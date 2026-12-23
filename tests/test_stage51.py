"""Analytical and technical tests; fixtures do not represent empirical study results."""
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout
from types import SimpleNamespace
from pathlib import Path
import tempfile
import io,json
import numpy as np
import cv2
import torch
from src.lens_soiling.temporal import Motion,MotionConfig,Maps,accumulate,contribution
from src.lens_soiling.temporal51 import (HISTORIES,ABLATIONS,build_maps,
    aggregate_cached,refine_b4,SensitivityRefiner)
from src.lens_soiling import stage51 as s
from src.lens_soiling.baseline import metrics_from_counts
from src.lens_soiling.common import write_json,sha256
from src.lens_soiling.stage5 import summarize_counts

def trans(dx,dy=0,q=1.):
    return Motion(np.array([[1.,0.,dx],[0.,1.,dy]]),q)

class Fake:
    def __init__(self):self.calls=0
    def features(self,rgb,p):return int(rgb[0,0,0])
    def estimate(self,a,b,shape):
        self.calls+=1
        return trans(b-a,q=.5)

class MathTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(42)
        self.p=self.rng.random((24,48),dtype=np.float32)
    def test_exact_full_accumulation_all_windows(self):
        past=[self.rng.random(self.p.shape,dtype=np.float32) for i in range(12)]
        motions=[trans(i-5,0.3*i,.2+.05*i) for i in range(12)]
        motions[4]=Motion(None,reason="few_matches")
        wins,_=build_maps(self.p,past,motions)
        for k,m in wins.items():
            direct=accumulate(self.p,past[-k:],motions[-k:])
            for name in ("p","b0","b1","C","S","g"):
                np.testing.assert_array_equal(getattr(m,name),getattr(direct,name))
    def test_ablations_exact_support(self):
        a,b=[self.rng.random(self.p.shape,dtype=np.float32) for _ in range(2)]
        past=[a,b]; motions=[trans(4,q=.5),Motion(None,reason="few_matches")]
        wins,ab=build_maps(self.p,past,motions)
        at=(10,20)
        self.assertAlmostEqual(wins[5].g[at],.0625)
        self.assertAlmostEqual(ab["no_q"].g[at],.125)
        self.assertAlmostEqual(ab["no_m"].g[at],.25)
        self.assertAlmostEqual(ab["no_qm"].g[at],.5)
        for m in [*wins.values(),*ab.values()]:
            self.assertEqual(m.g[10,0],0) # outside frame
            self.assertEqual(m.C[10,0],m.p[10,0])
            self.assertEqual(m.S[10,0],m.p[10,0])
        uq=accumulate(self.p,past,[trans(4,q=1.),motions[1]])
        u=accumulate(self.p,past,motions,unweighted=True)
        for name in ("C","S","g"):
            np.testing.assert_allclose(getattr(ab["no_q"],name),getattr(uq,name),atol=1e-14)
            np.testing.assert_array_equal(getattr(ab["no_qm"],name),getattr(u,name))
    def test_ablation_invalid_and_identity(self):
        singular=Motion(np.zeros((2,3)),1.)
        w,a=build_maps(self.p,[self.p],[singular])
        for m in [*w.values(),*a.values()]:np.testing.assert_array_equal(m.g,0)
        w,a=build_maps(self.p,[self.p],[trans(0,q=.6)])
        np.testing.assert_array_equal(w[5].g,0)
        np.testing.assert_allclose(a["no_m"].g,.6)
        np.testing.assert_allclose(a["no_qm"].g,1)
        np.testing.assert_allclose(a["no_m"].C,a["no_m"].S)
    def test_b4_analytic(self):
        p=np.array([[.5]]);u=np.array([[.65]]);g=np.ones_like(p)
        m=Maps(p,p,u,np.array([[.8]]),np.array([[.2]]),g,5,[])
        self.assertAlmostEqual(refine_b4(m,1).item(),.77189442,7)
        m.C,m.S=m.S,m.C
        self.assertLess(refine_b4(m,1).item(),u.item())
    def test_b4_zero_g_and_equal_maps(self):
        p=np.array([[0.,1.,.5]])
        u=np.array([[.2,.9,0.]])
        a=np.array([[.8,.4,.6]])
        b=np.array([[.4,.8,.2]])
        m=Maps(p,p,u,a,b,np.ones_like(p),5,[])
        expected=np.clip(u,1e-6,1-1e-6)
        np.testing.assert_array_equal(refine_b4(m,0),expected)
        m.g[:]=0;np.testing.assert_array_equal(refine_b4(m,4),expected)
        m.g[:]=1;m.S=m.C
        np.testing.assert_array_equal(refine_b4(m,4),expected)
    def test_b4_logit_bound(self):
        past=[self.rng.random(self.p.shape,dtype=np.float32) for _ in range(3)]
        w,_=build_maps(self.p,past,[trans(16,q=.8),trans(-4,q=.6),trans(2,q=.3)])
        m=w[5];u=np.clip(m.b1,1e-6,1-1e-6)
        for l in (0,.5,1,2,4):
            q=refine_b4(m,l)
            self.assertTrue(np.all((q>0)&(q<1)))
            logit=lambda x:np.log(x)-np.log1p(-x)
            self.assertTrue(np.all(np.abs(logit(q)-logit(u))<=l*m.g+1e-10))
    def test_first_frame_and_causality(self):
        a=Fake();r=SensitivityRefiner(estimator=a)
        def rgb(i):return np.full((*self.p.shape,3),i,np.uint8)
        m,_=r.step(rgb(0),self.p)
        for k in HISTORIES:
            self.assertEqual(m[k].h,0)
            np.testing.assert_array_equal(refine_b4(m[k],4),m[k].p)
        saved=[]
        for i in range(1,24):
            win,_=r.step(rgb(i),self.p)
            if i==12:saved.append(refine_b4(win[5],4).copy())
            self.assertEqual(win[12].h,min(i,12))
        self.assertEqual(a.calls,210)
        r2=SensitivityRefiner(estimator=Fake())
        for i in range(13):win,_=r2.step(rgb(i),self.p)
        np.testing.assert_array_equal(refine_b4(win[5],4),saved[0])
        win,_=r.step(rgb(0),self.p,reset=True);self.assertEqual(win[12].h,0)
    def test_grid_complete_zero_matches_controls(self):
        w,a=build_maps(self.p,[self.p],[trans(3)])
        result=dict(s.candidate_scores(w,a))
        self.assertEqual(len(result),33)
        self.assertEqual(set(result),set(s.candidate_keys()))
        gt=self.p>.5
        for threshold,control in ((.5,"B1_AUX"),(.6,"B1_K05")):
            np.testing.assert_array_equal(s.counts(result[("B4",0.,0.,threshold)],gt,threshold),
                                          s.counts(result[(control,0.,0.,threshold)],gt,threshold))
    def test_full_frame_orb_extended(self):
        cv2.setNumThreads(1)
        a=self.rng.integers(0,256,(256,384),dtype=np.uint8)
        a=cv2.GaussianBlur(a,(3,3),0);rgb=cv2.cvtColor(a,cv2.COLOR_GRAY2RGB)
        p=np.zeros(a.shape,np.float32);p[80:112,120:150]=.8
        r=SensitivityRefiner()
        r.step(rgb,p)
        dst=cv2.warpAffine(rgb,np.float32([[1,0,16],[0,1,8]]),(384,256))
        w,ab=r.step(dst,p)
        self.assertEqual(w[5].motion[0].reason,"ok")
        np.testing.assert_allclose(w[5].motion[0].matrix[:,2],[16,8],atol=2)
        for _,q in s.candidate_scores(w,ab):
            self.assertTrue(np.isfinite(q).all() and q.min()>=0 and q.max()<=1)

def fixture_rows(seed):
    rows=[]
    for method,b,l,t in s.candidate_keys():
        for w,n in (("all",24),("primary",12)):
            total=n*384*256
            for z in range(18):
                scene=f"scene{z//3}"
                for v in ("clean","opaque","semi"):
                    if v=="clean":tp,fp,fn=0,10,0
                    else:
                        # B4(.5) lambda=2 best; .6 lambda=4 better but not used in selection.
                        tp=500
                        if method=="B4" and l!=0:
                            tp+=int(20-5*abs(l-2)) if t==.5 else int(l*10)
                        fp,fn=100,600-tp
                    tn=total-tp-fp-fn
                    rows.append(dict(seed=seed,method=method,beta=b,**{"lambda":l},threshold=t,
                       window=w,source_id=f"s{z:02}",scene=scene,variant=v,frames=n,
                       tp=tp,fp=fp,fn=fn,tn=tn,**metrics_from_counts(tp,fp,fn,tn,v)))
    return rows

def old_rows(rows):
    names={"B0":"B0","B1_K05":"B1","B2_K05":"B2","B3_K05":"B3","B1_AUX":"B1"}
    return [{**r,"method":names[r["method"]]} for r in rows if r["method"] in names]

class ProtocolTests(unittest.TestCase):
    def test_config(self):
        self.assertEqual(s.config_at(Path("configs/stage51.yaml")),s.PLAN)
    def test_select_only_locked_threshold_tie(self):
        grid=[]
        for l in s.PLAN["b4_lambda_grid"]:
            for t in (.5,.6):
                grid.append(dict(method="B4",window="primary",threshold=t,**{"lambda":l},
                                 iou=.7 if t==.5 else .7+l/100))
        self.assertEqual(s.select_b4(grid),0)
        for r in grid:
            if r["threshold"]==.5 and r["lambda"]==2:r["iou"]+=.01
        self.assertEqual(s.select_b4(grid),2)
    def test_parity_and_tamper(self):
        rows=fixture_rows(42)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);s.table(p/"sequence_metrics.csv",old_rows(rows))
            self.assertEqual(s.compare_stage5_counts(rows,p),dict(stage5_exact_sequence_rows=540,b4_zero_exact_sequence_rows=216))
            bad=next(r for r in rows if r["method"]=="B3_K05")
            bad["fp"]+=1
            with self.assertRaises(ValueError):s.compare_stage5_counts(rows,p)
    def test_real_driver_small_fixture(self):
        class Net(torch.nn.Module):
            def forward(self,x):return (x[:,0:1]-.5)*8
        rows=[dict(source_id=f"s{i:02}",scene="urban",variant=v,sequence_id=f"s{i:02}__{v}",frame_index=str(f))
              for i in range(18) for v in ("clean","opaque","semi") for f in range(1,25)]
        ix=SimpleNamespace(rows={"val":rows},width=16,height=16,identity=lambda:{"fixture":True})
        def obs(index,r):
            rgb=np.zeros((16,16,3),np.uint8)
            if r["variant"]!="clean":rgb[4:8,4:8]=255
            return rgb
        def ref(index,r):return obs(index,r)[:,:,0]>0
        old={"checkpoint_sha256":"fixture"}
        f=dict(config=s.FIXED,stage5_runs={"42":"fixture"})
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"out"
            with patch.object(s,"verify_seed_inputs",return_value=(old,{"config":{"batch_size":4}},Net(),{"fixture":True})), \
                 patch.object(s,"observed",side_effect=obs),patch.object(s,"reference",side_effect=ref), \
                 patch.object(s,"compare_stage5_counts",return_value={"fixture":True}),redirect_stdout(io.StringIO()):
                s.evaluate_seed(ix,Path(d),Path(d),42,out,torch.device("cpu"),s.PLAN,f)
            rep=json.loads((out/"completed.json").read_text())
            self.assertEqual(rep["rows"],1296);self.assertEqual(rep["sequence_metric_rows"],3564)
            self.assertFalse(rep["test_evaluated"])
    def test_full_summary_fixture_and_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);stage5=root/"stage5";stage5.mkdir();runs=[]
            identity={"fixture":True};env={"fixture":True}
            f=dict(dataset=identity,checkpoints={str(i):str(i) for i in s.SEEDS},
                   stage5_runs={str(i):"fixture"+str(i) for i in s.SEEDS},
                   parameters={"fixture":True})
            for seed in s.SEEDS:
                p=root/f"seed{seed}";p.mkdir();runs.append(p)
                old=stage5/f"seed{seed}";old.mkdir()
                rows=fixture_rows(seed)
                s.table(old/"sequence_metrics.csv",old_rows(rows))
                s.table(p/"sequence_metrics.csv",rows)
                src=summarize_counts(rows);s.table(p/"source_metrics.csv",src)
                diag=[dict(seed=seed,source_id=f"s{i:02}",scene=f"scene{i//3}",variant=v,frame=j,
                           history=k,weighting=mode,h=k,accepted=k,mean_g=.1,active_fraction=.8,mean_abs_contrast=.01)
                      for i in range(18) for v in ("clean","opaque","semi") for j in range(13,25)
                      for k,mode in [(k,"full") for k in HISTORIES]+[(5,m) for m in ABLATIONS]]
                s.table(p/"frame_diagnostics.csv",diag)
                write_json(p/"preview_index.json",[dict(source_id="s00",scene="scene0",variant="clean",frame=13)])
                a=np.full((1,8,8),.5)
                np.savez_compressed(p/"preview_arrays.npz",rgb=np.zeros((1,8,8,3),np.uint8),
                        mask=np.zeros_like(a,bool),p=a,b0=a,b1=a,C=a,S=a,g=a)
                write_json(p/"completed.json",dict(status="completed",mode="stage51_validation_only",
                     test_evaluated=False,seed=seed,plan=s.PLAN,dataset=identity,checkpoint_sha256=str(seed),
                     stage5_completed_sha256=f["stage5_runs"][str(seed)],code=s.code_identity(),
                     stage5_code=s.stage5_code(),baseline_code=s.baseline_code(),environment=env,rows=1296,
                     parity=s.compare_stage5_counts(rows,old),sequence_metric_rows=len(rows),source_metric_rows=len(src),
                     files_sha256={q.name:sha256(q) for q in p.iterdir()}))
            out=root/"summary"
            with patch.object(s,"check_prior_seed",return_value={"environment":env}),redirect_stdout(io.StringIO()):
                s.summarize(runs,out,stage5,s.PLAN,f)
                r=json.loads((out/"summary.json").read_text())
                self.assertEqual(r["selected_b4_lambda"],2.)
                self.assertGreater(r["b4_validation_gain_at_aux"],0)
                self.assertEqual(len(r["selected_primary"]),7)
                self.assertTrue((out/"preview_seed44.png").is_file())
                frozen=json.loads((out/"frozen_stage51_parameters.json").read_text())
                self.assertEqual(frozen["original_primary_parameters"],f["parameters"])
                with (runs[0]/"sequence_metrics.csv").open("a") as file:file.write("tampered")
                with self.assertRaises(ValueError):s.read_run(runs[0],42,f,s.PLAN,stage5)

if __name__=="__main__":
    unittest.main()
