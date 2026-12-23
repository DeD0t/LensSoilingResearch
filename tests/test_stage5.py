"""Analytical/technical tests, not evidence of segmentation gain on real data."""
import unittest
from pathlib import Path
import tempfile
import numpy as np
import cv2
import torch
from src.lens_soiling.temporal import (Motion,MotionConfig,Maps,ORBMotion,TemporalRefiner,
    Features,affine_valid,accumulate,contribution,refine)
from src.lens_soiling.stage5 import (config_at, count_grid, choose, grid_tables,
    summarize_counts, paired_val, maps_for_grid,predict,read_seed,summarize,table, FIXED, code_identity,
    baseline_code_identity, candidates, THRESHOLDS)
from src.lens_soiling.baseline import LightUNet, metrics_from_counts
from src.lens_soiling.common import write_json,sha256

def translation(dx,dy=0,q=1):
    return Motion(np.array([[1.,0.,dx],[0.,1.,dy]]),q)

class FakeMotion:
    def features(self,rgb,p): return rgb[0,0,0].item()
    def estimate(self,a,b,shape): return translation(b-a)

class TemporalTests(unittest.TestCase):
    def setUp(self):
        self.p=np.full((24,48),.5,np.float32)
    def test_example(self):
        p=np.array([[.5]]);g=np.ones_like(p)
        for c,s,q in ((.8,.2,.77189442),(.2,.8,.22810558)):
            m=Maps(p,p,p,np.full_like(p,c),np.full_like(p,s),g,5,[])
            r,z=refine(m)
            self.assertAlmostEqual(r.item(),(.5+c)/2)
            self.assertAlmostEqual(z.item(),q,7)
    def test_fallback(self):
        for past,trans in (([],[]),([self.p],[translation(0)]),
                           ([self.p],[Motion(None,reason="few_matches")]),
                           ([self.p],[translation(100)])):
            m=accumulate(self.p,past,trans)
            r,q=refine(m)
            np.testing.assert_array_equal(m.g,0)
            np.testing.assert_array_equal(q,m.p)
            np.testing.assert_array_equal(r,m.p)
    def test_clipping_and_lambda_zero(self):
        p=np.array([[0,1,.4]],np.float32)
        m=accumulate(p,[],[])
        np.testing.assert_array_equal(refine(m,lam=0)[1],m.p)
        m=accumulate(self.p,[np.full_like(self.p,.8)],[translation(16)])
        r,q=refine(m,lam=0)
        np.testing.assert_array_equal(r,q)
        r,q=refine(m,lam=2)
        np.testing.assert_allclose(q,r) # constant P_i -> C=S
    def test_sign_and_border(self):
        a=np.zeros_like(self.p);a[:,4:8]=1
        m=accumulate(self.p,[a],[translation(16)])
        self.assertEqual(m.S[8,20],1)
        self.assertEqual(m.C[8,20],0)
        self.assertEqual(m.g[8,0],0)
        self.assertEqual(m.S[8,0],m.p[8,0])
        self.assertEqual(m.g[8,16],1) # sample x=0 valid
        m=accumulate(self.p,[a],[translation(-16)])
        self.assertEqual(m.g[8,31],1) # sample x=W-1 valid
        self.assertEqual(m.g[8,32],0)
    def test_exact_bilinear(self):
        a=np.tile(np.linspace(0,1,48,dtype=np.float32),(24,1))
        m=accumulate(self.p,[a],[translation(2.25)])
        self.assertAlmostEqual(m.S[10,12],.25*a[10,9]+.75*a[10,10])
        self.assertAlmostEqual(m.g[10,12],2.25/16)
    def test_same_weights(self):
        a=np.zeros_like(self.p);a[:,8:12]=1
        b=np.ones_like(a)
        m=accumulate(self.p,[a,b],[translation(16,q=.5),Motion(None)])
        self.assertAlmostEqual(m.g[10,24],.25)
        self.assertEqual(m.C[10,24],0)
        self.assertEqual(m.S[10,24],1)
    def test_reject(self):
        for T in (np.zeros((2,3)),np.array([[-1.,0,0],[0,1,0]]),
                  np.array([[.49,0,0],[0,1,0]]),np.array([[np.nan,0,0],[0,1,0]])):
            self.assertFalse(affine_valid(T))
            m=accumulate(self.p,[self.p],[Motion(T,1.)])
            np.testing.assert_array_equal(m.g,0)
    def test_fixed_vs_moving(self):
        a=np.zeros_like(self.p);a[:,24:32]=.9
        m=accumulate(self.p,[a],[translation(16)])
        r,q=refine(m)
        self.assertGreater(q[10,26],r[10,26]) # fixed coordinate
        self.assertLess(q[10,42],r[10,42]) # shifted scene response
        # broad fixed dirt may overlap both systems, so contrast can disappear
        a[:]=.9;m=accumulate(self.p,[a],[translation(16)])
        r,q=refine(m);np.testing.assert_allclose(r,q)
    def test_logit_bound(self):
        rng=np.random.default_rng(42)
        m=accumulate(rng.random(self.p.shape,dtype=np.float32),
                     [rng.random(self.p.shape,dtype=np.float32) for _ in range(2)],
                     [translation(9.3,q=.4),translation(-2.2,q=.9)])
        for lam in (0,.5,1,2):
            r,q=refine(m,lam=lam)
            self.assertTrue(np.all((q>0)&(q<1)))
            logit=lambda a:np.log(a)-np.log1p(-a)
            self.assertTrue(np.all(np.abs(logit(q)-logit(r))<=lam*m.g+1e-8))
    def test_reset_causality_transition(self):
        r=TemporalRefiner(2,estimator=FakeMotion())
        def rgb(v):return np.full((*self.p.shape,3),v,np.uint8)
        m0=r.step(rgb(0),self.p)
        m1=r.step(rgb(16),np.zeros_like(self.p))
        saved=refine(m1)[1].copy()
        m2=r.step(rgb(32),np.ones_like(self.p))
        self.assertEqual(m2.h,2)
        np.testing.assert_array_equal(refine(m1)[1],saved)
        # Disappearance can produce persistence until history is replaced.
        m3=r.step(rgb(0),np.zeros_like(self.p),reset=True)
        self.assertEqual(m3.h,0);np.testing.assert_array_equal(refine(m3)[1],m3.p)
        self.assertEqual(m0.h,0)
        # repeat prefix with different future
        s=TemporalRefiner(2,estimator=FakeMotion())
        s.step(rgb(0),self.p)
        np.testing.assert_array_equal(refine(s.step(rgb(16),np.zeros_like(self.p)))[1],saved)
    def test_orb_translation(self):
        cv2.setNumThreads(1)
        rng=np.random.default_rng(2026)
        gray=rng.integers(0,256,(256,384),dtype=np.uint8)
        gray=cv2.GaussianBlur(gray,(3,3),0)
        img=cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
        T=np.float32([[1,0,16],[0,1,8]])
        dst=cv2.warpAffine(img,T,(384,256))
        p=np.zeros(gray.shape,np.float32)
        orb=ORBMotion()
        a,b=orb.features(img,p),orb.features(dst,p)
        motion=orb.estimate(a,b,p.shape)
        self.assertEqual(motion.reason,"ok")
        np.testing.assert_allclose(motion.matrix[:,:2],np.eye(2),atol=.02)
        np.testing.assert_allclose(motion.matrix[:,2],[16,8],atol=2)
        self.assertGreater(motion.q,0)
        p[:]=1.
        masked=orb.features(img,p)
        self.assertEqual(len(masked.xy),0)
        self.assertEqual(orb.estimate(masked,b,p.shape).reason,"no_descriptors")
    def test_full_affine_non_similarity(self):
        cv2.setNumThreads(1)
        rng=np.random.default_rng(42)
        gray=cv2.GaussianBlur(rng.integers(0,256,(256,384),dtype=np.uint8),(3,3),0)
        rgb=cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
        T=np.float32([[1.01,.06,8],[-.03,.96,10]])
        dst=cv2.warpAffine(rgb,T,(384,256))
        p=np.zeros(gray.shape,np.float32)
        orb=ORBMotion();result=orb.estimate(orb.features(rgb,p),orb.features(dst,p),p.shape)
        self.assertEqual(result.reason,"ok")
        np.testing.assert_allclose(result.matrix[:,:2],T[:,:2],atol=.02)
        np.testing.assert_allclose(result.matrix[:,2],T[:,2],atol=2)
        self.assertGreater(result.inliers,20)
    def test_unweighted_ablation(self):
        m=accumulate(self.p,[self.p,self.p],[translation(4,q=.5),Motion(None)],unweighted=True)
        self.assertEqual(m.g[10,10],.5)
    def test_grid_counts(self):
        p=np.array([[.3,.5,.9,0.]])
        m=np.array([[1,0,1,0]],bool)
        np.testing.assert_array_equal(count_grid(p,m)[2],[1,1,1,1])
    def test_model_inference(self):
        torch.set_num_threads(2)
        model=LightUNet().eval()
        rng=np.random.default_rng(7)
        rgb=rng.integers(0,256,(32,48,3),dtype=np.uint8)
        other=np.zeros_like(rgb)
        p=predict(model,[rgb],torch.device("cpu"))[0]
        bat=predict(model,[rgb,other],torch.device("cpu"))[0]
        np.testing.assert_allclose(p,bat,atol=2e-6)
        r=TemporalRefiner(5)
        m=r.step(rgb,p)
        np.testing.assert_array_equal(m.b0,p)
        self.assertEqual(len(list(maps_for_grid(m))),14)

class SelectionTests(unittest.TestCase):
    def test_sequential_selection(self):
        a=[]
        for m,b,l,t,iou in (("B0",0,0,.4,.7),("B0",0,0,.5,.6),
              ("B1",0,0,.4,.6),("B1",0,0,.5,.65),
              ("B2",.5,0,.5,.8),("B2",.75,0,.4,.79),
              ("B3",.75,2,.4,.99),("B3",.5,1,.5,.81)):
            a.append(dict(method=m,beta=b,**{"lambda":l},threshold=t,window="primary",iou=iou,fpa=.01))
        p,aux=choose(a)
        self.assertEqual(p["B3"],dict(beta=.5,lam=1,threshold=.5))
        self.assertEqual(aux["B0"],.4)
        a[-1]["iou"]=.79
        p,_=choose(a);self.assertEqual(p["B3"]["lam"],0)
    def test_full_report_fixture(self):
        # Exercise 3-seed, 18-source aggregation, hashes, preview and freeze.
        # All variables are manufactured fixture counts, never study data.
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);runs=[]
            for seed in (42,43,44):
                p=root/str(seed);p.mkdir();runs.append(p)
                rows=[]
                for method,b,l in candidates():
                    for t in THRESHOLDS:
                        for w,n in (("all",24),("primary",12)):
                            total=n*384*256
                            for s in range(18):
                                for v in ("clean","opaque","semi"):
                                    c=(0,10,0,total-10) if v=="clean" else (500,100,50,total-650)
                                    rows.append(dict(seed=seed,method=method,beta=b,**{"lambda":l},
                                    threshold=t,window=w,source_id=f"s{s:02}",scene="urban",
                                    variant=v,frames=n,tp=c[0],fp=c[1],fn=c[2],tn=c[3],
                                    **metrics_from_counts(*c,v)))
                table(p/"sequence_metrics.csv",rows)
                table(p/"source_metrics.csv",summarize_counts(rows))
                (p/"registration_pairs.csv").write_text("fixture\n")
                diag=[dict(seed=seed,source_id=f"s{s:02}",scene="urban",variant=v,frame=f,
                           h=5,accepted=0,mean_g=0,active_fraction=0,mean_abs_contrast=0)
                      for s in range(18) for v in ("clean","opaque","semi") for f in range(13,25)]
                table(p/"frame_diagnostics.csv",diag)
                write_json(p/"preview_index.json",[dict(source_id="s00",variant="clean",scene="urban",frame=13)])
                a=np.full((1,8,8),.5)
                np.savez_compressed(p/"preview_arrays.npz",rgb=np.zeros((1,8,8,3),np.uint8),
                    mask=np.zeros_like(a,bool),p=a,b0=a,b1=a,C=a,S=a,g=a)
                write_json(p/"completed.json",dict(status="completed",mode="validation_only",test_evaluated=False,
                    seed=seed,config=FIXED,code=code_identity(),baseline_code=baseline_code_identity(),
                    dataset={"fixture":True},environment={"fixture":True},checkpoint_sha256=str(seed),
                    files_sha256={f.name:sha256(f) for f in p.iterdir()}))
            out=root/"summary";summarize(runs,out)
            import json
            report=json.loads((out/"summary.json").read_text())
            self.assertEqual(report["parameters"]["B3"]["lam"],0)
            self.assertEqual(report["mean_paired_validation_delta"],0)
            self.assertEqual(len(report["selected_primary"]),4)
            self.assertTrue((out/"preview_seed44.png").is_file())
            with (runs[0]/"sequence_metrics.csv").open("a") as f:f.write("tampered")
            with self.assertRaises(ValueError):read_seed(runs[0],42)
    def test_validation_driver_fixture(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from src.lens_soiling import stage5
        from contextlib import redirect_stdout
        import io,json
        class Net(torch.nn.Module):
            def forward(self,x): return (x[:,0:1]-.5)*8
        identity={"fixture":True}
        cfg={"batch_size":4}
        ck=dict(seed=42,dataset=identity,config=cfg,epoch=18,base_channels=16)
        rows=[dict(source_id=f"s{s:02}",scene="urban",variant=v,
                   sequence_id=f"s{s:02}__{v}",frame_index=str(f))
              for s in range(18) for v in ("clean","opaque","semi") for f in range(1,25)]
        ix=SimpleNamespace(rows={"val":rows},width=16,height=16,identity=lambda:identity)
        def obs(index,r):
            a=np.zeros((16,16,3),np.uint8)
            if r["variant"]!="clean": a[4:8,4:8]=255
            return a
        def ref(index,r):return obs(index,r)[:,:,0]>0
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); run=root/"run"; (run/"validation").mkdir(parents=True)
            (run/"validation"/"baseline_metrics.json").write_text("{}")
            out=root/"out"
            with patch.object(stage5,"verify_seed",return_value=({"config":cfg},{"checkpoint_sha256":"fixture","best_epoch":18})), \
                 patch.object(stage5,"load_trained_baseline",return_value=(Net(),ck)), \
                 patch.object(stage5,"configure_runtime"),patch.object(stage5,"observed",side_effect=obs), \
                 patch.object(stage5,"reference",side_effect=ref),patch.object(stage5,"parity",return_value={"fixture":True}), \
                 redirect_stdout(io.StringIO()):
                stage5.evaluate_seed(ix,run,42,out,torch.device("cpu"),FIXED)
            report=json.loads((out/"completed.json").read_text())
            self.assertEqual(report["rows"],1296)
            self.assertFalse(report["test_evaluated"])
            self.assertEqual(report["registration_reason_counts"],{"no_descriptors":54*105})
    def test_config(self):
        self.assertEqual(config_at(Path("configs/temporal.yaml")),FIXED)

if __name__=="__main__":
    unittest.main()
