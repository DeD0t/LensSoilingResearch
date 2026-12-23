"""Stage-6 analytical and generated fixture tests, NOT thesis results."""
import io
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from contextlib import redirect_stdout
import unittest
import numpy as np
import cv2
import torch

from src.lens_soiling import stage6 as s,stats6,stage6_real as real
from src.lens_soiling.baseline import metrics_from_counts
from src.lens_soiling.baseline_data import SCENES,VARIANTS
from src.lens_soiling.common import write_json,sha256,read_csv
from src.lens_soiling.temporal51 import build_maps,SensitivityRefiner
from src.lens_soiling.temporal import Motion,MotionConfig
from src.lens_soiling.correlation6 import ncc,CorrelationRefiner

IDS={(f"s{i:02}",SCENES[i//3],v) for i in range(18) for v in VARIANTS}
def fixture(config,seed):
    rows=[]
    for m,(b,l,t) in config.items():
        for w,n in s.PLAN["windows"].items():
            for sid,scene,v in sorted(IDS):
                tp,fp,fn=0,10,0
                if v!="clean":
                    tp=600 if m in ("B3","B4","B4_AUX") else 500
                    fp=100;fn=1000-tp
                tn=n*384*256-tp-fp-fn
                rows.append(dict(seed=seed,method=m,beta=b,**{"lambda":l},threshold=t,window=w,
                      source_id=sid,scene=scene,variant=v,frames=n,
                      tp=tp,fp=fp,fn=fn,tn=tn,**metrics_from_counts(tp,fp,fn,tn,v)))
    return rows

class MathTests(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)
        self.rng=np.random.default_rng(42)
    def test_ncc_exact_affine_intensity_and_degenerate(self):
        a=self.rng.uniform(.1,.5,(35,57))
        np.testing.assert_allclose(ncc(a,1.3*a+.1,9),1,atol=1e-12)
        np.testing.assert_array_equal(ncc(a,1-a,9),0)
        np.testing.assert_array_equal(ncc(a,np.ones_like(a),9),0)
    def test_ncc_causal_reset(self):
        gray=self.rng.integers(0,255,(32,48),dtype=np.uint8)
        rgb=cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
        ref=CorrelationRefiner((9,))
        self.assertFalse(ref.step(rgb)[9].any())
        np.testing.assert_allclose(ref.step(rgb)[9],1)
        saved=ref.step(rgb)[9].copy();ref.step(255-rgb)
        ref.reset();ref.step(rgb);ref.step(rgb)
        np.testing.assert_array_equal(ref.step(rgb)[9],saved)
        ref.reset();self.assertFalse(ref.step(rgb)[9].any())
    def test_exact_frozen_maps(self):
        p=self.rng.random((32,48),dtype=np.float32)
        old=self.rng.random((32,48),dtype=np.float32)
        wins,abl=build_maps(p,[old],[Motion(np.array([[1.,0.,4.],[0.,1.,0.]]),.7)])
        maps=s.score_maps(wins,abl)
        self.assertEqual(len(maps),25)
        self.assertEqual(set(maps),set(s.settings()))
        np.testing.assert_array_equal(maps["B0"],p)
        np.testing.assert_array_equal(maps["B4"],maps["B4_AUX"])
        np.testing.assert_allclose(maps["B1"],(p.astype(float)+old)/2)
        self.assertTrue(all(np.isfinite(v).all() for v in maps.values()))
    def test_bootstrap_independent_source_units(self):
        z=stats6.bootstrap([.01]*18)
        self.assertAlmostEqual(z["mean_delta"],.01)
        self.assertAlmostEqual(z["ci95_low"],.01)
        self.assertEqual(z["positive"],18)
        a=stats6.bootstrap(np.linspace(-.1,.1,18))
        self.assertLess(a["ci95_low"],0);self.assertGreater(a["ci95_high"],0)
        self.assertEqual(a,stats6.bootstrap(np.linspace(-.1,.1,18)))
    def test_physical_calibration_reference(self):
        a=np.full((256,384,3),110,np.uint8);b=a.copy()
        dirty=a.copy();dirty[90:150,100:160]=180
        mask,diag,support=real.calibration_mask([(a,b,dirty)]*3)
        self.assertTrue(mask[110,130]);self.assertFalse(mask[0,0])
        self.assertEqual(len(diag),3);self.assertTrue(np.isfinite(support).all())
    def test_standalone_benchmark_exact_masks(self):
        class Net(torch.nn.Module):
            def forward(self,x):return (x[:,:1]-.5)*8
        torch.set_num_threads(2)
        model=Net()
        ref=SensitivityRefiner()
        methods=("B0","B1","B2","B3","B4")
        pipes={m:s.InferenceMethod(m,model,torch.device("cpu"),MotionConfig(),{"window":9,"threshold":.7}) for m in methods}
        a=self.rng.integers(0,255,(256,384),dtype=np.uint8)
        for i in range(4):
            img=cv2.cvtColor(np.roll(a,5*i,axis=1),cv2.COLOR_GRAY2RGB)
            p=s.predict(model,[img],torch.device("cpu"))[0]
            w,ab=ref.step(img,p);scores=s.score_maps(w,ab)
            for m,pipe in pipes.items():
                np.testing.assert_array_equal(pipe.step(img),scores[m]>=s.settings()[m][-1])


class ProtocolTests(unittest.TestCase):
    def test_counts_recompute_and_tamper(self):
        c=s.settings();rows=fixture(c,42)
        src=s.validate_counts(rows,c,IDS,42)
        self.assertEqual(len(rows),2700);self.assertEqual(len(src),900)
        rows[0]["fp"]+=1
        with self.assertRaises(ValueError):s.validate_counts(rows,c,IDS,42)
    def test_reference_mismatch(self):
        rows=fixture(s.settings(),42)
        r=next(r for r in rows if r["method"]=="B3" and r["variant"]=="opaque")
        r["fn"]+=1;r["tn"]-=1
        with self.assertRaises(ValueError):s.validate_counts(rows,s.settings(),IDS,42)
    def test_correlation_validation_selection(self):
        c=s.corr_config();src=s.validate_counts(fixture(c,0),c,IDS,0)
        selection,grid=s.select_corr(src)
        self.assertEqual((selection["window"],selection["threshold"]),(9,.95))
        self.assertEqual(len(grid),30)
    def test_full_summary_fixture(self):
        # Complete 18-source counts with three neural runs and single NCC.
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);all_settings=s.settings();digest="fixture"
            identity={"fixture":True};env={"fixture":True}
            protocol=dict(dataset=identity,checkpoints={str(x):str(x) for x in s.SEEDS},
                          environment=env,settings={k:list(v) for k,v in all_settings.items()},
                          correlation={"window":9,"threshold":.7})
            for seed in s.SEEDS:
                path=root/f"seed{seed}";path.mkdir()
                rows=fixture(all_settings,seed)
                src=s.validate_counts(rows,all_settings,IDS,seed)
                s.table(path/"sequence_metrics.csv",rows);s.table(path/"source_metrics.csv",src)
                diag=[dict(seed=seed,source_id=sid,scene=scene,variant=v,frame=f,history=k,h=min(k,f-1),
                           accepted=min(k,f-1),mean_g=.1,active_fraction=.3,mean_abs_contrast=.05)
                      for sid,scene,v in sorted(IDS) for f in range(1,25) for k in s.HISTORIES]
                s.table(path/"frame_diagnostics.csv",diag)
                if seed==42:
                    c=s.corr_config(protocol["correlation"]);rows0=fixture(c,0)
                    src0=s.validate_counts(rows0,c,IDS,0)
                    s.table(path/"correlation_sequence_metrics.csv",rows0);s.table(path/"correlation_source_metrics.csv",src0)
                    for scene in SCENES:(path/f"preview_{scene}.png").write_bytes(b"fixture")
                write_json(path/"completed.json",dict(status="completed",mode="stage6_final_test",test_evaluated=True,seed=seed,
                    protocol_sha256=digest,stage51_frozen_sha256=s.STAGE51_SHA,dataset=identity,
                    checkpoint_sha256=str(seed),code=s.code_identity(),environment=env,rows=1296,
                    sequence_metric_rows=len(rows),source_metric_rows=len(src),
                    files_sha256={p.name:sha256(p) for p in path.iterdir()}))
            out=root/"summary";a=SimpleNamespace(out=out,runs_dir=root)
            ix=SimpleNamespace(identity=lambda:identity)
            with patch.object(s,"rows_for",return_value=[dict(source_id=x,scene=y,variant=z) for x,y,z in IDS]),redirect_stdout(io.StringIO()):
                s.summarize(a,ix,protocol,digest)
            report=s.load_json(out/"summary.json")
            self.assertEqual(report["primary_conclusion"],"supported")
            self.assertEqual(len(report["primary_metrics"]),8)
            self.assertEqual(report["independent_test_sources"],18)
            self.assertEqual(next(r for r in report["primary_metrics"] if r["method"]=="NCC")["seeds"],0)
            with (root/"seed42"/"sequence_metrics.csv").open("a") as f:f.write("tampered")
            with self.assertRaises(ValueError):s.read_test_run(root/"seed42",42,protocol,digest,IDS)
    def test_freeze_validation_only_and_tamper(self):
        c=s.corr_config();seq=fixture(c,0);src=s.validate_counts(seq,c,IDS,0)
        rows=[dict(source_id=x,scene=y,variant=z) for x,y,z in IDS]
        ix=SimpleNamespace(identity=lambda:{"fixture":True},rows={"val":rows})
        frozen=dict(checkpoints={str(x):str(x) for x in s.SEEDS},
                    stage51_runs={str(x):str(x) for x in s.SEEDS})
        env={"opencv":cv2.__version__}
        with tempfile.TemporaryDirectory() as d:
            a=SimpleNamespace(protocol_dir=Path(d)/"protocol")
            with patch.object(s,"corr_pass",return_value=(seq,src)) as called,redirect_stdout(io.StringIO()):
                s.freeze(a,ix,frozen,env)
                called.assert_called_once_with(ix,rows)
            protocol,digest=s.read_protocol(a,ix,frozen,env)
            self.assertFalse(protocol["test_evaluated"])
            self.assertEqual(digest,sha256(a.protocol_dir/"protocol.json"))
            with self.assertRaises(ValueError):s.freeze(a,ix,frozen,env)
            with (a.protocol_dir/"correlation_val_counts.csv").open("a") as f:f.write("tampered")
            with self.assertRaises(ValueError):s.read_protocol(a,ix,frozen,env)
    def test_test_driver_on_small_generated_fixture(self):
        class Net(torch.nn.Module):
            def forward(self,x):return (x[:,:1]-.5)*8
        torch.set_num_threads(2)
        rows=[dict(source_id=sid,scene=scene,variant=v,sequence_id=sid+"__"+v,frame_index=f)
              for sid,scene,v in sorted(IDS,key=lambda r:(r[0],VARIANTS.index(r[2])))
              for f in range(1,25)]
        ix=SimpleNamespace(identity=lambda:{"fixture":True},width=16,height=16)
        def obs(index,r):
            rgb=np.zeros((16,16,3),np.uint8)
            if r["variant"]!="clean":rgb[4:8,4:8]=255
            return rgb
        def gt(index,r):return obs(index,r)[:,:,0]>0
        validate=s.validate_counts
        protocol=dict(checkpoints={"42":"fixture"},correlation={"window":9,"threshold":.7})
        old=dict(config={"motion":vars(MotionConfig())})
        with tempfile.TemporaryDirectory() as d:
            a=SimpleNamespace(confirm_holdout=True,seed=42,device="cpu",out=Path(d)/"run")
            with patch.object(s,"load_model",return_value=({"config":{"batch_size":4}},Net(),{"fixture":True})), \
                 patch.object(s,"rows_for",return_value=rows),patch.object(s,"observed",side_effect=obs), \
                 patch.object(s,"reference",side_effect=gt), \
                 patch.object(s,"validate_counts",side_effect=lambda seq,c,ids,seed:validate(seq,c,ids,seed,pixels=256)), \
                 redirect_stdout(io.StringIO()):
                s.test_seed(a,ix,old,protocol,"fixture")
            done=s.load_json(a.out/"completed.json")
            self.assertTrue(done["test_evaluated"]);self.assertEqual(done["sequence_metric_rows"],2700)
            self.assertEqual(len(read_csv(a.out/"correlation_sequence_metrics.csv")),108)
            self.assertTrue(all((a.out/f"preview_{scene}.png").exists() for scene in SCENES))
    def test_test_requires_explicit_confirmation_before_data_access(self):
        a=SimpleNamespace(confirm_holdout=False)
        with patch.object(s,"rows_for",side_effect=AssertionError("Must not open test")):
            with self.assertRaises(ValueError):s.test_seed(a,None,None,None,None)

if __name__=="__main__":unittest.main()
