"""Technical fixtures: not scientific data or trained checkpoint results."""
import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import threading
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
import torch

from src.lens_soiling import demo7 as d, stage6, stage5
from src.lens_soiling.baseline import LightUNet
from src.lens_soiling.temporal import MotionConfig
from src.lens_soiling.temporal51 import SensitivityRefiner
from src.lens_soiling.correlation6 import CorrelationRefiner
from src.lens_soiling.common import sha256
from src.lens_soiling.stage7 import pct


def protocol():
    return dict(plan=stage6.PLAN,settings={k:list(v) for k,v in stage6.settings().items()},
                correlation={"window":9,"threshold":.9},checkpoints={str(s):"fixture" for s in stage5.SEEDS},
                dataset={"fixture":True})


class FixtureModel(torch.nn.Module):
    def forward(self,x):
        return 12*(x[:,:1]-.5)


def context(root,rows=()):
    ix=SimpleNamespace(rows={"val":list(rows)})
    return d.Context(d.Paths(root),ix,protocol(),{},[],None,"",MotionConfig(),1e-6,{"fixture":True})


def loader(*args):
    return FixtureModel().eval(),torch.device("cpu"),"fixture",{"fixture":True}


def image_file(path,seed=1):
    rgb=np.random.default_rng(seed).integers(0,256,(256,384,3),dtype=np.uint8)
    Image.fromarray(rgb).save(path)
    return rgb


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2);cv2.setNumThreads(1)

    def test_exact_hash_guard(self):
        with TemporaryDirectory() as t:
            p=Path(t)/"doc.json";p.write_text('{"a":1}')
            self.assertEqual(d.exact_json(p,sha256(p)),{"a":1})
            with self.assertRaises(ValueError):d.exact_json(p,"invalid")

    def test_catalog_filters_and_rejects_bad_sequences(self):
        rows=[dict(split="val",sequence_id="s",frame_index=i) for i in reversed(range(1,25))]
        self.assertEqual([x["frame_index"] for x in d.sequence_catalog(SimpleNamespace(rows={"val":rows,"test":[None]}))["s"]],list(range(1,25)))
        with self.assertRaises(ValueError):d.sequence_catalog(SimpleNamespace(rows={"val":rows[:-1]}))
        rows[0]["split"]="test"
        with self.assertRaises(ValueError):d.sequence_catalog(SimpleNamespace(rows={"val":rows}))

    def test_photo_has_no_temporal_methods(self):
        p=protocol()
        engine=d.FrameEngine(lambda a:np.full(a.shape[:2],.7,np.float32),p,MotionConfig(),1e-6,temporal=False)
        maps,diag,debug=engine.step(np.zeros((256,384,3),np.uint8))
        self.assertEqual(list(maps),["B0"]);self.assertTrue(maps["B0"].all())
        self.assertIsNone(diag["mean_g"]);self.assertEqual(debug,{})

    def test_first_frame_and_clear_history(self):
        p=protocol()
        engine=d.FrameEngine(lambda a:a[:,:,0].astype(np.float32)/255,p,MotionConfig(),1e-6,temporal=True)
        a=np.full((256,384,3),150,np.uint8)
        m,x,_=engine.step(a);self.assertEqual(x["history"],0)
        self.assertEqual(x["accepted"],0);self.assertEqual(x["mean_g"],0)
        for k in ("B1","B2","B3","B4"):np.testing.assert_array_equal(m[k],m["B0"])
        self.assertFalse(m["NCC"].any())
        engine.step(a);engine.reset();self.assertEqual(engine.step(a)[1]["history"],0)

    def test_cut_reset_external_only(self):
        p=protocol()
        engine=d.FrameEngine(lambda a:a[:,:,0].astype(np.float32)/255,p,MotionConfig(),1e-6,temporal=True,reset_on_cut=True)
        black=np.zeros((256,384,3),np.uint8);white=np.full_like(black,255)
        engine.step(black)
        m,x,_=engine.step(white)
        self.assertTrue(x["cut_reset"]);self.assertEqual(x["history"],0);self.assertTrue(m["B3"].all())
        self.assertFalse(m["NCC"].any())

    def test_exact_stage6_method_parity(self):
        p=protocol()
        base=np.random.default_rng(42).integers(0,256,(256,384,3),dtype=np.uint8)
        def score(a):return a[:,:,0].astype(np.float32)/255
        demo=d.FrameEngine(score,p,MotionConfig(),1e-6,temporal=True)
        research=SensitivityRefiner(MotionConfig(),1e-6)
        ncc=CorrelationRefiner((9,))
        for i in range(8):
            # Real ORB/RANSAC on a shifting textured technical fixture.
            a=cv2.warpAffine(base,np.float32([[1,0,i*3],[0,1,i]]),(384,256),borderMode=cv2.BORDER_REFLECT)
            masks,diag,debug=demo.step(a)
            windows,abl=research.step(a,score(a))
            result=stage6.score_maps(windows,abl)
            result["NCC"]=ncc.step(a)[9]
            for m in d.METHODS:
                t=p["correlation"]["threshold"] if m=="NCC" else p["settings"][m][-1]
                np.testing.assert_array_equal(masks[m],result[m]>=t,err_msg=f"frame {i}, {m}")
            np.testing.assert_allclose(debug["g"],windows[5].g,atol=1e-15,rtol=0)
            np.testing.assert_allclose(debug["C_minus_S"],windows[5].C-windows[5].S,atol=1e-15,rtol=0)
            self.assertEqual(diag["history"],min(i,5))

    def test_photo_pipeline_and_saved_provenance(self):
        with TemporaryDirectory() as t:
            root=Path(t);src=root/"photo.png";image_file(src)
            c=context(root)
            path=d.process(c,d.Request("photo",str(src),42,"cpu"),model_loader=loader)
            view=d.RunView(path);self.assertEqual(view.frames,1);self.assertEqual(view.methods,["B0"])
            self.assertFalse(view.manifest["has_reference"])
            self.assertEqual(view.manifest["source"]["sha256"],sha256(src))
            self.assertEqual(view.records[1,"B0"]["iou"],"")
            self.assertEqual(view.records[1,"B0"]["fpa"],"")
            self.assertEqual(view.mask(1,"B0").shape,(256,384))
            self.assertTrue(view.export_figure(1,["B0"]).is_file())
            with self.assertRaises(ValueError):view.mask(1)
            with self.assertRaises(ValueError):view.diagnostic(1,"g")
            with self.assertRaises(ValueError):d.process(c,d.Request("photo",str(src),42,"cpu"),path,model_loader=loader)
            (path/"masks/B0/0001.png").write_bytes(b"tampered")
            with self.assertRaises(ValueError):view.mask(1,"B0")

    def test_validation_pipeline_24_frames_real_unet_forward(self):
        with TemporaryDirectory() as t:
            root=Path(t);rows=[dict(split="val",sequence_id="fixture_opaque",frame_index=i,
                                   scene="urban",variant="opaque") for i in range(1,25)]
            c=context(root,rows)
            rng=np.random.default_rng(7); rgb=rng.integers(0,256,(256,384,3),dtype=np.uint8)
            gt=np.zeros((256,384),bool);gt[70:100,100:160]=True
            # Actual architecture with NEW RANDOM weights, NOT the scientific checkpoint.
            net=LightUNet(16).eval()
            def fixture_loader(*args):return net,torch.device("cpu"),"fixture",{"fixture":True}
            order=[]
            def obs(index,row):
                order.append(("obs",row["frame_index"]))
                return np.roll(rgb,row["frame_index"]*2,axis=1)
            def ref(index,row):
                order.append(("ref",row["frame_index"]))
                return gt.copy()
            with patch.object(stage5,"observed",side_effect=obs),patch.object(stage5,"reference",side_effect=ref):
                out=d.process(c,d.Request("validation","fixture_opaque",42,"cpu"),model_loader=fixture_loader)
            v=d.RunView(out)
            self.assertEqual(v.frames,24);self.assertEqual(len(v.records),24*8)
            self.assertEqual(set(v.methods),set(d.METHODS))
            self.assertEqual(order,[(k,i) for i in range(1,25) for k in ("obs","ref")])
            self.assertTrue(v.manifest["has_reference"])
            self.assertEqual(v.details[1]["history"],"0");self.assertEqual(v.details[24]["history"],"5")
            for r in v.aggregate:
                self.assertEqual(sum(int(r[k]) for k in d.COUNTS),24*98304)
                denom=int(r["tp"])+int(r["fp"])+int(r["fn"])
                self.assertAlmostEqual(float(r["iou"]),int(r["tp"])/denom)
            self.assertTrue(v.export_figure(13,["B0","B3","B4"]).is_file())
            for n,h in v.manifest["files_sha256"].items():self.assertEqual(sha256(out/n),h)

    def test_checked_loader_actual_serialized_fixture(self):
        with TemporaryDirectory() as t:
            root=Path(t);c=context(root);p=c.paths.stage4/"seed42";p.mkdir(parents=True)
            cfg={"cpu_threads":2,"deterministic":True}
            ck=dict(format_version=1,architecture="light_unet_v1",base_channels=16,
                    state_dict=LightUNet(16).state_dict(),seed=42,epoch=1,dataset=c.protocol["dataset"],config=cfg)
            torch.save(ck,p/"best.pt")
            digest=sha256(p/"best.pt");c.protocol["checkpoints"]["42"]=digest
            with patch.object(stage5,"verify_seed",return_value=({"config":cfg},{"checkpoint_sha256":digest,"best_epoch":1})):
                model,device,h,env=d.load_verified_model(c,42,"cpu")
                self.assertFalse(model.training);self.assertEqual(device.type,"cpu");self.assertEqual(h,digest)
                self.assertEqual(stage5.predict(model,[np.zeros((256,384,3),np.uint8)],device).shape,(1,256,384))

    def test_cancelled_run_leaves_no_output(self):
        with TemporaryDirectory() as t:
            root=Path(t);src=root/"photo.png";image_file(src)
            c=context(root);ev=threading.Event()
            path=d.run_folder(c.paths)
            def progress(msg,n,total):
                if n==1:ev.set()
            with self.assertRaises(d.Cancelled):
                d.process(c,d.Request("photo",str(src),42,"cpu"),path,model_loader=loader,cancel=ev,progress=progress)
            self.assertFalse(path.exists())
            self.assertEqual(list(c.paths.output.iterdir()),[])

    def test_wrong_output_and_invalid_request(self):
        with TemporaryDirectory() as t:
            c=context(Path(t))
            for req in (d.Request("video","x",start=-1),d.Request("video","x",max_frames=301),d.Request("video","x",device="auto")):
                with self.assertRaises(ValueError):req.validate()
            with self.assertRaises(ValueError):d.process(c,d.Request("photo","x"),Path(t)/"test",model_loader=loader)

    def test_external_dataset_path_rejected(self):
        with TemporaryDirectory() as t:
            root=Path(t);c=context(root)
            c.index.root=root/"data/dataset_stage3"
            p=c.index.root/"images/test/fixture.png"
            p.parent.mkdir(parents=True);image_file(p)
            with self.assertRaisesRegex(ValueError,"каталог валидации"):
                d.process(c,d.Request("photo",str(p),42,"cpu"),model_loader=loader)
            self.assertFalse(c.paths.output.exists())

    def test_ffmpeg_video_pipeline(self):
        if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
            self.skipTest("FFmpeg absent")
        with TemporaryDirectory() as t:
            root=Path(t);src=root/"fixture.avi"
            cmd=["ffmpeg","-v","error","-f","lavfi","-i","testsrc2=size=640x360:rate=10",
                 "-t","2","-c:v","mpeg4","-threads","1",str(src)]
            subprocess.run(cmd,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            c=context(root)
            out=d.process(c,d.Request("video",str(src),42,"cpu",start=0.,max_frames=5),model_loader=loader)
            v=d.RunView(out);self.assertEqual(v.frames,5);self.assertEqual(v.manifest["fps"],5)
            self.assertFalse(v.manifest["has_reference"])
            self.assertEqual(v.frame(5).shape,(256,384,3));self.assertEqual(v.details[5]["history"],"4")
            self.assertTrue(all(r["iou"]=="" for r in v.records.values()))

    def test_diagnostic_and_percent_scale(self):
        x=np.array([[-1.,0.,1.]])
        im=np.asarray(d.diagnostic_image("C_minus_S",x))
        np.testing.assert_array_equal(im,[[[0,0,255],[255,255,255],[255,0,0]]])
        self.assertEqual(pct(None),"—");self.assertEqual(pct(.5),"50.00%")

if __name__=="__main__":unittest.main()
