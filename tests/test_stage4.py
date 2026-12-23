"""Numerical, isolation and integration tests. Every generated fixture is non-research."""
import copy
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
import torch
from src.lens_soiling.baseline import (LightUNet,count_parameters,segmentation_loss,
    confusion_counts,metrics_from_counts,SequenceMetrics,select_threshold)
from src.lens_soiling.baseline_data import ResearchIndex,FrameDataset,CHECKS,SCENES,VARIANTS
from src.lens_soiling.common import write_csv,read_csv,write_json,sha256
from src.lens_soiling.stage4 import (load_baseline_config,train,load_trained_baseline,summarize)

CFG=Path("configs/baseline.yaml")
DEVICE=torch.device("cpu")


class BaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_architecture_full_size_and_parameter_count(self):
        net=LightUNet().eval()
        self.assertEqual(count_parameters(net),482625)
        with torch.no_grad():
            z=net(torch.rand(1,3,256,384))
        self.assertEqual(tuple(z.shape),(1,1,256,384))
        self.assertTrue(torch.isfinite(z).all())
        with self.assertRaises(ValueError):
            net(torch.rand(1,3,32,33))

    def test_loss_manual_and_gradients(self):
        z=torch.zeros((1,1,1,2),requires_grad=True)
        m=torch.tensor([[[[1.,0.]]]])
        eps=1e-6
        expected=.5*math.log(2)+.5*(1-(1+eps)/(2+eps))
        loss=segmentation_loss(z,m,eps)
        self.assertAlmostEqual(loss.item(),expected,places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertLess(float(z.grad[0,0,0,0]),0.)
        self.assertGreater(float(z.grad[0,0,0,1]),0.)
        self.assertTrue(torch.isfinite(segmentation_loss(torch.full_like(z,-100),torch.zeros_like(m))))

    def test_confusion_and_undefined(self):
        p=torch.tensor([[[[.9,.8,.2,.1]]]])
        m=torch.tensor([[[[1.,0.,1.,0.]]]])
        self.assertEqual(confusion_counts(p,m,.5).tolist(),[[1,1,1,1]])
        a=metrics_from_counts(1,1,1,1,"opaque")
        self.assertAlmostEqual(a["iou"],1/3);self.assertEqual(a["dice"],.5)
        self.assertIsNone(metrics_from_counts(0,0,2,2,"semi")["precision"])
        q=metrics_from_counts(0,1,0,3,"clean")
        self.assertIsNone(q["iou"]);self.assertEqual(q["fpa"],.25)

    def test_pooling_then_macro_and_frame_window(self):
        a=SequenceMetrics([.5],13)
        for sid in ("a","b"):
            for v in VARIANTS:
                for f in range(1,25):
                    m=torch.zeros(1,1,1,2)
                    if v!="clean":m[...,0]=1.
                    p=m.clone()
                    if sid=="b" and v!="clean" and f<13:p.zero_()
                    a.update(p,m,[{"source_id":sid,"variant":v,"frame_index":f}])
        seq,source,sums=a.tables(expected_sources=2)
        primary=next(x for x in sums if x["window"]=="primary")
        all_frames=next(x for x in sums if x["window"]=="all")
        self.assertEqual(primary["iou"],1.)
        self.assertEqual(all_frames["iou"],.75)
        self.assertEqual(primary["fpa"],0.)
        self.assertEqual(select_threshold(sums)["threshold"],.5)
        with self.assertRaises(ValueError):
            a.update(torch.zeros(1,1,1,2),torch.zeros(1,1,1,2),
                     [{"source_id":"b","variant":"semi","frame_index":24}])

    def test_threshold_tie_rule(self):
        r=[{"window":"primary","threshold":.3,"iou":.5,"fpa":.01},
           {"window":"primary","threshold":.5,"iou":.5,"fpa":.02},
           {"window":"primary","threshold":.6,"iou":.4,"fpa":0.}]
        self.assertEqual(select_threshold(r)["threshold"],.3)

    def test_config_contract(self):
        c=load_baseline_config(CFG)
        self.assertEqual(c["seeds"],[42,43,44])
        with TemporaryDirectory() as t:
            p=Path(t)/"config.yaml"
            p.write_text(CFG.read_text().replace("primary_first_frame: 13","primary_first_frame: 1"))
            with self.assertRaises(ValueError):load_baseline_config(p)


def fake_index(root):
    """Minimal TRAIN/VAL fixture for exercising the actual training loop.
    Not a ResearchIndex; no fake sample can pass the public CLI data contract.
    """
    index=SimpleNamespace(root=root,width=32,height=32,rows={"train":[],"val":[]})
    index.identity=lambda:{"dataset_info_sha256":"fixture","validation_report_sha256":"fixture",
                           "statistics_report_sha256":"fixture"}
    rng=np.random.default_rng(42)
    for split,sid in (("train","technical-train"),("val","technical-val")):
        for v in VARIANTS:
            for j in range(1,25):
                ip=Path("images")/split/f"{sid}__{v}"/f"{j:04d}.png"
                mp=Path("masks")/split/f"{sid}__{v}"/f"{j:04d}.png"
                for p in (ip,mp):(root/p).parent.mkdir(parents=True,exist_ok=True)
                m=np.zeros((32,32),dtype=np.uint8)
                if v!="clean":m[5:15,10:22]=255
                x=rng.integers(0,256,(32,32,3),dtype=np.uint8)
                if v!="clean":x[m>0]=60
                Image.fromarray(x).save(root/ip);Image.fromarray(m).save(root/mp)
                index.rows[split].append(dict(source_id=sid,variant=v,frame_index=str(j),
                                              image_path=ip.as_posix(),mask_path=mp.as_posix()))
    return index


class IntegrationTests(unittest.TestCase):
    def test_dataset_rejects_test_and_nonbinary(self):
        with TemporaryDirectory() as t:
            root=Path(t); idx=fake_index(root)
            with self.assertRaises(ValueError):FrameDataset(idx,"test")
            d=FrameDataset(idx,"train")
            x,m,_=d[0]
            self.assertEqual(tuple(x.shape),(3,32,32));self.assertEqual(tuple(m.shape),(1,32,32))
            self.assertEqual(m.sum().item(),0.)
            path=root/idx.rows["train"][0]["mask_path"]
            Image.fromarray(np.full((32,32),128,dtype=np.uint8)).save(path)
            with self.assertRaises(ValueError):d[0]

    def test_training_checkpoint_interruption_resume_and_validation(self):
        with TemporaryDirectory() as t:
            root=Path(t);idx=fake_index(root/"data")
            c=load_baseline_config(CFG)
            c.update(epochs=1,patience=1,workers=0,batch_size=8,cpu_threads=2)
            out=root/"run"
            # Simulate interruption after the last epoch, before final evaluation.
            with patch("src.lens_soiling.stage4.finish_validation",side_effect=RuntimeError("test interrupt")):
                with self.assertRaisesRegex(RuntimeError,"test interrupt"):
                    train(idx,c,CFG,42,out,DEVICE)
            self.assertTrue((out/"last.pt").is_file())
            train(idx,c,CFG,42,out,DEVICE,resume=True)
            result=json.loads((out/"validation"/"baseline_metrics.json").read_text())
            self.assertFalse(result["test_evaluated"]);self.assertEqual(result["rows"],72)
            self.assertEqual(result["best_epoch"],1)
            self.assertEqual(result["checkpoint_sha256"],sha256(out/"best.pt"))
            self.assertEqual(len(read_csv(out/"validation"/"threshold_metrics.csv")),10)
            self.assertTrue((out/"validation"/"predictions_val.png").is_file())
            model,ck=load_trained_baseline(out/"best.pt",DEVICE)
            self.assertFalse(model.training);self.assertEqual(ck["seed"],42)

    def test_resume_next_epoch_matches_uninterrupted_cpu(self):
        from src.lens_soiling import stage4
        with TemporaryDirectory() as t:
            root=Path(t);idx=fake_index(root/"data")
            c=load_baseline_config(CFG)
            c.update(epochs=2,patience=2,workers=0,batch_size=8,cpu_threads=2)
            full=root/"full";resumed=root/"resumed"
            train(idx,c,CFG,42,full,DEVICE)
            real=stage4.train_epoch
            calls=0
            def stop_on_second(*a,**kw):
                nonlocal calls
                calls+=1
                if calls==2:raise RuntimeError("interrupted inside second epoch")
                return real(*a,**kw)
            with patch("src.lens_soiling.stage4.train_epoch",side_effect=stop_on_second):
                with self.assertRaisesRegex(RuntimeError,"interrupted inside second epoch"):
                    train(idx,c,CFG,42,resumed,DEVICE)
            train(idx,c,CFG,42,resumed,DEVICE,resume=True)
            a=torch.load(full/"last.pt",map_location="cpu",weights_only=True)
            b=torch.load(resumed/"last.pt",map_location="cpu",weights_only=True)
            self.assertEqual(a["epoch"],2);self.assertEqual(b["epoch"],2)
            self.assertEqual(a["best_epoch"],b["best_epoch"])
            for k,v in a["model"].items():
                self.assertTrue(torch.equal(v,b["model"][k]),k)

    def test_research_index_refuses_pilot_or_bad_report(self):
        with TemporaryDirectory() as t:
            root=Path(t); data=root/"ds";data.mkdir()
            write_json(data/"dataset_info.json",{"mode":"research_pilot"})
            write_json(root/"summary.json",{"dataset_info_sha256":sha256(data/"dataset_info.json")})
            write_json(root/"validation.json",{"status":"passed","mode":"research_pilot"})
            with self.assertRaisesRegex(ValueError,"successful full"):
                ResearchIndex(data,root/"validation.json",root/"summary.json")

    def test_production_manifest_gate_and_test_pixels_not_opened(self):
        # Fabricate metadata only to test indexing; no physical research images exist.
        with TemporaryDirectory() as t:
            root=Path(t);data=root/"ds";data.mkdir()
            (data/"dataset.yaml").write_bytes(Path("configs/dataset.yaml").read_bytes())
            ss=[];seqs=[];rows=[]
            i=0
            for scene in SCENES:
                for split,n in (("train",14),("val",3),("test",3)):
                    for j in range(n):
                        i+=1;sid=f"fixture-{i}"
                        ss.append(dict(source_id=sid,assembly_group_id=sid,media_sha256=f"{i:064x}",
                                       kind="own",scene=scene,split=split))
                        for v in VARIANTS:
                            q=f"{sid}__{v}";seed=str(len(seqs)+1)
                            seqs.append(dict(sequence_id=q,source_id=sid,split=split,variant=v,seed=seed))
                            for f in range(1,25):
                                name=f"{f:04d}.png"
                                rows.append(dict(image_id=f"{q}__{f:04d}",source_id=sid,group_id=sid,scene=scene,
                                    sequence_id=q,frame_index=f,split=split,variant=v,seed=seed,
                                    image_path=f"images/{split}/{q}/{name}",mask_path=f"masks/{split}/{q}/{name}"))
            for fn,table in (("sources",ss),("sequences",seqs),("metadata",rows)):
                write_csv(data/f"{fn}.csv",table[0].keys(),table)
            split_counts={"train":6048,"val":1296,"test":1296}
            variants={v:2880 for v in VARIANTS}
            info=dict(mode="research",source_count=120,image_count=8640,sequence_count=360,
                      split_counts=split_counts,variant_counts=variants,config_sha256=sha256(data/"dataset.yaml"))
            for fn in ("sources","sequences","metadata"):info[fn+"_sha256"]=sha256(data/f"{fn}.csv")
            write_json(data/"dataset_info.json",info)
            write_json(root/"validation.json",dict(status="passed",mode="research",sources=120,sequences=360,
                      image_mask_pairs=8640,recomputed_pairs=8640,distinct_dirty_fields=240,clean_pairs=2880,
                      dirty_pairs=5760,checks=sorted(CHECKS),split_counts=split_counts))
            write_json(root/"summary.json",dict(dataset_info_sha256=sha256(data/"dataset_info.json"),
                      sources=120,sequences=360,pairs=8640,pairs_by_split=split_counts,pairs_by_variant=variants))
            idx=ResearchIndex(data,root/"validation.json",root/"summary.json")
            self.assertEqual(set(idx.rows),{"train","val"})
            self.assertEqual(len(idx.rows["train"]),6048)
            self.assertEqual(len(idx.rows["val"]),1296)
            # Changing metadata bytes must fail, even if the altered row has a held-out split.
            with (data/"metadata.csv").open("a") as f:f.write("\n")
            with self.assertRaisesRegex(ValueError,"Changed dataset file"):
                ResearchIndex(data,root/"validation.json",root/"summary.json")

    def test_three_seed_summary(self):
        with TemporaryDirectory() as t:
            root=Path(t); paths=[]
            for seed in (42,43,44):
                p=root/str(seed);v=p/"validation";v.mkdir(parents=True);paths.append(p)
                (p/"best.pt").write_bytes(str(seed).encode())
                identity={"dataset_info_sha256":"f","statistics_report_sha256":"g","validation_report_sha256":"h"}
                write_json(p/"run.json",dict(seed=seed,dataset=identity,config_sha256="cfg",code_sha256={},environment={}))
                per=dict(threshold=.5,iou=.1*seed/42,dice=.3,precision=None,recall=.5,fpa=.01)
                sr=[dict(window="primary",threshold=.5,source_id=f"fixture-{i}",iou=.1*seed/42) for i in range(18)]
                write_csv(v/"source_metrics.csv",sr[0].keys(),sr)
                for table in ("sequence_metrics.csv","threshold_metrics.csv"):
                    write_csv(v/table,sr[0].keys(),sr)
                rep=dict(mode="research_validation_only",test_evaluated=False,seed=seed,best_epoch=1,**identity,
                         checkpoint_sha256=sha256(p/"best.pt"),table_sha256={f:sha256(v/f) for f in
                         ("source_metrics.csv","sequence_metrics.csv","threshold_metrics.csv")})
                for k in ("fixed_05_primary","fixed_05_all_frames","selected_primary","selected_all_frames"):rep[k]=per
                write_json(v/"baseline_metrics.json",rep)
                write_json(p/"completed.json",dict(status="completed",checkpoint_sha256=rep["checkpoint_sha256"],
                           validation_sha256=sha256(v/"baseline_metrics.json")))
            out=root/"summary"
            summarize(paths,out)
            self.assertEqual(len(read_csv(out/"per_seed.csv")),12)
            self.assertEqual(len(read_csv(out/"source_iou_seed_mean.csv")),18)
            rows=read_csv(out/"seed_statistics.csv")
            self.assertTrue(all(r["undefined"]=="3" for r in rows if r["metric"]=="precision"))


if __name__=="__main__":
    unittest.main()
