"""Technical fixtures only. No scientific measurements or user data."""
import contextlib
import csv
import io
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest
import numpy as np
from PIL import Image
import torch
from src.lens_soiling import stage6_photos as p
from src.lens_soiling.common import read_csv,write_csv,sha256

def photo(path,n=1,shape=(400,600)):
    path.parent.mkdir(parents=True,exist_ok=True)
    a=np.full((*shape,3),80,np.uint8)
    a[100:200,120:240]=[n%256,(n//256)%256,180]
    Image.fromarray(a).save(path)

def prepared(root):
    raw=root/"raw"
    photo(raw/"clean"/"a.jpg",1)
    photo(raw/"opaque"/"b.png",2)
    a=SimpleNamespace(input=raw,out=root/"prepared")
    with contextlib.redirect_stdout(io.StringIO()):p.prepare(a)
    return a.out

class PhotoTests(unittest.TestCase):
    def test_normalize_geometry(self):
        with TemporaryDirectory() as d:
            f=Path(d)/"a.jpg";photo(f)
            rgb,meta=p.normalize(f)
            self.assertEqual(rgb.shape,(256,384,3))
            self.assertEqual(meta["oriented_width"],600)
    def test_exif_orientation(self):
        with TemporaryDirectory() as d:
            f=Path(d)/"a.jpg"
            im=Image.new("RGB",(400,600),(1,2,3));ex=im.getexif();ex[274]=6
            im.save(f,exif=ex)
            _,meta=p.normalize(f)
            self.assertEqual((meta["oriented_width"],meta["oriented_height"]),(600,400))
    def test_reject_transparency_and_small(self):
        with TemporaryDirectory() as d:
            f=Path(d)/"a.png"
            Image.new("RGBA",(384,256),(1,2,3,100)).save(f)
            with self.assertRaises(ValueError):p.normalize(f)
            Image.new("RGB",(100,100)).save(f)
            with self.assertRaises(ValueError):p.normalize(f)
    def test_prepared_hash_tamper(self):
        with TemporaryDirectory() as d:
            root=Path(d);prep=prepared(root)
            rows,_=p.read_prepared(prep)
            self.assertEqual(len(rows),2)
            self.assertEqual([r["variant_hint"] for r in rows],["clean","opaque"])
            photo(prep/rows[0]["image_path"],8)
            with self.assertRaises(ValueError):p.read_prepared(prep)
    def test_duplicate_rejection(self):
        with TemporaryDirectory() as d:
            root=Path(d);raw=root/"raw";photo(raw/"a.png",1)
            (raw/"b.png").write_bytes((raw/"a.png").read_bytes())
            with self.assertRaises(ValueError):p.prepare(SimpleNamespace(input=raw,out=root/"out"))
            self.assertFalse((root/"out").exists())
    def test_binary_masks_strict(self):
        with TemporaryDirectory() as d:
            f=Path(d)/"m.png";m=np.zeros((256,384),np.uint8);m[5:10,5:10]=255
            Image.fromarray(m).save(f)
            self.assertEqual(p.read_mask(f).sum(),25)
            m[1,1]=128;Image.fromarray(m).save(f)
            with self.assertRaises(ValueError):p.read_mask(f)
    def test_group_aggregation(self):
        rows=[]
        for seed in p.SEEDS:
            for g,counts in (("g1",[(1,0,0,3),(1,0,0,3)]),("g2",[(0,0,1,3)])):
                for tp,fp,fn,tn in counts:
                    rows.append(dict(seed=seed,group_id=g,variant="opaque",tp=tp,fp=fp,fn=fn,tn=tn))
        _,per,overall=p.summaries(rows)
        self.assertEqual(len(per),6)
        for x in overall:
            self.assertEqual(x["iou"],.5)
            self.assertEqual(x["groups"],2)
            self.assertEqual(x["photos"],3)
            self.assertEqual(x["precision"],1)
            self.assertEqual(x["precision_undefined_group_seed_units"],3)
    def test_label_review_and_unknown(self):
        with TemporaryDirectory() as d:
            root=Path(d);prep=prepared(root);rows,_=p.read_prepared(prep)
            labels=root/"labels.csv"
            rr=[dict(photo_id=rows[0]["photo_id"],group_id="g1",variant="clean",mask_path="",reviewed="yes",mask_origin=""),
                dict(photo_id=rows[1]["photo_id"],group_id="",variant="unknown",mask_path="",reviewed="no",mask_origin="")]
            write_csv(labels,p.LABEL_FIELDS,rr)
            got=p.load_labels(labels,rows);self.assertEqual(len(got),1);self.assertFalse(got[rows[0]["photo_id"]]["mask"].any())
            rr[0]["reviewed"]="no";write_csv(labels,p.LABEL_FIELDS,rr)
            with self.assertRaises(ValueError):p.load_labels(labels,rows)
    def test_confusion(self):
        t=np.array([[1,1],[0,0]],bool);pr=np.array([[1,0],[1,0]],bool)
        self.assertEqual(p.confusion(pr,t),(1,1,1,1))
    def test_qualitative_and_quantitative_pipeline(self):
        class Model(torch.nn.Module):
            def forward(self,x):return (x[:,:1]-.5)*8
        torch.set_num_threads(2)
        with TemporaryDirectory() as d:
            root=Path(d);prep=prepared(root);rows,_=p.read_prepared(prep)
            ix=SimpleNamespace(identity=lambda:{"fixture":True})
            protocol={"checkpoints":{str(x):"fixture" for x in p.SEEDS}}
            for mode in ("qualitative","quantitative"):
                labels=None
                if mode=="quantitative":
                    labels=root/"labels.csv";m=np.zeros((256,384),np.uint8);m[10:20,10:20]=255
                    Image.fromarray(m).save(root/"m.png")
                    rr=[dict(photo_id=rows[0]["photo_id"],group_id="g1",variant="clean",mask_path="",reviewed="yes",mask_origin=""),
                        dict(photo_id=rows[1]["photo_id"],group_id="g2",variant="opaque",mask_path="m.png",reviewed="yes",mask_origin="manual")]
                    write_csv(labels,p.LABEL_FIELDS,rr)
                a=SimpleNamespace(confirm_independent=True,out=root/mode,prepared=prep,labels=labels,device="cpu")
                with patch.object(p,"prior",return_value=(ix,None,protocol,"fixture",{})),patch.object(p.s,"load_model",return_value=({},Model(),{})),contextlib.redirect_stdout(io.StringIO()):
                    p.evaluate(a)
                rep=p.load_json(a.out/"summary.json")
                self.assertEqual(rep["prediction_rows"],6)
                self.assertEqual(rep["scored_photos"],0 if labels is None else 2)
                self.assertEqual((a.out/"summary_metrics.csv").exists(),labels is not None)
                self.assertTrue((a.out/"previews"/f'{rows[0]["photo_id"]}.png').is_file())
                for n,h in rep["files_sha256"].items():self.assertEqual(sha256(a.out/n),h)
    def test_burst_shape_and_order_validation(self):
        with TemporaryDirectory() as d:
            root=Path(d);raw=root/"raw"
            for i in range(3):
                for v in p.VARIANTS:
                    (raw/f"s{i}"/v).mkdir(parents=True)
            photo(raw/"s0"/"clean"/"0001.png")
            with self.assertRaises(ValueError):p.prepare_bursts(SimpleNamespace(input=raw,out=root/"out"))
            self.assertFalse((root/"out").exists())

    def test_complete_real_burst_structural_fixture(self):
        with TemporaryDirectory() as d:
            root=Path(d);raw=root/"raw";n=0
            for i in range(3):
                for v in p.VARIANTS:
                    for j in range(1,25):
                        n+=1;photo(raw/f"s{i}"/v/f"{j:04d}.png",n,shape=(256,384))
            out=root/"out"
            with contextlib.redirect_stdout(io.StringIO()):
                p.prepare_bursts(SimpleNamespace(input=raw,out=out))
            rows=read_csv(out/"frames_manifest.csv")
            self.assertEqual(len(rows),216)
            self.assertEqual(len(read_csv(out/"recordings_template.csv")),9)
            self.assertEqual(rows[23]["frame_path"],"frames/s0_clean/0024.png")
            self.assertEqual(p.load_json(out/"prepared_bursts.json")["sessions"],3)
            for r in rows:self.assertEqual(sha256(out/r["frame_path"]),r["image_sha256"])

if __name__=="__main__":unittest.main()
