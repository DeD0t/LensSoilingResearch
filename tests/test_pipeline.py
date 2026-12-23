import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from src.lens_soiling.common import load_config,stable_seed
from src.lens_soiling.contamination import (Field,clean_field,form_linear,generate_field,
    linear_to_srgb,mask_from_alpha,render_rgb8,srgb_to_linear,union_alpha,save_field,load_field)
from src.lens_soiling.prepare import split_sources,allocate
from src.lens_soiling.sources import safe_remote,sha1_matches,approved_rows,canonical_license,download
from src.lens_soiling.common import SOURCE_FIELDS,write_csv
from unittest.mock import patch
from src.lens_soiling.sources import discover
from src.lens_soiling.common import read_csv

CFG=load_config(Path("configs/dataset.yaml"))

class TestMath(unittest.TestCase):
    def test_srgb_round_trip(self):
        x=np.arange(256,dtype=np.float32)/255
        np.testing.assert_array_equal(np.rint(linear_to_srgb(srgb_to_linear(x))*255),np.arange(256))
    def test_clean_identity(self):
        rng=np.random.default_rng(42)
        x=rng.integers(0,256,(32,64,3),dtype=np.uint8)
        f=clean_field(32,64,42)
        np.testing.assert_array_equal(render_rgb8(x,f),x)
        self.assertEqual(int(mask_from_alpha(f.alpha,.1).sum()),0)
    def test_opaque_identity(self):
        x=np.full((3,4,3),.8,np.float32)
        d=np.full_like(x,.2)
        f=Field(np.ones((3,4),np.float32),d,1,3,0,1,1)
        np.testing.assert_allclose(form_linear(x,f),d,atol=1e-7)
    def test_unblurred_formula(self):
        x=np.full((3,4,3),.8,np.float32)
        f=Field(np.full((3,4),.6,np.float32),np.full_like(x,.2),.5,0,0,1,1)
        np.testing.assert_allclose(form_linear(x,f),.62,atol=1e-7)
    def test_stage1_numeric(self):
        from unittest.mock import patch
        x=np.full((3,4,3),.8,np.float32)
        f=Field(np.full((3,4),.6,np.float32),np.full_like(x,.2),.5,2,0,1,1)
        with patch("src.lens_soiling.contamination.gaussian_filter",return_value=np.full_like(x,.7)):
            np.testing.assert_allclose(form_linear(x,f),.59,atol=1e-7)
    def test_union(self):
        np.testing.assert_allclose(union_alpha([np.array([[.3]],np.float32),np.array([[.4]],np.float32)]),.58,atol=1e-7)
    def test_mask_threshold_inclusive(self):
        np.testing.assert_array_equal(mask_from_alpha(np.array([[.09,.1,.11]],np.float32),.1),[[0,255,255]])
    def test_field_variants_and_reproducibility(self):
        for v in ("opaque","semi"):
            for b in range(3):
                f=generate_field(CFG,v,stable_seed(2026,v,b),b)
                f2=generate_field(CFG,v,stable_seed(2026,v,b),b)
                np.testing.assert_array_equal(f.alpha,f2.alpha)
                np.testing.assert_array_equal(f.texture,f2.texture)
                lo,hi=CFG["contamination"]["coverage_bins"][b]
                self.assertTrue(lo<=np.mean(mask_from_alpha(f.alpha,.1)>0)<=hi)
                self.assertTrue(np.all((f.alpha>=0)&(f.alpha<=1)))
                with TemporaryDirectory() as tmp:
                    p=Path(tmp)/"f.npz"
                    save_field(p,f); ff=load_field(p)
                    np.testing.assert_array_equal(f.alpha,ff.alpha)
                    self.assertEqual(f.seed,ff.seed)
    def test_split_group_and_determinism(self):
        rows=[dict(source_id=f"src-{i}",assembly_group_id=f"group-{i}",scene=f"cat-{i%6}") for i in range(120)]
        a=split_sources(rows,CFG); b=split_sources(list(reversed(rows)),CFG)
        self.assertEqual(a,b)
        self.assertEqual({s:list(a.values()).count(s) for s in ("train","val","test")},CFG["split_counts"])
        rows[1]["assembly_group_id"]=rows[0]["assembly_group_id"]
        with self.assertRaises(ValueError): split_sources(rows,CFG)
    def test_allocation(self):
        self.assertEqual(allocate({"a":20,"b":20},28),{"a":14,"b":14})
    def test_remote_and_sha(self):
        self.assertTrue(safe_remote("https://upload.wikimedia.org/wikipedia/commons/a/a0/test.webm"))
        self.assertFalse(safe_remote("https://upload.wikimedia.org.bad.net/test.webm"))
        self.assertTrue(sha1_matches("0"*39+"a","0"*39+"a"))
        self.assertTrue(sha1_matches("a","0"*39+"a"))
    def test_canonical_license(self):
        self.assertEqual(canonical_license("CC BY 4.0","http://creativecommons.org/licenses/by/4.0/deed.en"),"https://creativecommons.org/licenses/by/4.0/")
        self.assertIsNone(canonical_license("CC BY 4.0","https://creativecommons.org.evil.test/licenses/by/4.0/"))
        self.assertIsNone(canonical_license("CC BY-SA 4.0","https://creativecommons.org/licenses/by-sa/4.0/"))
    def test_mock_download_and_hash_rejection(self):
        import hashlib,io
        payload=b"technical-bytes-not-real-video"
        url="https://upload.wikimedia.org/mock.webm"
        class FakeResponse(io.BytesIO):
            def geturl(self): return url
        with TemporaryDirectory() as tmp:
            tmp=Path(tmp); manifest=tmp/"sources.csv"
            row=dict(source_id="commons-test",assembly_group_id="g1",scene="x",kind="commons",
                reviewed="yes",single_shot="yes",start_s="0",source_url="https://commons.wikimedia.org/wiki/File:mock.webm",
                download_url=url,title="Mock",author="Test",license="CC BY 4.0",
                license_url="https://creativecommons.org/licenses/by/4.0/",attribution="Test",
                commons_sha1=hashlib.sha1(payload).hexdigest())
            write_csv(manifest,SOURCE_FIELDS,[row])
            with patch("src.lens_soiling.sources.urlopen",return_value=FakeResponse(payload)), patch("src.lens_soiling.sources.time.sleep"):
                self.assertEqual(download(manifest,tmp/"raw",tmp/"verified.csv","test@example.com"),1)
            verified=read_csv(tmp/"verified.csv")[0]
            self.assertEqual(verified["media_sha256"],hashlib.sha256(payload).hexdigest())
            (tmp/"raw"/"commons-test.webm").write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                download(manifest,tmp/"raw",tmp/"second.csv","test@example.com")
            self.assertFalse((tmp/"second.csv").exists())
    def test_fixture_rejected(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/"s.csv"
            write_csv(p,SOURCE_FIELDS,[dict(source_id="f",assembly_group_id="f",scene="x",kind="fixture",reviewed="yes",single_shot="yes",start_s="0")])
            with self.assertRaises(ValueError): approved_rows(p)
            self.assertEqual(len(approved_rows(p,allow_fixture=True)),1)
    def test_mock_commons_license_filter(self):
        def page(n,license,url):
            return {"pageid":n,"title":f"File:test-{n}.webm","imageinfo":[
                {"mime":"video/webm","size":1024,"sha1":"a","url":f"https://upload.wikimedia.org/test-{n}.webm",
                 "descriptionurl":f"https://commons.wikimedia.org/wiki/File:test-{n}.webm",
                 "extmetadata":{"LicenseShortName":{"value":license},"LicenseUrl":{"value":url},"Artist":{"value":"<b>Author</b>"}}}
            ]}
        with TemporaryDirectory() as tmp:
            tmp=Path(tmp); q=tmp/"q.txt"; q.write_text("test: scene",encoding="utf-8"); out=tmp/"out.csv"
            with patch("src.lens_soiling.sources.get_json",return_value={"query":{"pages":[
                page(1,"CC BY 4.0","https://creativecommons.org/licenses/by/4.0/"),
                page(2,"CC BY-SA 4.0","https://creativecommons.org/licenses/by-sa/4.0/")]}}), patch("src.lens_soiling.sources.time.sleep"):
                self.assertEqual(discover(q,out,10,"test@example.com"),1)
            row=read_csv(out)[0]
            self.assertEqual(row["reviewed"],"no")
            self.assertEqual(row["author"],"Author")
if __name__=="__main__":
    unittest.main()
