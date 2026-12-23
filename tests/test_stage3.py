import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from src.lens_soiling import stage3 as s
from src.lens_soiling.common import SOURCE_FIELDS, write_csv, read_csv, load_config
from src.lens_soiling.prepare import split_sources

def candidate(i, scene="urban"):
    sid=f"commons-{i}"
    url=f"https://commons.wikimedia.org/wiki/File:video-{i}.webm"
    return dict(source_id=sid,assembly_group_id=sid,scene=scene,kind="commons",reviewed="no",
         single_shot="no",start_s="",local_path="",source_url=url,
         download_url=f"https://upload.wikimedia.org/video-{i}.webm",title=f"Video {i}",author="Test",
         license="CC BY 4.0",license_url="https://creativecommons.org/licenses/by/4.0/",
         attribution="Test",commons_sha1=f"{i:040x}",media_sha256="",remarks="Mock test only")

class TestStage3(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.log=self.root/"review.csv"
        self.pilot=self.root/"pilot.csv"
        write_csv(self.pilot,SOURCE_FIELDS,[candidate(999)])
    def accept(self, r, group=None):
        s.append_decision(self.log,dict(source_id=r["source_id"],fingerprint=s.fingerprint(r),
            decision="accept",scene=r["scene"],group_id=group or r["assembly_group_id"],start_s="0",reason="reviewed"))
    def test_pool_dedup_and_exclusion(self):
        a,b=self.root/"a.csv",self.root/"b.csv"
        r1,r2=candidate(10),candidate(11,"nature")
        duplicate=dict(candidate(12),commons_sha1="a") # numeric SHA1 ten, base36
        write_csv(a,SOURCE_FIELDS,[r1,r2,candidate(999)])
        write_csv(b,SOURCE_FIELDS,[r1,duplicate])
        out,rep=self.root/"pool.csv",self.root/"pool.json"
        with contextlib.redirect_stdout(io.StringIO()):
            rows=s.pool([a,b],[self.pilot],out,rep)
        self.assertEqual(len(rows),2)
        self.assertEqual(json.loads(rep.read_text())["excluded"],dict(pilot=1,same_id=1,same_sha1=1))
        self.assertTrue(all(r["reviewed"]=="no" for r in rows))
    def test_conflicting_provenance(self):
        a,b=self.root/"a.csv",self.root/"b.csv"
        write_csv(a,SOURCE_FIELDS,[candidate(10)])
        write_csv(b,SOURCE_FIELDS,[dict(candidate(10),author="Changed")])
        with self.assertRaises(ValueError):
            s.pool([a,b],[self.pilot],self.root/"pool.csv",self.root/"pool.json")
        self.assertFalse((self.root/"pool.csv").exists())
    def test_selection_balance_and_determinism(self):
        rows=[candidate(i*100+j+1,sc) for i,sc in enumerate(s.SCENES) for j in range(22)]
        for r in rows: self.accept(r)
        p=self.root/"pool.csv"; write_csv(p,SOURCE_FIELDS,rows)
        with contextlib.redirect_stdout(io.StringIO()):
            selected=s.finalize(p,self.log,[self.pilot],[],self.root/"sources.csv",self.root/"selection.json")
        self.assertEqual(len(selected),120)
        cfg=load_config(Path("configs/dataset.yaml"))
        split=split_sources(selected,cfg)
        for scene in s.SCENES:
            r=[r for r in selected if r["scene"]==scene]
            self.assertEqual(len(r),20)
            self.assertEqual({k:sum(split[x["source_id"]]==k for x in r) for k in ("train","val","test")},
                             {"train":14,"val":3,"test":3})
        p2=self.root/"reverse.csv"; write_csv(p2,SOURCE_FIELDS,reversed(rows))
        with contextlib.redirect_stdout(io.StringIO()):
            selected2=s.finalize(p2,self.log,[self.pilot],[],self.root/"sources2.csv",self.root/"selection2.json")
        self.assertEqual({r["source_id"] for r in selected},{r["source_id"] for r in selected2})
    def test_shortage_and_duplicate_group(self):
        rows=[candidate(i+10) for i in range(20)]
        for r in rows: self.accept(r,group="same")
        p=self.root/"pool.csv"; write_csv(p,SOURCE_FIELDS,rows)
        with contextlib.redirect_stdout(io.StringIO()):
            status=s.status(p,self.log)
        self.assertEqual(status["accepted_independent_by_scene"]["urban"],1)
        with self.assertRaises(ValueError):
            s.finalize(p,self.log,[self.pilot],[],self.root/"sources.csv",self.root/"selection.json")
        self.assertFalse((self.root/"sources.csv").exists())
    def test_stale_review(self):
        r=candidate(10); self.accept(r)
        p=self.root/"pool.csv"; write_csv(p,SOURCE_FIELDS,[dict(r,author="Changed")])
        with contextlib.redirect_stdout(io.StringIO()):
            status=s.status(p,self.log)
        self.assertEqual(status["stale_decisions_require_review"],[r["source_id"]])
        self.assertEqual(status["accepted_rows"],0)
    def test_latest_decision(self):
        r=candidate(10); self.accept(r)
        s.append_decision(self.log,dict(source_id=r["source_id"],fingerprint=s.fingerprint(r),
                              decision="reject",scene=r["scene"],group_id="",start_s="",reason="duplicate"))
        self.assertEqual(s.ledger(self.log)[r["source_id"]]["decision"],"reject")
    def test_stats_metadata_only(self):
        import shutil
        from src.lens_soiling.common import sha256, write_json
        root=self.root/"dataset"
        root.mkdir()
        shutil.copyfile("configs/dataset.yaml",root/"dataset.yaml")
        cfg=load_config(root/"dataset.yaml")
        sources=[candidate(i*100+j+1,sc) for i,sc in enumerate(s.SCENES) for j in range(20)]
        split=split_sources(sources,cfg)
        for r in sources: r["split"]=split[r["source_id"]]
        fields=SOURCE_FIELDS+["split"]
        write_csv(root/"sources.csv",fields,sources)
        seqs=[]; rows=[]
        for r in sources:
            for v in ("clean","opaque","semi"):
                q=dict(source_id=r["source_id"],split=r["split"],variant=v,
                       mask_coverage="0.0" if v=="clean" else "0.0625",
                       target_coverage_bin="-1" if v=="clean" else "1")
                seqs.append(q); rows.extend([q]*24)
        write_csv(root/"sequences.csv",seqs[0].keys(),seqs)
        write_csv(root/"metadata.csv",rows[0].keys(),rows)
        info=dict(mode="research",config_sha256=sha256(root/"dataset.yaml"))
        for k in ("sources","sequences","metadata"): info[f"{k}_sha256"]=sha256(root/f"{k}.csv")
        write_json(root/"dataset_info.json",info)
        with contextlib.redirect_stdout(io.StringIO()):
            rep=s.stats(root,self.root/"stats")
        self.assertEqual(rep["pairs"],8640)
        self.assertEqual(rep["pairs_by_split"],{"train":6048,"val":1296,"test":1296})
        self.assertAlmostEqual(rep["global_foreground_fraction"],(2/3)*.0625)
        self.assertEqual(len(read_csv(self.root/"stats"/"coverage_stats.csv")),12)
        with (root/"metadata.csv").open("a") as f: f.write("altered\n")
        with self.assertRaises(ValueError):
            s.stats(root,self.root/"stats2")
