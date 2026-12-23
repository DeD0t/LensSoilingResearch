from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from .sources import discover,download
from .prepare import prepare
from .generate import generate
from .validate import validate,preview
from .fixture import make_fixtures

def main():
    parser=argparse.ArgumentParser(description="LensSoilingResearch stage 2 data tools")
    sub=parser.add_subparsers(dest="cmd",required=True)
    p=sub.add_parser("discover",help="Find Commons candidates; does not approve any")
    p.add_argument("--queries",type=Path,default=Path("configs/queries.txt"))
    p.add_argument("--out",type=Path,required=True); p.add_argument("--per-query",type=int,default=20)
    p.add_argument("--contact",required=True)
    p=sub.add_parser("download",help="Download only explicitly approved sources")
    p.add_argument("--manifest",type=Path,required=True);p.add_argument("--raw-dir",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--contact",required=True)
    p=sub.add_parser("prepare",help="Freeze split and extract reviewed clips")
    p.add_argument("--manifest",type=Path,required=True);p.add_argument("--config",type=Path,default=Path("configs/dataset.yaml"))
    p.add_argument("--out",type=Path,required=True);p.add_argument("--fixture",action="store_true")
    p=sub.add_parser("generate",help="Produce fixed alpha fields and paired images/masks")
    p.add_argument("--prepared",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--acknowledge-warnings",action="store_true");p.add_argument("--fixture",action="store_true")
    p=sub.add_parser("validate",help="Verify all pairs and optionally recompute every image")
    p.add_argument("--dataset",type=Path,required=True);p.add_argument("--deep",action="store_true")
    p.add_argument("--report",type=Path)
    p=sub.add_parser("preview",help="Generate contact sheet for selected split")
    p.add_argument("--dataset",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--split",choices=("train","val","test"),default="train")
    p.add_argument("--max-sources",type=int,default=3);p.add_argument("--frame",type=int,default=1)
    p=sub.add_parser("pilot",help="Run separated technical fixture test, NEVER research data")
    p.add_argument("--out",type=Path,default=Path("pilot_run"))
    args=parser.parse_args()
    if args.cmd=="discover": print(f"Candidates: {discover(args.queries,args.out,args.per_query,args.contact)}")
    elif args.cmd=="download": print(f"Verified sources: {download(args.manifest,args.raw_dir,args.out,args.contact)}")
    elif args.cmd=="prepare": prepare(args.manifest,args.config,args.out,args.fixture)
    elif args.cmd=="generate": generate(args.prepared,args.out,args.acknowledge_warnings,args.fixture)
    elif args.cmd=="validate": print(json.dumps(validate(args.dataset,args.deep,args.report),indent=2,ensure_ascii=False))
    elif args.cmd=="preview": preview(args.dataset,args.out,args.split,args.max_sources,args.frame)
    elif args.cmd=="pilot":
        args.out.mkdir(parents=True,exist_ok=False)
        manifest=make_fixtures(args.out/"sources")
        prepare(manifest,Path("configs/pilot.yaml"),args.out/"prepared",fixture=True)
        generate(args.out/"prepared",args.out/"dataset",fixture=True)
        print(json.dumps(validate(args.out/"dataset",True,args.out/"validation.json"),indent=2))
        preview(args.out/"dataset",args.out/"preview.png","train")
        print("PILOT ONLY: do not use for research or publication.")
if __name__=="__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}",file=sys.stderr)
        sys.exit(1)
