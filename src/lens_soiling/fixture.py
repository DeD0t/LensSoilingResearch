"""Generate NON-research diagnostic videos for end-to-end testing without internet."""
from __future__ import annotations
from pathlib import Path
import tempfile
import numpy as np
from PIL import Image,ImageDraw
from .common import SOURCE_FIELDS,new_output,run_command,write_csv,require_tools,sha256

def make_fixtures(out: Path):
    require_tools()
    new_output(out)
    rows=[]
    for i in range(3):
        sid=f"fixture-{i+1}"
        p=out/f"{sid}.mp4"
        rng=np.random.default_rng(42+i)
        # Unique textured procedural diagnostic backgrounds, NOT photographs.
        base=np.asarray(Image.fromarray(rng.integers(10,246,(28,40,3),np.uint8))
                        .resize((720,480),Image.Resampling.BICUBIC)).copy()
        im=Image.fromarray(base)
        d=ImageDraw.Draw(im)
        for j in range(45):
            x,y=rng.integers(0,700),rng.integers(0,460)
            d.rectangle((int(x),int(y),int(x+18+rng.integers(30)),int(y+12+rng.integers(30))),
                        outline=tuple(int(k) for k in rng.integers(0,255,3)),width=2)
        d.text((80,45),f"TECHNICAL FIXTURE {i+1} - NOT RESEARCH DATA",fill="white")
        base=np.asarray(im)
        with tempfile.TemporaryDirectory() as tmp:
            td=Path(tmp)
            for k in range(52):
                shift=int((k*(i+1))%76) if i!=1 else int(k*0.4)
                frame=Image.fromarray(base[:,shift:shift+640].copy())
                ImageDraw.Draw(frame).ellipse((20+k*2,260,70+k*2,310),fill=(240,90+20*i,25))
                frame.save(td/f"{k+1:04d}.png",compress_level=1)
            run_command(["ffmpeg","-v","error","-nostdin","-framerate","10","-start_number","1",
                         "-i",str(td/"%04d.png"),"-c:v","mpeg4","-q:v","2","-pix_fmt","yuv420p",
                         str(p)],timeout=120)
        rows.append(dict(source_id=sid,assembly_group_id=sid,scene="diagnostic",kind="fixture",
                         reviewed="yes",single_shot="yes",start_s="0",local_path=p.name,
                         title="Procedural diagnostic video, not research",author="Generated software",
                         license="fixture-only",media_sha256=sha256(p),remarks="Never use for training/evaluation"))
    write_csv(out/"sources.csv",SOURCE_FIELDS,rows)
    return out/"sources.csv"
