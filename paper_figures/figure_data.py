"""Portable read-only input adapter for the supplied v2 revision figure scripts."""
from pathlib import Path
import argparse, json, hashlib, io
ROOT = Path(__file__).resolve().parent.parent
def setup():
    p=argparse.ArgumentParser(description="Replot archived observations; no training")
    p.add_argument("--out",type=Path,required=True,help="Fresh output directory")
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    return a.out.resolve()
def read(suffix):
    if (ROOT/suffix).is_file():
        p=ROOT/suffix
    elif (ROOT/"results"/suffix).is_file():
        p=ROOT/"results"/suffix
    elif (ROOT/"docs"/"checkpoints"/suffix).is_file():
        p=ROOT/"docs"/"checkpoints"/suffix
    else:
        matches=[p for p in (ROOT/"results").rglob(Path(suffix).name) if p.as_posix().endswith("/"+suffix)]
        if len(matches)!=1: raise ValueError((suffix,matches))
        p=matches[0]
    return p.relative_to(ROOT).as_posix(),p.read_bytes()
def json_record(suffix):
    return json.loads(read(suffix)[1])
def reported():
    return json.loads((ROOT/"paper_figures"/"reported_summaries.json").read_text())
def digest(data): return hashlib.sha256(data).hexdigest()
