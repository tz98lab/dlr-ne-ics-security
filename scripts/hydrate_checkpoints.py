"""Restore omitted large checkpoints from the author's existing local handoff. No downloads."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
_sys.path.insert(0, str(_REPO_ROOT)) if str(_REPO_ROOT) not in _sys.path else None

import argparse, hashlib, json, shutil
from pathlib import Path
ROOT=_REPO_ROOT
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
p=argparse.ArgumentParser(description=__doc__);p.add_argument("--source",type=Path,required=True,help="Existing archived project/code directory");a=p.parse_args()
rows=json.loads((ROOT/"docs"/"large_checkpoints_manifest.json").read_text())
for row in rows:
    src=a.source/row["path"]; dst=ROOT/row["path"]
    if not src.is_file() or src.stat().st_size!=row["bytes"] or digest(src)!=row["sha256"]: raise SystemExit(f"Missing or incorrect source: {src}")
    if dst.exists() and digest(dst)!=row["sha256"]: raise SystemExit(f"Refusing to overwrite differing file: {dst}")
for row in rows:
    src=a.source/row["path"];dst=ROOT/row["path"]
    if not dst.exists(): dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
    assert digest(dst)==row["sha256"]
print(f"Verified {len(rows)} large checkpoints")
