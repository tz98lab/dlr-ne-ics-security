"""Safe entry point for a refreshed finite-action minimax comparison.
Always write a fresh output directory; uniform training is an explicit control only.
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
_sys.path.insert(0, str(_REPO_ROOT)) if str(_REPO_ROOT) not in _sys.path else None

import argparse
from pathlib import Path
from experiments.minimax_training import main

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--n",type=int,nargs="+",default=[100])
    p.add_argument("--seeds",type=int,nargs="+",default=[0])
    p.add_argument("--steps",type=int,default=60)
    p.add_argument("--batch",type=int,default=12)
    p.add_argument("--draws",type=int,default=4)
    p.add_argument("--rank",type=int,default=4)
    p.add_argument("--inner",type=int,default=10)
    p.add_argument("--lr",type=float,default=.01)
    p.add_argument("--beta",type=float,default=.01)
    p.add_argument("--modes",nargs="+",choices=["dlr_minimax","dense_minimax","dlr_uniform"],default=["dlr_minimax"])
    a=p.parse_args()
    if a.out.exists(): p.error("output path already exists; choose a fresh path")
    if min(a.n)<20 or a.rank<1 or 2*a.rank>min(a.n) or min(a.steps,a.batch,a.draws,a.inner)<1: p.error("require n >= 20, 1 <= 2r <= n, positive step/batch/draw budgets")
    args=[]
    for key,value in vars(a).items():
        args.append("--"+key);args.extend(map(str,value if isinstance(value,list) else [value]))
    main(args)
