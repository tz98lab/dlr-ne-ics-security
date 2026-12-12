import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
_sys.path.insert(0, str(_REPO_ROOT)) if str(_REPO_ROOT) not in _sys.path else None

import argparse,json,numpy as np
from pathlib import Path
from experiments.minimax_training import run,clean
p=argparse.ArgumentParser();p.add_argument('--n',nargs='+',type=int,default=[100]);p.add_argument('--modes',nargs='+',default=['dlr_minimax','dlr_uniform','dense_minimax']);p.add_argument('--out',type=Path,default=_REPO_ROOT/'results/reconstructed_replay');args=p.parse_args();out=args.out;out.mkdir(exist_ok=True,parents=True);old=json.load(open(_REPO_ROOT/'results/t15/task15_validation.json')); rows=[]
for n in args.n:
 for mode in args.modes:
  r=run(n,0,60,12,4,4,10,.01,.01,mode,out)
  orig=next(x for x in old['runs'] if (x['n'],x['seed'],x['mode'])==(n,0,mode))
  a=np.load(out/f'n{n}_seed0_{mode}.npz');b=np.load(_REPO_ROOT/f'results/t15/n{n}_seed0_{mode}.npz')
  errs={k:float(np.max(abs(a[k]-b[k]))) for k in ('W','U','S','V','w_out','b') if k in a and k in b}
  # Compare reconstructed weights separately from potentially rotated bases.
  Wa=a['U']@a['S']@a['V'].T if 'U' in a else a['W'];Wb=b['U']@b['S']@b['V'].T if 'U' in b else b['W']
  dif=float(np.max(abs(np.array([h['minimax_rmse'] for h in r['history']])-np.array([h['minimax_rmse'] for h in orig['history']]))))
  fit=float(np.max(abs(np.array([h['fit_rmse'] for h in r['train']])-np.array([h['fit_rmse'] for h in orig['train']]))))
  rows.append(dict(n=n,mode=mode,params_max_abs=errs,effective_weight_max_diff=float(np.max(abs(Wa-Wb))),max_history_rmse_diff=dif,max_training_fit_rmse_diff=fit,initial_max_diff=float(np.max(abs(np.array(r['initial_values'])-orig['initial_values']))),replayed_final=r['history'][-1]['minimax_rmse'],archived_final=orig['history'][-1]['minimax_rmse'])); print(rows[-1],flush=True)
  (out/'replay_comparison.json').write_text(json.dumps(clean(rows),indent=2))
