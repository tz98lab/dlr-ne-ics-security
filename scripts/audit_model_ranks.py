"""Read-only rank audit of archived model arrays; writes derived evidence to a fresh location."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
_sys.path.insert(0, str(_REPO_ROOT)) if str(_REPO_ROOT) not in _sys.path else None

import argparse,csv,json
from pathlib import Path
import numpy as np

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',required=True,type=Path);args=ap.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True); path=out/'t18_rank_audit.csv'
 if path.exists(): raise FileExistsError(path)
 root=_REPO_ROOT/'results/t18'; rows=[]
 for f in sorted(root.glob('n*_seed*_*.npz')):
  if f.stem.endswith('_pilot'): continue
  with np.load(f,allow_pickle=False) as a:
   n=int(a['n']);seed=int(a['seed']);mode=str(a['mode']);keys=set(a.files)
   if {'U','S','V'}<=keys:
    _,ru=np.linalg.qr(a['U'],mode='reduced');_,rv=np.linalg.qr(a['V'],mode='reduced');sv=np.linalg.svd(ru@a['S']@rv.T,compute_uv=False);names=['U','S','V','w_out','b'];rank_type='hidden weight';inner=(4*16+2*n if mode.startswith('dlr') else 16+2*n if mode.startswith('fixed') else None)
   elif {'A','Q'}<=keys:
    _,ra=np.linalg.qr(a['A'],mode='reduced');_,rq=np.linalg.qr(a['Q'],mode='reduced');sv=np.linalg.svd(ra@rq.T,compute_uv=False);names=['A','Q','w_out','b'];rank_type='hidden weight';inner=4*n+2*n
   elif {'coef','Q','center','scale'}<=keys:
    sv=None;names=['Q','coef','center','scale'];rank_type='linear feature model (not comparable)';inner=a['coef'].size
   else: raise ValueError(f)
   if sv is not None:
    energy=sv**2;prob=energy[energy>0]/energy.sum() if energy.sum()>0 else np.array([]);er=float(np.exp(-np.sum(prob*np.log(prob)))) if len(prob) else 0.;nr=int(np.count_nonzero(sv>max(n,n)*np.finfo(float).eps*sv[0])) if sv[0]>0 else 0
   else:er=nr=None
   rows.append(dict(n=n,seed=seed,mode=mode,file=f.name,stored_scalars=sum(a[k].size for k in names),fixed_inner_trainable_scalars=inner,entropy_effective_rank=er,numerical_rank=nr,rank_type=rank_type))
 assert len(rows)==60 and len({(r['n'],r['seed'],r['mode']) for r in rows})==60
 with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 (out/'t18_rank_audit.json').write_text(json.dumps(rows,indent=2));print('Audited',len(rows),'archived T18 final models')
if __name__=='__main__': main()
