"""New paired compression test: truncate the same trained dense finite model, with/without centered bias. No retraining."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
_sys.path.insert(0, str(_REPO_ROOT)) if str(_REPO_ROOT) not in _sys.path else None

from pathlib import Path
import json,csv
import numpy as np
from scripts.task21_reconstructed_finite import evaluate
from src.parameter_bounds import default_bounds
root=_REPO_ROOT/'results'/'t21_finite_new';out=root/'posthoc';out.mkdir(exist_ok=True)
g=np.load(root/'reconstructed_finite_game.npz');P,R,X,ref=[g[k] for k in ('P','R','X','Vref')];center=X.mean(0);rx=np.max(np.linalg.norm(X,axis=1));rc=np.max(np.linalg.norm(X-center,axis=1));rows=[]
for seed in (21000,21001,21002):
    with np.load(root/f'finite_seed{seed}_rank0.npz') as z: W,w,b=[z[k] for k in ('W','w_out','b')]
    orig=np.tanh(X@W.T+b)@w;refstats=evaluate(orig,P,R,ref);u,s,vh=np.linalg.svd(W,full_matrices=False)
    for r in (2,4,8,16):
        U=u[:,:r];S=np.diag(s[:r]);V=vh[:r,:].T;Wr=U@S@V.T;delta=W-Wr
        for mode in ('fixed','centered'):
            bb=b.copy() if mode=='fixed' else b+delta@center; raw=bb.copy();cap=default_bounds(len(w))[2];bb*=min(1,cap/max(np.linalg.norm(bb),1e-300));bound=np.linalg.norm(w)*((rx if mode=='fixed' else rc)*s[r]+np.linalg.norm(raw-bb));v=np.tanh(X@Wr.T+bb)@w;stats=evaluate(v,P,R,ref);err=float(np.max(abs(v-orig)));assert err<=bound+1e-10
            rows.append(dict(seed=seed,rank=r,mode=mode,stored_scalars=U.size+S.size+V.size+w.size+bb.size,compression_reduction=1-(U.size+S.size+V.size+w.size+bb.size)/(W.size+w.size+b.size),ref_output_max=err,truncation_bound=float(bound),bias_cap_hit=bool(np.linalg.norm(raw)>cap),defense_security_loss_change=stats['defender_loss_max']-refstats['defender_loss_max'],best_response_gap_change=stats['gap_max']-refstats['gap_max'],**stats))
            np.savez_compressed(out/f'seed{seed}_r{r}_{mode}.npz',U=U,S=S,V=V,w_out=w,b=bb)
(out/'posthoc.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
keys=['seed','rank','mode','stored_scalars','compression_reduction','ref_output_max','truncation_bound','bias_cap_hit','value_max','gap_max','defense_security_loss_change','best_response_gap_change'];
with (out/'posthoc.csv').open('w') as f:w=csv.DictWriter(f,keys,extrasaction='ignore');w.writeheader();w.writerows(rows)
print('24 checks passed')
for r in (2,4,8,16):
 for mode in ('fixed','centered'):
  a=[x for x in rows if x['rank']==r and x['mode']==mode];print(r,mode,*[round(np.mean([x[k] for x in a]),6) for k in ('ref_output_max','gap_max','defense_security_loss_change','best_response_gap_change')])
