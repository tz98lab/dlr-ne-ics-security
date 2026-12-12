"""Read-only, independent post-training audit of available T21 and archived summaries.
No training. No historical file is modified. Run from the repository root with one BLAS thread.
Finite game: independently solve both 2x2 saddle LPs, then solve best responses by
contraction iteration instead of the policy-iteration implementation used in T21.
Continuous: reconstruct evaluation inputs; replay network and 3 finite stage games per
checkpoint, recompute recorded residual and paired return metrics. This is not a
full continuous game certificate, nor a replay of all training or trajectory paths.
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
_sys.path.insert(0, str(_REPO_ROOT)) if str(_REPO_ROOT) not in _sys.path else None

import json, argparse
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from src.minimax_training import GameConfig, GameEnv, action_grid, lhs
from src.end_to_end_diagnostics import matrix
G=.95
R=_REPO_ROOT/'results'
class Saved:
    def __init__(self,p):
        with np.load(p,allow_pickle=False) as f:self.arr={k:f[k] for k in f.files}
    def forward_batch(self,X):
        a=self.arr
        y=X@a['W'].T if 'W' in a else X@a['V']@a['S'].T@a['U'].T
        return np.tanh(y+a['b'])@a['w_out']
    @property
    def count(self):return sum(x.size for x in self.arr.values())

def saddle(Q):
    a,d=Q.shape
    # Attacker minimizes upper envelope; defender maximizes lower envelope.
    att=linprog(np.r_[np.zeros(a),1.],A_ub=np.c_[Q.T,-np.ones(d)],b_ub=np.zeros(d),A_eq=[np.r_[np.ones(a),0]],b_eq=[1],bounds=[(0,None)]*a+[(None,None)],method='highs')
    de=linprog(np.r_[np.zeros(d),-1.],A_ub=np.c_[-Q,np.ones(a)],b_ub=np.zeros(a),A_eq=[np.r_[np.ones(d),0]],b_eq=[1],bounds=[(0,None)]*d+[(None,None)],method='highs')
    assert att.success and de.success
    p,q=att.x[:-1],de.x[:-1];lo=float(np.min(Q@q));hi=float(np.max(p@Q));assert hi-lo<1e-7 and abs(p.sum()-1)<1e-8 and abs(q.sum()-1)<1e-8
    return (lo+hi)/2,p,q

def br_vi(P,R,pi,attack):
    if attack:rr=np.einsum('sad,sd->sa',R,pi);pp=np.einsum('sadt,sd->sat',P,pi);f=np.min
    else:rr=np.einsum('sad,sa->sd',R,pi);pp=np.einsum('sadt,sa->sdt',P,pi);f=np.max
    v=np.zeros(len(R))
    for _ in range(2000):
        vn=f(rr+G*(pp@v),axis=1)
        if np.max(abs(vn-v))<1e-13:v=vn;break
        v=vn
    return v

def main(out):
    out.parent.mkdir(parents=True,exist_ok=True);assert not out.exists()
    fdir=R/'t21_finite_new';f=json.load(open(fdir/'finite_results.json'));z=np.load(fdir/'reconstructed_finite_game.npz');P,rew,X,ref=[z[k] for k in ('P','R','X','Vref')];z.close()
    yr=np.array([saddle(Q)[0] for Q in rew+G*(P@ref)]);reference_radius=float(np.max(abs(yr-ref))/(1-G)); assert reference_radius<1e-9
    finite=[]
    for rec in f['rows']:
        if rec['rank']<0: continue
        model=Saved(fdir/f"finite_seed{rec['seed']}_rank{rec['rank']}.npz");v=model.forward_batch(X);s=[saddle(Q) for Q in rew+G*(P@v)];y=np.array([q[0] for q in s]);pa=np.array([q[1] for q in s]);pd=np.array([q[2] for q in s]);lo=br_vi(P,rew,pd,True);hi=br_vi(P,rew,pa,False)
        metrics={'prediction':float(np.max(abs(v-rec['pred']))),'residual':abs(float(np.max(abs(v-y)))-rec['residual_max']),'reference_error':abs(float(np.max(abs(v-ref)))-rec['value_max']),'gap':abs(float(np.max(hi-lo))-rec['gap_max']),'Jminus':float(np.max(abs(lo-rec['Jminus']))),'Jplus':float(np.max(abs(hi-rec['Jplus'])))}
        assert max(metrics.values())<1e-8 and model.count==rec['stored_scalars'];finite.append({'seed':rec['seed'],'rank':rec['rank'],**metrics})
    continuous=[];controls=[];envs={n:GameEnv(GameConfig(n,42)) for n in [100,1000]};aa,dd=action_grid(3),action_grid(5)
    for path in sorted(R.glob('t21_continuous_n*/continuous_results.json')):
        for rec in json.load(open(path)):
            v=np.asarray(rec['prediction']);y=np.asarray(rec['labels']);e=v-y;nom,att,de=np.asarray(rec['returns']);
            metrics={'rmse':abs(float(np.sqrt(np.mean(e*e)))-rec['residual_rmse']),'gap':abs(float(np.mean(de-att))-rec['signed_gap_mean']),'attack_gain':abs(float(np.mean(nom-att))-rec['attack_gain_mean']),'defense_gain':abs(float(np.mean(de-nom))-rec['defense_gain_mean'])}
            assert max(metrics.values())<1e-10
            if rec['rank']<0:controls.append({'n':rec['n'],'seed':rec['seed'],'method':rec['method'],**metrics});continue
            n,seed,rank=rec['n'],rec['seed'],rec['rank'];model=Saved(path.parent/f'n{n}_seed{seed}_rank{rank}.npz');rng=np.random.default_rng(seed+30000);Xq=lhs(rng,24,n);noise=rng.normal(0,.01,(24,16,n));metrics['prediction']=float(np.max(abs(model.forward_batch(Xq)-v)));metrics['label_replay']=max(abs(saddle(matrix(envs[n],model,Xq[i],aa,dd,noise[i])[0])[0]-y[i]) for i in (0,11,23));assert max(metrics.values())<1e-7 and model.count==rec['stored_scalars'];continuous.append({'n':n,'seed':seed,'rank':rank,**metrics})
    # Archive consistency, not retraining: compute means and SD from actual records.
    t15=json.load(open(R/'t15/task15_validation.json'))['runs'];t18=json.load(open(R/'t18/task18_summary.json'));t15_groups=[];t18_groups=[]
    for n in (100,1000):
        for mode in ('dlr_minimax','dlr_uniform','dense_minimax'):
            a=np.array([r['history'][-1]['minimax_rmse'] for r in t15 if r['n']==n and r['mode']==mode]);assert len(a)==3;t15_groups.append(dict(n=n,mode=mode,mean=float(a.mean()),population_sd=float(a.std())))
    for q in t18['summary']:
        a=np.array([x['final']['minimax_rmse'] for b in t18['blocks'] for x in b['runs'] if b['n']==q['n'] and x['mode']==q['mode']]);assert len(a)==3 and abs(a.mean()-q['fresh_rmse_mean'])<1e-10 and abs(a.std(ddof=1)-q['fresh_rmse_sd'])<1e-10;t18_groups.append(dict(n=q['n'],mode=q['mode'],mean=float(a.mean()),sample_sd=float(a.std(ddof=1))))
    result=dict(scope='independent evaluation of available T21 final checkpoints and log aggregation; not retraining or full historical replay',finite_reference_radius=reference_radius,finite_checkpoint_count=len(finite),finite_full_state_games=16*(len(finite)+1),continuous_checkpoint_count=len(continuous),continuous_replayed_stage_games=3*len(continuous),continuous_analytic_controls=len(controls),finite=finite,continuous=continuous,controls=controls,t15_groups=t15_groups,t18_groups=t18_groups,passed=True)
    out.write_text(json.dumps(result,indent=2,allow_nan=False));print('passed:',len(finite),len(continuous),len(controls),'max errors',max(x['gap'] for x in finite),max(x['label_replay'] for x in continuous),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);main(p.parse_args().out)
