"""Continuous-state rank/storage study with reconstructed finite-action targets.
Uses a controlled fixed budget without overwriting archived outputs. Evaluates
feasible proxy deviations, not full best responses; pure-saddle shortcuts are
verified by security envelopes.
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
_sys.path.insert(0, str(_REPO_ROOT)) if str(_REPO_ROOT) not in _sys.path else None

import argparse,json,csv,time
from pathlib import Path
import numpy as np
from scipy.linalg import qr
from experiments.low_rank_value_iteration import DLRAVI,FCNNAVI
from src.minimax_training import GameConfig,GameEnv,action_grid,lhs,FiniteBellmanTarget
from src.end_to_end_diagnostics import evaluate_games,matrix
from src.policy_security import solve_policies
from threadpoolctl import threadpool_limits
G=.95
class Proxy:
    def __init__(self,env): self.env=env
    def forward_batch(self,X):return -np.sum((X@self.env.Cr.T)**2,axis=1)/(1-G)
class Constant:
    def __init__(self,env):self.c=-(np.sum((np.ones(env.cfg.n)@env.Cr.T)**2)+.05**2*np.sum(env.Cr**2)/3)/(1-G)
    def forward_batch(self,X):return np.full(len(X),self.c)
def expanded(q):
    a=list(action_grid(q,True));a.extend(.02*np.eye(q));a.extend(.10*np.eye(q));a.extend([.02*np.ones(q),.1*np.ones(q)]);return np.array(list(dict.fromkeys(tuple(x) for x in a)))
def draw(p,u):return min(len(p)-1,int(np.searchsorted(np.cumsum(p),u,side='right')))
def rollout(env,net,seed,H=24,N=4):
    """Independent paired evaluation: same initial states, execution shocks and mix draws.
    Proxy uses enlarged candidates and actual fixed opponent policy, not observed action.
    Planning noise bank is frozen and independent of execution randomness."""
    n=env.cfg.n; rng=np.random.default_rng(seed); aa,dd=action_grid(3),action_grid(5); ae,de=expanded(3),expanded(5)
    planning=rng.normal(0,.01,(4,n)); init=rng.uniform(.95,1.05,(N,n)); noise=rng.normal(0,.01,(H,N,n)); u=rng.random((H,N,2)); proxy=Proxy(env); returns=[]; zero=[]; mixed=[]
    for mode in ['nominal','attack_proxy','defense_proxy']:
        X=init.copy(); ret=np.zeros(N); action_zero=[0,0]; both_mixed=[0,0]
        for t in range(H):
            A=[];D=[];drift=env.f0_batch(X)
            for j,x in enumerate(X):
                Q,*_=matrix(env,net,x,aa,dd,planning,drift=drift[j]);p,q,l,h=solve_policies(Q,fast=True)
                assert h-l<=1e-7
                a=aa[draw(p,u[t,j,0])];d=dd[draw(q,u[t,j,1])]
                if mode=='attack_proxy':
                    ids=np.flatnonzero(q>0);Qp,*_=matrix(env,proxy,x,ae,dd[ids],planning,drift=drift[j]);a=ae[np.argmin(Qp@q[ids])]
                elif mode=='defense_proxy':
                    ids=np.flatnonzero(p>0);Qp,*_=matrix(env,proxy,x,aa[ids],de,planning,drift=drift[j]);d=de[np.argmax(p[ids]@Qp)]
                A.append(a);D.append(d);action_zero[0]+=int(np.all(a==0));action_zero[1]+=int(np.all(d==0));both_mixed[0]+=int(np.sum(p>1e-7)>1);both_mixed[1]+=int(np.sum(q>1e-7)>1)
            A=np.asarray(A);D=np.asarray(D);ret+=G**t*env.reward_batch(X,A,D); X=env.step_batch(X,A,D,noise[t]);
        returns.append(ret);zero.append((np.array(action_zero)/(N*H)).tolist());mixed.append((np.array(both_mixed)/(N*H)).tolist())
    nominal,att,defn=returns;gap=defn-att
    return dict(nominal_mean=float(nominal.mean()),attack_gain_mean=float((nominal-att).mean()),defense_gain_mean=float((defn-nominal).mean()),signed_gap_mean=float(gap.mean()),signed_gap_se=float(gap.std(ddof=1)/np.sqrt(N)),returns=[a.tolist() for a in returns],zero_fractions=zero,mixed_fractions=mixed,paths=N,horizon=H,planning_draws=4,action_counts=[len(aa),len(dd),len(ae),len(de)])
def metrics(env,net,X,z):
    result=evaluate_games(env,net,X,action_grid(3),action_grid(5),z,fast=True);v=net.forward_batch(X);e=v-result['values'];return dict(residual_rmse=float(np.sqrt(np.mean(e*e))),residual_max=float(np.max(abs(e))),centered_residual_rmse=float(np.std(e)),output_sd=float(np.std(v)),max_lp_gap=float(np.max(abs(result['upper']-result['lower']))),prediction=v.tolist(),labels=result['values'].tolist())
def save(net,path):
    arr={k:getattr(net,k) for k in ('U','S','V','W','w_out','b') if hasattr(net,k)};np.savez_compressed(path,**arr);return sum(a.size for a in arr.values()),sum(a.nbytes for a in arr.values()),path.stat().st_size

def run(n,seeds,ranks,out,steps=40,do_dense=True):
    out.mkdir(parents=True,exist_ok=False);rows=[];env=GameEnv(GameConfig(n,42));aa,dd=action_grid(3),action_grid(5)
    for seed in seeds:
        rng=np.random.default_rng(seed);maxrank=max(ranks);U=qr(rng.normal(size=(n,maxrank)),mode='economic')[0];V=qr(rng.normal(size=(n,maxrank)),mode='economic')[0];w=rng.normal(size=n)/np.sqrt(n);b=np.zeros(n);W=U[:,:2]@(.1*np.eye(2))@V[:,:2].T
        ev=np.random.default_rng(seed+30000);Xq=lhs(ev,24,n);z=ev.normal(0,.01,(24,16,n));init=np.tanh(Xq@W.T)@w
        for r in [*ranks]+([0] if do_dense else []):
            if r:
                alg=DLRAVI(env,n,n,r,lr=.01,beta=.01,s_star=10);net=alg.value;net.U=U[:,:r].copy();net.V=V[:,:r].copy();net.S=np.zeros((r,r));net.S[:2,:2]=.1*np.eye(2)
            else:alg=FCNNAVI(env,n,n,lr=.01);net=alg.value;net.W=W.copy()
            net.w_out=w.copy();net.b=b.copy();assert np.max(abs(net.forward_batch(Xq)-init))<1e-11
            alg.bellman=FiniteBellmanTarget(env,G,aa,dd,4,seed+10000,fast=True);tr=np.random.default_rng(seed+20000);history=[];t0=time.perf_counter()
            for k in range(steps):
                X=lhs(tr,12,n);alg.iteration(X);err=net.forward_batch(X)-alg.bellman.last['values'];history.append(dict(update=k+1,fit_rmse=float(np.sqrt(np.mean(err*err))),lp_gap=float(np.max(abs(alg.bellman.last['upper']-alg.bellman.last['lower'])))))
            train_sec=time.perf_counter()-t0
            count,nbytes,filesize=save(net,out/f'n{n}_seed{seed}_rank{r}.npz');q=metrics(env,net,Xq,z)
            ev_start=time.perf_counter();pol=rollout(env,net,seed+40000);pol_seconds=time.perf_counter()-ev_start
            row=dict(n=n,seed=seed,rank=r,method='DLR' if r else 'Dense one GD',stored_scalars=count,raw_bytes=nbytes,npz_bytes=filesize,reduction=1-count/(n*n+2*n),train_seconds=train_sec,policy_seconds=pol_seconds,**q,**pol,history=history);rows.append(row)
            print(n,seed,r,'residual',q['residual_rmse'],'gap',pol['signed_gap_mean'],'train',round(train_sec,3),'eval',round(pol_seconds,3),flush=True);(out/'continuous_results.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
        # New analytical constant and physical proxy controls use same evaluation inputs.
        for name,net in [('constant',Constant(env)),('state_proxy',Proxy(env))]:
            row=dict(n=n,seed=seed,rank=-1,method=name,stored_scalars=1 if name=='constant' else 0,raw_bytes=8 if name=='constant' else 0,npz_bytes=None,reduction=None,train_seconds=0,**metrics(env,net,Xq,z),**rollout(env,net,seed+40000));rows.append(row);(out/'continuous_results.json').write_text(json.dumps(rows,indent=2,allow_nan=False)); print(n,seed,name,row['residual_rmse'],row['signed_gap_mean'],flush=True)
    keys=['n','seed','rank','method','stored_scalars','raw_bytes','npz_bytes','reduction','train_seconds','residual_rmse','residual_max','centered_residual_rmse','output_sd','nominal_mean','attack_gain_mean','defense_gain_mean','signed_gap_mean','signed_gap_se'];
    with (out/'continuous_runs.csv').open('w') as f: w=csv.DictWriter(f,keys,extrasaction='ignore');w.writeheader();w.writerows(rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[21100,21101,21102]);p.add_argument('--ranks',type=int,nargs='+',default=[2,4,8,16]);p.add_argument('--steps',type=int,default=40);p.add_argument('--skip-dense',action='store_true');p.add_argument('--out',type=Path,required=True);a=p.parse_args();
    with threadpool_limits(limits=1):run(a.n,a.seeds,a.ranks,a.out,a.steps,not a.skip_dense)
