"""Reconstructed state-only drift reuse and finite-candidate evaluator."""
import numpy as np
from .policy_security import solve_policies

def matrix(env,value,x,a,d,z,gamma=.95,drift=None):
    # Form each payoff entry after the common-noise average. Avoid recomputing dense physical drift.
    cfg=env.cfg
    f0=env.f0_batch(x[None,:])[0] if drift is None else drift
    ga=1/(1+np.exp(-(x-.5)*10)); logits=x@env.Wd.T; gd=np.exp(logits-logits.max());gd/=gd.sum()
    da=(a@env.Ba_bar.T)*ga;dd=(d*gd)@env.Bd_bar.T
    nxt=np.clip(f0[None,None,None,:]+da[:,None,None,:]+dd[None,:,None,:]+z[None,None,:,:],cfg.x_min,cfg.x_max)
    sign=getattr(cfg,'attack_cost_sign',-1)
    reward=-np.sum((x@env.Cr.T)**2)+sign*cfg.ca*np.sum(a*a,axis=1)[:,None]-cfg.cd*np.sum(d*d,axis=1)[None,:]
    return reward+gamma*value.forward_batch(nxt.reshape(-1,len(x))).reshape(len(a),len(d),len(z)).mean(2), int(np.sum((nxt==cfg.x_min)|(nxt==cfg.x_max))),int(np.any((nxt==cfg.x_min)|(nxt==cfg.x_max),axis=-1).sum())

def evaluate_games(env,value,X,a,d,z,record_saturation=True,gamma=.95,mode='minimax',fast=False):
    mats=[];pa=[];pd=[];ll=[];uu=[];bound=br=0; drift=env.f0_batch(X)
    for x,w,f0 in zip(X,z,drift):
        Q,c,b=matrix(env,value,x,a,d,w,gamma,f0);mats.append(Q);bound+=c;br+=b
        if mode=='finite_uniform': p=np.ones(len(a))/len(a);q=np.ones(len(d))/len(d);l=u=float(Q.mean())
        else:p,q,l,u=solve_policies(Q,fast)
        pa.append(p);pd.append(q);ll.append(l);uu.append(u)
    mats=np.array(mats);ll=np.array(ll);uu=np.array(uu);N=len(X);pairs=N*len(a)*len(d);rows=pairs*z.shape[1]
    return dict(matrices=mats,attacker=np.array(pa),defender=np.array(pd),lower=ll,upper=uu,values=(ll+uu)/2,counts=dict(states=N,action_pairs=pairs,next_states=rows,network_rows=rows,drift_rows=N,lp_calls=0 if mode=='finite_uniform' else (None if fast else 2*N),chunks=N,boundary_coordinates=bound,boundary_rows=br))
