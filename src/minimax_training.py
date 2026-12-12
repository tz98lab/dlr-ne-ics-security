"""Reconstructed T15 interfaces, based on the actual uploaded entry point and recorded protocol."""
from itertools import product
from time import perf_counter
import numpy as np
from experiments.low_rank_value_iteration import PowerSystemConfig,PowerSystemEnv
from .end_to_end_diagnostics import evaluate_games

class GameConfig(PowerSystemConfig):
    def __init__(self,n=1000,seed=42,sign=1):
        super().__init__(n,seed);self.attack_cost_sign=sign
class GameEnv(PowerSystemEnv):
    def reward_batch(self,X,A,D):
        cfg=self.cfg;return -np.sum((X@self.Cr.T)**2,axis=1)+cfg.attack_cost_sign*cfg.ca*np.sum(A*A,axis=1)-cfg.cd*np.sum(D*D,axis=1)
def action_grid(q,refined=False):
    a=[np.zeros(q),np.ones(q),*(.25*np.eye(q)),*np.eye(q)]
    if refined:a.extend(np.array(list(product([0.,1.],repeat=q))));a.extend(.5*np.eye(q))
    # preserve insertion order
    return np.array(list(dict.fromkeys(tuple(x) for x in a)))
def lhs(rng,N,n):
    X=rng.random((N,n));
    for i in range(n):X[:,i]=(rng.permutation(N)+X[:,i])/N
    return .95+.1*X

def grid_radius(a):
    q=a.shape[1];corners=np.array(list(product([0.,1.],repeat=q))); lower=float(np.min(np.linalg.norm(corners[:,None,:]-a[None,:,:],axis=-1),axis=1).max());centers=np.array(list(product(np.arange(4)/4,repeat=q)));far=np.maximum(abs(centers[:,None,:]-a[None,:,:]),abs(centers[:,None,:]+.25-a[None,:,:]));return dict(count=len(a),lower=lower,upper=float(np.min(np.linalg.norm(far,axis=-1),axis=1).max()),cells=len(centers))

class FiniteBellmanTarget:
    def __init__(self,env,gamma,a,d,draws,seed,mode='minimax',fast=False):
        self.env=env;self.gamma=gamma;self.a=a;self.d=d;self.draws=draws;self.rng=np.random.default_rng(seed);self.mode=mode;self.fast=fast;self.calls=0
    def compute_targets(self,X,value_fn,k_avg=1):
        t=perf_counter();z=self.rng.normal(0,self.env.cfg.sigma_w,(len(X),self.draws,X.shape[1]));self.last=evaluate_games(self.env,value_fn,X,self.a,self.d,z,gamma=self.gamma,mode=self.mode,fast=self.fast);self.calls+=1;self.seconds=perf_counter()-t;return self.last['values']
def query(env,value,X,a,d,z):
    res=evaluate_games(env,value,X,a,d,z);f=value.forward_batch(X);y=res['values'];u=res['matrices'].mean((1,2));err=f-y;erru=f-u;err_op=y-u
    return dict(minimax_rmse=float(np.sqrt(np.mean(err*err))),minimax_max=float(np.max(abs(err))),uniform_rmse=float(np.sqrt(np.mean(erru**2))),uniform_max=float(np.max(abs(erru))),operator_rmse=float(np.sqrt(np.mean(err_op**2))),operator_max=float(np.max(abs(err_op))),mean_value=float(f.mean()),mean_minimax_label=float(y.mean()),max_lp_gap=float(np.max(abs(res['upper']-res['lower']))),mixed_attacker=int(np.sum((res['attacker']>1e-7).sum(1)>1)),mixed_defender=int(np.sum((res['defender']>1e-7).sum(1)>1)),attacker_effort=float(np.mean(res['attacker']@np.sum(a*a,1))),defender_effort=float(np.mean(res['defender']@np.sum(d*d,1))),boundary_fraction=res['counts']['boundary_coordinates']/(res['counts']['next_states']*X.shape[1]),boundary_state_fraction=res['counts']['boundary_rows']/res['counts']['next_states'],counts=res['counts'],values=f.tolist(),minimax_labels=y.tolist(),uniform_labels=u.tolist(),attacker=res['attacker'].tolist(),defender=res['defender'].tolist())
