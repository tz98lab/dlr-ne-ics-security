"""Direct reference payoff evaluation independent of optimized streamed implementation."""
import numpy as np
from .policy_security import solve_policies

def payoff_matrix(env,value,x,a,d,noise,gamma=.95):
    na,nd,L=len(a),len(d),len(noise); X=np.broadcast_to(x,(na*nd*L,len(x))); A=np.repeat(a,nd*L,axis=0); D=np.tile(np.repeat(d,L,axis=0),(na,1)); W=np.tile(noise,(na*nd,1)); y=env.reward_batch(X,A,D)+gamma*value.forward_batch(env.step_batch(X,A,D,W));return y.reshape(na,nd,L).mean(-1)

def solve_game(Q):
    p,d,l,u=solve_policies(Q);return (l+u)/2
