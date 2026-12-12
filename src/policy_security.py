"""Reconstructed zero-sum finite game solver: attacker minimizes rows, defender maximizes columns."""
import numpy as np
from scipy.optimize import linprog

def solve_policies(Q,fast=False):
    Q=np.asarray(Q,float); a,d=Q.shape
    if fast:
        # Pure saddle if the lower and upper security envelopes agree (not a heuristic zero-action rule).
        rowmax=Q.max(1); colmin=Q.min(0); i=int(rowmax.argmin()); j=int(colmin.argmax())
        if rowmax[i]-colmin[j]<=1e-12:
            p=np.eye(a)[i]; q=np.eye(d)[j];return p,q,float(colmin[j]),float(rowmax[i])
    # center the matrix for numerical conditioning; bracket evaluated on original matrix.
    C=Q-Q.mean()
    ra=linprog(np.r_[np.zeros(a),1.],A_ub=np.column_stack((C.T,-np.ones(d))),b_ub=np.zeros(d),A_eq=[np.r_[np.ones(a),0.]],b_eq=[1.],bounds=[(0,None)]*a+[(None,None)],method='highs')
    rd=linprog(np.r_[np.zeros(d),-1.],A_ub=np.column_stack((-C,np.ones(a))),b_ub=np.zeros(a),A_eq=[np.r_[np.ones(d),0.]],b_eq=[1.],bounds=[(0,None)]*d+[(None,None)],method='highs')
    if not ra.success or not rd.success: raise RuntimeError((ra.message,rd.message))
    p=np.maximum(ra.x[:-1],0);p/=p.sum();q=np.maximum(rd.x[:-1],0);q/=q.sum();lo=float(np.min(Q@q));hi=float(np.max(p@Q));
    if hi-lo>1e-7: raise RuntimeError(f'LP gap {hi-lo}')
    return p,q,lo,hi
