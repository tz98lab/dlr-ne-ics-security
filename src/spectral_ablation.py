"""Reconstructed optional rank-aware penalty. At zero spread choose zero retained gradient."""
import numpy as np

def rank_aware_penalty_gradient(S,r):
    U,s,Vh=np.linalg.svd(S,full_matrices=False); a=s[:r]**2; E=a-a.mean(); R=np.linalg.norm(E); g=np.zeros_like(s); g[r:]=2*s[r:]
    if R>1e-12: g[:r]=2*s[:r]*E/R
    return float(R+np.sum(s[r:]**2)),(U*g)@Vh

def rank_aware_penalty(S,r): return rank_aware_penalty_gradient(S,r)[0]
