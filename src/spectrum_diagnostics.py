"""Reconstructed spectrum diagnostics."""
import numpy as np

def core_spectrum_stats(S):
    s=np.linalg.svd(S,compute_uv=False); l=len(s); a=s*s; mean=a.mean(); R=np.linalg.norm(a-mean); rank=int(np.sum(s>l*np.finfo(s.dtype).eps*s[0])); return dict(kappa=float(s[0]/s[-1]) if rank==l else float('inf'),sigma_r=float(s[-1]),sigma_1=float(s[0]),R_spectral=float(R),relative_spread=float(R/mean) if mean>0 else None,numerical_rank=rank,core_dim=l,numerical_rank_deficient=rank<l)
