"""Reconstructed network and spectrum diagnostics used by archived DLRAVI."""
import numpy as np
from .spectrum_diagnostics import core_spectrum_stats

def network_lipschitz(S,w): return float(np.linalg.norm(S,2)*np.linalg.norm(w))
def spectral_tradeoff(S):
    s=np.linalg.svd(S,compute_uv=False); r=len(s)//2; total=np.sum(s*s); a=core_spectrum_stats(S); b=core_spectrum_stats(np.diag(s[:r])); return dict(tail_fraction=float(np.sum(s[r:]**2)/total) if total else 0.,relative_spread=a['relative_spread'],tail_fro=float(np.linalg.norm(s[r:])),tail_op=float(s[r]),kappa_aug=a['kappa'],kappa_post=b['kappa'])
