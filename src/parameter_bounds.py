"""Reconstructed from V20 manuscript and T05 README; not recovered original source."""
import numpy as np

def default_bounds(m): return (2*np.sqrt(m),10*np.sqrt(m),2*np.sqrt(m))
def project_parameters_(S,w,b,bounds):
    flags=[]
    for a,cap in zip((S,w,b),bounds):
        if not np.isfinite(a).all(): raise FloatingPointError('nonfinite parameter proposal')
        norm=np.linalg.norm(a); hit=norm>cap
        if hit: a*=cap/norm
        flags.append(bool(hit))
    return flags

def project_network_(net): return project_parameters_(net.S if hasattr(net,'S') else net.W,net.w_out,net.b,net.bounds)
