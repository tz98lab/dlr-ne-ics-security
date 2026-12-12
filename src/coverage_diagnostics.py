"""Reconstructed fitting and deterministic box-fill diagnostics."""
import numpy as np
from itertools import product

def fitting_metrics(pred,Y,penalty,beta,ref,ref_penalty):
    mse=np.mean((pred-Y)**2); rmse=np.sqrt(mse); ref_mse=np.mean((ref-Y)**2); J=.5*mse+beta*penalty; Jref=.5*ref_mse+beta*ref_penalty; excess=max(0,J-Jref)
    return dict(mse=float(mse),rmse=float(rmse),max_abs=float(np.max(abs(pred-Y))),penalty=float(penalty),objective=float(J),reference_mse=float(ref_mse),reference_penalty=float(ref_penalty),reference_objective=float(Jref),reference_excess=float(excess),comparison_mse_bound=float(ref_mse+2*beta*(ref_penalty-penalty)+2*excess))
