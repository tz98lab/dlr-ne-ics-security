"""T22 opt-in stopping wrapper; archived DLRAVI update is unchanged.
Numerical sampled residuals are not uniform error certificates.
"""
from dataclasses import dataclass
import numpy as np
from .end_to_end_diagnostics import evaluate_games

def residual_metrics(pred, labels):
    p,y=np.asarray(pred,float),np.asarray(labels,float)
    if p.ndim!=1 or p.shape!=y.shape or not p.size or not (np.isfinite(p).all() and np.isfinite(y).all()):
        raise ValueError('expected finite, nonempty matching vectors')
    e=p-y
    return dict(rmse=float(np.sqrt(np.mean(e*e))),maximum=float(np.max(np.abs(e))),signed_maximum=float(np.max(e)))

def certified_value_bound(maximum,label_error,modulus,gamma):
    """Conditional upper bound; caller must establish the label and residual
    modulus bounds on the SAME checking set for the frozen current network.
    Floating point evaluation, not interval arithmetic.
    """
    v=np.asarray([maximum,label_error,modulus],float)
    if not np.isfinite(v).all() or np.any(v<0) or not 0<gamma<1:raise ValueError('invalid certificate inputs')
    return float(v.sum()/(1-gamma))

def query_policy(env,value,states,attacker_actions,defender_actions,noise,gamma):
    """Both finite-game mixed policies and lower/upper envelopes. A stationary
    query rule reuses a fixed independent planning noise bank, not execution noise.
    """
    return evaluate_games(env,value,states,attacker_actions,defender_actions,noise,gamma=gamma,mode='minimax',fast=False)

@dataclass(frozen=True)
class StopMonitor:
    mode: str='fixed'
    tolerance: float=0.25
    check_every: int=5
    def __post_init__(self):
        if self.mode not in ('fixed','empirical','certified') or not np.isfinite(self.tolerance) or self.tolerance<0 or self.check_every<1:raise ValueError('invalid stopping configuration')

def train(alg,batch_fn,max_updates,monitor=StopMonitor(),check_fn=None,confirm_fn=None):
    """check_fn/confirm_fn compute fresh CURRENT-network self-targets; separate
    independent RNG streams required. Empirical uses RMSE, confirming each
    candidate and continuing after failure. Certified uses an externally justified
    full-domain value error bound. Fixed budget never stops on checks.
    """
    if max_updates<1:raise ValueError('max_updates must be >=1')
    if monitor.mode!='fixed' and check_fn is None:raise ValueError('missing current-network check')
    if monitor.mode=='empirical' and confirm_fn is None:raise ValueError('missing independent confirmation')
    checks=[];fits=[];reason='budget'
    for k in range(1,max_updates+1):
        X=batch_fn(k);alg.iteration(X)
        fits.append(dict(update=k,**residual_metrics(alg.value.forward_batch(X),alg.diag['Y'])))
        if check_fn is None or (k%monitor.check_every and k!=max_updates):continue
        c=dict(check_fn(alg.value));c.update(update=k,confirmation=None);checks.append(c)
        if monitor.mode=='certified':
            bound=c.get('value_error_bound')
            if bound is None or not np.isfinite(bound) or bound<0:raise ValueError('missing valid uniform value bound')
            if bound<=monitor.tolerance:reason='certified_bound';break
        if monitor.mode=='empirical':
            if not np.isfinite(c['rmse']) or c['rmse']<0:raise ValueError('invalid monitoring residual')
            if c['rmse']<=monitor.tolerance:
                c['confirmation']=dict(confirm_fn(alg.value));rmse=c['confirmation']['rmse']
                if not np.isfinite(rmse) or rmse<0:raise ValueError('invalid confirmation residual')
                if rmse<=monitor.tolerance:reason='sampled_confirmed';break
    return dict(updates=k,reason=reason,checks=checks,fit=fits,mode=monitor.mode,tolerance=monitor.tolerance)
