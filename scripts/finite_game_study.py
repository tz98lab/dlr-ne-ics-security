"""Exact finite-game reference study with shared initial value functions.
Uses a documented nuisance-feature/rotation construction and DLRAVI.iteration
through reconstructed dependencies and an exact target adapter. This is a fresh
controlled study, not a replay of the archived reference experiment.
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
_sys.path.insert(0, str(_REPO_ROOT)) if str(_REPO_ROOT) not in _sys.path else None

import argparse,json,csv
from pathlib import Path
import numpy as np
from scipy.linalg import qr
from experiments.low_rank_value_iteration import DLRAVI,FCNNAVI
from src.parameter_bounds import project_network_,project_parameters_
from src.policy_security import solve_policies
from threadpoolctl import threadpool_limits
G=.95

def game():
    ij=np.array([(i,j) for i in range(4) for j in range(4)]);x,y=(2*ij/3-1).T;P=np.full((16,2,2,16),.15/16);R=np.zeros((16,2,2))
    for s,(i,j) in enumerate(ij):
        for a in range(2):
            for d in range(2):
                t=4*np.clip(i+2*a-1,0,3)+np.clip(j+2*d-1,0,3);P[s,a,d,t]+=.6;P[s,a,d,s]+=.25
                R[s,a,d]=-.3-.33*x[s]**2-.24*y[s]**2-.15*x[s]*y[s]+.15*x[s]-.12*y[s]+.58*(2*(a==d)-1)+.11*(2*a-1)*y[s]-.10*(2*d-1)*x[s]
    rng=np.random.default_rng(202001);latent=np.column_stack([x,y,x*x,y*y,x*y,rng.normal(0,.18,(16,27))]);rot=qr(rng.normal(size=(32,32)))[0];X=latent@rot
    return P,R,X

def stage(Q):
    # 2x2 saddle solver with feasible envelopes; LP crosscheck below.
    a,b,c,d=Q.ravel(); den=a-b-c+d
    rowmax=Q.max(1);colmin=Q.min(0);i=rowmax.argmin();j=colmin.argmax()
    if rowmax[i]-colmin[j]<=1e-13: p=np.eye(2)[i];q=np.eye(2)[j]
    elif abs(den)>1e-14:
        u=(d-c)/den;v=(d-b)/den;p=np.array([u,1-u]);q=np.array([v,1-v]);assert min(p.min(),q.min())>=-1e-10;p=np.clip(p,0,1);p/=p.sum();q=np.clip(q,0,1);q/=q.sum()
    else:return solve_policies(Q)
    lo=float((Q@q).min());hi=float((p@Q).max());assert hi-lo<1e-10
    return p,q,lo,hi

def op(v,P,R):
    Q=R+G*(P@v);out=[stage(q) for q in Q];return np.array([(l+u)/2 for p,q,l,u in out]),np.array([p for p,q,l,u in out]),np.array([q for p,q,l,u in out]),Q

def ref_solve(P,R):
    v=np.zeros(16)
    for k in range(2000):
        vn,*_=op(v,P,R)
        if np.max(abs(vn-v))<1e-13: v=vn;break
        v=vn
    res=float(np.max(abs(op(v,P,R)[0]-v)));return v,res/(1-G),k+1

def br(P,R,opponent,attacker):
    if attacker: rr=np.einsum('sad,sd->sa',R,opponent);pp=np.einsum('sadt,sd->sat',P,opponent);sel=np.argmin
    else: rr=np.einsum('sad,sa->sd',R,opponent);pp=np.einsum('sadt,sa->sdt',P,opponent);sel=np.argmax
    states=np.arange(16);policy=np.zeros(16,int)
    for _ in range(100):
        v=np.linalg.solve(np.eye(16)-G*pp[states,policy],rr[states,policy]);qs=rr+G*(pp@v);new=sel(qs,axis=1)
        if np.array_equal(policy,new) or np.max(abs(qs[states,new]-v))<1e-12: break
        policy=new
    residual=float(np.max(abs(qs[states,new]-v)));assert residual<1e-10
    return v,residual/(1-G)

def evaluate(v,P,R,ref):
    y,p,q,Q=op(v,P,R);low,le=br(P,R,q,True);high,he=br(P,R,p,False);rho=float(np.max(abs(v-y)));err=float(np.max(abs(v-ref)));gap=float(np.max(high-low));assert np.all(low<=ref+1e-9) and np.all(high>=ref-1e-9);assert rho/(1+G)<=err+1e-9 and err<=rho/(1-G)+1e-9
    return dict(residual_max=rho,value_max=err,gap_max=gap,defender_loss_max=float(np.max(ref-low)),attacker_loss_max=float(np.max(high-ref)),br_error_radius=max(le,he),mean_nominal=float(np.mean(np.linalg.solve(np.eye(16)-G*np.einsum('sadt,sa,sd->st',P,p,q),np.einsum('sad,sa,sd->s',R,p,q)))),pred=v.tolist(),attacker=p.tolist(),defender=q.tolist(),Jminus=low.tolist(),Jplus=high.tolist())

class Targets:
    def __init__(self,P,R,X):self.P=P;self.R=R;self.X=X
    def compute_targets(self,X,value_fn,k_avg=1):return op(value_fn.forward_batch(self.X),self.P,self.R)[0]

# common rank-2 initial function embedded into each rank, all branches share the same U,V,w,b
# new benchmark (not original T20 training protocol). Dense comparator uses projected Adam with reset per outer iteration.
def dense_adam(net,X,Y,steps=10,lr=.01):
    pars=[net.W,net.w_out,net.b];ms=[np.zeros_like(p) for p in pars];vs=[np.zeros_like(p) for p in pars]
    for t in range(1,steps+1):
        H=np.tanh(X@net.W.T+net.b);e=H@net.w_out-Y;dh=e[:,None]*net.w_out*(1-H*H);gs=[dh.T@X/len(X),H.T@e/len(X),dh.mean(0)]
        for i,(p,g) in enumerate(zip(pars,gs)):
            ms[i]=.9*ms[i]+.1*g;vs[i]=.999*vs[i]+.001*g*g;p-=lr*(ms[i]/(1-.9**t))/(np.sqrt(vs[i]/(1-.999**t))+1e-8)
        project_network_(net)

def run(out):
    out.mkdir(parents=True,exist_ok=False);P,R,X=game();assert np.allclose(P.sum(-1),1)
    ref,rad,it=ref_solve(P,R);old=json.load(open(_REPO_ROOT/'results/t20/task20_summary.json'))['reference'];dref=float(np.max(abs(ref-np.array(old['value']))));assert dref<1e-9
    rng=np.random.default_rng(21002);lpmax=0.
    for Q in rng.normal(size=(64,2,2)):
        a=stage(Q);b=solve_policies(Q);lpmax=max(lpmax,abs((a[2]+a[3]-b[2]-b[3])/2))
    assert lpmax<1e-8
    np.savez_compressed(out/'reconstructed_finite_game.npz',P=P,R=R,X=X,Vref=ref)
    rows=[]; hist=[];n=m=32;ranks=(2,4,8,16);steps=140
    for seed in (21000,21001,21002):
        rng=np.random.default_rng(seed);U=qr(rng.normal(size=(m,16)),mode='economic')[0];V=qr(rng.normal(size=(n,16)),mode='economic')[0];w=rng.normal(size=m)/np.sqrt(m);b=np.zeros(m);W=U[:,:2]@(.1*np.eye(2))@V[:,:2].T;init=np.tanh(X@W.T+b)@w
        for rank in (*ranks,0):
            if rank:
                alg=DLRAVI(None,n,m,rank,lr=.01,beta=.01,s_star=10);net=alg.value;net.U=U[:,:rank].copy();net.V=V[:,:rank].copy();net.S=np.zeros((rank,rank));net.S[:2,:2]=.1*np.eye(2);alg.bellman=Targets(P,R,X)
            else:alg=FCNNAVI(None,n,m,lr=.01);net=alg.value;net.W=W.copy()
            net.w_out=w.copy();net.b=b.copy();assert np.max(abs(net.forward_batch(X)-init))<1e-12
            for k in range(steps+1):
                if k%20==0 or k==steps: hist.append(dict(seed=seed,rank=rank,update=k,**evaluate(net.forward_batch(X),P,R,ref)))
                if k==steps:break
                if rank:alg.iteration(X)
                else:dense_adam(net,X,op(net.forward_batch(X),P,R)[0])
            params={k:getattr(net,k) for k in ('U','S','V','W','w_out','b') if hasattr(net,k)};count=sum(v.size for v in params.values());np.savez_compressed(out/f'finite_seed{seed}_rank{rank}.npz',**params)
            row=dict(seed=seed,rank=rank,method='DLR' if rank else 'Dense Adam',stored_scalars=count,reduction=1-count/(m*n+2*m),**evaluate(net.forward_batch(X),P,R,ref));rows.append(row);print(seed,rank,count,row['residual_max'],row['gap_max'],flush=True)
    # analytic constant and stage proxy using exact game; no training
    for name,val in [('constant',np.full(16,op(np.zeros(16),P,R)[0].mean()/(1-G))),('stage_proxy',op(np.zeros(16),P,R)[0]/(1-G))]: rows.append(dict(seed=-1,rank=-1,method=name,stored_scalars=1 if name=='constant' else None,reduction=None,**evaluate(val,P,R,ref)))
    # full policy and all per-state evaluations, do not overwrite historic T20 evidence
    report=dict(scope='NEW experiment; documented transition/reward reproduced, feature rotation new; not V20 checkpoint reconstruction',reference_radius=rad,reference_iterations=it,archived_reference_max_difference=dref,random_matrix_lp_crosscheck=lpmax,steps=steps,rows=rows,history=hist)
    (out/'finite_results.json').write_text(json.dumps(report,indent=2,allow_nan=False));keys=['method','rank','seed','stored_scalars','reduction','residual_max','value_max','gap_max','defender_loss_max','attacker_loss_max','br_error_radius','mean_nominal'];
    with (out/'finite_runs.csv').open('w') as f: wr=csv.DictWriter(f,keys,extrasaction='ignore');wr.writeheader();wr.writerows(rows)
    print('reference max diff',dref,'radius',rad,'LP check',lpmax)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    with threadpool_limits(limits=1):run(a.out)
