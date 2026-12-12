"""Algorithm validation using recovered DLRAVI; archived outputs are not overwritten."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
_sys.path.insert(0, str(_REPO_ROOT)) if str(_REPO_ROOT) not in _sys.path else None

import argparse,json,copy,time
from pathlib import Path
import numpy as np
from scipy.linalg import qr
from threadpoolctl import threadpool_limits
from experiments.low_rank_value_iteration import DLRAVI
from src.minimax_training import GameConfig,GameEnv,FiniteBellmanTarget,action_grid,lhs
from src.parameter_bounds import project_parameters_
from src.stopping_diagnostics import residual_metrics,certified_value_bound,query_policy,StopMonitor,train
from scripts.finite_game_study import game,op,ref_solve,Targets,evaluate,G

def gd(alg,U,V,S,X,Y):
    S=S.copy();w=alg.value.w_out.copy();b=alg.value.b.copy();Z=X@V
    for _ in range(alg.s_star):
        H=np.tanh(Z@S.T@U.T+b);e=H@w-Y;D=e[:,None]*w*(1-H*H)
        gs=U.T@D.T@Z/len(X)+alg.beta*alg.grad_spectral(S)
        gw=H.T@e/len(X);gb=D.mean(0)
        S-=alg.lr*gs;w-=alg.lr*gw;b-=alg.lr*gb;project_parameters_(S,w,b,alg.value.bounds)
    return S,w,b

def pred(U,V,pars,X):
    S,w,b=pars;return np.tanh(X@V@S.T@U.T+b)@w

def rotation_tests():
    rows=[]
    for seed in range(3):
        env=GameEnv(GameConfig(100,42));np.random.seed(seed+2200);alg=DLRAVI(env,100,100,4,lr=.01,s_star=10)
        rng=np.random.default_rng(seed+22000);X=lhs(rng,12,100);Xq=lhs(rng,24,100)
        Y=FiniteBellmanTarget(env,.95,action_grid(3),action_grid(5),4,seed+22100).compute_targets(X,alg.value)
        U,V,S=alg.basis_augmentation(X,Y);A=qr(rng.normal(size=(8,8)))[0];B=qr(rng.normal(size=(8,8)))[0];Ur=U@A;Vr=V@B;Sr=A.T@S@B
        start=float(np.max(abs(pred(U,V,(S,alg.value.w_out,alg.value.b),Xq)-pred(Ur,Vr,(Sr,alg.value.w_out,alg.value.b),Xq))))
        lift=float(np.max(abs(U@S@V.T-alg.value.U@alg.value.S@alg.value.V.T)));assert start<1e-12 and lift<1e-12
        for beta in [0.,.01]:
            alg.beta=beta;regerr=abs(alg.spectral_regularizer(S)-alg.spectral_regularizer(Sr));assert regerr<1e-12
            for name,solver in [('Adam',alg.inner_loop),('GD',lambda u,v,s,x,y:gd(alg,u,v,s,x,y))]:
                a=solver(U,V,S,X,Y);b=solver(Ur,Vr,Sr,X,Y);delta=pred(U,V,a,Xq)-pred(Ur,Vr,b,Xq)
                rmse=float(np.sqrt(np.mean(delta*delta)));weight=float(np.linalg.norm(U@a[0]@V.T-Ur@b[0]@Vr.T))
                rows.append(dict(seed=seed,beta=beta,optimizer=name,initial_max=start,lift_weight_max=lift,initial_penalty_delta=regerr,fit_original=residual_metrics(pred(U,V,a,X),Y)['rmse'],fit_rotated=residual_metrics(pred(Ur,Vr,b,X),Y)['rmse'],output_rmse=rmse,weight_fro=weight))
                if name=='GD':assert rmse<1e-10 and weight<1e-10
    assert all(r['output_rmse']>1e-6 for r in rows if r['optimizer']=='Adam')
    return rows

def counterexamples():
    signed=residual_metrics([-10,-9],[0,0]);assert signed['signed_maximum']<.1 and signed['maximum']==10
    oldfit=residual_metrics([1],[1]);selfres=residual_metrics([1],[1+.95]);assert oldfit['maximum']==0 and selfres['maximum']>.9
    M=np.eye(2);X=np.diag([1.,0.]);Y=np.diag([0.,1.]);assert np.linalg.norm(M-X)==np.linalg.norm(M-Y)==1 and not np.array_equal(X,Y)
    class Dummy:
        def __init__(self):self.value=self;self.k=0
        def forward_batch(self,X):return np.zeros(len(X))
        def iteration(self,X):self.k+=1;self.diag={'Y':np.zeros(len(X))}
    d=Dummy();r=train(d,lambda k:np.zeros((1,1)),4,StopMonitor('empirical',.25,1),lambda v:dict(rmse=.20),lambda v:dict(rmse=.30 if v.k==1 else .21))
    assert r['updates']==2 and r['reason']=='sampled_confirmed' and r['checks'][0]['confirmation']['rmse']>.25
    try:certified_value_bound(.1,-1,0,.95);raise AssertionError('accepted negative error')
    except ValueError:pass
    return dict(signed=signed,frozen_fit=oldfit,fresh_self=selfres,distinct_svd_errors=[1,1],failed_confirmation_then_success=r)

def continuous_tests(n):
    rows=[]
    for seed in [22010,22011,22012]:
        env=GameEnv(GameConfig(n,42));np.random.seed(seed);alg=DLRAVI(env,n,n,4,lr=.01,beta=.01,s_star=10)
        aa,dd=action_grid(3),action_grid(5);alg.bellman=FiniteBellmanTarget(env,.95,aa,dd,4,seed+100)
        control=copy.deepcopy(alg);monitored=copy.deepcopy(alg);early=copy.deepcopy(alg)
        def run(a,mode):
            tr=np.random.default_rng(seed+200);mr=np.random.default_rng(seed+300);cr=np.random.default_rng(seed+400);counts={'monitor':0,'confirm':0}
            def check(v,rng,kind):
                X=lhs(rng,12,n);z=rng.normal(0,.01,(12,8,n));rs=query_policy(env,v,X,aa,dd,z,.95);counts[kind]+=rs['counts']['lp_calls'];return dict(**residual_metrics(v.forward_batch(X),rs['values']),max_lp_gap=float(np.max(rs['upper']-rs['lower'])))
            t=time.perf_counter();rec=train(a,lambda k:lhs(tr,12,n),40,StopMonitor('empirical' if mode=='early' else 'fixed',.25,5),None if mode=='control' else lambda v:check(v,mr,'monitor'),lambda v:check(v,cr,'confirm') if mode=='early' else None);rec.update(seconds=time.perf_counter()-t,query_lp_counts=counts,training_target_calls=a.bellman.calls,mode_label=mode)
            assert a.bellman.calls==rec['updates'];return rec
        c=run(control,'control');m=run(monitored,'monitored');e=run(early,'early')
        names=['U','S','V','w_out','b'];delta=max(float(np.max(abs(getattr(control.value,p)-getattr(monitored.value,p)))) for p in names);assert delta==0 and c['fit']==m['fit']
        assert c['fit'][:e['updates']]==e['fit'];assert c['updates']==m['updates']==40
        rng=np.random.default_rng(seed+500);X=lhs(rng,24,n);z=rng.normal(0,.01,(24,16,n));hold=[]
        for a in [control,early]:
            q=query_policy(env,a.value,X,aa,dd,z,.95);assert np.allclose(q['attacker'].sum(1),1) and np.allclose(q['defender'].sum(1),1)
            assert np.min(q['upper']-q['lower'])>=-1e-10 and np.max(q['upper']-q['lower'])<1e-7
            hold.append(dict(**residual_metrics(a.value.forward_batch(X),q['values']),max_lp_gap=float(np.max(q['upper']-q['lower']))))
        row=dict(n=n,seed=seed,parameter_parity_max=delta,control=c,monitored=m,early=e,holdout_fixed=hold[0],holdout_early=hold[1]);rows.append(row)
        print('continuous',n,seed,'stop',e['updates'],e['reason'],'holdout',hold[1]['rmse'],flush=True)
    return rows

def finite_tests():
    P,R,X=game();ref,rad,_=ref_solve(P,R);rows=[]
    for seed in [22020,22021,22022]:
        np.random.seed(seed);alg=DLRAVI(None,32,32,4,lr=.01,beta=.01,s_star=10);alg.bellman=Targets(P,R,X)
        def check(net):
            v=net.forward_batch(X);y,p,q,Q=op(v,P,R);lo=np.min(np.einsum('sad,sd->sa',Q,q),axis=1);hi=np.max(np.einsum('sa,sad->sd',p,Q),axis=1);mid=(lo+hi)/2;assert np.max(abs(y-mid))<1e-10
            met=residual_metrics(v,mid);nu=float(np.maximum(hi-lo,0).max()/2);bound=certified_value_bound(met['maximum'],nu,0,G);err=float(np.max(abs(v-ref)));assert err<=bound+rad+1e-10
            return dict(**met,half_gap=nu,value_error_bound=bound,reference_error=err)
        rec=train(alg,lambda k:X,140,StopMonitor('certified',1.,5),check);final=check(alg.value);quality=evaluate(alg.value.forward_batch(X),P,R,ref);rows.append(dict(seed=seed,stop=rec,final=final,full_gap=quality['gap_max']))
        print('finite',seed,rec['updates'],rec['reason'],final['value_error_bound'],flush=True)
    return rows

def sd_audit():
    a=json.load(open(_REPO_ROOT/'results/t15/task15_validation.json'))['runs'];b=json.load(open(_REPO_ROOT/'results/t18/task18_summary.json'));rows=[]
    for n in [100,1000]:
        for mode in ['dlr_minimax','dlr_uniform','dense_minimax']:
            z=np.array([r['history'][-1]['minimax_rmse'] for r in a if r['n']==n and r['mode']==mode]);rows.append(dict(task='T15',n=n,mode=mode,mean=float(z.mean()),population=float(z.std()),sample=float(z.std(ddof=1)),reported_convention='population'))
    for r in b['summary']:
        z=np.array([x['final']['minimax_rmse'] for s in b['blocks'] for x in s['runs'] if s['n']==r['n'] and x['mode']==r['mode']]);assert len(z)==3 and abs(z.std(ddof=1)-r['fresh_rmse_sd'])<1e-10
        rows.append(dict(task='T18',n=r['n'],mode=r['mode'],mean=float(z.mean()),population=float(z.std()),sample=float(z.std(ddof=1)),reported_convention='sample'))
    return rows

def main(out,part):
    out.mkdir(parents=True,exist_ok=True);p=out/f'{part}.json'
    if p.exists():raise FileExistsError(p)
    d=dict(scope='new algorithm-validation tests using the recovered core; not bitwise historical recovery')
    if part=='controls':d.update(counterexamples=counterexamples(),rotation=rotation_tests(),sd_audit=sd_audit())
    elif part=='finite':d['finite']=finite_tests()
    else:d['continuous']=continuous_tests(int(part))
    d['passed']=True;p.write_text(json.dumps(d,indent=2,allow_nan=False));print('PASSED',part,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--part',choices=['controls','finite','100','1000'],required=True);a=ap.parse_args()
    with threadpool_limits(limits=1):main(a.out,a.part)
