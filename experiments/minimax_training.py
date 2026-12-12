"""Refreshed minimax labels at every outer iteration.
Run from the repository root:
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python experiments/minimax_training.py --out results/minimax_training
The historical low_rank_value_iteration.run_one remains a legacy uniform-action API.
"""
import argparse,json,platform,sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from threadpoolctl import threadpool_limits,threadpool_info
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiments.low_rank_value_iteration import DLRAVI,FCNNAVI
from src.minimax_training import GameConfig,GameEnv,action_grid,grid_radius,lhs,FiniteBellmanTarget,query
from src.minimax_diagnostics import payoff_matrix
from src.end_to_end_diagnostics import evaluate_games
from src.policy_security import solve_policies
from src.parameter_bounds import project_network_
from src.spectrum_diagnostics import core_spectrum_stats

def exact_control():
    Q=np.array([[3.,-1.],[-2.,0.]])
    p,d,l,u=solve_policies(Q); v=0.; w=0.; gamma=.95
    for k in range(800):
        _,_,lo,hi=solve_policies(Q+gamma*v) if k<120 else (p,d,l+gamma*v,u+gamma*v)
        v=(lo+hi)/2; w=float(Q.mean()+gamma*w)
    assert abs(v+20/3)<1e-10 and abs(w)<1e-12 and np.allclose(p,[1/3,2/3]) and np.allclose(d,[1/6,5/6])
    return dict(matrix=Q.tolist(),minimax_stage_value=(l+u)/2,uniform_stage_value=float(Q.mean()),minimax_fixed_point=v,uniform_fixed_point=w,uniform_minimax_residual=abs((l+u)/2+gamma*w-w),attacker=p.tolist(),defender=d.tolist())

def reference_checks():
    rows=[]
    for sign in (-1,1):
        for n in (100,1000):
            env=GameEnv(GameConfig(n,42,sign)); np.random.seed(15); alg=DLRAVI(env,n,n,4)
            rng=np.random.default_rng(99); x=lhs(rng,2,n); a=action_grid(3); d=action_grid(5); z=rng.normal(0,.01,(2,4,n)); res=evaluate_games(env,alg.value,x,a,d,z,record_saturation=True)
            ref=np.stack([payoff_matrix(env,alg.value,x[i],a,d,z[i]) for i in range(len(x))]); err=float(np.max(abs(ref-res['matrices'])))
            assert err<1e-10
            at=env.reward_batch(x,np.ones((2,3)),np.zeros((2,5)))-env.reward_batch(x,np.zeros((2,3)),np.zeros((2,5)))
            assert np.allclose(at,sign*.3)
            rows.append(dict(n=n,sign=sign,entries=int(ref.size),max_error=err,attack_reward_change=at.tolist(),boundary_fraction=res['counts']['boundary_coordinates']/(res['counts']['next_states']*n),mean_minimax=float(res['values'].mean()),mean_uniform=float(ref.mean()),attack_effort=float(np.mean(res['attacker']@np.sum(a*a,axis=1)))))
    return rows

def run(n,seed,steps,batch,draws,rank,inner,lr,beta,mode,outdir):
    env=GameEnv(GameConfig(n,42)); np.random.seed(seed+1000)
    low=DLRAVI(env,n,n,rank,gamma=.95,lr=lr,beta=beta,s_star=inner)
    if mode=='dense_minimax':
        alg=FCNNAVI(env,n,n,gamma=.95,lr=lr); alg.value.W=low.value.U@low.value.S@low.value.V.T; alg.value.w_out=low.value.w_out.copy(); alg.value.b=low.value.b.copy(); project_network_(alg.value)
    else: alg=low
    aa,dd=action_grid(3),action_grid(5)
    alg.bellman=FiniteBellmanTarget(env,.95,aa,dd,draws,seed+2000,'finite_uniform' if mode=='dlr_uniform' else 'minimax')
    rng=np.random.default_rng(seed+3000); ev=np.random.default_rng(seed+4000)
    Xq=lhs(ev,8,n); nq=ev.normal(0,.01,(8,16,n))
    Xr=lhs(ev,4,n); nr=ev.normal(0,.01,(4,8,n)); nr32=ev.normal(0,.01,(4,32,n))
    initial=alg.value.forward_batch(Xq).tolist(); history=[]; train=[]; total=target=0.; lp_calls=0; rows=0
    q0=query(env,alg.value,Xq,aa,dd,nq); q0['iteration']=0; history.append(q0)
    for k in range(1,steps+1):
        t=perf_counter(); X=lhs(rng,batch,n); alg.iteration(X); elapsed=perf_counter()-t; total+=elapsed; target+=alg.bellman.seconds
        z=alg.bellman.last; c=z['counts']; lp_calls+=c['lp_calls']; rows+=c['next_states']; err=alg.value.forward_batch(X)-z['values']
        log=dict(iteration=k,seconds=elapsed,target_seconds=alg.bellman.seconds,fit_rmse=float(np.sqrt(np.mean(err**2))),fit_max=float(np.max(abs(err))),lp_gap=float(np.max(abs(z['upper']-z['lower']))) if mode!='dlr_uniform' else None,mean_label=float(z['values'].mean()),boundary_fraction=c['boundary_coordinates']/(c['next_states']*n))
        if mode!='dense_minimax': log.update(augmented_fit=alg.diag['fitting'],retraction=alg.diag['cp02'],spectrum=core_spectrum_stats(alg.value.S))
        train.append(log)
        assert np.isfinite(err).all() and np.isfinite(z['values']).all()
        if k%10==0 or k==steps:
            q=query(env,alg.value,Xq,aa,dd,nq); q['iteration']=k; history.append(q)
    assert alg.bellman.calls==steps and lp_calls==(0 if mode=='dlr_uniform' else 2*batch*steps)
    final_coarse=query(env,alg.value,Xr,aa,dd,nr); final_refined=query(env,alg.value,Xr,action_grid(3,True),action_grid(5,True),nr); final_noise=query(env,alg.value,Xr,aa,dd,nr32)
    final_coarse['grid_value_delta_max']=float(np.max(abs(np.array(final_refined['minimax_labels'])-final_coarse['minimax_labels'])))
    final_coarse['noise_value_delta_max']=float(np.max(abs(np.array(final_noise['minimax_labels'])-final_coarse['minimax_labels'])))
    Xrep=np.repeat(Xr,128,axis=0); au=ev.random((len(Xrep),3)); du=ev.random((len(Xrep),5)); wu=ev.normal(0,.01,Xrep.shape)
    cont=(env.reward_batch(Xrep,au,du)+.95*alg.value.forward_batch(env.step_batch(Xrep,au,du,wu))).reshape(len(Xr),128).mean(axis=1)
    cont_res=float(np.max(abs(alg.value.forward_batch(Xr)-cont)))
    arr={key:getattr(alg.value,key) for key in ('U','S','V','W','w_out','b') if hasattr(alg.value,key)}
    np.savez_compressed(outdir/f'n{n}_seed{seed}_{mode}.npz',**arr,n=n,seed=seed,mode=mode,attack_cost_sign=1,iterations=steps)
    r=dict(n=n,seed=seed,mode=mode,initial_values=initial,history=history,train=train,train_seconds=total,target_seconds=target,lp_calls=lp_calls,next_state_rows=rows,target_calls=alg.bellman.calls,final_coarse=final_coarse,final_refined=final_refined,final_independent_noise=final_noise,continuous_uniform_128_max=cont_res)
    print(f'n={n} seed={seed} {mode}: {history[0]["minimax_rmse"]:.5g} -> {history[-1]["minimax_rmse"]:.5g}; max={history[-1]["minimax_max"]:.5g}; time={total:.3f}s LP={lp_calls}',flush=True)
    return r

def clean(v):
    if isinstance(v,dict):return {k:clean(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [clean(x) for x in v]
    if isinstance(v,np.generic):return clean(v.item())
    if isinstance(v,float) and not np.isfinite(v):return None
    return v

def plot(rows,out):
    ns=sorted(set(r['n'] for r in rows)); fig,axs=plt.subplots(len(ns),1,figsize=(3.65,2.0*len(ns)+.35),squeeze=False,sharex=True)
    for ax,n in zip(axs[:,0],ns):
        for mode,label,style in [('dlr_minimax','DLR minimax','-'),('dlr_uniform','DLR finite-uniform','--'),('dense_minimax','Dense minimax (1 GD)',':')]:
            rr=[r for r in rows if r['n']==n and r['mode']==mode];
            if not rr:continue
            x=[h['iteration'] for h in rr[0]['history']]; y=np.array([[h['minimax_rmse'] for h in r['history']] for r in rr]); ax.plot(x,y.mean(0),style,label=label,lw=1.5); ax.fill_between(x,np.maximum(y.mean(0)-y.std(0),1e-8),y.mean(0)+y.std(0),alpha=.13)
        ax.set_title(f'n = {n}',fontsize=9); ax.grid(alpha=.22,which='both'); ax.set_yscale('log'); ax.set_ylabel('Sampled RMSE',fontsize=8); ax.tick_params(labelsize=8)
    axs[-1,0].set_xlabel('Outer updates',fontsize=8); axs[0,0].legend(fontsize=7,loc='upper right'); fig.tight_layout(pad=.75); fig.savefig(out,dpi=250); plt.close(fig)

def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[1]/'results'/'t15');p.add_argument('--n',nargs='+',type=int,default=[100,1000]);p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2]);p.add_argument('--steps',type=int,default=60);p.add_argument('--batch',type=int,default=12);p.add_argument('--draws',type=int,default=4);p.add_argument('--rank',type=int,default=4);p.add_argument('--inner',type=int,default=10);p.add_argument('--lr',type=float,default=.01);p.add_argument('--beta',type=float,default=.01);p.add_argument('--modes',nargs='+',choices=['dlr_minimax','dlr_uniform','dense_minimax'],default=['dlr_minimax','dlr_uniform','dense_minimax']); args=p.parse_args(argv)
    args.out.mkdir(parents=True,exist_ok=True); rows=[]
    with threadpool_limits(limits=1):
        data=dict(config={**vars(args),'out':str(args.out),'env_seed':42,'gamma':.95,'reward_sign':1,'check_states':8,'check_noise':16,'refined_states':4,'refined_noise':8,'evaluation_note':'fixed independent check bank; sampled finite-game errors; no tuning or stop on evaluation','platform':platform.platform(),'threadpools':threadpool_info()},exact=exact_control(),reference_checks=reference_checks(),grids={f'{name}_{g}':grid_radius(action_grid(d,g=='refined')) for name,d in [('attacker',3),('defender',5)] for g in ['train','refined']},runs=rows)
        for n in args.n:
            for seed in args.seeds:
                for mode in args.modes:
                    rows.append(run(n,seed,args.steps,args.batch,args.draws,args.rank,args.inner,args.lr,args.beta,mode,args.out)); (args.out/'task15_validation.json').write_text(json.dumps(clean(data),indent=2,allow_nan=False))
        for n in args.n:
            for seed in args.seeds:
                rr=[r for r in rows if r['n']==n and r['seed']==seed]
                for r in rr[1:]:assert np.allclose(r['initial_values'],rr[0]['initial_values'],atol=1e-12)
        plot(rows,args.out/'exp2_t15_minimax.png')
        data['passed']=True; (args.out/'task15_validation.json').write_text(json.dumps(clean(data),indent=2,allow_nan=False))
    print('ALL MINIMAX CHECKS PASSED',flush=True)
if __name__=='__main__':main()
