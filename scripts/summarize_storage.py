"""Independent storage counts and summaries for the finite/continuous studies.
Writes derived artifacts; this is not a historical replay.
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
_sys.path.insert(0, str(_REPO_ROOT)) if str(_REPO_ROOT) not in _sys.path else None

import csv,json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict
ROOT=_REPO_ROOT
OUT=ROOT/'results'/'t21_accounting'; OUT.mkdir(exist_ok=True)
def dump(name,v): (OUT/name).write_text(json.dumps(v,indent=2,allow_nan=False))
def count_file(p):
    with np.load(p,allow_pickle=False) as z:
        fields=set(z.files);kind='other';names=[]
        if {'U','S','V','w_out','b'}<=fields:kind='DLR/two-sided';names=['U','S','V','w_out','b']
        elif {'W','w_out','b'}<=fields:kind='dense';names=['W','w_out','b']
        elif {'A','Q','w_out','b'}<=fields:kind='fixed-right';names=['A','Q','w_out','b']
        else: return dict(path=str(p.relative_to(ROOT)),kind='unclassified (not used for headline storage)',fields=sorted(fields))
        arr={k:z[k] for k in names}; return dict(path=str(p.relative_to(ROOT)),kind=kind,arrays={k:{'shape':list(a.shape),'dtype':str(a.dtype),'scalars':a.size,'bytes':a.nbytes} for k,a in arr.items()},stored_scalars=sum(a.size for a in arr.values()),raw_model_bytes=sum(a.nbytes for a in arr.values()),file_bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
arch=[count_file(p) for name in ('t15','t17','t18','t19') for p in sorted((ROOT/'results'/name).rglob('*.npz'))];dump('archived_checkpoint_inventory.json',arch)
# Formula counts distinguish representation, dimension (rank exactly r), and optimizer state.
counts=[]
for n in (32,100,200,1000):
    m=n;dense=m*n+2*m
    for r in (2,4,5,8,16,20):
        if 2*r>min(m,n):continue
        stored=(m+n)*r+r*r+2*m;aug=2*(m+n)*r+4*r*r+2*m;train=4*r*r+2*m;dof=r*(m+n-r)+2*m
        counts.append(dict(n=n,m=m,rank=r,dense=dense,stored=stored,stored_reduction=1-stored/dense,rank_exact_stratum_plus_vectors=dof,augmented_storage=aug,inner_trainable=train,adam_two_moments=2*train,aug_plus_adam_moments=aug+2*train,diag_core_alternative=(m+n)*r+r+2*m,float64_model_bytes=8*stored,float64_aug_plus_moments_bytes=8*(aug+2*train)))
# Actual model arrays verified from T15 dense and low-rank saves, with metadata excluded.
for a in arch:
    if not a['path'].startswith('results/t15/') or 'stored_scalars' not in a:continue
    arr=a['arrays'];m=arr['b']['scalars'];n=arr['W']['shape'][1] if a['kind']=='dense' else arr['V']['shape'][0];r=arr['S']['shape'][0] if a['kind']!='dense' else 0
    assert a['stored_scalars']==(m*n+2*m if not r else (m+n)*r+r*r+2*m)
dump('parameter_counts.json',counts)
with (OUT/'parameter_counts.csv').open('w') as f:w=csv.DictWriter(f,list(counts[0]));w.writeheader();w.writerows(counts)
finite=json.load(open(ROOT/'results/t21_finite_new/finite_results.json'))['rows'];cont=[r for p in sorted((ROOT/'results').glob('t21_continuous_n*/continuous_results.json')) for r in json.load(open(p))]
assert len([r for r in finite if r['rank']>=0])==15 and len(cont)==42
assert len({(r['n'],r['seed'],r['rank'],r['method']) for r in cont})==42
for r in cont:
    assert abs(r['defense_gain_mean']+r['attack_gain_mean']-r['signed_gap_mean'])<1e-10
    if r['rank']>=0:
        expected=r['n']**2+2*r['n'] if r['rank']==0 else 2*r['n']*r['rank']+r['rank']**2+2*r['n'];assert expected==r['stored_scalars'] and r['raw_bytes']==8*expected and max(x['lp_gap'] for x in r['history'])<1e-7

def aggregate(rows,keys,metrics):
    groups=defaultdict(list)
    for r in rows:groups[tuple(r[k] for k in keys)].append(r)
    out=[]
    for k,g in groups.items():
        a=dict(zip(keys,k));a['seeds']=len(g)
        for m in metrics:
            v=[r.get(m) for r in g];v=[x for x in v if x is not None]
            a[m+'_mean']=float(np.mean(v)) if v else None;a[m+'_sample_sd']=float(np.std(v,ddof=1)) if len(v)>1 else None
        out.append(a)
    return out
fa=aggregate(finite,['method','rank'],['stored_scalars','reduction','residual_max','value_max','gap_max','defender_loss_max','attacker_loss_max','mean_nominal'])
ca=aggregate(cont,['n','method','rank'],['stored_scalars','raw_bytes','npz_bytes','reduction','residual_rmse','residual_max','centered_residual_rmse','output_sd','nominal_mean','attack_gain_mean','defense_gain_mean','signed_gap_mean','train_seconds'])
# policy gains: signed difference, not true optimal response. Report all original runs and paired differences against dense for learned models.
for r in ca:
    if r['rank']<=0:continue
    d={(x['seed']):x for x in cont if x['n']==r['n'] and x['rank']==0};a=[x for x in cont if x['n']==r['n'] and x['rank']==r['rank']];delta=[x['nominal_mean']-d[x['seed']]['nominal_mean'] for x in a];r['paired_nominal_return_difference_mean']=float(np.mean(delta));r['paired_nominal_return_difference_sd']=float(np.std(delta,ddof=1))
dump('summary.json',dict(finite=fa,continuous=ca,validation=dict(archived_checkpoint_files=len(arch),finite_training_runs=15,finite_updates=2100,finite_stage_solves_training=33600,continuous_training_runs=30,continuous_updates=1200,continuous_stage_games_training=14400,continuous_policy_rows=42,continuous_policy_branch_paths=42*3*4,continuous_policy_steps=42*3*4*24,all_count_checks_passed=True)))
for name,rows in [('finite_summary.csv',fa),('continuous_summary.csv',ca)]:
    fields=list(dict.fromkeys(k for row in rows for k in row));
    with (OUT/name).open('w') as f:w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
# Plot raw model size on x (log); separate quality metrics; show per-seed SD, not confidence intervals.
fig,ax=plt.subplots(1,2,figsize=(8,3.4),layout='constrained')
for a,metric,title in [(ax[0],'residual_max','Full-state self-residual'),(ax[1],'gap_max','Full best-response gap')]:
    for row in sorted([r for r in fa if r['rank']>=0],key=lambda r:r['stored_scalars_mean']):
        label=f"r={row['rank']}" if row['rank'] else 'Dense';a.errorbar(row['stored_scalars_mean'],row[metric+'_mean'],yerr=row[metric+'_sample_sd'],fmt='o',capsize=3,label=label);a.annotate(label,(row['stored_scalars_mean'],row[metric+'_mean']),xytext=(5,3),textcoords='offset points',fontsize=8)
    a.set_xscale('log');a.set_xlabel('Stored model scalars');a.set_ylabel(title);a.grid(alpha=.22)
fig.savefig(OUT/'finite_storage_quality.png',dpi=220);plt.close(fig)
fig,ax=plt.subplots(2,2,figsize=(8,6),layout='constrained')
for i,n in enumerate((100,1000)):
    for j,metric in enumerate(('residual_rmse','signed_gap_mean')):
        a=ax[i,j];sub=[r for r in ca if r['n']==n and r['rank']>=0];
        for row in sorted(sub,key=lambda r:r['stored_scalars_mean']):
            label=f"r={row['rank']}" if row['rank'] else 'Dense';a.errorbar(row['stored_scalars_mean'],row[metric+'_mean'],yerr=row[metric+'_sample_sd'],fmt='o',capsize=3);a.annotate(label,(row['stored_scalars_mean'],row[metric+'_mean']),xytext=(4,3),textcoords='offset points',fontsize=7)
        c=next(r for r in ca if r['n']==n and r['method']=='constant');a.axhline(c[metric+'_mean'],ls=':',label='Analytic constant');a.set_xscale('log');a.set_title(f'n={n}');a.set_ylabel('Sampled self-residual RMSE' if j==0 else 'Signed restricted 24-step gap');a.set_xlabel('Stored model scalars');a.grid(alpha=.22);a.legend(fontsize=7)
fig.savefig(OUT/'continuous_storage_quality.png',dpi=220);plt.close(fig)
print('all count and summary assertions passed; archived npz:',len(arch))
