"""Reproducible Fig. 3. No simulated or interpolated observations.
Inputs: packaged archived records and retained reported summary table. T19 only has reported
summary values available for the plotted budget comparison; no invented SD.
"""
from pathlib import Path
import zipfile,json,hashlib,io,re
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator,FixedFormatter,NullFormatter
from plot_inputs import setup, read, reported, digest
OUT=setup(); sources={}
def get(suffix,kind='json'):
 n,b=read(suffix);sources[n]=digest(b);return json.loads(b) if kind=='json' else pd.read_csv(io.BytesIO(b))
# Cross-check source-run summaries against individual records.
raw17=pd.DataFrame([{'n':r['n'],'scale':r['scale'],'seed':r['seed'],'mode':r['mode'],'tail':100*r['median_tail'],'kappa':r['median_kappa'],'gap':r['strategy']['gains']['gap']['mean']} for s in ['t17/dlr256.json','t17/dlr1000.json'] for r in get(s)['runs']])
t17=get('t17/task17_runs.csv','csv'); t17=t17[t17.group.str.startswith('dlr')]
chk=raw17.merge(t17,on=['n','scale','seed','mode'],validate='1:1');assert len(chk)==27
for a,b,m in [('tail','aug_tail_median',100),('kappa','post_kappa_median',1),('gap','gap16',1)]:assert np.allclose(chk[a],m*chk[b])
cont=pd.DataFrame([r for s in ['t21_continuous_n100/continuous_results.json']+[f't21_continuous_n1000_s{s}/continuous_results.json' for s in [21100,21101,21102]] for r in get(s)])
assert len(cont)==42
cs=get('t21_accounting/continuous_summary.csv','csv'); cf=get('t21_accounting/finite_summary.csv','csv'); fin=pd.DataFrame(get('t21_finite_new/finite_results.json')['rows']); ph=get('posthoc/posthoc.csv','csv'); b18=get('t18/task18_runs.csv','csv')
assert len(fin)==17 and len(ph)==24 and len(b18)==60
for _,row in cs.iterrows():
 d=cont[(cont.n==row.n)&(cont.method==row.method)&(cont['rank']==row['rank'])];assert len(d)==3
 for v in ['stored_scalars','residual_rmse','signed_gap_mean','nominal_mean']:
  assert np.isclose(d[v].mean(),row[v+'_mean'])
  assert np.isclose(d[v].std(ddof=1),row[v+'_sample_sd'])
for _,row in cf.iterrows():
 d=fin[(fin.method==row.method)&(fin['rank']==row['rank'])];assert len(d)==row.seeds
 for v in ['residual_max','value_max','gap_max']:
  assert np.isclose(d[v].mean(),row[v+'_mean'])
  if len(d)>1:assert np.isclose(d[v].std(ddof=1),row[v+'_sample_sd'])
# The T19 in-budget table is only recoverable as a reported summary.
t19=reported()['budget_summary_reported_only']
# Exact summaries in audit and plots.
pen=raw17.groupby(['n','scale','mode'])[['tail','kappa','gap']].agg(['mean','std']);
base=b18.groupby(['n','mode']).agg(rmse=('fresh_rmse','mean'),sd=('fresh_rmse','std'),time=('total_seconds','median'),gap=('signed_gap','mean'),storage=('stored_scalars','mean'))
W=240/72.27;H=4.90
plt.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','STIXGeneral','DejaVu Serif'],'mathtext.fontset':'stix','font.size':7.3,'axes.labelsize':7.3,'xtick.labelsize':6.7,'ytick.labelsize':6.7,'legend.fontsize':6.3,'legend.markerscale':.62,'axes.titlesize':7.5,'axes.linewidth':.55,'lines.linewidth':.95,'pdf.fonttype':42,'ps.fonttype':42,'axes.unicode_minus':False,'xtick.direction':'in','ytick.direction':'in','xtick.major.width':.55,'ytick.major.width':.55,'xtick.major.size':2.5,'ytick.major.size':2.5,'xtick.minor.size':1.5,'savefig.facecolor':'white'})
B='#176A9E';O='#CB7418';M='#A53E70';G='#25847B';D='#333333';GR='#797979'
fig=plt.figure(figsize=(W,H)); axes=[]
for y in [.735,.425,.115]:axes.extend([fig.add_axes([.145,y,.35,.205]),fig.add_axes([.645,y,.335,.205])])
a,b,c,d,e,f=axes
for ax in axes:
 ax.set_axisbelow(True);ax.grid(True,which='major',color='#D4D9DE',lw=.38,alpha=.8);ax.tick_params(pad=2);ax.minorticks_off()
 for sp in ax.spines.values():sp.set_color('#4E4E4E')
def title(ax,letter,txt):ax.set_title(r'$\mathbf{('+letter+')}$ '+txt,loc='left',pad=4)
penalty={'dlr_none':(GR,'o','None'),'dlr_full':(B,'s','Full'),'dlr_rankaware':(G,'^','Rank-aware')}
configs=[(256,1.,'-'),(256,.1,':'),(1000,1.,'--')]
fig.legend(handles=[Line2D([],[],c=co,marker=mk,ms=3.3,ls='none',label=lab) for co,mk,lab in penalty.values()],loc='upper center',bbox_to_anchor=(.55,.998),ncol=3,frameon=False,handlelength=.8,columnspacing=1.2,handletextpad=.3,borderaxespad=.05)
for n,s,ls in configs:
 g=pen.loc[(n,s)];modes=list(penalty)
 for ax,xvar,yvar in [(a,'kappa','tail'),(b,'kappa','gap')]:
  ax.plot([g.loc[m,(xvar,'mean')] for m in modes],[g.loc[m,(yvar,'mean')] for m in modes],ls=ls,c='#9EA4AA',lw=.7,zorder=1)
  for mode,(co,mk,lab) in penalty.items():
   r=g.loc[mode];ax.errorbar(r[(xvar,'mean')],r[(yvar,'mean')],xerr=r[(xvar,'std')],yerr=r[(yvar,'std')],fmt=mk,ms=3.7,c=co,mfc='white' if s==.1 else co,elinewidth=.65,capsize=1.5,mew=.7,ls='none',zorder=3)
a.set(xlim=(1.15,2.92),ylim=(.15,3),yscale='log',xticks=[1.5,2,2.5],yticks=[.2,.5,1,2],xlabel=r'Retained-core $\kappa$',ylabel='Discarded energy (%)');a.set_yticklabels(['.2','.5','1','2']);title(a,'a','Balance vs. retraction')
b.set(xlim=(1.15,2.92),ylim=(0,8),xticks=[1.5,2,2.5],yticks=[0,2,4,6,8],xlabel=r'Retained-core $\kappa$',ylabel='Restricted gap (16 steps)');title(b,'b','Strategic performance')
a.legend(handles=[Line2D([],[],c=GR,ls=ls,label=f'{n}, {s:g}') for n,s,ls in configs],title=r'$(n,\mathrm{scale})$',title_fontsize=6.2,loc='lower right',frameon=False,handlelength=1.4,handletextpad=.3,borderpad=.2,labelspacing=.2)
# Continuous storage fractions and residuals, no fictional position for the state proxy.
for n,co,mk in [(100,B,'o'),(1000,M,'^')]:
 g=cs[(cs.n==n)&(cs.method=='DLR')].sort_values('rank');dense=cs[(cs.n==n)&(cs.method=='Dense one GD')].iloc[0];con=cs[(cs.n==n)&(cs.method=='constant')].iloc[0]
 x=100*g.stored_scalars_mean/dense.stored_scalars_mean
 c.errorbar(x,g.residual_rmse_mean,yerr=g.residual_rmse_sample_sd,fmt=mk+'-',c=co,ms=3.2,mfc='white',mew=.7,capsize=1.5,elinewidth=.65)
 c.errorbar(100,dense.residual_rmse_mean,yerr=dense.residual_rmse_sample_sd,fmt='s',c=co,ms=3.2,capsize=1.5,elinewidth=.65)
 c.axhline(con.residual_rmse_mean,c=co,ls=':',lw=.6,alpha=.8)
 for xx,yy,r in zip(x,g.residual_rmse_mean,g['rank']):
  if r in [2,16]:c.annotate(str(r),(xx,yy),xytext=(0,5),textcoords='offset points',ha='center',fontsize=6.1,color=co)
c.set(xscale='log',yscale='log',xlim=(.48,145),ylim=(.08,1.35),xticks=[.5,1,10,100],yticks=[.1,.2,.5,1],xlabel=r'Model storage $P/P_D$ (%)',ylabel='Self-Bellman RMSE');c.set_xticklabels(['.5','1','10','100']);c.set_yticklabels(['.1','.2','.5','1']);title(c,'c','Continuous rank sweep')
c.legend(handles=[Line2D([],[],c=B,marker='o',label='100'),Line2D([],[],c=M,marker='^',label='1000'),Line2D([],[],c=D,marker='s',ls='none',label='Dense'),Line2D([],[],c=D,ls=':',label='Constant')],title='$n$ / controls',title_fontsize=6.1,loc='center right',frameon=False,handlelength=1.1,handletextpad=.3,borderpad=.2,labelspacing=.15)
# Finite full-response gap and value error, plus post-hoc gap with both biases.
g=cf[cf.method=='DLR'].sort_values('rank');x=g.stored_scalars_mean.values
for metric,co,mk,ls in [('gap_max',B,'o','-'),('value_max',M,'^','--')]:
 d.errorbar(x,g[metric+'_mean'],yerr=g[metric+'_sample_sd'],fmt=mk+ls,c=co,ms=3.1,mfc='white',mew=.7,capsize=1.5,elinewidth=.6)
 dense=cf[cf.method=='Dense Adam'].iloc[0];d.errorbar(dense.stored_scalars_mean,dense[metric+'_mean'],yerr=dense[metric+'_sample_sd'],fmt='s',c=co,ms=3.1,capsize=1.4,elinewidth=.6)
for mode,co,mk,ls in [('fixed',O,'v','-'),('centered',G,'D','--')]:
 gg=ph[ph['mode']==mode].groupby('rank').agg(x=('stored_scalars','mean'),y=('gap_max','mean'),sd=('gap_max','std'))
 # Group means only here; all 24 observations and SD are retained in the audit.
 d.plot(gg.x,gg.y,marker=mk,ls=ls,c=co,ms=2.8,mfc='white',mew=.7)
constant=cf[cf.method=='constant'].iloc[0];d.axhline(constant.gap_max_mean,c=GR,ls=':',lw=.65)
d.set(xscale='log',yscale='log',xlim=(155,1650),ylim=(.05,35),xticks=[200,600,1400],yticks=[.1,1,10],xlabel='Stored scalars',ylabel='Value error / full gap');d.set_xticklabels(['200','600','1400']);title(d,'d','Finite reference')
d.legend(handles=[Line2D([],[],c=B,marker='o',label='DLR gap'),Line2D([],[],c=M,marker='^',ls='--',label='DLR value'),Line2D([],[],c=O,marker='v',label='Fixed trunc.'),Line2D([],[],c=G,marker='D',ls='--',label='Center trunc.'),Line2D([],[],c=D,marker='s',ls='none',label='Dense')],loc='upper right',frameon=True,framealpha=1,edgecolor='none',handlelength=.95,handletextpad=.25,borderpad=.14,labelspacing=.08,fontsize=5.8)
# All ten common-pilot competitors: ratios of aggregate summaries, not paired speedups.
order=['dlr_default','dlr_none','fixed_anchor','fixed_pool','fixed_right','fixed_pool_center','fixed_right_center','linear','projected_gd','projected_bt']
labels=['D','N','A','P','R','CP','CR','L','G','BT']
for n,co,mk in [(100,B,'o'),(1000,M,'^')]:
 g=base.loc[n].loc[order];ref=g.loc['dlr_default'];ii=np.arange(len(order))
 e.errorbar(ii+(-.13 if n==100 else .13),g.rmse/ref.rmse,yerr=g.sd/ref.rmse,fmt=mk,c=co,ms=2.5,mfc='white',mew=.65,capsize=1.1,elinewidth=.65)
 e.plot(ii+(-.30 if n==100 else .30),g.time/ref.time,ls='none',marker='x',ms=2.4,c=co,lw=.8)
e.axhline(1,c=GR,lw=.6,ls='--');e.set(yscale='log',xlim=(-.48,9.48),ylim=(.55,65),xticks=np.arange(10),yticks=[.6,1,2,10,40],ylabel='Ratio to DLR');e.set_xticklabels(labels,fontsize=6.1,rotation=50,ha='right');e.set_yticklabels(['.6','1','2','10','40']);title(e,'e','Common pilot / budget')
e.legend(handles=[Line2D([],[],c=B,label='100'),Line2D([],[],c=M,label='1000'),Line2D([],[],c=D,marker='o',label='RMSE'),Line2D([],[],c=D,marker='x',ls='none',label='Time')],loc='upper left',ncol=2,frameon=False,handlelength=1.0,handletextpad=.25,columnspacing=.55,borderpad=.1,labelspacing=.2,fontsize=6.0)
# Reported T19 matched-time summary, no guessed uncertainty.
u=np.array([r[1:] for r in t19]);x=np.arange(len(u));
for col,co,mk in [(0,B,'o'),(1,M,'^')]:f.plot(x,u[:,col],marker=mk,ms=3.3,c=co,ls='none',mfc='white',mew=.85)
f.axhline(.25,c=GR,ls=':',lw=.7);f.set(xlim=(-.5,7.5),ylim=(.1,2.9),yscale='log',xticks=x,yticks=[.1,.25,1,2],ylabel='In-budget RMSE');f.set_xticklabels(['D','A','CP','CR','BT','L','F10','F1'],fontsize=6.1,rotation=50,ha='right');f.set_yticklabels(['.1','.25','1','2']);title(f,'f','Tuned time budget')
f.legend(handles=[Line2D([],[],c=B,marker='o',ls='none',label='100: 1.795 s'),Line2D([],[],c=M,marker='^',ls='none',label='1000: 3.391 s')],loc='upper left',frameon=False,handlelength=.8,handletextpad=.3,borderpad=.2,labelspacing=.2)
for ax in axes:ax.minorticks_off()
fig.text(.55,.018,'D: DLR; N: no penalty; A: anchor; P/R: pooled/right;\nCP/CR: centered; L: ridge; G/BT: projected GD; F: dense.',ha='center',va='bottom',fontsize=6.2,linespacing=1.15)
fig.savefig(OUT/'Fig3_single_column.pdf');fig.savefig(OUT/'Fig3_single_column.png',dpi=600);plt.close(fig)
# Store all plotted numbers and source-level traceability outside the paper.
lossrow=cs[(cs.n==1000)&(cs.method=='DLR')&(cs['rank']==4)].iloc[0];dense=cs[(cs.n==1000)&(cs.method=='Dense one GD')].iloc[0]
nomloss=(dense.nominal_mean_mean-lossrow.nominal_mean_mean)/abs(dense.nominal_mean_mean)
assert np.isclose(nomloss,.001672276,rtol=.002)
pen.columns=['_'.join(x) for x in pen.columns]
audit={'source_records_sha256':sources,'summary_source':reported()['source'],'summary_source_sha256':reported()['source_sha256'],'regularization_groups':json.loads(pen.reset_index().to_json(orient='records')),'continuous_summary':json.loads(cs.to_json(orient='records')),'finite_summary':json.loads(cf.to_json(orient='records')),'posthoc':json.loads(ph.to_json(orient='records')),'competitive_summary':json.loads(base.reset_index().to_json(orient='records')),'budget_summary_reported_only':t19,'nominal_loss_fraction':float(nomloss),'paired_difference_mean':float(lossrow.paired_nominal_return_difference_mean),'paired_difference_sample_sd':float(lossrow.paired_nominal_return_difference_sd),'width_mm':W*25.4,'height_mm':H*25.4,'notes':'T17 groups are mean and sample SD of three per-run medians (kappa, tail) and signed gap16. T21 rank summaries cross-checked against individual runs. T19 budget summaries cross-checked against R2.7 and supplied figure audit only; no SD. T12-14 also only summaries located. No new training.'}
(OUT/'fig3_data_audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False))
print('Fig3 created',W*25.4,H*25.4,nomloss)
