"""Replot Figure 2 from archived observations; no model training.
Usage: python paper_figures/plot_figure_2.py --out runs/figures
Timing data are reported summaries, not raw repetitions.
"""
import sys, json, re, zipfile, hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter, LogFormatterMathtext, ScalarFormatter
from figure_data import setup, read, json_record as get, reported, digest
out=setup()
tr=get('t15/task15_validation.json');pol=get('t16/task16_summary.json');fin=get('t22_new/finite.json');cov=get('checkpoint02_validation.json');const=get('t20/task20_summary.json')
summary=reported();timing=np.array(summary['timing_rows']);ratios=summary['timing_monitor_ratios'];rr=summary['frozen_label_rmse']
W=240/72.27; H=4.85
plt.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','STIXGeneral','DejaVu Serif'],'mathtext.fontset':'stix','font.size':7.3,'axes.labelsize':7.3,'xtick.labelsize':6.7,'ytick.labelsize':6.7,'legend.fontsize':6.5,'axes.titlesize':7.6,'axes.linewidth':.55,'lines.linewidth':.95,'pdf.fonttype':42,'ps.fonttype':42,'axes.unicode_minus':False,'xtick.direction':'in','ytick.direction':'in','xtick.major.width':.55,'ytick.major.width':.55,'xtick.major.size':2.5,'ytick.major.size':2.5,'xtick.minor.size':1.5,'savefig.facecolor':'white'})
B='#176A9E'; O='#CB7418'; M='#A53E70'; G='#25847B'; D='#333333'; GR='#797979'
fig=plt.figure(figsize=(W,H)); axes=[]
for y in [.735,.42,.105]:
 axes.extend([fig.add_axes([.145,y,.35,.205]),fig.add_axes([.645,y,.335,.205])])
a,b,c,d,e,f=axes
for ax in axes:
 ax.set_axisbelow(True);ax.grid(True,which='major',color='#D4D9DE',lw=.38,alpha=.8);ax.tick_params(pad=2);ax.minorticks_off()
 for sp in ax.spines.values():sp.set_color('#4E4E4E')
def title(ax,letter,txt):ax.set_title(r'$\mathbf{('+letter+')}$ '+txt,loc='left',pad=4)
modes={'dlr_minimax':(B,'DLR-M'),'dlr_uniform':(O,'DLR-U'),'dense_minimax':(M,'Dense-M')}
fig.legend(handles=[Line2D([],[],c=co,lw=1.4,label=l) for co,l in modes.values()],loc='upper center',bbox_to_anchor=(.54,.997),ncol=3,frameon=False,handlelength=1.3,columnspacing=1.0,handletextpad=.4,borderaxespad=.05)
audit={}
# (a) actual checkpoints, with population SD as in T15 protocol.
conv=[]; constants=[]
for n,ls,marker in [(100,'-','o'),(1000,'--','^')]:
 for mode,(co,label) in modes.items():
  r=[x for x in tr['runs'] if x['n']==n and x['mode']==mode];assert len(r)==3
  k=[h['iteration'] for h in r[0]['history']];y=np.array([[h['minimax_rmse'] for h in u['history']] for u in r]);mu=y.mean(0);sd=y.std(0)
  assert np.all(mu-sd>0)
  a.fill_between(k,mu-sd,mu+sd,color=co,alpha=.10,lw=0);a.plot(k,mu,ls=ls,c=co,marker=marker,ms=2.8,mfc='white' if n==100 else co,mew=.55)
  conv.append(dict(n=n,mode=mode,k=k,mean=mu.tolist(),population_sd=sd.tolist(),median_training_time=float(np.median([u['train_seconds'] for u in r]))))
 q=[x for x in const['continuous'] if x['dataset']=='T15' and x['n']==n and x['mode']=='constant' and x['checkpoint']=='final'];assert len(q)==1
 cv=q[0]['rmse_mean'];a.axhline(cv,c=GR,ls=ls,lw=.55,alpha=.8);constants.append(dict(n=n,rmse=cv))
a.set(yscale='log',xlim=(-2,62),ylim=(.078,10),xticks=[0,20,40,60],yticks=[.1,1,10],xlabel='Outer update $k$',ylabel='Self-Bellman RMSE');a.legend(handles=[Line2D([],[],c=D,ls='-',marker='o',ms=2.6,mfc='white',label='100'),Line2D([],[],c=D,ls='--',marker='^',ms=2.6,label='1000')],title='$n$',title_fontsize=6.5,frameon=False,loc='upper right',handlelength=1.6,labelspacing=.2,borderpad=.2,handletextpad=.3);a.text(2,.083,'Constant controls',color=GR,fontsize=6.0,va='bottom');title(a,'a','Minimax residuals')
# (b) gain-gain plane: two different response gains, both in payoff units.
for gg in [2,4,10]:
 x=np.linspace(max(0,gg-5.5),min(8.3,gg),20);b.plot(x,gg-x,c='#A7AEB6',ls=':',lw=.65,zorder=1)
 # label each diagonal where it doesn't obscure data
 if gg==10:b.text(7.9,2.2,'10',color=GR,fontsize=6.1,rotation=-26,ha='right')
 elif gg==4:b.text(3.5,.65,'4',color=GR,fontsize=6.1,rotation=-26)
 else:b.text(.16,1.74,'2',color=GR,fontsize=6.1,rotation=-26)
for r in pol['groups']:
 co=modes[r['mode']][0];marker='o' if r['n']==100 else '^'
 b.errorbar(r['attacker_gain']['mean'],r['defender_gain']['mean'],xerr=r['attacker_gain']['sd'],yerr=r['defender_gain']['sd'],fmt=marker,ms=4.1,mfc='white' if marker=='o' else co,mew=.85,c=co,elinewidth=.75,capsize=1.8,zorder=3)
b.set(xlim=(-.25,8.45),ylim=(-.58,5.55),xticks=[0,2,4,6,8],yticks=[0,2,4],xlabel='Attacker gain',ylabel='Defender gain');b.text(.99,.015,r'$g_A+g_D$ contours',transform=b.transAxes,ha='right',va='bottom',fontsize=6.1,color=GR);title(b,'b','Restricted responses')
# (c) paired finite-model posterior certificates; no interpolated values after stop.
for r,co,mk in zip(fin['finite'],[B,G,M],['o','s','^']):
 ch=r['stop']['checks'];k=[h['update'] for h in ch];u=[h['value_error_bound'] for h in ch];v=[h['reference_error'] for h in ch];assert np.all(np.asarray(v)<=np.asarray(u)+2e-12)
 c.plot(k,u,c=co,ls='-',lw=.95);c.plot(k,v,c=co,ls='--',lw=.95);c.plot(k[-1],u[-1],marker=mk,c=co,ms=3.1,mfc='white',mew=.8);c.plot(k[-1],v[-1],marker=mk,c=co,ms=3.1,mfc=co,mew=.5)
c.axhline(1,c=GR,ls=':',lw=.8);c.text(6,1.12,r'$\epsilon_{\rm tol}=1$',fontsize=6.3,color=GR);c.set(yscale='log',xlim=(3,74),ylim=(.043,25),xticks=[5,35,70],yticks=[.1,1,10],xlabel='Outer update $k$',ylabel='Value error');c.legend(handles=[Line2D([],[],c=D,ls='-',label='Posterior bound'),Line2D([],[],c=D,ls='--',label='Reference error')],loc='upper right',frameon=False,handlelength=1.55,borderpad=.2,handletextpad=.3,labelspacing=.2);title(c,'c','Finite-game stopping')
# (d) 6 actual short-update snapshots, with 2 bases each. The plotted lower witnesses
# and enclosing-box upper bounds are NOT the other 12-snapshot study.
cover=[]
for r in cov['snapshots']:
 for typ,p in [('aug',8),('post',4)]:
  x=r[typ]['heldout_radius'];lo=r[typ+'_fill_lower'];hi=r[typ+'_fill_upper'];assert 0<x<=lo<=hi
  co=B if r['n']==100 else M;mk='o' if p==4 else '^'
  d.plot([x,x],[lo,hi],c=co,lw=.8,alpha=.82);d.plot(x,lo,marker=mk,ms=3.0,mfc='white',c=co,mew=.7);d.plot(x,hi,marker=mk,ms=3.0,mfc=co,c=co,mew=.5)
  cover.append(dict(n=r['n'],seed=r['seed'],p=p,heldout=x,lower=lo,upper=hi))
d.plot([.045,.34],[.045,.34],c=GR,ls='--',lw=.7);d.set(xscale='log',yscale='log',xlim=(.047,.36),ylim=(.045,5.0),xticks=[.05,.1,.3],yticks=[.1,1],xlabel='Held-out radius',ylabel='Fill-distance bounds');d.set_xticklabels(['.05','.1','.3']);d.text(.049,.065,'Equality',color=GR,fontsize=6.2,rotation=19);d.legend(handles=[Line2D([],[],c=B,marker='o',ls='-',ms=2.5,label='100, 4'),Line2D([],[],c=B,marker='^',ls='-',ms=2.5,label='100, 8'),Line2D([],[],c=M,marker='o',ls='-',ms=2.5,label='1000, 4'),Line2D([],[],c=M,marker='^',ls='-',ms=2.5,label='1000, 8')],title=r'$(n,p)$',title_fontsize=6.3,loc='lower right',frameon=False,borderpad=.15,handlelength=.85,handletextpad=.25,labelspacing=.13);title(d,'d','Projected coverage')
# (e) two calculation scopes and two dense step counts in one plot.
for col,co,mk,ls in [(1,B,'o','-'),(2,B,'s','--'),(3,G,'o','-'),(4,G,'s','--')]:e.plot(timing[:,0],timing[:,col],c=co,marker=mk,ls=ls,ms=3.3,mfc='white' if col%2 else co,mew=.7)
e.axhline(1,c=GR,ls=':',lw=.8);e.set(xscale='log',yscale='log',xlim=(82,2450),ylim=(.075,65),xticks=[100,500,1000,2000],yticks=[.1,1,10],xlabel='Dimension $n=m$',ylabel='Dense / DLR time');e.set_xticklabels(['100','500','1000','2000']);e.legend(handles=[Line2D([],[],c=B,label='Frozen labels'),Line2D([],[],c=G,label='Game + policy'),Line2D([],[],c=D,ls='-',marker='o',ms=2.5,label='Dense 1'),Line2D([],[],c=D,ls='--',marker='s',ms=2.5,label='Dense 10')],loc='upper left',frameon=False,handlelength=1.35,borderpad=.1,handletextpad=.3,labelspacing=.16);title(e,'e','Computational cost')
# (f) use same error for monitored/unmonitored one-step branch: represented parameters identical.
pts=[('DLR',1,rr[0],B,'o'),('GD1',ratios['Ordinary one step'],rr[1],M,'s'),('GD10',ratios['Ordinary ten steps'],rr[2],M,'^'),('SVD5',ratios['Monitor every five updates'],rr[1],O,'o'),('SVD1',ratios['Monitor every update'],rr[1],O,'o'),('Proj.',ratios['Actual rank projection'],rr[3],G,'D')]
f.plot([ratios['Ordinary one step'],ratios['Monitor every update']],[rr[1],rr[1]],c=GR,ls=':',lw=.65)
for l,x,y,co,mk in pts:
 f.scatter(x,y,marker=mk,s=19,c=co,edgecolors='white',lw=.45,zorder=3)
 # precise labels placed to avoid collisions.
 positions={'DLR':(3,4),'GD1':(-2,5),'GD10':(0,5),'SVD5':(0,-10),'SVD1':(-1,5),'Proj.':(-1,-10)}
 dx,dy=positions[l];f.annotate(l,(x,y),xytext=(dx,dy),textcoords='offset points',ha='left' if l=='DLR' else 'right' if l=='Proj.' else 'center',fontsize=6.3,color=co)
f.set(xscale='log',yscale='log',xlim=(.72,83),ylim=(.082,2.8),xticks=[1,10,50],yticks=[.1,.3,1,2],xlabel='Time / DLR time',ylabel='Frozen-label RMSE');f.set_xticklabels(['1','10','50']);f.set_yticklabels(['.1','.3','1','2']);title(f,'f','SVD overhead')
for ax in axes: ax.minorticks_off()
fig.savefig(out/'figure_2_convergence_and_efficiency.pdf');fig.savefig(out/'figure_2_convergence_and_efficiency.png',dpi=600);plt.close(fig)
audit=dict(sources={'record_sha256':{read(k)[0]:digest(read(k)[1]) for k in ['t15/task15_validation.json','t16/task16_summary.json','t22_new/finite.json','checkpoint02_validation.json','t20/task20_summary.json']},'summary_source':summary['source'],'summary_source_sha256':summary['source_sha256'],'records':['t15/task15_validation.json','t16/task16_summary.json','t22_new/finite.json','checkpoint02_validation.json','t20/task20_summary.json'],'timing_scope':'Retained reported summary tables; no raw timing repetitions'},convergence=conv,constant=constants,response=pol['groups'],finite=fin['finite'],coverage=cover,coverage_medians={k:float(np.median([r[k] for r in cover])) for k in ['heldout','lower','upper']},timing_rows=timing.tolist(),timing_monitor=[dict(label=l,time=x,rmse=y) for l,x,y,co,mk in pts],width_mm=W*25.4,height_mm=H*25.4)
(out/'figure_2_data_audit.json').write_text(json.dumps(audit,indent=2))
print('figure created',audit['coverage_medians'],[(r['seed'],r['stop']['updates'],r['final']['value_error_bound'],r['final']['reference_error'],r['full_gap']) for r in fin['finite']]);print(timing)
