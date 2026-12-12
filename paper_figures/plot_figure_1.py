"""Replot Figure 1 from archived numerical records; no training or synthetic data.
Usage: python paper_figures/plot_figure_1.py --out runs/figures
Output: a single-column vector PDF, a high-resolution PNG, and a numerical audit.
"""
import sys,json,zipfile,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator,NullFormatter,FixedLocator,LogFormatterMathtext,MultipleLocator
from matplotlib.lines import Line2D
from matplotlib import font_manager
from figure_data import setup, read, json_record as load, digest
out=setup()
ctrl=load('t17/dense256.json')['runs']; long=load('t17/long256.json')['runs']; large=load('t17/dense1000.json')['runs']
tr=load('t20/task20_summary.json')['truncation']
checks=load('checkpoint01_validation.json')['checks']
# Actual width of the autart two-column text block: 240 TeX points.
W=240/72.27
plt.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','STIXGeneral','DejaVu Serif'],'mathtext.fontset':'stix','font.size':7.3,'axes.labelsize':7.3,'xtick.labelsize':6.7,'ytick.labelsize':6.7,'legend.fontsize':6.7,'axes.titlesize':7.6,'axes.linewidth':.55,'lines.linewidth':.9,'pdf.fonttype':42,'ps.fonttype':42,'axes.unicode_minus':False,'xtick.direction':'in','ytick.direction':'in','xtick.major.width':.55,'ytick.major.width':.55,'xtick.major.size':2.5,'ytick.major.size':2.5,'xtick.minor.size':1.5,'ytick.minor.size':1.5,'xtick.minor.width':.4,'ytick.minor.width':.4,'savefig.facecolor':'white'})
BLUE='#176A9E'; ORANGE='#CB7418'; MAGENTA='#A53E70'; GREEN='#25847B'; DARK='#333333'; GRAY='#797979'
colors={'dense_plain':BLUE,'dense_decay':ORANGE,'dense_shrink':MAGENTA}; modes=list(colors)
fig=plt.figure(figsize=(W,3.05))
# Manually allocate the plot rectangles at the final printing scale.
ax1=fig.add_axes([.142,.59,.365,.315]); ax2=fig.add_axes([.645,.59,.332,.315]); ax3=fig.add_axes([.142,.125,.365,.315]); ax4=fig.add_axes([.645,.125,.332,.315]); axes=[ax1,ax2,ax3,ax4]
for ax in axes:
 ax.set_axisbelow(True); ax.grid(True,which='major',color='#D4D9DE',lw=.38,alpha=.8); ax.tick_params(pad=2)
 for spine in ax.spines.values():spine.set_color('#4E4E4E')

def title(ax,letter,txt):
 ax.set_title(r'$\mathbf{('+letter+')}$ '+txt,loc='left',pad=4)
# (a) combine the six measured spectra; each curve a median of 3 seeds.
for rows,n,ls in [(long,256,'-'),(large,1000,'--')]:
 for mode in modes:
  v=np.array([x['final']['sigma'] for x in rows if x['mode']==mode]);assert v.shape==(3,n)
  v=v/v[:,0,None]; x=np.arange(1,n+1)/n
  # Only shrinkage needs a seed range; other curves nearly coincide.
  if mode=='dense_shrink':
   ax1.fill_between(x,np.maximum(v.min(0),1e-15),np.maximum(v.max(0),1e-15),color=colors[mode],alpha=.13,lw=0)
  ax1.plot(x,np.maximum(np.median(v,axis=0),1e-15),color=colors[mode],ls=ls,lw=.9,zorder=3 if mode=='dense_shrink' else 2,marker='o' if mode=='dense_plain' and n==256 else None,markevery=max(1,n//8),ms=2.0,mfc='white',mew=.55)
 for xx in [200/n]:ax1.axvline(xx,ls=':',color='.55',lw=.55,zorder=1)
ax1.set(xlim=(0,1.015),ylim=(4e-16,3),yscale='log',xticks=[0,.5,1],yticks=[1,1e-5,1e-10,1e-15],xlabel='Normalized index $i/n$',ylabel=r'$\sigma_i/\sigma_1$'); ax1.minorticks_off()
ax1.legend(handles=[Line2D([],[],c=DARK,ls='-',label=r'$256,\ 200$'),Line2D([],[],c=DARK,ls='--',label=r'$1000,\ 60$')],title=r'$(n,\mathrm{steps})$',title_fontsize=6.4,loc='lower left',bbox_to_anchor=(.012,.025),frameon=False,borderpad=0,handlelength=1.9,handletextpad=.4,labelspacing=.23)
title(ax1,'a','Weight spectra')
# Shared training-mode key, covering (a,b).
fig.legend(handles=[Line2D([],[],c=BLUE,marker='o',ms=2,mfc='white',mew=.55,label='No penalty'),Line2D([],[],c=ORANGE,label='Weight decay'),Line2D([],[],c=MAGENTA,label='Decay + shrinkage')],loc='upper center',bbox_to_anchor=(.54,.997),ncol=3,frameon=False,handlelength=1.3,handletextpad=.32,columnspacing=.8,borderaxespad=.05)
# (b) multi-rank output approximation curves, across all controlled dense runs.
# Curves connect measured ranks only. Bands are observed seed/configuration ranges.
ratios=[]; sweep=[]
for rows,n,steps,ls,marker in [(ctrl,256,60,':','o'),(long,256,200,'-','s'),(large,1000,60,'--','^')]:
 base={(r['seed'],r['coupling'],r['scale']):r for r in rows if r['mode']=='dense_plain'}
 for mode in modes:
  rr=[r for r in rows if r['mode']==mode]; ranks=[4,20,200]
  vals=np.array([[next(t['rmse'] for t in r['truncation'] if t['rank']==rank) for rank in ranks] for r in rr]); assert (vals>0).all()
  mean=vals.mean(0)
  if mode=='dense_shrink':
   ax2.fill_between(ranks,vals.min(0),vals.max(0),color=colors[mode],alpha=.12,lw=0)
  ax2.plot(ranks,mean,c=colors[mode],ls=ls,lw=.85,marker=marker,ms=2.7,mfc='white' if mode=='dense_plain' else colors[mode],mew=.55,zorder=4 if mode=='dense_plain' else 3)
  sweep.append(dict(n=n,steps=steps,mode=mode,ranks=ranks,samples=len(rr),means=mean.tolist(),minimum=vals.min(0).tolist(),maximum=vals.max(0).tolist()))
  if mode!='dense_plain':
   for r in rr:
    b=base[(r['seed'],r['coupling'],r['scale'])]
    e=lambda a:next(t['rmse'] for t in a['truncation'] if t['rank']==4)
    ratios.append(dict(n=n,steps=steps,seed=r['seed'],coupling=r['coupling'],scale=r['scale'],mode=mode,rank_ratio=r['final']['effective_rank']/b['final']['effective_rank'],rmse_ratio=e(r)/e(b)))
ax2.set(xscale='log',yscale='log',xlim=(3.2,245),ylim=(1e-10,8),xticks=[4,20,200],yticks=[1,1e-3,1e-6,1e-9],xlabel='Truncation rank $r$',ylabel='Output RMSE');ax2.set_xticks([4,20,200],labels=['4','20','200']);ax2.minorticks_off()
ax2.legend(handles=[Line2D([],[],c=DARK,ls=ls,marker=m,mfc='white',ms=2.6,mew=.55,label=l) for ls,m,l in [(':','o','256, 60'),('-','s','256, 200'),('--','^','1000, 60')]],title=r'$(n,\mathrm{steps})$',title_fontsize=6.4,loc='lower left',bbox_to_anchor=(.015,.018),frameon=False,borderpad=0,handlelength=1.7,handletextpad=.35,labelspacing=.22)
title(ax2,'b','Truncation accuracy')
# (c) 324 paired comparisons, not summary bars. Exact empirical distributions.
local=[]
for q,c,ls in [(4,BLUE,'-'),(5,GREEN,'--'),(9,MAGENTA,'-.')]:
 rr=[r for r in checks if r['q']==q]; assert len(rr)==108
 raw=np.array([r['augmented_error'] for r in rr]); frozen=np.array([r['freeze_error'] for r in rr]); assert (frozen>0).all() and (raw>0).all()
 ratio=raw/frozen; s=np.sort(ratio); y=np.arange(1,len(s)+1)/len(s)
 ax3.step(np.r_[.035,s,2e4],np.r_[0,y,1],where='post',c=c,ls=ls,lw=1.0,label=rf'$q={q}$')
 local.append(dict(q=q,n=len(s),median_augmented=float(np.median(raw)),median_frozen=float(np.median(frozen)),wins=int((raw<frozen).sum()),median_ratio=float(np.median(ratio))))
ax3.axvspan(.035,1,color='#E6F1EA',alpha=.65,lw=0);ax3.axvline(1,c=GRAY,ls=':',lw=.8)
ax3.set(xscale='log',xlim=(.035,2e4),ylim=(0,1.035),xticks=[.1,1,10,100,1000,10000],yticks=[0,.25,.5,.75,1],xlabel=r'Error ratio $e_q/e_{\rm fr}$',ylabel='Empirical CDF');ax3.set_xticks([.1,1,10,100,1000,10000],labels=[r'$10^{-1}$','1',r'$10^1$',r'$10^2$',r'$10^3$',r'$10^4$']);ax3.minorticks_off();ax3.legend(loc='lower right',frameon=False,borderpad=.15,handlelength=1.4,labelspacing=.25,handletextpad=.35)
title(ax3,'c','Local surrogate error')
# (d) all eight truncation/retraction configurations, using like-for-like means.
# The abscissa is the spectral upper bound and the ordinate the sampled maximum.
# Pair fixed/centered values; do not imply per-seed uncertainty from aggregate records.
for row in tr:
 a,b=row['op_bound'],row['centered_bound']; u,v=row['raw_max'],row['centered_max']; marker=({'dense':{100:'o',1000:'^'},'DLR':{100:'s',1000:'D'}}[row['kind']][row['n']])
 ax4.plot([a,b],[u,v],c='#8C939A',lw=.55,zorder=2)
 ax4.scatter(a,u,s=16,marker=marker,c=BLUE,edgecolors='white',lw=.45,zorder=4)
 ax4.scatter(b,v,s=16,marker=marker,facecolors='white',edgecolors=MAGENTA,lw=.85,zorder=4)
ax4.plot([8e-10,.045],[8e-10,.045],c=GRAY,ls='--',lw=.7,zorder=1)
ax4.set(xscale='log',yscale='log',xlim=(7e-10,60),ylim=(8e-15,.045),xticks=[1e-8,1e-4,1],yticks=[1e-12,1e-8,1e-4],xlabel='Spectral error bound',ylabel='Sampled max. error');ax4.minorticks_off()
ax4.text(1.6e-8,2.5e-7,r'$e=b$',color=GRAY,fontsize=6.4,rotation=34)
ax4.annotate('DLR',xy=(20.7375455048548,.011936282715131105),xytext=(.52,.89),textcoords='axes fraction',ha='left',va='center',fontsize=6.4,arrowprops={'arrowstyle':'-','color':'.45','lw':.45,'shrinkA':1,'shrinkB':2})
ax4.annotate(r'$r=4$',xy=(14.801399763064268,.0004969217031979648),xytext=(.61,.60),textcoords='axes fraction',ha='left',va='center',fontsize=6.4,arrowprops={'arrowstyle':'-','color':'.45','lw':.45,'shrinkA':1,'shrinkB':2})
ax4.text(.52,.22,r'$r=20$',ha='left',va='bottom',transform=ax4.transAxes,fontsize=6.4,color=DARK)
ax4.text(.05,.15,r'$r=50$',ha='left',va='bottom',transform=ax4.transAxes,fontsize=6.4,color=DARK)
ax4.legend(handles=[Line2D([],[],c=BLUE,marker='o',ls='',ms=3.6,label='Fixed'),Line2D([],[],c=MAGENTA,marker='o',mfc='white',ls='',ms=3.6,label='Centered')],loc='upper left',bbox_to_anchor=(.012,.99),frameon=True,facecolor='white',edgecolor='none',framealpha=1,handlelength=.8,handletextpad=.35,borderpad=.1,labelspacing=.22)
title(ax4,'d','Truncation bounds')
fig.savefig(out/'figure_1_low_rank_approximation.pdf');fig.savefig(out/'figure_1_low_rank_approximation.png',dpi=600);plt.close(fig)
# Independent reconstruction record, not intended as manuscript text.
report=dict(sources={'record_sha256':{read(k)[0]:digest(read(k)[1]) for k in ['t17/dense256.json','t17/long256.json','t17/dense1000.json','t20/task20_summary.json','checkpoint01_validation.json']},'records':['t17/dense256.json','t17/long256.json','t17/dense1000.json','t20/task20_summary.json','checkpoint01_validation.json']},spectral_curves=6,paired_rank_accuracy=ratios,rank_sweep=sweep,local=local,truncation=tr,width_mm=W*25.4,height_mm=3.05*25.4)
(out/'figure_1_data_audit.json').write_text(json.dumps(report,indent=2))
