"""Reproduce the revised scene summaries and plots from released numerical records.
Usage: python reproduce.py [output-directory]. No model or dataset access.
Dependencies: numpy, pandas, matplotlib. All paired changes in percentage points.
"""
from pathlib import Path
import numpy as np, pandas as pd, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib import font_manager
source=Path(__file__).resolve().parent
out=Path(sys.argv[1]) if len(sys.argv)>1 else source/'reproduced'
out.mkdir(parents=True, exist_ok=True)
def written(stem):
 d=pd.read_csv(source/(stem+'.csv'),float_precision='round_trip')
 return d.loc[d.stage=='redecoded'].copy()
g=written('T24_scene_gains')
d={}
for mode in ('hidden','full'):
 t=g[g.target_mode==mode].pivot(index='scene',columns='strength',values='ideal_minus_control_gain_pp').sort_index()
 assert (t.count()==49).all()
 t=t.dropna()
 assert len(t)==49
 idx=np.random.default_rng(2026).integers(0,len(t),(50000,len(t)))
 den=t[0].values[idx].mean(1)
 for s in t.columns:
  samples=100*t[s].values[idx].mean(1)/den
  lo,hi=np.quantile(samples,[.025,.975])
  d[(mode,s)]=(len(t),t[s].mean(),100*t[s].mean()/t[0].mean(),lo,hi,(t[s]<t[0]).sum())
  if s==.2:print(mode,s,d[mode,s])
summary=pd.DataFrame.from_dict(d,orient='index',columns=['n','gain_pp','ratio_percent','low','high','lower_than_zero_strength_n'])
summary.index=pd.MultiIndex.from_tuples(summary.index,names=['target_mode','strength'])
summary.to_csv(out/'joint_gain.csv')
a=written('T14_scene_seed_metrics').pivot(index=['scene','seed'],columns=['configuration','metric'],values='value_percent')
b=written('T34_scene_seed_metrics').set_index(['scene','seed','configuration']).drop(columns=['stage']).unstack().swaplevel(0,1,axis=1)
def delta(x,first,base,metric):
 p=(x[first,metric]-x[base,metric]).unstack('seed')
 assert p.shape[1]==3
 return p.dropna().mean(axis=1)
u='HYB2';r='M1_post';h='NG_hold_cv';post='PAL_post'
ret='retained_iou';chg='changed_iou';fo='stale_false_occupied'
conf=pd.concat([delta(a,u,r,ret),delta(a,u,h,chg),delta(a,u,h,fo),delta(a,u,r,chg)],axis=1)
conf.columns=['ret_vs_redenoise','chg_vs_hold','fo_vs_hold','chg_vs_redenoise']
conf.to_csv(out/'joint_confirmation.csv')
ok=(conf.iloc[:,0]>0)&(conf.iloc[:,1]>0)
print('confirmation',len(conf),ok.sum(),conf.fo_vs_hold.count(),(ok&(conf.fo_vs_hold<0)).sum(),(conf.chg_vs_redenoise< -2).sum())
assert (len(conf),ok.sum(),conf.fo_vs_hold.count(),(ok&(conf.fo_vs_hold<0)).sum(),(conf.chg_vs_redenoise< -2).sum())==(99,88,95,84,12)
planes=[conf.iloc[:,:2].dropna()]
for base,n in [('PAL_pre_free',46),('PAL_pre_pinned',38)]:
 v=pd.concat([delta(b,post,base,chg),delta(b,post,base,fo)],axis=1)
 v.columns=['chg_pp','fo_pp']
 v.to_csv(out/('joint_vs_'+base+'.csv'))
 v=v.dropna()
 assert len(v)==48 and ((v>0).all(axis=1)).sum()==n
 planes.append(v)
print([np.round(np.stack([p.min().values,p.max().values]),2).tolist() for p in planes])
plt.rcParams.update({'pdf.fonttype':42,'font.family':'Arial' if any(a.name=='Arial' for a in font_manager.fontManager.ttflist) else 'DejaVu Sans','font.size':7.25,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#95a1ad','axes.linewidth':.5,'axes.labelcolor':'#223650','text.color':'#23364a','xtick.color':'#37495c','ytick.color':'#37495c','xtick.major.size':2,'ytick.major.size':2,'xtick.major.pad':2,'ytick.major.pad':2})
blue='#226fbc'; orange='#c46021';grey='#95a4b2'
def zero(ax,dim):
 (ax.axvline if dim=='x' else ax.axhline)(0,color='#647581',lw=.75,ls=(0,(3,2.5)),zorder=1)
def output(fig,key):
 fig.canvas.draw()
 for text in fig.findobj(matplotlib.text.Text):
  if not text.get_visible() or not text.get_text() or text.axes is None:continue
  b=text.get_window_extent()
  if b.width*b.height and not (b.xmin>0 and b.ymin>0 and b.xmax<fig.bbox.xmax and b.ymax<fig.bbox.ymax):print('Check margin',key,text.get_text(),b)
 fig.savefig(out/(key+'.pdf'))
 fig.savefig(out/(key+'.png'),dpi=420)
 plt.close(fig)
fig=plt.figure(figsize=(7.16,1.94),dpi=160)
for j,(frame,head,xlab,ylab) in enumerate(zip(planes,['(a) Confirmation · two baselines','(b) Development · post − released','(c) Development · post − pinned'],['Δ Retained vs. Re-denoise+CV (pp)','Δ Changed IoU (pp)','Δ Changed IoU (pp)'],['Δ Changed vs. Hold+CV (pp)','Δ False occupancy (pp)','Δ False occupancy (pp)'])):
 ax=fig.add_axes([.075+.332*j,.24,.245,.568])
 x,y=frame.values.T;ok=(x>0)&(y>0)
 color=blue if j==0 else orange
 for side in ['x','y']:zero(ax,side)
 ax.set_xlabel(xlab,labelpad=2,fontsize=7.25);ax.set_ylabel(ylab,labelpad=2,fontsize=7.25)
 ax.xaxis.set_major_locator(MaxNLocator(nbins=5,steps=[1,2,2.5,5,10]));ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
 ax.scatter(x[~ok],y[~ok],s=11,facecolors='white',edgecolors='#38495b',lw=.7,zorder=3)
 ax.scatter(x[ok],y[ok],s=11,facecolors=color,edgecolors='white',lw=.24,alpha=.85,zorder=2)
 ax.margins(.085,.10)
 ax.text(0,1.18,head,ha='left',va='bottom',fontsize=7.85,fontweight='bold',transform=ax.transAxes)
 ax.text(0,1.035,f'{ok.sum()}/{len(x)} '+('gain on both comparisons' if j==0 else 'gain IoU with more ghosts'),transform=ax.transAxes,fontsize=7.1,va='bottom',color=color)
output(fig,'Fig9')
fig=plt.figure(figsize=(7.16,1.39),dpi=180)
df=written('T34_paired_comparisons').set_index(['comparison','metric'])
for j,(metric,title,lim,ticks) in enumerate([(ret,'Retained IoU ↑',(-1.7,.45),[-1.5,-1,-.5,0]),(chg,'Changed IoU ↑',(-1,17),[0,5,10,15]),('stale_false_free','False-free rate ↓',(-21,1),[-20,-15,-10,-5,0]),(fo,'False-occupied rate ↓',(-1,18),[0,5,10,15])]):
 ax=fig.add_axes([.131+.219*j,.183,.196,.622])
 ax.set_title(title,pad=5,fontsize=8.2,fontweight='bold')
 zero(ax,'x')
 ax.set(xlim=lim,xticks=ticks,ylim=(-.32,1.82),yticks=[1,0],yticklabels=['Post − released','Post − pinned'] if j==0 else [])
 ax.tick_params(axis='y',length=0)
 ax.spines['left'].set_visible(False)
 for i,base in enumerate(['PAL_pre_free','PAL_pre_pinned']):
  rec=df.loc[('PAL_post-'+base,metric)]
  v,l,h=rec['mean'],rec.lo,rec.hi
  y=1-i
  c=orange if j==3 else blue
  ax.errorbar(v,y,xerr=np.array([[v-l],[h-v]]),color=c,fmt='o',ms=4,elinewidth=1.15,capsize=2.25,capthick=.9,zorder=3)
  label=f'{v:+.1f} [{l:.1f}, {h:.1f}]'.replace('-','−')
  if i==1 and j==0:label=f'{v:+.2f} [{l:.2f}, {h:.2f}]'.replace('-','−')
  tx=[-.86,8.8,-10.8,9.25][j]
  ax.text(tx,y+.24,label,fontsize=7.1 if (i==1 and j==0) else 7.3,ha='center',va='bottom',color='#243c54',bbox=dict(facecolor='white',edgecolor='none',pad=.25))
output(fig,'Fig7')
