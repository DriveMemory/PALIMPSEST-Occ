"""Verify the pose study from archived data. Only aggregate and scene-level scores are used.
The cross-policy intersection filters are unavailable for 126 exploratory summaries.
Python 3.10+, NumPy, pandas. See README.md for units and eligibility.
"""
from pathlib import Path
import json, re, hashlib, csv
from functools import lru_cache
import numpy as np, pandas as pd
if not __debug__: raise SystemExit("Run without the -O flag to enable checks.")
A=Path(__file__).resolve().parent
B='T67_'
F=''
O=A/'reproduced'/'pose'
O.mkdir(parents=True,exist_ok=True)
rd=lambda prefix,t:pd.read_csv(A/(prefix+t+'.csv'),float_precision='round_trip',encoding='utf-8-sig')
meta={}
for row in csv.DictReader((A/'index.csv').read_text(encoding='utf-8-sig').splitlines()):
 assert hashlib.sha256((A/row['filename']).read_bytes()).hexdigest()==row['sha256']
pr=json.loads((A/'pose_protocol.json').read_text(encoding='utf8'))
raw=rd(B,'raw_index')
assert len(raw)==raw.sha256.nunique()==600 and set(map(tuple,raw[['arm','scene','seed']].values))==set(tuple(z[:3]) for z in pr['jobs'])
assert raw.parameter_sha.nunique()==1
meta['runs']=raw.groupby('arm')[['frames','samples','steps']].sum().to_dict('index')
meta['primary']=pr['primary']
meta['expected_branches']=len(rd(B,'midpoint_values').query("condition=='Causal'"))*6
assert raw.steps.sum()==288690 and meta['expected_branches']==3690
print('integrity',meta['runs'])
D=rd(B,'scene_seed_metrics'); assert not D.duplicated(['scene','seed','method']).any() and len(D)==1200
def curves(x):return {m:g.set_index(['scene','seed']).drop(columns='method').sort_index() for m,g in x.groupby('method')}
T=curves(D);T['O_Hold']=T['Hold'];S=curves(rd(F,'T66_scene_seed_metrics'))
def same(a,b):
 assert a.index.equals(b.index)
 np.testing.assert_allclose(a.values,b.values,rtol=0,atol=1e-8,equal_nan=True)
 return int(a.notna().sum().sum())
meta['crossmatch']={}
for c,o in [('O_PAL','HYB2'),('O_ReD','M1_post'),('O_Anchor','A1'),('Hold','NG_hold_cv')]:
 n=0
 for m in S[o]:
  col=m.replace('future_all_','global_17class_').replace('future_dynamic_','global_dynamic_')
  if col in T[c] and (c!='Hold' or re.match('redecoded|pre_patch',col)):
   n+=same(T[c][col],S[o][m])
 meta['crossmatch'][c]=n
print('historical per-cell comparisons',meta['crossmatch'])
@lru_cache(None)
def indices(n,nrep):return np.random.default_rng(2026).integers(n,size=(nrep,n))
def dist(x,nrep=1000):
 x=np.asarray(x);d=x[indices(len(x),nrep)].mean(axis=1)
 return np.r_[x.mean(),np.percentile(d,[2.5,97.5])]
audit=[]
def verify(group,key,observed,expected):
 a=np.array(observed,dtype=float);b=np.array(expected,dtype=float)
 assert a.shape==b.shape
 e=float(np.max(np.abs(a-b))) if len(a) else 0.
 audit.append(dict(group=group,comparison=str(key),maxerr=e,fields=len(a),pass_check=bool(np.allclose(a,b,rtol=0,atol=1e-8,equal_nan=True))))
def verify_row(group,key,v,r):
 v=v.dropna();s=v.groupby('scene',sort=True).mean()
 x=[*dist(s.values),len(s),len(v),*v.groupby('seed').mean().values]
 y=[r['mean'],r.low,r.high,r.scenes,r.pairs,r.seed0,r.seed1,r.seed2]
 if 'win' in r.index:
  sg=-1 if 'stale_false' in r.metric else 1;z=sg*s
  x.extend([(z>0).sum(),(z==0).sum(),(z<0).sum()])
  y.extend([r.win,r.tie,r.loss])
 verify(group,key,x,y)
for f in ['causal_summary_metrics','causal_paired_comparisons','causal_vs_oracle_paired','causal_interaction_effects']:
 for _,r in rd(B,f).iterrows():
  m=r.metric
  if 'method' in r: v=T[r.method][m];key=(r.method,m)
  elif 'baseline' in r:
   m='redecoded_'+m;k=r.baseline
   c=T['PAL'][m]-T[k][m];o=T['O_PAL'][m]-T['O_'+k][m]
   v=c-o;key=(k,m)
   for label,value in [('C',c),('O',o),('PAL_C',T['PAL'][m]),('PAL_O',T['O_PAL'][m]),('base_C',T[k][m]),('base_O',T['O_'+k][m])]:
    common=value[v.notna()]
    verify('interaction_parts',(*key,label),[*dist(common.groupby('scene').mean().values),*common.groupby('seed').mean().values],[r[label+'_'+j] for j in ['mean','low','high','seed0','seed1','seed2']])
  else:v=T[r.left][m]-T[r.right][m];key=(r.left,r.right,m)
  verify_row(f,key,v,r)
ff=rd(B,'causal_regional_future_paired')
unavailable=ff.kind.eq('intersection')&ff.right.str.startswith('O_')
meta['unavailable_intersection_rows']=int(unavailable.sum())
for _,r in ff[~unavailable].iterrows():
 def series(m):
  v=T[m][('' if m.startswith('O_') else r.kind+'_')+r.metric]
  if r.rule=='complete3': v=v.where(v.groupby('scene').transform('count')==3)
  return v
 left,right=series(r.left),series(r.right)
 v=left-right
 common=v.notna()
 def avg(a):return a.groupby('scene').mean().mean()
 verify('forecast_levels',(r.kind,r.rule,r.left,r.right,r.metric),[avg(left[common]),avg(right[common])],[r.paired_left,r.paired_right])
 verify_row('forecast',(r.kind,r.rule,r.left,r.right,r.metric),v,r)
for _,r in rd(B,'causal_pose_error_stats').iterrows():
 p=rd(B,'pose_unique');assert not p.duplicated(['scene','frame','delta']).any()
 cond={'updates':p.frame.gt(3),'bootstrap':p.frame.eq(3),'all':p.frame.ge(3)}[r.group]
 v=p.loc[cond&(p.delta==2*r.horizon),r.metric]
 verify('pose',(r.group,r.horizon,r.metric),[len(v),v.mean(),v.median(),v.quantile(.95)],[r.n,r['mean'],r['median'],r.p95])

W=rd(B,'washout_scene_gains');W0=rd(F,'T24_scene_gains')
for (protocol,target),g in W.groupby(['protocol','target']):
 g=g.sort_values('scene');x=g.iloc[:,3:].to_numpy()
 if protocol=='pooled':
  for st,i in [(0,2),(.2,3)]:
   y=W0.loc[(W0.stage=='redecoded')&(W0.target_mode==target)&W0.strength.eq(st)].dropna().sort_values('scene')
   assert y.scene.tolist()==g.scene.tolist()
   verify('original_washout_scene',(target,st),x[:,i],y.ideal_minus_control_gain_pp)
 boot=x[indices(len(g),50000)].mean(1)
 def loss(a):return 100*(1-a[...,1::2]/a[...,::2])
 def compute(a):
  y=loss(a);return [np.r_[a[:2],y[0]],np.r_[a[2:],y[1]],np.r_[a[:2]-a[2:],y[0]-y[1]]]
 for lab,vals,bb in zip(['Causal','Oracle','Causal-Oracle'],compute(x.mean(0)),[loss(boot)[:,0],loss(boot)[:,1],loss(boot)[:,0]-loss(boot)[:,1]]):
  r=rd(B,'causal_washout_summary').query('protocol==@protocol and target==@target and condition==@lab').iloc[0]
  gains={'Causal':boot[:,:2],'Oracle':boot[:,2:],'Causal-Oracle':boot[:,:2]-boot[:,2:]}[lab]
  verify("gain_ci",(protocol,target,lab),np.percentile(gains,[2.5,97.5],axis=0).T.ravel(),[r.G0_low,r.G0_high,r.G02_low,r.G02_high])
  verify('washout',(protocol,target,lab),[*vals,*np.percentile(bb,[2.5,97.5]),len(x)],[r.G0,r.G02,r.loss,r.low,r.high,r.scenes])

P=rd(B,'causal_interaction_effects')
primary=P.loc[P.primary]
assert len(primary)==1 and primary.iloc[0].baseline=='ReD' and primary.iloc[0].metric=='retained_iou'
assert (raw.groupby('arm').size()==150).all()
assert meta['unavailable_intersection_rows']==126
print(primary[['baseline','metric','mean','low','high','scenes','pairs']].to_string(index=False))
a=pd.DataFrame(audit);a.to_csv(O/'verification.csv',index=False,encoding='utf-8-sig')
meta['counts']=a.groupby('group').agg(rows=('group','size'),passed=('pass_check','sum'),fields=('fields','sum'),maxerr=('maxerr','max')).to_dict('index')
print(a.groupby('group').pass_check.agg(['size','sum']))
print(a[~a.pass_check].head(6))

(O/'audit.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2,default=float),encoding='utf8')
assert a.pass_check.all()

read=lambda s:rd(B,s)
meta={}
D=read("scene_seed_metrics")
T={m: d.set_index(['scene','seed']).sort_index() for m,d in D.groupby('method')}
T['O_Hold']=T['Hold']
Y=read('interaction_keys')
assert not Y.duplicated(['scene','seed','baseline','metric']).any()
for (m,k),d in Y.groupby(['baseline','metric']):
    col='redecoded_'+k
    c=T['PAL'][col]-T[m][col]
    o=T['O_PAL'][col]-T['O_'+m][col]
    a=pd.concat([c,o,c-o],axis=1).dropna()
    z=d.set_index(['scene','seed']).sort_index()[['causal_gap','oracle_gap','interaction']]
    assert a.index.equals(z.index)
    np.testing.assert_allclose(a.to_numpy(),z.to_numpy(),atol=1e-10,rtol=0)
meta['four_way_keys']=len(Y)
G=read('washout_scene_gains')
F=read('midpoint_values')
assert not F.duplicated(['scene','midpoint','seed','condition']).any()
assert (F.groupby(['scene','midpoint']).size()==6).all()
assert len(F)==1230
F['complete']=F.iloc[:,5:11].notna().all(axis=1)
F=F[F.groupby(['scene','midpoint']).complete.transform('all')].copy()
for protocol,dd in [('all',F),('partial',F[~F.dropout]),('dropout',F[F.dropout])]:
    meta[protocol]={'events':len(dd)//6, 'scenes':dd.scene.nunique(), 'compared':0}
    for target in ['full','hidden']:
        ref=G[(G.protocol==protocol)&(G.target==target)].set_index('scene').sort_index()
        for cond,prefix in [('Causal','causal'),('Oracle','oracle')]:
            df=dd[dd.condition==cond]
            for short,full in [('0','0'),('2','02')]:
                tmp=(df[target+short]-df['control'+short]).groupby(df.scene).mean()
                x=ref[prefix+full]
                assert tmp.index.equals(x.index)
                np.testing.assert_allclose(tmp.values,x.values,rtol=0,atol=1e-10)
                meta[protocol]['compared']+=len(tmp)
for m,f in read('causal_branch_routing_counts').groupby('method'):
    q=f.set_index(['group','item'])['count']
    z=['Free','Static','Dynamic']
    arr=np.array([[q.loc['matrix',x+'_'+y] for y in z] for x in z])
    assert (f.hidden==arr.sum()).all() and (f.either_occupied==arr.sum()-arr[0,0]).all()
    assert q.loc['route','held']==arr[:2,:2].sum()
    assert q.loc['route','candidate']==arr.sum()-arr[:2,:2].sum()
    assert q.loc['vs_held','add']==arr[2,0] and q.loc['vs_held','clear']==arr[0,2]
    np.testing.assert_allclose(f.percent,100*f['count']/f.hidden,rtol=0,atol=1e-10)
    np.testing.assert_allclose(f.percent_occupied,100*f.count_occupied/f.either_occupied,rtol=0,atol=1e-10)
    meta[m]={'row':'candidate','column':'held','order':z,'matrix':arr.tolist()}
(O/'key_checks.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
print('Four-way keys',meta['four_way_keys'],'event-equal fields',sum(meta[k]['compared'] for k in ('all','partial','dropout')))
