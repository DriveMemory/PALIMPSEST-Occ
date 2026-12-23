"""Reproduce the secondary contrasts from archived scores. Run with Python 3, NumPy, and pandas."""
import json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent
for row in pd.read_csv(root/'index.csv').itertuples():
    assert hashlib.sha256((root/row.filename).read_bytes()).hexdigest()==row.sha256, row.filename
def table(item):
    return pd.read_csv(root/(item+'.csv'))
def draws(n):
    return np.random.Generator(np.random.PCG64(2026)).integers(0,n,(50000,n))
def ci(x):
    return np.percentile(x,[2.5,97.5]).tolist()
def losses(per_scene):
    frame=per_scene.sort_index().dropna()
    idx=draws(len(frame))
    ans={'scenes':len(frame)}
    replicates={}
    for name in ['hidden','full']:
        low,high=frame[[name+'_0',name+'_02']].to_numpy().T
        denom=low[idx].mean(1)
        assert (denom>0).all()
        replicates[name]=100*(1-high[idx].mean(1)/denom)
        ans[name]=dict(gain0=low.mean(),gain02=high.mean(),loss_percent=100*(1-high.mean()/low.mean()),
                       ci=ci(replicates[name]),decline=int((low>high).sum()))
    ans['loss_hidden_minus_full_pp']=dict(mean=ans['hidden']['loss_percent']-ans['full']['loss_percent'],
                                         ci=ci(replicates['hidden']-replicates['full']))
    return ans
g=table('T24_scene_gains')
g=g[(g.stage=='redecoded')&g.strength.isin([0,.2])].copy()
g['key']=g.target_mode+'_'+g.strength.map({0:'0',.2:'02'})
out={'fig3_pooled':losses(g.pivot(index='scene',columns='key',values='ideal_minus_control_gain_pp'))}
e=table('T24_event_sensitivity')
assert e.shape==(615,12) and not e.duplicated(['scene','event_id','seed']).any()
assert e.groupby(['scene','event_id']).hidden_voxels.nunique().eq(1).all()
whole=e.hidden_voxels==640000
for s in ['0','02']:
    assert np.allclose(e.loc[whole,'hidden_'+s],e.loc[whole,'full_'+s],equal_nan=True)
    for m in ['hidden','full']:
        e[m+'_'+s]-=e['control_'+s]
res=dict(n=len(e),missing=int(e.isna().any(axis=1).sum()),zero_region=int((e.changed_voxels==0).sum()))
for name,a in [('all',e),('partial',e[~whole]),('whole',e[whole])]:
    groups=['scene','event_id']
    v=a.dropna().groupby(groups).filter(lambda x:set(x.seed)=={0,1,2})
    res[name]=losses(v.groupby(groups)[['hidden_0','hidden_02','full_0','full_02']].mean().groupby('scene').mean())
    res[name].update(raw_events=len(a)//3,complete_events=len(v)//3)
out['T24_event_sensitivity']=res
def values(sample,metric):
    data=table(sample+'_scene_seed_metrics')
    data=data[data.stage=='redecoded'].copy()
    if sample=='T22c':
        data['configuration']+='_'+data['group']
    if sample!='T34':
        data=data[data.metric==metric]
        field='value_percent' if sample=='T14' else 'value'
    else:
        field=metric
    return data.pivot(index=['scene','seed'],columns='configuration',values=field).sort_index()
def paired(sample,metric,terms):
    raw=values(sample,metric)
    d=sum(weight*raw[col] for col,weight in terms.items()).unstack('seed')
    assert list(d.columns)==[0,1,2]
    return d.dropna().mean(axis=1).sort_index()
def estimate(x):
    a=x.to_numpy()
    return dict(n=len(a),mean=a.mean(),ci=ci(a[draws(len(a))].mean(1)))
out['contrasts_pp']={}
for name,key,terms in [
    ('pinned-released','T34',dict(PAL_pre_pinned=1,PAL_pre_free=-1)),
    ('P-R pred minus gt','T22c',dict(HYB2_pred=1,M1_post_pred=-1,HYB2_gt=-1,M1_post_gt=1))]:
    out['contrasts_pp'][name]={metric:estimate(paired(key,metric,terms)) for metric in
                              ['retained_iou','changed_iou','stale_false_free','stale_false_occupied']}
ret=paired('T14','retained_iou',dict(HYB2=1,M1_post=-1))
def intersection(baseline,threshold):
    ch=paired('T14','changed_iou',{'HYB2':1,baseline:-1})
    d=pd.concat([ret,ch],axis=1).dropna()>threshold
    m=d.sum().to_list()
    return dict(n=len(d),marginal=m,joint=int(d.all(axis=1).sum()),lower_bound=max(sum(m)-len(d),0))
out['fig9']=dict(two_references={str(i):intersection('NG_hold_cv',i) for i in [0,1,2,5,10]},same_R=intersection('M1_post',0))
t=table('T14_branch_label_counts')
t=t[t.configuration=='HYB2']
out['routing']={}
for name,u in [('all',t),('some_nonfree',t[(t.h_label!=17)|(t.c_label!=17)])]:
    n=int(u.voxel_frames.sum())
    k=int(u.loc[u.selected_branch=='revision','voxel_frames'].sum())
    out['routing'][name]=dict(n=n,k=k,percent=100*k/n)
folder=root/'reproduced'
folder.mkdir(exist_ok=True)
(folder/'sensitivity.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf8')
print('Tables S15 and S16, pinning, camera-source interaction, and routing in reproduced/sensitivity.json.')
