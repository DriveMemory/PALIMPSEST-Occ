"""Reproduce the exploratory four-strategy comparison and check paired forecast eligibility."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
out = root/'reproduced'
out.mkdir(exist_ok=True)
def read(name):
    return pd.read_csv(root/(name+'.csv'), float_precision='round_trip')

def emit(name, rows):
    result = pd.DataFrame(rows)
    result.to_csv(out/(name+'.csv'), index=False, float_format='%.14g')
    if (root/(name+'.csv')).is_file():
        pd.testing.assert_frame_equal(read(name), result, check_exact=False, atol=1e-10, rtol=1e-10)

def interval(v, n=1000):
    ids = np.random.default_rng(2026).integers(len(v),size=(n,len(v)))
    return np.percentile(np.asarray(v)[ids].mean(axis=1), [2.5,97.5])

p = read('T66_scene_seed_metrics').set_index(['scene','seed','method']).sort_index()
arms = ['C1_post','M1_post','A1','HYB2']
stats = []
for metric in ['retained_iou','changed_iou','changed_miou','stale_false_free','stale_false_occupied']:
    matrix = p['redecoded_'+metric].unstack()[arms].dropna()
    assert (matrix.groupby(level=0).size()==3).all()
    x = matrix.groupby(level=0).mean()
    a,b,c,d = [x[k] for k in arms]
    for name, values in [('denoising_without_selector',b-a),('denoising_with_selector',d-c),
                          ('difference_of_increments',(d-c)-(b-a))]:
        lo,hi = interval(values,50000)
        stats.append(dict(metric=metric,contrast=name,n=len(x),mean=values.mean(),low=lo,high=hi))
emit('strategy_contrasts',stats)

w = p.redecoded_changed_iou.unstack()[['HYB2','A1','NG_hold_cv']].dropna()
both = (w.HYB2-w.A1).unstack().dropna()
d = both.mean(axis=1)
loo = (d.sum()-d)/(len(d)-1)
base = (w.A1-w.NG_hold_cv).groupby(level=0).mean()
full = (w.HYB2-w.NG_hold_cv).groupby(level=0).mean()
assert d.index.equals(base.index) and len(d)==49
info=dict(positive_means=int((d>0).sum()),negative_means=int((d<0).sum()),
          all_positive=int((both.min(axis=1)>0).sum()), all_negative=int((both.max(axis=1)<0).sum()),
          mixed=int(((both.min(axis=1)<0)&(both.max(axis=1)>0)).sum()),
          leave_one_out_min=loo.min(),leave_one_out_max=loo.max(),bypass_gain=base.mean(),
          full_gain=full.mean(),fraction_of_mean_gain=base.mean()/full.mean())
(out/'development_detail.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')

forecast = []
def validate(tag, key, v, n, ref):
    pairs = v.unstack().sort_index()
    valid = pairs.mean(axis=1).dropna()
    complete = pairs.dropna().mean(axis=1)
    use = complete if tag=='T18_F' else valid
    assert len(use)==n
    np.testing.assert_allclose([use.mean(),*interval(use)],ref,rtol=0,atol=1e-8)
    forecast.append(dict(series=tag,comparison=key,all_three=len(complete),common_valid=len(valid),
                         published_n=n,published_mean=ref[0],published_low=ref[1],published_high=ref[2]))
q = read('T18_F_scene_seed_metrics')
for r in read('T18_F_pairs').itertuples():
    rows=q[(q.metric==r.metric)&(q.domain==r.domain)&(q.horizon_s==r.horizon_s)]
    z=rows.pivot(index=['scene','seed'],columns='method',values='value')
    a,b=r.comparison.split('-')
    validate('T18_F',f'{a}-{b}/{r.domain}/{r.metric}/{r.horizon_s}',z[a]-z[b],r.scenes,[r.mean,*json.loads(r.ci95)])
for r in read('T66_regional_future_paired').itertuples():
    z=p[r.metric].unstack()
    validate('T66',f'{r.left}-{r.right}/{r.metric}',z[r.left]-z[r.right],r.scenes,[r.mean,r.low,r.high])
emit('forecast_eligibility',forecast)
print(info)
print(pd.DataFrame(stats).round(3).to_string(index=False))
f=pd.DataFrame(forecast)
print(f.groupby('series').size(),f[f.all_three!=f.common_valid].groupby('series').size())
