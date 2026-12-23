"""Recalculate paired contrasts, source-routing counts and timing from CSV files.
Usage: python check_evidence.py [output-directory]. Requires NumPy.
"""
import csv,json,sys,collections
import numpy as np
from pathlib import Path
base=Path(__file__).resolve().parent
out=Path(sys.argv[1]) if len(sys.argv)>1 else base/'reproduced'
out.mkdir(exist_ok=True,parents=True)
def rows(stem):
 with (base/(stem+'.csv')).open('r',encoding='utf-8-sig',newline='') as fp:
  yield from csv.DictReader(fp)
def ident(row,method,key):
 return (row.get('group',''),row.get('stage',''),method,row.get('domain',''),row.get('horizon_s',''),key)
def pick(item,*keys):
 for k in keys:
  if k in item:return float(item[k])
 raise KeyError(keys)
def confirm(batch):
 metrics=collections.defaultdict(dict)
 for r in rows(batch+'_scene_seed_metrics'):
  name=r.get('configuration',r.get('method'))
  items=[(r['metric'],r.get('value',r.get('value_percent')))] if 'metric' in r else list(r.items())[4:]
  for k,v in items:
   if not v:continue
   channel=metrics[ident(r,name,k)]
   index=(r['scene'],int(r['seed']))
   assert index not in channel
   channel[index]=float(v)
 errors=[]
 suffix='_pairs' if batch in ('T14','T16','T18_F') else '_paired_comparisons'
 for r in rows(batch+suffix):
  a,b=r['comparison'].split('-') if 'comparison' in r else [r['method'],r['reference']]
  x,y=[metrics[ident(r,m,r['metric'])] for m in (a,b)]
  scenes=list(dict.fromkeys(s for s,k in x))
  if batch!='T34':scenes.sort()
  differences=np.array([[x.get((s,k),np.nan)-y.get((s,k),np.nan) for k in range(3)] for s in scenes])
  d=differences[np.isfinite(differences).all(axis=1)].mean(axis=1)
  assert len(d)==pick(r,'scenes','valid_scenes')
  expected=json.loads(r['ci95']) if 'ci95' in r else [pick(r,*keys) for keys in [('ci_low','CI_low','lo','low','ci95_low'),('ci_high','CI_high','hi','high','ci95_high')]]
  bmeans=np.random.default_rng(2026).choice(d,size=(1000,len(d)),replace=True).mean(axis=1)
  errors.append(np.abs(np.r_[d.mean(),np.quantile(bmeans,[.025,.975])]-np.r_[pick(r,'difference_pp','mean'),expected]))
 worst=np.max(errors,axis=0)
 assert max(worst)<1e-8,(batch,worst)
 return dict(rows=len(errors),max_error_in_mean_and_limits=worst.tolist())
def route(batch):
 def cat(k):return 'F' if k==17 else 'D' if k in (2,3,4,5,6,7,9,10) else 'S'
 grid=collections.Counter()
 for r in rows(batch+'_branch_label_counts'):
  if r['configuration']!='HYB2':continue
  h,c=cat(int(r['h_label'])),cat(int(r['c_label']))
  assert r['selected_branch']==('revision' if 'D' in h+c else 'held')
  grid[h+c]+=int(r['voxel_frames'])
 f=collections.Counter()
 for r in rows(batch+'_branch_frame_counts'):
  if r['configuration']=='HYB2':f.update({k:int(r[k]) for k in ('hidden_voxels','revision_branch_voxels','cD_hD','cND_hD','cD_hND','cND_hND')})
 assert f['hidden_voxels']==sum(grid.values())
 assert f['cD_hD']==grid['DD'] and f['cND_hD']==grid['DS']+grid['DF'] and f['cD_hND']==grid['FD']+grid['SD']
 assert f['revision_branch_voxels']==sum(v for k,v in grid.items() if 'D' in k)
 return {'by_held_then_revised':dict(grid),'hidden':f['hidden_voxels'],'revision':f['revision_branch_voxels'],'pct':100*f['revision_branch_voxels']/f['hidden_voxels']}
data=np.array([[float(r[k]) for k in ('total_s','prediction_s')] for r in rows('T14_HYB2_timing')])
net=data[:,0]-data[:,1]
timing=dict(n=len(net),total_median=np.median(data[:,0]),without_prediction_median=np.median(net),without_prediction_p95=np.percentile(net,95),fraction_above_half_second_without_prediction=np.mean(net>.5))
check=dict(routing={k:route(k) for k in ('T13b','T14')},timing=timing)
print(check)
check['paired']={k:confirm(k) for k in ('T14','T16','T18_F','T22c','T24_S1','T34')}
check['number_of_contrasts']=sum(v['rows'] for v in check['paired'].values())
assert check['number_of_contrasts']==672
print(check['number_of_contrasts'],'paired contrasts verified')
(out/'check_evidence.json').write_text(json.dumps(check,indent=2),encoding='utf8')

