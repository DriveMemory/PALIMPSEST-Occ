"""Verify the current-denoising control from the public development CSVs.
Run with Python 3 and NumPy. The script uses no weights, sensor files or network.
"""
from pathlib import Path
from collections import Counter
import hashlib, json, re, csv
import numpy as np

if not __debug__:
    raise RuntimeError("Do not pass -O. Verification relies on assertions.")
root = Path(__file__).resolve().parent

def data(path):
    with path.open('r',encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def get(name):
    return data(root / ('T66_' + name + '.csv'))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def chk(value, reference):
    missing = (None, '', 'NA')
    if value in missing or reference in missing:
        assert value in missing and reference in missing, (value, reference)
    else:
        assert abs(float(value) - float(reference)) < 1.e-9, (value, reference)

manifest = data(root / 'index.csv')
names = {p['filename'] for p in manifest}
assert len(names) == len(manifest)
assert names == {p.name for p in root.glob('*.csv')} - {'index.csv', 'aliases.csv'}
for r in manifest:
    f = root / r['filename']
    assert digest(f) == r['sha256'], f.name
    with f.open(encoding='utf-8-sig', newline='') as stream:
        assert sum(1 for _ in csv.DictReader(stream)) == int(r['data_rows']), f.name

raw = get('run_index')
scenes = sorted({r['scene'] for r in raw})
keys = [(s,k) for s in scenes for k in range(3)]
assert len(keys) == len(raw) == len({r['sha256'] for r in raw}) == 150
assert sorted((r['scene'], int(r['seed'])) for r in raw) == keys
assert all(int(r['frames']) > 0 and re.fullmatch('[0-9a-f]{64}',r['sha256']) for r in raw)
assert sum(int(r['frames']) for r in raw) == 4356
rows = get('scene_seed_metrics')
vals = {(r['method'],r['scene'],int(r['seed'])):r for r in rows}
arms = ('HYB2','A1','C1_post','M1_post','NG_hold_cv')
assert len(vals)==len(rows)==750 and set(vals)=={(a,s,k) for a in arms for s,k in keys}
counts = {'indexed_csv_files':len(manifest),'scenes':len(scenes),'score_rows':len(rows)}
n = 0
for r in data(root/'T18_F_scene_seed_metrics.csv'):
    if r['method'] not in ['HYB2','M1_post']:continue
    v = vals[r['method'], r['scene'], int(r['seed'])]
    met = {'occupancy_iou':'iou','dynamic_miou':'dynamic'}[r['metric']]
    chk(v['_'.join((r['domain'],met,r['horizon_s']))],r['value'])
    n+=1
counts['T18F_fields_including_NA'] = n
a5 = {r['scene']:r for r in get('scene_paired_differences')}
assert len(get('scene_paired_differences'))==50 and sorted(a5)==scenes
n = 0
stats=get('summary_metrics')
comparisons=get('paired_vs_hyb2')+get('paired_vs_baselines')+get('regional_future_paired')
for row in stats + comparisons:
    left = row.get('method') or row['left']
    right = row.get('right')
    m = row['metric']
    out = []
    for s,k in keys:
        x = vals[left,s,k][m]
        y = vals[right,s,k][m] if right else '0'
        out.append(float(x)-float(y) if x not in ('','NA') and y not in ('','NA') else np.nan)
    table = np.asarray(out).reshape(-1,3)
    assert np.isfinite(table).sum()==int(row['pairs'])
    for i in range(3):
        chk(np.nanmean(table[:,i]),row['seed'+str(i)])
        assert np.isfinite(table[:,i]).sum()==int(row['n'+str(i)])
    v = np.array([np.nanmean(a) if np.isfinite(a).any() else np.nan for a in table])
    if left=='HYB2' and right=='A1':
        for sc,val in zip(scenes,v):
            chk(a5[sc][m], val if np.isfinite(val) else None)
            n+=1
    v=v[np.isfinite(v)]
    assert len(v)==int(row['scenes'])
    chk(v.mean(),row['mean'])
    b=np.random.default_rng(2026).choice(v,(1000,len(v)),replace=True).mean(1)
    for x,field in zip(np.quantile(b,[.025,.975]),('low','high')):
        chk(x,row[field])
    if right:
        v*= -1 if 'stale_false' in m else 1
        assert [int(row[t]) for t in ('win','tie','loss')]==[(v>0).sum(),(v==0).sum(),(v<0).sum()]
counts.update(unique_submissions=len(raw),frames=sum(int(x['frames']) for x in raw),absolute_rows=len(stats),paired_rows=len(comparisons),paired_scene_cells_including_NA=n)

assert len(stats)==126 and len(comparisons)==84 and n==1500
assert len(set((row.get('method') or row['left'],row.get('right'),row['metric']) for row in stats+comparisons))==210

# The two source axes are recorded as candidate, held in the CSV.
# Table S14 displays held by candidate.
routes=get('branch_routing_counts')
assert len(routes)==36
old=Counter()
def label(row,prefix):
    if row[prefix+'_label']=='17':
        return 'Free'
    return 'Dynamic' if row[prefix+'_dynamic']=='True' else 'Static'
for r in data(root/'T13b_branch_label_counts.csv'):
    if r['configuration']=='HYB2':
        old[label(r,'c')+'_'+label(r,'h')] += int(r['voxel_frames'])
route_share={}
for arm in ('HYB2','A1'):
    arm_rows=[r for r in routes if r['method']==arm]
    cells={r['item']:int(r['count']) for r in arm_rows if r['group']=='matrix'}
    assert len(cells)==9
    if arm=='HYB2':
        assert cells==dict(old)
    total=sum(cells.values())
    occupied=total-cells['Free_Free']
    assert total==592965408
    g=Counter()
    gocc=Counter()
    for cell,value in cells.items():
        c,h=cell.split('_')
        quadrant=''.join('D' if key=='Dynamic' else 'N' for key in (c,h))
        source='held' if quadrant=='NN' else 'candidate'
        event={'Dynamic_Free':'add','Free_Dynamic':'clear'}.get(cell,'unchanged_occupancy')
        for key in [('matrix',cell), ('quadrant',quadrant), ('route',source), ('vs_held',event)]:
            g[key]+=value
            gocc[key]+=value if cell!='Free_Free' else 0
    assert len(g)==len(arm_rows)==18
    for row in arm_rows:
        key=row['group'],row['item']
        for field, expected in [('count',g[key]), ('hidden',total), ('either_occupied',occupied),
                                ('count_occupied',gocc[key]), ('percent',100*g[key]/total),
                                ('percent_occupied',100*gocc[key]/occupied)]:
            chk(row[field], expected)
    route_share[arm]={'candidate_pct':100*g['route','candidate']/total,
                      'candidate_if_either_occupied_pct':100*gocc['route','candidate']/occupied}
counts['routing_rows']=len(routes)
timing=get('timings_summary')
for group in ['A1_all','HYB2_all']:
    by_stage={r['metric']:r for r in timing if r['group']==group}
    assert len(by_stage)==6
    assert all(int(r['frames'])==4356 and 0<=float(r['median'])<=float(r['p95']) and
               0<=float(r['over_500ms_pct'])<=100 for r in by_stage.values())
    chk(by_stage['total_s']['over_500ms_pct'],100)
counts['timing_rows_checked_for_units_and_bounds_only']=12
primary=next(r for r in get('paired_vs_hyb2') if r['metric']=='redecoded_changed_iou')
result={'verified':True,'counts':counts,'primary_full_minus_bypass_pp':primary,
        'selector':route_share,'sha256':{p.name:digest(p) for p in sorted(root.glob('T66_*.csv'))},
        'scope':'Statistics from development records. The run hashes identify records outside this release. Timing summaries are archived quantiles.'}
out=root/'reproduced'
out.mkdir(exist_ok=True)
(out/'anchor_check.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
print(json.dumps(counts))
print('Verified change in written-state changed IoU (pp): {mean} [{low}, {high}]'.format(**primary))
