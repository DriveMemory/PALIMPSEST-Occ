"""Verify existing section VI-I / Appendix E source values without computing new endpoints."""
from pathlib import Path
import csv,hashlib
root=Path(__file__).resolve().parent
def rows(p):
    with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
lookup=rows(root/'pose_readings.csv')
assert len(lookup)==33
assert len(set((r['filename'],r['csv_line']) for r in lookup))==33
for r in lookup:
    f=r['filename']
    x=rows(root/f)[int(r['csv_line'])-2]
    if 'target' in x:
        key=(x['condition'],x['target'],x['protocol'],'','loss_percent')
        score=x['loss']
        if x['protocol']=='partial':
            assert x['events_input']=='156' and x['events_used']=='147'
    elif 'baseline' in x:
        key=('C-O gap','PAL',x['baseline'],'',x['metric'])
        score=x['mean']
    else:
        key=(x.get('kind','C-O' if 'oracle' in f else 'C'),x['left'],x['right'],x.get('rule',''),x['metric'])
        score=x['mean']
    assert key==tuple(r[k] for k in ['policy','method','reference','rule','metric']),r
    assert r['n']==x['scenes']
    assert all(float(a)==float(b) for a,b in zip((score,x['low'],x['high']),(r['point'],r['low'],r['high']))),r
prim=[r for r in rows(root/'T67_causal_interaction_effects.csv') if r['primary']=='True']
assert len(prim)==1 and prim[0]['baseline']=='ReD' and prim[0]['metric']=='retained_iou' and prim[0]['pairs']=='147'
r=rows(root/'T67_causal_vs_oracle_paired.csv')[1]
assert ('%.3f'%(-float(r['low'])))=='3.029'
print('33 unique source lines verified for metric, comparison, rule, n, estimate and interval. One prespecified retention-gap endpoint. Decrease upper limit 3.029 pp.')
