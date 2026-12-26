"""Check real-panel D accounting and all component and random batch aggregates."""
from pathlib import Path as P
import sys,hashlib,json
if not __debug__: raise RuntimeError('enable assertions')
r=P(sys.argv[1]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def get(f,h):
    p=r/f;assert sha(p)==h;return json.loads(p.read_bytes())
main=get('report.json','4e19d9a6757784d5554fda6cbf66604ad91431abe86f208e808ff7a646e0223b')
audit=get('audit.json','ade1892537e0b60b27ae1692c4fb0b96f42c6c687e865f600f567f72de6acf72')
a=get('attr_report.json','0b5367db1da6716a66a704b2fc605703eec34914123149b1ea7dac90a02b869f')
b=get('batch_report.json','0502e759024ca6cb850ec7bfc1941533b7925762623672b1547e183b06d0db1e');budget=get('budget_report.json','de24191a392901dc1dcced4172e7d053f0e77d76dd4f116fe74f56d3207087c5')
assert set(a)==set(audit)=={'SINGLE10-B','MIX10-C'}
for panel,v in audit.items():
    assert v['totals']['checks']==720 and len(v['contrasts'])==72
    for name,t in v['contrasts'].items():
        row=main['panels'][panel]['arms'][name];assert row['sent']+v['totals']['old_K']==t['K'] and row['normal']==t['added_normal']
        for ab,field in [('i','single'),('s','short'),('l','long')]:assert t['vs_D_'+ab]>=t['outside_'+ab]==row[field]
    for key,t in a[panel].items():
        assert t['sent']==20 and t['short']==a[panel]['BASE']['short']+t['gain_s']-t['lost_s']
        assert 0<=t['single']<=t['short'] and t['normal']+t['short']+t['long']<=20
        assert t['normal']<=t['normal5']<=100 and 0<=t['up']<=10 and 0<=t['zero']<=5
    for k,base in [('NEURAL','ROBUST'),('BASE','BASE')]:
        t=budget[panel]['arms'][base];assert all(a[panel][k][f]==t[f] for f in t.keys()&a[panel][k].keys())
for field,v in b['original'].items():assert sum(arms['BASE'][field] for arms in a.values())==v
for k,z in b['results'].items():
    row=z['one_batch'];v=z['splits'];assert row['sent']==40 and row['short']==21+row['gain_s']-row['lost_s'] and sum(row[i] for i in ['short','long','normal'])<=40
    assert 0<=z['no_harm']<=z['zero_loss']<=100 and v['sent']['min']==v['sent']['max']==40
    assert abs(v['short']['mean']-21-v['gain_s']['mean']+v['lost_s']['mean'])<1e-8
    for x in v.values():assert 0<=x['min']<=x['mean']<=x['max']
print('PASS: 144 old-vs-outside contrasts, 16 ablations, three 100-split summaries')
