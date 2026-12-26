"""Offline verifier of aggregate records, no private records or numpy required."""
from pathlib import Path as P
import sys,hashlib,json
if not __debug__:raise RuntimeError('enable assertions')
root=P(sys.argv[1]) if len(sys.argv)>1 else P(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def load(name,h):
    path=root/name
    assert sha(path)==h,name
    return json.loads(path.read_bytes())
a=load('summary.json','6cf50cd311afcc7f250ea4256977e59767cadb364ed3965993f2a8d6e73f08d1')
b=load('summary2.json','ac35d7ea5380366e6e07c3c41c588f3a57d193969c137294da3b0412e0ea883d')
c=load('summary3.json','cebc61edbcc898ae362db9bce5cd465b3ae185c01d3684c2bf6d5884e27964a0')
d=load('summary4.json','b6ad04cba5e674a2b0c102764b1adf6b4984ebbcf5e8b1d1fe0e1a8b01377da9')
u=load('audit.json','ef4488eb5ccc66a2fcce787d241375ea6f4febbbb12bba1b1c9b5a526a4ac4a1')
proof=load('guard/proof.json','1f990950e4fcf0f57aae1de4f6355cc10e483aa84e2a1e87331cba024bf96e2e')
gu=load('guard/summary.json',proof['summary'])
assert proof['verified_maps']==20 and u['files']==20 and u['cases']==20*(135+98+18+30)
for name,h in proof['sources'].items():assert sha(root/'guard'/name)==h
for data,count,orig,mask in [(c,18,86,424),(d,30,710,848)]:
    assert (data['cost']['original'],data['cost']['masked'],data['cost']['files'])==(orig,mask,20)
    assert data['results'].keys()==a.keys()
    for panel,v in data['results'].items():
        base=a[panel]['base'];assert len(v['arms'])==count and u['corrected_sources'][panel]==base['sources']
        assert v['base']['sources']==(0 if count==18 else base['sources'])
        assert all(n==base[k] for k,n in v['base'].items() if k!='sources')
        for name,r in v['arms'].items():
            stem,policy=name.rsplit('_',1);ref=a[panel]['arms'][stem]
            assert all(r[k]==ref[k] for k in ['K','active','moves','lost_l','lost_s','lost_i'])
            assert r['K']==sum(r[k] for k in ('hit_s','hit_l','normal','dup')) and not r['lost_l']
            for g in 'sli':assert r['hit_'+g]-base['hit_'+g]==r['gain_'+g]-r['lost_'+g]
            for g in 'si':assert r['gain_'+g]<=ref['oracle_'+g]
            if policy in ['CENTER','STROKE','EDGE']:assert r==b[panel]['arms'][('BASE' if stem=='GAIN' else stem)+'_'+policy]
        for tag,row in gu[panel]['arms'].items():
            assert row['K']==base['K'] and not row['lost_long']
            for i,t in zip('sli',['short','long','single']):assert row[t]-base['hit_'+i]==row['new_'+t]-row['lost_'+t]
            if tag=='GAIN':assert [row[k] for k in ('short','long','single','normal')]==[a[panel]['arms']['GAIN'][k] for k in ('hit_s','hit_l','hit_i','normal')]
for panel,pairs in u['comparisons'].items():
    for name,by_group in pairs.items():
        prefix='GAIN_' if name.startswith('GAIN_') else 'ADD_AGREE_'
        def arm(tag):return (c if tag[0]=='3' else d)['results'][panel]['arms'][prefix+tag[1:]]
        left,right=map(arm,name[len(prefix):].split('-vs-'))
        for g,(plus,minus) in by_group.items():assert left['hit_'+g]-right['hit_'+g]==plus-minus
print('PASS: 96 neural rows, signed event contrasts, 10 guard rows, two cost records, corrected source counts')
