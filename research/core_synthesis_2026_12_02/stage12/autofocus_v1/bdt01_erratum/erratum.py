"""Post-seal reporting correction. No predictions regenerated. No truth files."""
import json,hashlib,gzip,csv,io
from pathlib import Path as P
from collections import Counter,defaultdict
if not __debug__:raise RuntimeError('checks required')
def read(f,h):
    b=P(f).read_bytes();assert hashlib.sha256(b).hexdigest()==h;return b
def get(f,h):return json.loads(read(f,h))
base=P('../bdt01');run=base/'run2'
s=get(run/'pred_seal.json','9ea7784a292d8cda62a98aa1724d531c66ef9bcc3245d04db1cb57e70c8e4d18');m=get(base/'data/map.json','4d4c9b2a564d2fd3b0ec00d4f43d3aa6d3caf2fb4869dd5233194253cd9b0c24');assert m.keys()==s['files'].keys() and len(m)==350
t={r['key']:r for r in csv.DictReader(io.StringIO(read('../vec870/private/list.csv','438ecd9882273a2f7ea1946d029cd2f546dbe59bd05b26958f588384e8084cbe').decode('utf-8-sig')))}
values=defaultdict(Counter);alternative=defaultdict(Counter)
for k,v in m.items():
    z=json.loads(gzip.decompress(read(run/'pred'/(k+'.json.gz'),s['files'][k])));ps=['U350'] if int(t[v]['overlap']) else ['U350','U279']
    groups=defaultdict(list)
    for b,d,info,p in zip(z['points']['ZB'],z['points']['ZD'],z['info'],z['points']['P'],strict=True):
        if info['valid']:
            legal=set(info['ranking']);assert {b,d,p}<=legal and len(legal)==len(info['ranking'])
            other=legal-{b,d};groups[b!=d,len(other)].append((p!=d,p in other,len(other),len(legal)-1))
    locked={'R-POS':sum(not any(other and nt>1 for _,other,nt,_ in g) for g in groups.values()),'R-ALT':sum(not any(mv and cnt>1 for mv,_,_,cnt in g) for g in groups.values())}
    for a,r in z['random'].items():
        for p in ps:
            values[p,a]['strata']+=r['strata'];values[p,a]['unpermutable']+=r['unpermutable']
            if a.split(':')[0] in locked:
                assert r['unpermutable']==locked[a.split(':')[0]] and len(groups)==r['strata'];alternative[p,a]['n']+=1
root=base/'score2';rec=get(root/'receipt.json','3bf296206cd0dca0c26666ffd0bc73f72b81638d0ab02a8ea820f48b3f77eaaf');name='random_controls.csv';rows=list(csv.DictReader(io.StringIO(read(root/'tables'/name,rec['files'][name]).decode())));delta=Counter();out=P('corrected.csv')
for r in rows:
    arm=r['arm'];key=(r['panel'],arm+':'+r['rep']);val=values[key];assert int(r['strata'])==val['strata']
    if arm=='R-MOVE':assert int(r['unpermutable'])==val['unpermutable']
    else:assert alternative[key]['n']==int(r['panel'][1:])
    delta[(r['panel'],arm,int(r['unpermutable']),val['unpermutable'])]+=1;r['unpermutable']=val['unpermutable']
assert len(rows)==600 and len(delta)==6;print('CORRECTIONS',dict(delta))
with out.open('x') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
print(hashlib.sha256(out.read_bytes()).hexdigest())
