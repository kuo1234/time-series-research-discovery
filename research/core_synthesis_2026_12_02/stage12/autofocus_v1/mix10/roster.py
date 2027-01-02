# Selection service: read only counts and membership from pre-existing audit. Never consult method metrics.
from base import *
from collections import Counter
import secrets
outer=P('../outside01');bdt=P('../bdt01/data');vec=P('../vec870/private/list.csv')
idx=get(outer/'mapping.json','276b1b501ff7a4b07f1c5f5e6d24ff3b1699ad3c7fc23e5081943747695043cb')
old={};receipt=get(outer/'eval1/receipt.json','2f2c4e87f66e3ffa2bcba0f14dd37f0becbb5443276d72db1181b7a7cdf7278e');panels=[]
for path,h in [('../vit_parallel4','ba66788e2be5a9b40c0c43b60abf764065791d93771d58d8dc5cd114719bf87f'),('../vit_parallel3','391f9371c8cfcfd38c5b2401d558d93451256ceaecc730328a6ccfacb915c2ed')]:
    v=P(path);panels.append(get(v/'private/REAL/mapping.json',get(v/'out/REAL_input.json',h)['mapping']))
meta={m['key']:m for m in csv.DictReader(io.StringIO(read(vec,'438ecd9882273a2f7ea1946d029cd2f546dbe59bd05b26958f588384e8084cbe').decode('utf-8-sig'))) if m['scope']=='old'}
for k,(s,u) in idx.items():
    if s!='REAL':continue
    v=panels[1][panels[0][u]]
    if v in meta:assert v not in old;old[v]=(k,u)
assert len(old)==350
eligible=[]
for v,(k,u) in old.items():
    r=get(outer/'eval1'/(k+'.json'),receipt['files'][k])['counts'];ns,nl=r['s'],r['l']
    if ns and nl:eligible.append((v,ns,nl))
assert len(eligible)>=10
chosen=[];uses=Counter();freq=Counter()
for j in range(10):
    def priority(row):
        v,a,b=row;return (uses[meta[v]['source']],-min(a,b),-(a if j%2==0 else b),sha(('mix10v1:'+v).encode()))
    pick=min(eligible,key=priority);eligible.remove(pick);v,a,b=pick;uses[meta[v]['source']]+=1;chosen.append(v);freq.update(dict(short=a,long=b))
slot={v:k for k,v in get(bdt/'map.json','4d4c9b2a564d2fd3b0ec00d4f43d3aa6d3caf2fb4869dd5233194253cd9b0c24').items()};assert slot.keys()==old.keys()
roster={secrets.token_hex(16):[old[v][0],old[v][1],slot[v],v] for v in chosen}
print('MIXED_POOL',len(eligible)+10,'SELECTED',len(roster),'SOURCES',len(uses),'EVENTS',freq,'ROSTER',put('private.json',roster))
