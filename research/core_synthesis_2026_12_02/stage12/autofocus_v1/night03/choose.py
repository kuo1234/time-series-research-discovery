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
prior={row[-1] for row in get('../mix10/private.json','ee664ac5bfb10cf15b41b844b32cebe91eb323f5419ad4a4ff2febeca4e72f48').values()};assert len(prior)==10
prior.update(row[-1] for row in get('../night01/private.json','7cf700e8c7baf6e30bb157382807ded445dc27e509ecc407f0ad32c21395d1f6').values());assert len(prior)==30
slot={v:k for k,v in get(bdt/'map.json','4d4c9b2a564d2fd3b0ec00d4f43d3aa6d3caf2fb4869dd5233194253cd9b0c24').items()};assert slot.keys()==old.keys()
counts={v:get(outer/'eval1'/(k+'.json'),receipt['files'][k])['counts'] for v,(k,u) in old.items() if v not in prior}
mp={};panels={};pools={}
for name in ['MIX10-C','SINGLE10-B']:
    pool=[v for v,c in counts.items() if v not in prior and (c['single'] if name=='SINGLE10-B' else c['s'] and c['l'])];pools[name]=len(pool);uses=Counter();n=Counter();panels[name]=[]
    def priority(v):
        c=counts[v];return uses[meta[v]['source']],sha(('night03:'+name+':'+v).encode())
    for j in range(min(10,len(pool))):
        v=min(pool,key=priority);pool.remove(v);uses[meta[v]['source']]+=1;prior.add(v);key=secrets.token_hex(16);mp[key]=[*old[v],slot[v],v];panels[name].append(key);n.update({k:counts[v][k] for k in ('s','l','single','T')})
    print(name,'pool',pools[name],'selected',len(panels[name]),'sources',len(uses),n)
assert all(panels.values());print('KEYS',put('private.json',mp),put('groups.json',dict(panels=panels,pools=pools)))
