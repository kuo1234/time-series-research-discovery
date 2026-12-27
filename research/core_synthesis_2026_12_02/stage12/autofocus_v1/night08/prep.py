from base import *
from edge import extract
from secrets import token_hex
seals={'OLD':'dd4992069df133c10b06b5156325b05dc45815c15bd86eb1f91c7d2201d6f375','OVER':'b81ef9552967fb4cd5c3105451615cdea9579b26e3f442f76479265bcdbaa260','REST':'8eb3825fefa890643e99405bdb3b8b65c6591be6311fba43d3a1570106ab1ad4'}
ref={k:(s,r) for s,h in seals.items() for k,r in get('../ink01/'+s+'.json',h)['records'].items()}
lm=get('long.json','417b9f6f5e0bfa5038497dc7c91913df053eb2a560d027c08879a73610b7fe57');q=get('../night06/seal.json','fc92e57a7ff2442e5d3d62dd8fbeb65d5d2bc412843add7c6a2b90de6df499ec');parent=get('../night06/pred.json',q['data']);gpu=get('../night07/request.json','44d51fdab6e10fc75c1251c3f1c38da41b7d3d5f9efe70de422aed3a5ab0ef07')
r=P('../night04');s=get(r/'seal.json','30b5f51387052ba259a2264766d3860a51f9a7d80b07a50771f0ccbefb3f9f9d');cfg=get(r/'freeze.json',s['config']);links=get(r/'links.json',cfg['links']);m=get(r/'manifest.json',cfg['manifest']);a=P('../night03');idx=get(a/'inputs.json','839474ac5d04da7b6eb44e28bf04d60e5eb1c1da00fa396adca77e740040689b');mp=get(a/'private.json',idx['roster'])
v=P('../outside01');d=P('../bdt01/data');o=get(v/'seal.json','5574c8d2b05190158a5de276bce4ab5ffe2bfb7ff11707b1765a199537d7b551');inputs=get(v/'inputs.json',o['input'])['files'];bp=get(d/'inputs.json','0232147019414aaf0cf4d2c72304598e13ff50e78cb063ce911afd0ec26498e3')
lookup={v[1]:k for k,v in get(v/'mapping.json','276b1b501ff7a4b07f1c5f5e6d24ff3b1699ad3c7fc23e5081943747695043cb').items() if v[0]=='NORMAL4'}
records={};tasks={};mapping={};files={};P('in').mkdir()
def save(k,x,t,old,group,u):
    rows=extract(x);assert len(rows)==4 and np.isfinite([t['RAW'] for t in rows]).all()
    if k in links:assert rows==parent['records'][k]
    t=dict(t,centers=[p['pair'][1] for p in rows[2:]],boxes=x['boxes'].tolist());tasks[k]=t;records[k]=rows;mapping[k]=[group,u];p=P('in')/(k+'.npz')
    np.savez(p,c=old['c'],c2=old['c2'],boxes=x['boxes']);files[k]=file(p)
for k,(group,j,_) in links.items():
    if group=='PULSE':continue
    key,u=(lookup[j],j) if group=='CLEAN' else mp[j][:2];old=array(v/'blind'/(key+'.npz'),inputs[key]);x=array(r/'in'/(k+'.npz'),m[k]);assert np.array_equal(x['d'],old['d']);save(k,x,gpu[k],old,group,u)
for k,(key,u,bkey,vkey) in lm.items():
    old=array(v/'blind'/(key+'.npz'),inputs[key]);b=array(d/'blind'/(bkey+'.npz'),bp[bkey]);z=get(v/'pred'/(key+'.json'),o['files'][key]);stage,t=ref[vkey];assert t['views']==len(b['s60']);x=dict(d=old['d'],fine=old['f'],local=old['l4'],starts=b['s60'],dual=b['dual'],boxes=np.array(z['boxes'],int).reshape(-1,2));save(k,x,dict(stage=stage,key=vkey,hash=t['input'],image=t['image']),old,'LONG10',u)
assert len(tasks)==46
print('prepared',put('request.json',tasks),put('manifest.json',dict(records=records,files=files,mapping=put('mapping.json',mapping))))
