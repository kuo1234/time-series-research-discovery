"""Trusted rekey and visual-only export of sealed caches (no labels)."""
from base import *
from routes import backproject
import secrets
r=P('../night08');s=get(r/'sealed.json','9d471997c1430fec525d27345f667869c5e83b284218a6de5bdfa1a1ebe01eb4');fr=get(r/'decision_freeze.json',s['freeze']);m=get(r/'manifest.json',get(r/'freeze.json',fr['config'])['manifest']);links=get(r/'mapping.json',m['mapping']);net=get(r/'neural.json',fr['neural']);plans=get(r/'plans.json',s['data']);lm=get(r/'long.json','417b9f6f5e0bfa5038497dc7c91913df053eb2a560d027c08879a73610b7fe57')
r8,m8,l8=r,m,links
r=P('../night04');s=get(r/'seal.json','30b5f51387052ba259a2264766d3860a51f9a7d80b07a50771f0ccbefb3f9f9d');cfg=get(r/'freeze.json',s['config']);links=get(r/'links.json',cfg['links']);m=get(r/'manifest.json',cfg['manifest']);a=P('../night03');idx=get(a/'inputs.json','839474ac5d04da7b6eb44e28bf04d60e5eb1c1da00fa396adca77e740040689b');mp=get(a/'private.json',idx['roster'])
v=P('../outside01');d=P('../bdt01/data');o=get(v/'seal.json','5574c8d2b05190158a5de276bce4ab5ffe2bfb7ff11707b1765a199537d7b551');inputs=get(v/'inputs.json',o['input'])['files'];bp=get(d/'inputs.json','0232147019414aaf0cf4d2c72304598e13ff50e78cb063ce911afd0ec26498e3')
lookup={v[1]:k for k,v in get(v/'mapping.json','276b1b501ff7a4b07f1c5f5e6d24ff3b1699ad3c7fc23e5081943747695043cb').items() if v[0]=='NORMAL4'}
P('blind').mkdir();files={};match={};control={};lraw={k:v for t in ('REAL30','CLEAN') for k,v in plans[t][0][1]['L_RAW'].items()}
for k,(panel,u) in l8.items():
    code=secrets.token_hex(16);z=array(r8/'in'/(k+'.npz'),m8['files'][k]);boxes=z['boxes'];D=[]
    if k in lm:
        key,uid,bkey,_=lm[k];assert uid==u;g=array(d/'blind'/(bkey+'.npz'),bp[bkey]);st=g['s60'];dual=g['dual'];D=g['slots'][:,3].tolist()
    else:
        _,j,_=links[k];g=array(r/'in'/(k+'.npz'),m[k]);st=g['starts'];dual=g['dual']
        if panel=='CLEAN':key=lookup[u]
        else:
            key,uid=mp[j][:2];assert uid==u;D=array(a/'in'/(j+'.npz'),idx['files'][j])['pts'].tolist()
    old=array(v/'blind'/(key+'.npz'),inputs[key]);assert all(any(a0<=p<b0 for a0,b0 in boxes) for p in D)
    n=len(old['d']);t=np.arange(n);i=np.searchsorted(st+60,t,side='right');col=t-st[i];ink=np.zeros(n);dual=dual.astype(float)
    for c in range(60):
        ix=np.flatnonzero(col==c);dist=abs(np.arange(60)-c);flank=np.flatnonzero((dist>=3)&(dist<=8));ink[ix]=dual[i[ix],c]-np.median(dual[i[ix,None],flank],axis=1)
    deep=np.minimum.reduce([backproject(n,int(w),arr) for w,arr in net['files'][k]['maps'].items()])
    x=dict(d=old['d'],fine=old['f'],local=old['l4'],c=old['c'],c2=old['c2'],ink=ink,deep=deep);assert all(vv.shape==(n,) and np.isfinite(vv).all() for vv in x.values());p=P('blind')/(code+'.npz');np.savez(p,boxes=boxes,**{f:y.astype(float) for f,y in x.items()});p.chmod(0o400);files[code]=file(p)
    match[code]=[panel,u];control[code]=dict(D=D,A1=[row['pair'][1] for row in m8['records'][k][:2]]+[c for _,c in lraw[k]])
assert len(files)==46;P('blind').chmod(0o500);print(put('manifest.json',dict(files=files,control=put('control.json',control),match=put('match.json',match))))
