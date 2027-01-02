from base import *
from method import peaks,midrank,predict
import secrets
cfg=get('freeze.json','4595e020d5c65ff433bed7cb613b17a0293e444a6594c137d577d7e9eb4983aa');idx=get('inputs.json',cfg['inputs']);mp=get('private.json',idx['roster']);g=get('gpu.json',cfg['gpu']);ref=P('../bdt01/data');bp=get(ref/'inputs.json','0232147019414aaf0cf4d2c72304598e13ff50e78cb063ce911afd0ec26498e3');dest=P('side');dest.mkdir();jobs={};pool={};links={}
for k,h in idx['files'].items():
    x=array(P('in')/(k+'.npz'),h);b=mp[k][2];v=array(ref/'blind'/(b+'.npz'),bp[b]);assert np.array_equal(x['dual'],v['dual']) and np.array_equal(x['starts'],v['s60'])
    d,f,l=x['d'],x['fine'],x['local'];n=len(d);ag=np.minimum(midrank(f),midrank(l));ok=np.ones(n,bool);ok[:2]=False;ok[-2:]=False
    for a,z in x['boxes']:ok[max(0,a-2):z+2]=False
    q=np.unique(np.concatenate([peaks(y) for y in (d,f,l)]));q=q[ok[q]&(q%60>=2)&(q%60<=57)]
    def top(s):
        ix=q[np.argsort(-s[q],kind='stable')];return ix[np.sort(np.unique(ix//60,return_index=True)[1])[:12]].tolist()
    raw,agree=top(d),top(ag);base=predict(**x,ordinal=0)['Q'];assert raw[:4]==base['RAW'] and agree[:4]==base['AGREE']
    candidates=sorted(set(raw+agree));ask=sorted({p+j for p in candidates for j in range(-2,3)});key=secrets.token_hex(16);links[key]=k;jobs[key]=dict(g[k],ask=ask)
    path=dest/(key+'.npz');np.savez(path,**{name:v[name] for name in ('dual','ref4','ref12','s60')});path.chmod(0o400)
    pool[key]=dict(raw=raw,agree=agree,ask=ask,weights=ag[candidates],hash=file(path))
print('READY',put('side_links.json',links),put('side_pool.json',pool),put('side_gpu.json',jobs),sum(len(r['ask']) for r in pool.values()))
