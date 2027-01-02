from base import *
from geom import midrank
r=P('../night04');s=get(r/'seal.json','30b5f51387052ba259a2264766d3860a51f9a7d80b07a50771f0ccbefb3f9f9d');cfg=get(r/'freeze.json',s['config']);m=get(r/'manifest.json',cfg['manifest'])
pin='fc92e57a7ff2442e5d3d62dd8fbeb65d5d2bc412843add7c6a2b90de6df499ec';q=get('seal.json',pin);z=get('pred.json',q['data']);records=z['records'];keys=z['plans']['REAL:2'][0][0]
freeze=put('reserve_freeze.json',dict(parent=pin,time=time.time(),code={p:file(p) for p in ('RESERVE.md','reserve.py','rescore.py','base.py','geom.py')}));strength={}
for k in keys:
    x=array(r/'in'/(k+'.npz'),m[k]);a=np.median([midrank(x[h]) for h in ('d','fine','local')],axis=0);assert np.isfinite(a).all()
    for lo,hi in x['boxes']:a[lo:hi]=-1
    for i in (2,3):
        c=records[k][i]['pair'][1];wins=[a[j:j+61] for j in range(max(0,c-60),min(c,len(a)-61)+1) if np.min(a[j:j+61])>=0];strength[k,i]=float(np.quantile(wins,.25,axis=1).max()) if wins else -1.
plans={}
for tag in ['REAL','MIX10-C','SINGLE10-B']+['R'+str(i) for i in range(1,101)]:
    plans[tag]=[]
    for batch,selection in z['plans'][tag+':2']:
        order=sorted(((k,i) for k in batch for i in (2,3)),key=lambda t:(-records[t[0]][t[1]]['RAW'],t[1],t[0]));b=len(selection['RAW']);assert list(map(list,order[:b]))==selection['RAW']
        plans[tag].extend(order[:b-1]+[max(order[b-1:],key=strength.get)])
print(put('reserve_seal.json',dict(time=time.time(),freeze=freeze,data=put('reserve_pred.json',plans))))
