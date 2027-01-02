from base import *
from geom import midrank
pin,nh=sys.argv[1:];fr=get('freeze.json',pin);assert all(file(k)==h for k,h in fr['cpu_code'].items());nn=get('neural.json',nh);assert nn['config']==pin
s=get('../night06/seal.json',fr['parent']);b=get('../night06/pred.json',s['data']);rec=b['records'];tasks=get('request.json',fr['gpu']);assert nn['files'].keys()==rec.keys()==tasks.keys()
rows={};count=0
for k,items in nn['files'].items():
    assert len(items)==2
    for i,t in enumerate(items,2):
        assert tasks[k]['centers'][i-2]==rec[k][i]['pair'][1] and 4<=t['n']<=24;count+=2*(1+t['n'])
        w=[t['small'],t['wide']]
        for a in w:
            for method,j in a['pick'].items():
                assert 1<=j<=t['n'] and all(0<=v<=2 for v in a['stats'][method].values())
        r={name:np.mean([v['stats'][name]['residual'] for v in w]) for name in ('NN','PIX','MID')}
        r.update(NARROW=w[0]['stats']['NN']['residual'],WIDE=w[1]['stats']['NN']['residual'],INK=np.mean([v['stats']['NN']['target'] for v in w]),CONTEXT=np.mean([v['context'] for v in w]),RAW=rec[k][i]['RAW'])
        assert np.isfinite(list(r.values())).all();rows[k,i]=r
assert count==nn['bill']['masked']
def select(ks,old):
    keys=[(k,i) for k in ks for i in (2,3)];cap=len(old['RAW']);vals={name:[rows[t][name] for t in keys] for name in rows[keys[0]]}
    for mode,ref in [('FUSE','NN'),('F_PIX','PIX'),('F_MID','MID')]:vals[mode]=midrank(np.asarray(vals['RAW']))+midrank(np.asarray(vals[ref]))
    out={}
    for mode,v in vals.items():
        idx=sorted(range(len(keys)),key=lambda j:(-v[j],-vals['RAW'][j],keys[j][1],keys[j][0]))
        out[mode]=[list(keys[j]) for j in idx[:cap]]
    assert out['RAW']==old['RAW'];return out
plans={name:[(ks,select(ks,q)) for ks,q in parts] for name,parts in b['plans'].items()}
print(put('seal.json',dict(config=pin,features=nh,data=put('pred.json',dict(records=rec,plans=plans)),time=time.time())))
