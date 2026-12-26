"""Independent opening and scoring. Inputs: seal pin. Writes only anonymous panel summaries."""
import itertools, json, sys, time, resource
from pathlib import Path
from collections import Counter, defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import lock
import numpy as np

# Pin only the existing evaluator's grouping and truth indices. No other predictions.
INDEX='839474ac5d04da7b6eb44e28bf04d60e5eb1c1da00fa396adca77e740040689b'
LABELS={'REAL':'a85fa51a8ecf68db08580ee58bcee8fdc5d1b0c9a5c7bd73b47d0033b28ffc11',
        'NORMAL4':'7f405978467e340d276cf2a2e11fde5a6d29c0ef1a2a40fac4d57479bfb47269'}
KINDS=('short','single','long')
COSTS=('w','positions','normal','empty','normal5')


def outcomes(y,boxes):
    assert y.ndim==1 and np.all((y==0)|(y==1))
    active=y.astype(bool)
    transitions=np.diff(np.r_[False,active,False].astype(np.int8))
    starts=np.where(transitions==1)[0]; lengths=np.where(transitions==-1)[0]-starts
    inside=np.zeros(len(y),bool)
    for a,b in boxes:
        inside[a:b]=True
    idx=np.where(active,np.cumsum(transitions[:-1]==1)-1,-1)
    frame=set(idx[inside]) - {-1}
    types={k:set(np.flatnonzero(sel))-frame for k,sel in zip(KINDS,(lengths<=60,lengths==1,lengths>60))}
    base=dict(files=1,events=len(starts),in_frame=len(frame),**{k:len(v) for k,v in types.items()})
    cache={}
    def measure(pair):
        seeds,pts=pair
        key=tuple(seeds),tuple(pts)
        if key not in cache:
            w=len(seeds)
            assert w==len(pts)==len({p//60 for p in seeds})<=2
            windows=[]
            for p,t in zip(seeds,pts):
                assert 0<=p-2<=t<=p+2<len(y) and (p-2)//60==(p+2)//60 and not inside[p-2:p+3].any()
                windows.append(int(active[p-2:p+3].sum()))
            hit=set(idx[pts])-{-1}-frame
            normal=int(w-active[pts].sum())
            row=dict(w=w,positions=w*5,normal=normal,normal5=w*5-sum(windows),empty=windows.count(0))
            row.update({k:len(hit&v) for k,v in types.items()})
            assert row['short']+row['long']==len(hit)
            cache[key]=(hit,row)
        return cache[key]
    return base,types,measure


def delta(first,other,types):
    a,x=first; b,y=other
    out={}
    for k,ids in types.items():
        out['gain_'+k]=len((a-b)&ids); out['loss_'+k]=len((b-a)&ids)
        assert out['gain_'+k]-out['loss_'+k]==x[k]-y[k]
    for k in COSTS:
        out['delta_'+k]=x[k]-y[k]; out['up_'+k]=int(x[k]>y[k])
    return out


def load_grouping(cfg,files):
    links=lock.read('links.json',cfg['links']); assert links.keys()==files.keys()
    counts=Counter(z[0] for z in links.values())
    names=sorted(counts,key=lambda p:(counts[p],p))
    assert [counts[p] for p in names]==[10,10,16,16]
    r=Path('../night03'); ix=lock.read(r/'inputs.json',INDEX)
    roster=lock.read(r/'private.json',ix['roster'])
    root=Path('../vit_parallel4')
    label_index={stage:lock.read(root/'out'/(stage+'_opened.json'),h)['truth'] for stage,h in LABELS.items()}
    def get(key):
        p,j,pair=links[key]; panel='ABCD'[names.index(p)]
        if panel in 'AB':
            code=roster[j][1]; source=roster[j][0]; stage='REAL'
        else:
            stage='NORMAL4'; code=j; source=None
        f=root/'private'/stage/'labels'/(code+'.npz')
        assert Path(code).name==code and lock.digest(f)==label_index[stage][code]
        with np.load(f,allow_pickle=False) as z:
            y=z['y']
        if panel in 'CD':
            assert len(y)==4800 and int(y.sum())==int(panel=='D')
        return panel,source,y
    return get


def process(p,row,y,boxes,src):
    base,types,measure=outcomes(y,boxes)
    p['base'].update(base); p['read'].update(row['cost'])
    arms=row['arms']; assert len(arms)==37 and arms['D']==[[],[]]
    assert arms['EDGE1']==[z[:1] for z in arms['EDGE2']] and len(arms['EDGE2'][0])==2
    fixed=measure(arms['EDGE2'])
    samples={}
    for w in range(3):
        match=row['match'][str(w)]
        assert match['prefix']==[a[:w] for a in arms['EDGE2']]
        assert match['subsets']==[[[a[i] for i in subset] for a in arms['EDGE2']] for subset in itertools.combinations(range(2),w)]
        assert len(match['random'])==200 and all(len(z[0])==w for z in match['random'])
        samples[w]=measure(match['prefix']),list(map(measure,match['subsets'])),list(map(measure,match['random']))
    for name,pair in arms.items():
        result=measure(pair); hits,z=result; w=z['w']
        prefix,subsets,random=samples[w]
        totals=p['totals'][name]; totals.update(z)
        for num in range(3):
            for key in ('w','empty','normal'):
                totals[f'{key}{num}_files']+=int(z[key]==num)
        for num in range(11):
            totals[f'n5_{num}_files']+=int(z['normal5']==num)
        totals['subset_count']+=len(subsets)
        for target,comparison in [('fixed',fixed),('prefix',prefix)]:
            diff=delta(result,comparison,types)
            p[target][name].update(diff)
            if src is not None:
                p['source'][name][src].update(dict(files=1,**diff))
        if name.endswith(('_seed','_back')):
            same=arms[name.rsplit('_',1)[0]]
            assert pair[0]==same[0]
            p['location'][name].update(delta(result,measure(same),types))
            continue
        for alt in subsets:
            p['subset_mean'][name].update({k:v/len(subsets) for k,v in alt[1].items()})
        for i,alt in enumerate(random):
            p['random'][name][i].update(alt[1])


def finish(p):
    rnd=p.pop('random'); loo=p.pop('source')
    p['random200']={}; p['loo']={}
    for name,runs in rnd.items():
        summary={}
        for k in KINDS+COSTS:
            vals=np.array([r[k] for r in runs]); observed=p['totals'][name][k]
            summary[k]=dict(mean=float(vals.mean()),q05_q50_q95=np.quantile(vals,[.05,.5,.95]).tolist(),
                            below=int((vals<observed).sum()),equal=int((vals==observed).sum()))
        p['random200'][name]=summary
    for name,sources in loo.items():
        main=p['prefix'][name]
        # Marginal anonymous distributions only, not a linkable source-by-arm matrix.
        summary={'groups':len(sources)}
        for key in KINDS:
            net=lambda d:d['gain_'+key]-d['loss_'+key]
            summary[key]=sorted(net(main)-net(v) for v in sources.values())
        for key in ['loss_long','delta_normal','delta_normal5','delta_empty']:
            summary[key]=sorted(main[key]-v[key] for v in sources.values())
        p['loo'][name]=summary
    for name,t in p['totals'].items():
        assert sum(t[f'w{i}_files'] for i in range(3))==p['base']['files']
        assert t['positions']==5*t['w'] and t['normal']<=t['normal5']
        if name in p['random200']:
            assert p['random200'][name]['w']['equal']==200 and p['subset_mean'][name]['w']==t['w']
    return p


def run(pin):
    start=time.process_time()
    seal=lock.read(lock.HERE/'seal.json',pin); cfg,parent,files=lock.verify(seal['lock'])
    data=lock.HERE/'private.jsonl'
    assert seal['predictions']==lock.digest(data) and seal['replay']==[52,52]
    assert seal['at']<=time.time()
    lock.write('opened.json',dict(seal=pin,at=time.time()))
    load=load_grouping(cfg,files)
    panels={}
    for tag in 'ABCD':
        p={k:defaultdict(Counter) for k in ['totals','fixed','prefix','subset_mean','location']}
        p.update(base=Counter(),read=Counter(),source=defaultdict(lambda:defaultdict(Counter)),
                 random=defaultdict(lambda:[Counter() for _ in range(200)]))
        panels[tag]=p
    seen=set()
    with data.open() as f:
        for line in f:
            row=json.loads(line); key=row.pop('key'); assert key not in seen; seen.add(key)
            path=Path('in')/(key+'.npz'); assert lock.digest(path)==files[key]
            with np.load(path,allow_pickle=False) as x:
                boxes=x['boxes']; n=len(x['d'])
            tag,src,y=load(key); assert len(y)==n
            process(panels[tag],row,y,boxes,src)
    assert seen==files.keys() and seal['predictions']==lock.digest(data)
    lock.verify(seal['lock'])
    for p in panels.values():
        finish(p)
    checks=dict(implementation=lock.revision(),lock=seal['lock'],seal=pin,replay=seal['replay'],
                prediction_cpu_s=seal['cpu_s'],prediction_peak_kib=seal['peak_kib'],numpy=seal['numpy'],
                scoring_cpu_s=time.process_time()-start,scoring_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                guarantee=False,K=None,old_hits=None,old_deletions=0,max_w=2,replicates=200)
    print('SUMMARY',lock.write('panels.json',dict(checks=checks,panels=panels)))
    print('source group counts',[panels[s]['loo']['EDGE2']['groups'] for s in 'AB'])

if __name__=='__main__':
    run(sys.argv[1])
