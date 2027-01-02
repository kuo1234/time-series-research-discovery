from base import *
from collections import Counter,defaultdict
from bisect import bisect_left
from multiprocessing import get_context

def ceiling(w):
    # One distinct event per interval; exact bipartite matching.
    matched={}
    def go(i,used):
        for j in sorted(w[i]-used):
            used.add(j)
            if j not in matched or go(matched[j],used):matched[j]=i;return True
        return False
    return sum(go(i,set()) for i in range(len(w)))

def one(k):
    _,label,_,v=mp[k];x=array(P('in')/(k+'.npz'),idx[k]);y=array(P('../vit_parallel4/private/REAL/labels')/(label+'.npz'),truth[label])['y'];n=len(y)
    assert np.isin(y,[0,1]).all() and y.shape==x['d'].shape and y.ndim==1
    a,b=np.flatnonzero(np.diff(np.r_[0,y.astype(int),0])).reshape(-1,2).T
    ids=np.where(y>0,((y>0)&np.r_[True,y[:-1]==0]).cumsum()-1,-1)
    S=set(np.flatnonzero(b-a<=60));L=set(np.flatnonzero(b-a>60));I=set(np.flatnonzero(b-a==1))
    D=set(x['pts'].tolist());P0=set(x['p0'].tolist());mask=np.zeros(n,bool)
    for lo,hi in x['boxes']:mask[lo:hi]=True
    def hits(q):
        r=sorted(q);h=set(ids[r])-{-1};assert h=={j for j,(l,t) in enumerate(zip(a,b)) if bisect_left(r,l)<bisect_left(r,t)};return h
    def mask61(q):
        out=np.zeros(n-60,bool)
        for p in q:out[max(0,p-60):min(n-60,p+1)]=True
        return out
    orig=hits(D);cover=set(ids[mask])-{-1};covered=mask61(D);nn=lambda q:int(np.count_nonzero(y[sorted(q)]==0));normal=nn(D)
    z=out[k];r={};base=Counter(files=1,n=n,K=len(D),short=len(S),long=len(L),single=len(I),hit_s=len(orig&S),hit_l=len(orig&L),hit_i=len(orig&I),normal=normal,dup=len(D)-normal-len(orig),windows=n-60)
    for name,(drop,new) in z['arms'].items():
        mode=name.split(':')[0];anchor=D-set(drop);final=anchor|set(new);add=mode.startswith('ADD_');plus=mode.startswith('PLUS_');assert set(drop)<=D-P0 and P0<=final and len(drop)==(0 if add else len(new)) and len(new)<=4
        assert len(final)==len(D)+len(new)*add and len(new)==len({p//60 for p in new}) and all(2<=p<n-2 and (p-2)//60==(p+2)//60 and not mask[p-2:p+3].any() for p in new)
        if ':' in name:assert drop==z['arms'][mode][0] and len(new)==len(z['arms'][mode][1])
        safe=not (covered&~mask61(anchor)).any();assert safe or plus
        assert not (covered&~mask61(final)).any();h=hits(final);gain=h-orig;loss=orig-h;assert not loss&L
        points=nn(final);net=len(h&S)-len(orig&S);windows=[set(ids[p-2:p+3])-{-1} for p in new];seen=set().union(*windows)-orig
        row=Counter(K=len(final),moves=len(new),active=int(bool(new)),hit_s=len(h&S),hit_l=len(h&L),hit_i=len(h&I),gain_s=len(gain&S),lost_s=len(loss&S),gain_i=len(gain&I),lost_i=len(loss&I),gain_l=len(gain&L),lost_l=len(loss&L),normal=points,normal_up=int(points>normal),dup=len(final)-len(h)-points,unsafe_anchor=int(not safe),outside_s=len((gain-cover)&S),win=int(net>0),lose=int(net<0),empty5=sum(not w for w in windows),normal5=sum(nn(range(p-2,p+3)) for p in new),touch_s=len(seen&S),touch_i=len(seen&I),oracle_s=ceiling([(w-orig)&S for w in windows]),oracle_i=ceiling([(w-orig)&I for w in windows]))
        assert row['gain_s']<=row['oracle_s']<=min(len(new),row['touch_s']) and row['gain_i']<=row['oracle_i']<=row['oracle_s'] and row['dup']>=0
        r[name]=row
        original=mode.rsplit('_',1)[0];base_drop,base_take=z['arms'][original+'_CENTER'];assert drop==base_drop and all(abs(p-c)<=2 for p,c in zip(new,base_take,strict=True))
    gold=get(P('output2')/(k+'.json'),gold2[k])['arms']
    for m,f in [('GAIN','BASE'),('ADD_AGREE','ADD_AGREE')]:
        for t in ('CENTER','EDGE','STROKE'):assert z['arms'][m+'_'+t]==gold[f+'_'+t]
    return k,base,r

if __name__=='__main__':
    pin=sys.argv[1];s=get('seal4.json',pin);fr=get('freeze.json','ef70f42aa7e7ca7ac78421426c1ef779aa36d7f080dacb982a72e82e4ad285c4');assert s['start']<=s['end']<=time.time() and all(file(p)==h for p,h in get('config4.json',s['config'])['code'].items());gold2=get('seal2.json','31b7dd2bce1d78de981b80568da9a32609ee9571a520cd0371d8f9f6c4959c7e')['files']
    manifest=get('inputs.json',fr['inputs']);idx=manifest['files'];mp=get('private.json',manifest['roster']);panels=get('groups.json',fr['groups'])['panels'];out={k:get(P('output4')/(k+'.json'),h) for k,h in s['files'].items()};assert len(out)==20 and out.keys()==mp.keys()==idx.keys()
    op=file('opened4.json');prior=get('opened4.json',op);assert prior['seal']==pin and prior['script']==file('score4.py');put('rescore4.json',dict(opened=op,script=file(__file__),time=time.time()))
    truth=get('../vit_parallel4/out/REAL_opened.json','a85fa51a8ecf68db08580ee58bcee8fdc5d1b0c9a5c7bd73b47d0033b28ffc11')['truth'];meta={r['key']:r['source'] for r in csv.DictReader(io.StringIO(read('../vec870/private/list.csv','438ecd9882273a2f7ea1946d029cd2f546dbe59bd05b26958f588384e8084cbe').decode('utf-8-sig')))}
    with get_context('fork').Pool(4) as pool:rows={k:[b,r] for k,b,r in pool.map(one,sorted(mp))}
    summary={}
    for name,keys in panels.items():
        base=Counter();arms=defaultdict(Counter);src=defaultdict(Counter)
        for k in keys:
            b,r=rows[k];base.update(b);assert (b['single'] if name=='SINGLE10' else b['short'] and b['long']) and len(r)==30
            for arm,row in r.items():arms[arm].update(row);src[arm][meta[mp[k][-1]]]+=row['gain_s']-row['lost_s']
        assert len(arms)==30
        for arm,t in arms.items():
            assert t['hit_s']+t['hit_l']+t['normal']+t['dup']==t['K']
            t['loo_min']=sum(src[arm].values())-max(src[arm].values())
        base['sources']=len(src['GAIN_CENTER']);summary[name]=dict(base=base,arms=arms)
    print('DONE',put('receipt4.json',dict(opened=op,rows=put('rows4.json',rows),summary=put('summary4.json',dict(results=summary,cost=s['bill'])),end=time.time())))
