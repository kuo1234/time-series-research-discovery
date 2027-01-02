"""Post-opening diagnostics only. No truth-filtered reference can enter the score ledger."""
import sys
from collections import Counter,defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common22 import np,s,bg,load,arrays,H,OLD,digest
import read22,phase21

def events(y):
    assert y.ndim==1 and y.dtype==bool
    ids=y*np.cumsum(np.diff(y.astype(int),prepend=0)>0)
    size=np.bincount(ids,minlength=1)
    size[0]=0
    return ids,size[ids]

def within(y,starts,z):
    _,length=events(y)
    assert z.shape==(5,61) and z.dtype==np.float64 and np.isfinite(z).all()
    rows=defaultdict(Counter)
    for a,x in zip(sorted(starts),z):
        sizes=length[a:a+61]
        single=np.flatnonzero(sizes==1)
        neg=x[sizes==0]
        tags=['all','long_present' if (sizes>=61).any() else 'no_long']
        if not sizes.any():
            tags.append('background')
        if len(single):
            tags.append('endpoint' if 0 in single or 60 in single else 'interior')
            tags.append('with_other' if np.count_nonzero(sizes)>1 else 'alone')
        pair=len(single)>=2
        impossible=0
        if pair:
            gap=int(np.diff(single).min())-1
            impossible=int(gap<2)
            tags.append('gap1' if gap==1 else 'gap2_4' if gap<5 else 'gap5_15' if gap<16 else 'gap16_60')
        delta=neg[None,:]-x[single,None]
        cost=int((delta>0).sum()*2+(delta==0).sum())
        def double(gap):
            order=np.argsort(-x,kind='stable')
            p=order[0]
            q=next(j for j in order if abs(j-p)>=gap)
            return int(sizes[p]==sizes[q]==1)
        for tag in tags:
            rows[tag].update(total=1,singles=len(single),pairs=delta.size,cost2=cost,
                             ties=int((delta==0).sum()),windows=int(bool(delta.size)),
                             rate_sum=cost/(2*delta.size) if delta.size else 0.,
                             double_windows=int(pair),impossible=impossible,
                             double=double(3) if pair else 0,double_relaxed=double(1) if pair else 0)
    for row in rows.values():
        row['files']=int(bool(row['windows']))
        row['file_sum']=row['rate_sum']/max(1,row['windows'])
    return rows

def platform(y,start,ids,x,v,singles=None):
    if singles is None:
        singles=events(y)[1]==1
    pos=start+ids
    assert pos.shape==x.shape==v.shape and np.all(np.diff(ids)==1) and 0<=pos[0]<=pos[-1]<len(y)
    t=pos[singles[pos]]
    r=bg.peak_report(x,v)
    r.update(frames=1,singles=len(t),single_frames=int(bool(len(t))))
    for name,u in [('base',x),('after',v)]:
        points=pos[u==u.max()]
        dt=abs(t[:,None]-points).min(axis=1)
        r[name+'_size']=len(points)
        r[name+'_positive']=int(y[points].sum())
        r[name+'_first_exact']=int(points[0] in t)
        for j,field in enumerate(('exact','within1','within2')):
            r[name+'_'+field]=int((dt<=j).sum())
    return r

def phase(y,data,prior=None):
    singles=events(y)[1]==1
    out={}
    for w in s.GLOBAL:
        ids,_=phase21.aligned(w)
        t=data[f't{w}']
        for layer in s.LAYERS:
            for arm in s.MAIN:
                prefix=f'{arm}_{w}_{layer}_'
                for tag in ('aligned','wrong','left','right','shuffle','dup','repeat'):
                    key=f'{arm}/{w}/{layer}/{tag}'
                    total=Counter()
                    for i,a in enumerate(t):
                        x=data[prefix+'base'][i]
                        v=data[prefix+tag][i]
                        row=platform(y,a,ids,x,v,singles)
                        if prior is not None:
                            p=prior[key][i]
                            assert p['position']==a and all(row[k]==p[k] for k in ('first','nearest','rank_mae','overlap','center'))
                            assert p['base']==ids[x==x.max()].tolist() and p['after']==ids[v==v.max()].tolist()
                        total.update(row)
                    out[key]=total
    return out

def filtered(y,t,w,x,cs):
    # Same selected references as the blind arm, then remove all non-normal frames.
    normal=cs[t+w]==cs[t]
    x=x.astype(float)
    raw=np.full((len(t),15),.5)
    count=np.zeros(len(t),int)
    for i,ref in enumerate(bg.references(t,w,64)):
        ix=ref[normal[ref]]
        count[i]=len(ix)
        if len(ix)>=8:
            distances=np.sqrt(np.mean((x[ix]-x[i])**2,axis=-1))
            raw[i]=np.partition(distances,2,axis=0)[2]
    valid=count>=8
    if valid.any():
        raw[valid]=bg.ranks(raw[valid])
    return bg.paint(len(y),t,w,raw,count)

def references(y,bank,aux):
    ids,length=events(y)
    cs=np.r_[0,y.cumsum()]
    rows,clean={},{}
    for w in s.GLOBAL:
        all_t,desc=bank[w]
        axes=bg.axes(len(y),w)
        assert np.array_equal(all_t,axes[0])
        maps=[]
        for side,t in zip('AB',axes[1:]):
            name=f'{w}{side}'
            if not len(t):
                rows[name]=dict(frames=0,columns=0,missing=1)
                maps.append((np.full(len(y),.5),np.zeros(len(y),int)))
                continue
            x=desc[np.searchsorted(all_t,t)]
            third=np.full((len(t),15),-1,np.int64)
            values,count,_=read22.columns(x,t,w,64,0,False,None,third)
            for field,v in [('third',third),('count',count),('view',values)]:
                assert np.array_equal(aux[field+name],v)
            ok=count>=8
            ref=third[ok]
            query=t[ok,None]
            left=np.minimum(query,ref)+w-1
            right=np.maximum(query,ref)
            assert np.all(left<right)
            same=(length[left]>=61)&(ids[left]==ids[right])
            rows[name]=dict(frames=len(t),columns=ref.size,missing=0,supported=int(ok.sum()),
                same_long=int(same.sum()),contaminated=int((cs[ref+w]>cs[ref]).sum()),
                **{f'n{c}':int(n) for c,n in zip(*np.unique(count,return_counts=True))})
            maps.append(filtered(y,t,w,x,cs))
        clean[w]=(np.maximum(maps[0][0],maps[1][0]),np.minimum(maps[0][1],maps[1][1]))
    return rows,clean

def support(y,j,curves,bank,aux,arm,top):
    rows,clean=references(y,bank,aux)
    maps={cap:read22.context(len(y),bank,cap=cap) for cap in (8,16,64)}
    assert np.array_equal(curves[arm],bg.revise(j,maps[64])[0])
    assert np.array_equal(curves[arm+'_16'],bg.revise(j,maps[16])[0])
    length=events(y)[1]
    idx=np.flatnonzero(y&~np.r_[False,y[:-1]])
    inside=np.zeros(len(y),bool)
    for a in idx[length[idx]>=61]:
        inside[a+30:a+length[a]-30]=True
    zones=dict(normal=~y,single=length==1,short2=(length>1)&(length<61),
               boundary=(length>=61)&~inside,inner=inside)
    assert sum(int(z.sum()) for z in zones.values())==len(y)
    for w in s.GLOBAL:
        common=np.logical_and.reduce([m[w][1]>=8 for m in maps.values()])
        for cap,m in maps.items():
            v,count=m[w]
            normal=common&~y
            rows[f'cap{cap}/{w}']=dict(points=len(y),common=int(common.sum()),normal=int(normal.sum()),
                rank_sum=float(v[normal].sum()),available=int((count>=8).sum()),at_cap=int((count==cap).sum()),
                zero_files=int(count.max()<8))
    before=top(j,max(1,len(j)//100))
    for name,x in [(arm,curves[arm]),(arm+'_CLEAN_DIAGNOSTIC',bg.revise(j,clean)[0])]:
        after=top(x,int(before.sum()))
        for zone,z in zones.items():
            rows[name+'/'+zone]=dict(points=int(z.sum()),changed=int((z&(j!=x)).sum()),
                before=int((z&before).sum()),after=int((z&after).sum()),kept=int((z&before&after).sum()),
                exits=int((z&before&~after).sum()),entries=int((z&after&~before).sum()),
                changed_top=int((z&before&(j!=x)).sum()))
    return rows

def setup(b):
    b.phases=load(OLD/'phase21_read/done.json',b.cfg['books']['phase21_read'])['files']
    assert set(b.phases)==b.prev.repeat
    if 'S22' in b.books:
        b.signed=load(H/'validate_bank/accepted.json',b.opened['parents']['signed'])['files']
    return dict(phase=b.cfg['books']['phase21_read'])

def inspect(b,k):
    import d20
    from native21 import m
    y=b.labels(k)[0].astype(bool)
    j=arrays(OLD/'historical'/(k+'.npz'),b.idx[k]['tracks'])['J14']
    assert digest(j)==b.idx[k]['j']
    curves=b.ranking(k)
    result=d20.pair_rows(y,j,curves)
    result.update(phase={},reference={})
    for a in b.cfg['primary']:
        if a not in b.books:
            continue
        aux=arrays(H/a/(k+'_aux.npz'),b.books[a][k]['aux'])
        if a=='R22':
            raw=arrays(OLD/'g21'/(k+'.npz'),b.idx[k]['energy'])
            bank={w:(raw[f't{w}'],raw[f'w{w}_l4']) for w in s.GLOBAL}
        else:
            r=b.signed[k]
            raw=arrays(H/'peer_bank'/(r['name']+'.npz'),r['output'])
            bank={w:(raw[f't{w}'],raw[f'signed{w}']) for w in s.GLOBAL}
        del raw
        result['reference'][a]=support(y,j,curves,bank,aux,a,m.alarm13.top)
    z=arrays(H/'joint_cache'/k/'maps.npz',b.books['joint_cache'][k]['maps'])
    starts=load(OLD/'geometry'/(k+'.json'),b.idx[k]['geometry'])['o']['starts']
    result['within']={a:within(y,starts,v) for a,v in z.items()}
    if k in b.phases:
        data=arrays(OLD/'phase21_read'/(k+'.npz'),b.phases[k]['output'])
        result['phase']=phase(y,data,b.outputs('G22',k))
    return result

if __name__=='__main__':
    from open22 import evaluate
    evaluate('diagnose',inspect,*sys.argv[1:],setup=setup,dependencies=[read22.__file__])
