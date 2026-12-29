"""Blinded, batched implementation of background22; no truth or raw inputs."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common22 import *
from receive22 import S0,ADD

def references(t,w,cap,rng):
    n=len(t)
    pool=np.linspace(0,n-1,min(n,cap+3),dtype=int)
    avail=abs(t[:,None]-t[pool])>=w
    sizes=avail.sum(1)
    counts=np.minimum(cap,sizes)
    ids=np.full((n,int(counts.max())),-1,dtype=int)
    if rng is None:
        for m in np.unique(sizes):
            select=sizes==m
            raw=np.nonzero(avail[select])[1].reshape(int(select.sum()),m)
            pick=np.linspace(0,m-1,cap,dtype=int) if m>cap else np.arange(m)
            ids[select,:len(pick)]=pool[raw[:,pick]]
    else:
        # Valid indices form two disjoint ranges; draw on their concatenation.
        lo=np.searchsorted(t,t-w,'right')
        hi=np.searchsorted(t,t+w,'left')
        for i,m in enumerate(counts):
            x=rng.choice(n-hi[i]+lo[i],size=m,replace=False)
            ids[i,:m]=np.where(x<lo[i],x,x+hi[i]-lo[i])
    return counts,ids

def columns(x,t,w,cap,shift,tail,rng,third=None):
    assert x.shape==(len(t),15,30) and np.isfinite(x).all()
    assert len(t) and np.all(np.diff(t)>0) and 1<=cap<=256 and shift in (0,1)
    counts,ids=references(t,w,cap,rng)
    z=x.astype(np.float64)
    if tail:
        gen=np.random.Generator(np.random.PCG64(2101))
        proj=np.vstack([np.repeat(np.eye(2),15,axis=1),2*gen.integers(2,size=(24,30))-1])
        z=np.round(np.einsum('ncd,kd->nck',z,proj,optimize=False),6)
    ref=np.roll(z,shift,axis=1) if shift else z
    raw=np.full((len(t),15),.5)
    for m in np.unique(counts[counts>=8]):
        ix=np.flatnonzero(counts==m)
        step=max(1,2048//m)
        for j in range(0,len(ix),step):
            rows=ix[j:j+step]
            ii=ids[rows,:m]
            v=ref[ii]
            if tail:
                q=((v<z[rows,None]).sum(1)+.5*(v==z[rows,None]).sum(1)+.5)/(m+1)
                raw[rows]=-np.log(2*np.minimum(q,1-q)).mean(-1)
            else:
                v-=z[rows,None]
                np.square(v,out=v)
                d=np.sqrt(v.mean(-1))
                if third is None:
                    raw[rows]=np.partition(d,2,axis=1)[:,2]
                else:
                    order=np.argsort(d,axis=1,kind='stable')[:,2,:]
                    raw[rows]=np.take_along_axis(d,order[:,None],axis=1)[:,0]
                    third[rows]=t[np.take_along_axis(ii,order,axis=1)]
    ok=counts>=8
    if ok.any():
        raw[ok]=bg.ranks(raw[ok])
    return raw,counts,ids

def context(n,bank,cap=64,shift=0,tail=False,rng=None,diagnostics=None):
    assert set(bank)==set(s.GLOBAL)
    out={}
    for w in s.GLOBAL:
        t,x=bank[w]
        all_t,a,b=bg.axes(n,w)
        assert t.dtype==np.int64 and np.array_equal(t,all_t)
        assert x.shape==(len(t),15,30) and x.dtype==np.float32 and np.isfinite(x).all()
        views=[]
        for ab,sub in zip('AB',(a,b)):
            if not len(sub):
                views.append((np.full(n,.5),np.zeros(n,dtype=int)))
                continue
            third=None if diagnostics is None else np.full((len(sub),15),-1,dtype=np.int64)
            values,count,_=columns(x[np.searchsorted(t,sub)],sub,w,cap,shift,tail,rng,third)
            if diagnostics is not None:
                diagnostics[f'third{w}{ab}']=third
                diagnostics[f'count{w}{ab}']=count
                diagnostics[f'view{w}{ab}']=values
            views.append(bg.paint(n,sub,w,values,count))
        out[w]=(np.maximum(views[0][0],views[1][0]),np.minimum(views[0][1],views[1][1]))
    return out

def compute(j,bank,arm):
    assert j.dtype==np.float64 and arm in ('R22','S22')
    aux={}
    main=context(len(j),bank,diagnostics=aux)
    result={}
    for rule in ('both','240','960','no_short'):
        name=arm if rule=='both' else arm+'_'+rule.upper()
        result[name]=bg.revise(j,main,rule=rule)[0]
    for suffix,opts in (('TAIL',dict(tail=True)),('16',dict(cap=16)),('256',dict(cap=256)),
                        ('WRONG',dict(shift=1)),('RANDOM',dict(rng=np.random.Generator(np.random.PCG64(2208))))):
        result[arm+'_'+suffix]=bg.revise(j,context(len(j),bank,**opts))[0]
    return result,aux

def one(k):
    row=idx[k]
    j=arrays(OLD/'historical'/(k+'.npz'),row['tracks'])['J14']
    assert digest(j)==row['j'] and j.shape==(row['n'],)
    if arm=='R22':
        data=arrays(OLD/'g21'/(k+'.npz'),row['energy'])
        bank={w:(data[f't{w}'],data[f'w{w}_l4']) for w in s.GLOBAL}
        curves,aux=compute(j,bank,arm)
    else:
        r=signed[k]
        data=arrays(H/'peer_bank'/(r['name']+'.npz'),r['output'])
        def view(field):
            return {w:(data[f't{w}'],data[f'{field}{w}']) for w in s.GLOBAL}
        curves,aux=compute(j,view('signed'),arm)
        curves['S22_2209']=bg.revise(j,context(len(j),view('second')))[0]
        curves['R22_REDRAW']=bg.revise(j,context(len(j),view('energy')))[0]
        # Recompute the score from the primary images with verified redraw probes.
        curves['S22_REDRAW']=bg.revise(j,context(len(j),view('signed')))[0]
        assert digest(curves['S22_REDRAW'])==digest(curves['S22'])
    assert all(v.dtype==j.dtype and v.shape==j.shape and np.isfinite(v).all() for v in curves.values())
    return dict(curves=stash(folder/(k+'.npz'),curves),aux=stash(folder/(k+'_aux.npz'),aux),
                fields={f:digest(x) for f,x in curves.items()},j=row['j'],n=len(j))

def run(which,workers,bankpin=None):
    global arm,idx,folder,signed
    env()
    assert which in ('R22','S22')
    cfg=frozen(S0)
    arm=which
    idx=roster(cfg)
    folder=H/arm
    folder.mkdir(exist_ok=True)
    if arm=='S22':
        book=load(H/'validate_bank/accepted.json',bankpin)
        assert book['add']==ADD and set(book['files'])==set(idx)
        signed=book['files']
    else:
        assert bankpin is None
    src=OLD/'g21' if arm=='R22' else H/'peer_bank'
    receipt=dict(s0=S0,device=ADD,bank=bankpin,arm=arm,index=cfg['index'],
                 code=sha(__file__),adapter=sha(H/'receive22.py'),test=sha(H/'test_read22.py'))
    pin=check(folder/'recipe.json',receipt)
    restrict([folder,src,OLD/'historical',Path(__file__).resolve()],[OLD/'render',OLD/'geometry',OLD/'alarm'])
    batch(arm,pin,sorted(idx,key=lambda k:(-idx[k]['n'],k)),workers,one)

if __name__=='__main__':run(*sys.argv[1:])
