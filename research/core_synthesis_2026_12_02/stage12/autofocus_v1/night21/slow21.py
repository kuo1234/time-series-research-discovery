"""Independent scalar checks of the no-label probe and the sealed readout."""
from pathlib import Path
import math,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common21 import H,s,np,loc,arrays,digest,env,load,sha,axis,check_bank,restrict
from seals21 import S0,validate_rank
from read21 import readout

def tail(descriptors,segment):
    a=descriptors.astype(float)
    if segment:
        a=np.stack([np.sort(a[:,max(0,min(c-2,10)):max(0,min(c-2,10))+5],axis=1)[:,2]
                    for c in range(15)],axis=1)
    flat=a.reshape(-1,30)
    rng=np.random.Generator(np.random.PCG64(2101))
    directions=np.vstack([[1]*15+[0]*15,[0]*15+[1]*15,rng.integers(0,2,(24,30))*2-1])
    scores=np.zeros(len(flat))
    for d in directions:
        vals=np.round(np.sum(flat*d,axis=1),6)
        for i,x in enumerate(vals):
            m=2*min(np.count_nonzero(vals<x),np.count_nonzero(vals>x))+np.count_nonzero(vals==x)
            scores[i]-=math.log(m/len(flat))/26
    return scores.reshape(len(a),15)

def slow(n,w,descriptors,segment):
    t,a,b=axis(n,w)
    out=[]
    for idx in (a,b):
        v=np.full(n,np.nan)
        if len(idx):
            z=tail(descriptors[idx],segment)
            for p in range(n):
                hits=[(abs(2*(p-t[j])-w+1),t[j],k) for k,j in enumerate(idx) if t[j]<=p<t[j]+w]
                if hits:
                    _,start,k=min(hits)
                    c=min(239,240*(p-start)//(w-1))//16
                    v[p]=z[k,c]
        out.append(v)
    return np.fmin(*out)

def check(root,name,n):
    p=root/(name+".npz")
    x=arrays(p,sha(p))
    widths=s.GLOBAL if n==1440 else s.ZOOM
    bank={w:(axis(n,w)[0],{l:x[f"{w}_{l}"] for l in s.LAYERS}) for w in widths}
    pinned=check_bank(bank,n,n==120)
    ref=readout(bank,n,n!=120)
    if n==1440:
        validate_rank(ref,n)
    else:
        assert (s.columns(15)==np.arange(15)).all()
    maximum=0.
    for l in s.LAYERS:
        for segment in ([False,True] if n==1440 else [False]):
            v=[slow(n,w,bank[w][1][l],segment) for w in widths]
            if n==1440:
                a=("T21" if segment else "P21")+("" if l==4 else "_"+str(l))
                value=np.maximum.reduce(v)
            else:
                a="Z21" if l==4 else "Z"+str(l)
                value=np.minimum(v[0],v[1])
            err=abs(value-ref[a]).max()
            assert err<1e-10,(a,err)
            maximum=max(maximum,err)
    w=widths[0]
    t,arr=bank[w]
    for broken in ((t[:-1],{l:v[:-1] for l,v in arr.items()}),(t,{4:arr[8],8:arr[4],12:arr[12]})):
        try:
            check_bank(dict(bank)|{w:broken},n,n==120,pinned)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted damaged probe")
    print(name,"readout",maximum,"layer and frame rejection OK")

def main():
    env()
    cfg=load(H/"freeze.json",S0)
    root=H/"smoke2"
    restrict([root],[H/"render",H/"geometry",H/"history"])
    done=load(root/"done.json",cfg["probes"][0])
    token=arrays(root/"tokens.npz",done["test"]["sample"])
    fp=arrays(root/"global.npz",sha(root/"global.npz"))
    for l,h in zip(s.LAYERS,done["blank"]):
        blank=token[f"blank{l}"]
        assert digest(blank)==h
        u=token[str(l)].astype(float)-blank.astype(float)
        v=np.empty((2,15,30))
        for col in range(15):
            for row in range(15):
                z=u[:,row,col]
                v[:,col,row]=np.sqrt(np.sum(z*z,axis=1))
                v[:,col,row+15]=np.mean([np.sqrt(np.sum((z-u[:,row,i])**2,axis=1))
                    for i in (col-1,col+1) if 0<=i<15],axis=0)
        err=abs(v-fp[f"60_{l}"][:2]).max()
        assert err<2e-6
        print("descriptor",l,err)
    check(root,"global",1440)
    check(root,"zoom",120)

if __name__=="__main__":
    main()
