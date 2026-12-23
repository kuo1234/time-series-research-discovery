"""Check diagonal joins against direct distances and five toy events."""
from profile_cpu import profiles,measure,np
from freeze import classify,LEVELS
from scipy.spatial.distance import cdist


def check_join():
    x=np.random.default_rng(28).normal(size=460)
    x[18:58]=0
    y=np.zeros(len(x),int)
    y[80:83]=y[220:240]=1
    for m in (8,40,121):
        q,z,d,mp=profiles(x,y,m,True)
        w=np.lib.stride_tricks.sliding_window_view(x,m)
        assert np.array_equal(q,np.lib.stride_tricks.sliding_window_view(y,m).any(1))
        std=w.std(1,keepdims=True)
        u=(w-w.mean(1,keepdims=True))/np.where(std==0,1,std)
        near=np.abs(np.subtract.outer(np.arange(len(w)),np.arange(len(w))))<=m
        for arr,target in [(u,z),(w,d)]:
            dist=cdist(arr,arr)
            if arr is u:
                np.testing.assert_allclose(np.where(near,np.inf,dist).min(1),mp,atol=1e-6)
            dist[q[None,:]|(near&~q[:,None])]=np.inf
            np.testing.assert_allclose(dist.min(1),target,atol=1e-6)


def toys():
    p=64
    for expected in ('SHORT','CYCLE','LONG','AMP','NONE'):
        x=np.zeros((32,p))
        x[:,16]=1
        x[:,48]=-1
        if expected=='LONG':
            x[:,48]=0
            x[1::2,16]=-1
            x[16]=x[15]
        elif expected=='SHORT':
            x[16,17]=10
        elif expected=='CYCLE':
            x[:,48]=-2
            x[:,32]=3
            x[16,8:24],x[16,40:56]=x[16,40:56].copy(),x[16,8:24].copy()
        elif expected=='AMP':
            x[:]=0
            x[::8,32]=1
            x[16]*=2
        a,b=16*p,17*p
        if expected=='SHORT':
            a,b=a+17,a+18
        y=np.zeros(x.size,int)
        y[a:b]=1
        row={}
        for k,m in zip(LEVELS,(16,64,192)):
            out=measure(x.ravel(),y,m,[(a,b)],500,False)
            for v in ('z','raw'):
                row[k+'_'+v]=out[v][0]
        print(expected,classify(row),row)
        assert classify(row)==expected


if __name__=='__main__':
    check_join()
    toys()
