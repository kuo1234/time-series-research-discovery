from routes import *
from itertools import combinations

def tests():
    for w in [240,480]:
        for n in (w,w+3,6*w):
            nr=(n-w+w//4-1)//(w//4)+1;v=backproject(n,w,np.ones((nr,15)));assert np.array_equal(v,np.ones(n))
        assert np.array_equal(backproject(w,w,np.arange(15)[None,:]),np.repeat(np.arange(15),w//15))
    # sustained band has stronger support than an isolated dominant point
    x=np.zeros(600);x[250:311]=2;x[80]=20
    q=proposals(x,[(435,501)],[[61,61]]);assert q[0]==(2.,280) and all(c//60!=1 and not 405<=c<=530 for v,c in q)
    for n in range(3,10):
        for L in range(1,n+1):
            for p in range(n):
                for new in combinations(range(n),2):
                    reachable=all(not(j<=p<j+L) or any(j<=v<j+L for v in new) for j in range(n-L+1));assert reachable==check(n,[p],new,L)
    a=dict(n=550,base=[[4,4],[84,84]],short=[(10.,0.,[140,140]),(3.,9.,[210,210])],pools={k:[(1.,280)] for k in ['deep','cache','shift']});keys=list(range(10));r,safe=assign(keys,{k:a for k in keys});assert not safe and r['SAFE']==r['RAW']
    for mode,v in r.items():assert sum(map(len,v.values()))==dict(BASE=0,EXTRA=5,MORE_RAW=5).get(mode,4)
    print('PASS: projection, plateau, long coverage, fallback, budget')
if __name__=='__main__':tests()
