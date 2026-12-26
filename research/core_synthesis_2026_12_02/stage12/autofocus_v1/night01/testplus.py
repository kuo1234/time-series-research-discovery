from plus import *
from itertools import product
count=0;improve=0
for n in range(3,8):
    for state in product(range(4),repeat=n):
        old={i for i,c in enumerate(state) if c in (1,2)};locked={i for i,c in enumerate(state) if c==2};new=[i for i,c in enumerate(state) if c==3]
        if not new or not old-locked or len(new)>4:continue
        for length in (2,3):
            need=[set(range(j,j+length)) for j in range(n-length+1) if old.intersection(range(j,j+length))];val=[]
            for fill in [False,True]:
                drop,take=best(old,locked,n,range(n),new,fill,length)
                feasible=lambda s:all(w&s for w in need)
                assert feasible((old-set(drop))|(set(take) if fill else set())) and not locked.intersection(drop)
                ans=next(list(t) for k in range(len(new),-1,-1) for t in combinations(new,k) if any(feasible((old-set(b))|(set(t) if fill else set())) for b in combinations(old-locked,k)))
                assert take==ans;val.append(len(take));count+=1
            assert val[0]<=val[1];improve+=int(val[0]<val[1])
print('PASS',count,improve)
