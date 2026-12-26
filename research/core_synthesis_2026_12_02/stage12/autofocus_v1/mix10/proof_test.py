from method import check
from itertools import product
ncase=0
for n in range(1,8):
 for a in range(1<<n):
    old={i for i in range(n) if (a>>i)&1}
    for b in range(1<<n):
        new={i for i in range(n) if (b>>i)&1}
        longest=max([0]+[r-l for l in range(n) for r in range(l+1,n+1) if old.intersection(range(l,r)) and not new.intersection(range(l,r))])
        for length in range(1,n+2):
            assert check(n,old,new,length)==(longest<length);ncase+=1
assert check(100,[0,3,61],[0,61]) and not check(100,[0,3,62],[0,62])
assert check(61,[0,60],[60]) and not check(62,[0,61],[61])
assert all(check(110,[0,30,60,90],r) for r in [[0,30,90],[0,60,90]]) and not check(110,[0,30,60,90],[0,90])
print('GEOMETRY',ncase,'plus five edge cases')
