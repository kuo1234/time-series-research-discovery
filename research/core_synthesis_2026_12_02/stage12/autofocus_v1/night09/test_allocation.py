import numpy as np
from allocation import allocate
rng=np.random.default_rng(827101)
for n in (61,300,3000,6000):
    x={k:rng.normal(size=n) for k in ('c','c2','d','deep','fine','local','ink')}
    x['deep'][n//4:n//2]+=9
    for k in ('fine','local','d'):x[k][n//3]+=10
    a=allocate(x)
    assert a['A2'][0]==a['A3'][0]==a['A4'][0]
    assert a==allocate({k:v.copy() for k,v in reversed(list(x.items()))})
    if n>=300:assert a['A4'][0]
print('PASS: three mask policies keep identical long centers')
