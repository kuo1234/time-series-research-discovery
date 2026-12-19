"""lab: input, permutation, time-axis and negative-control contracts."""
import numpy as np
from encode import paired
from score import distances,recurrence

for offset in (0,53):
    z = paired(0,offset,.03)[28800:].reshape(5,24,240)
    assert np.array_equal(z[0,:12],z[1,:12])
    assert np.array_equal(z[0,14:],z[1,14:])
    assert np.array_equal(z[0].ravel()[:2880+offset],z[4].ravel()[:2880+offset])

rng = np.random.default_rng(0)
c = rng.normal(size=(76,15,896)).astype('f')
s = np.arange(76)*60
normal = distances(c[:2],c[2:])
flipped = distances(c[1::-1],c[2:])
changed = c[:2].copy()
changed[0] = c[7]
assert np.array_equal(normal['mean'],distances(changed,c[2:])['mean'])
assert np.array_equal(normal['bag'],np.minimum(normal['direct'],normal['reverse']))
assert np.allclose(normal['direct'],flipped['reverse'])
assert np.allclose(normal['bag'],flipped['bag'])
for arm in ['main','disjoint','template']:
    row,count,ready,_ = recurrence('white_0_1',6,c,s,arm)
    assert np.all(count>=1) and np.all(np.diff(ready)>=0)
    assert count.max()==(1 if arm=='disjoint' else 4)
    if arm=='template':
        assert row['active']==0 and row['effective']==0
print('PASS')
