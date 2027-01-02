"""Compare all private frozen system outputs byte-for-byte before crediting a side channel."""
import argparse
import numpy as np
from common34 import check, digest, read, vector

KEYS='res j14 m2 boxes primary secondary locks o'


def same(a,b):
    check(set(a)==set(b)==set(KEYS.split()), 'missing protected outputs')
    n=a['res'].size
    for k in ('res','j14'):
        vector(a[k],n)
    for k in ('m2','locks'):
        check(a[k].shape==(n,) and np.isin(a[k],[0,1]).all(),k)
    for k,v in a.items():
        check(v.dtype.kind in 'fiub' and np.isfinite(v).all(),'invalid protected output')
        x=b[k]
        check(v.dtype.str==x.dtype.str and v.shape==x.shape and v.tobytes()==x.tobytes(),
              'changed protected '+k)
    return digest(a)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('before')
    p.add_argument('after')
    a=p.parse_args()
    print(same(read(a.before,KEYS),read(a.after,KEYS)))
