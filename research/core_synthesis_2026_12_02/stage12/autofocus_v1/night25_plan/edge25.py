"""Label-free boundary controls. These are stress tests, not recommended deletion rules."""
import numpy as np
from review25 import need


def side(n, box):
    l,r,p = map(int,box)
    need(0<=l<=p<r<=n,'parent')
    c = max(8, r-l)
    u = l-(c-r+l)//2
    f = min(64,max(8,(c+3)//4))
    return int(u<f), int(n-u-c<f)


def flag(n,box,mode):
    l,r,p = box
    left,right = side(n,box)
    if mode == 'both':
        return bool(left or right)
    if mode == 'first':
        return bool(left)
    if mode == 'last':
        return bool(right)
    if mode == 'touch':
        return l==0 or r==n
    if mode == 'near':
        return bool(left or right) and l>0 and r<n
    if mode == 'peak':
        return p==0 or p==n-1
    raise ValueError('mode')
