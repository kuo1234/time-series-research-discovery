"""MIX10 geometry and cached visual proposals only. No filesystem interface."""
from bisect import bisect_left
import numpy as np

def check(n,old,now,length=61):
    # Failure iff a gap in the final set contains a lost point and has >=length integers.
    x=[-1,*sorted(now),n]
    for p in set(old)-set(now):
        j=bisect_left(x,p)
        if x[j]-x[j-1]>length:return False
    return True

def midrank(x):
    _,inv,cnt=np.unique(x,return_inverse=True,return_counts=True)
    return ((np.cumsum(cnt)-cnt*.5)/len(x))[inv.reshape(-1)]

def peaks(x):
    if np.ptp(x)==0:return np.array([],int)
    a=np.r_[0,np.flatnonzero(np.diff(x))+1];v=x[a];return a[np.r_[True,v[1:]>v[:-1]]&np.r_[v[:-1]>v[1:],True]]
