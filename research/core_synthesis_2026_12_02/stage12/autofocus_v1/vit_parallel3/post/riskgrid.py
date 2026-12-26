"""Counts on 61 nested operating points, no ground-truth input to predictions."""
import numpy as np
from scipy.special import ndtri

def counts(h,positive,left,right):
 # Count superlevel components by vertices minus edges in two path graphs.
 # The second contracts intervening normal runs between successive positives;
 # its component count equals number of non-empty alarms.
 thresholds=h.mean()+ndtri(1.-10.**(-np.arange(20,81)/20))*h.std()
 def above(v):
  a=np.searchsorted(thresholds,v,side='left')
  return np.bincount(a,minlength=62)[::-1].cumsum()[::-1][1:]
 points=above(h);components=points-above(np.minimum(h[1:],h[:-1]));tp=above(h[positive]);links=np.minimum(h[positive[1:]],h[positive[:-1]])
 if len(left)>1:
  gaps=np.r_[right[:-1]-1,left[1:]+1].reshape(2,-1).T.ravel();cuts=np.minimum.reduceat(h[:gaps[-1]],gaps[:-1])[::2];links[np.flatnonzero(np.diff(positive)>1)]=cuts
 empty=components-tp+above(links);short=right-left<=60
 mx=np.maximum.reduceat(h[:right[-1]],np.column_stack((left,right)).ravel()[:-1])[::2] if len(left) else np.empty(0)
 cov=above(mx[short]);assert min(empty)>=0 and np.all(points>=tp)
 return np.column_stack((empty,points-tp,cov))
if __name__=='__main__':
 rng=np.random.default_rng(700)
 for T in [1,12,121,504]:
  for prob in (0,.1,.6,1):
   for h in [np.ones(T),rng.integers(0,7,T),rng.normal(size=T)]:
    y=rng.random(T)<prob;L,R=np.flatnonzero(np.diff(np.r_[0,y,0])).reshape(-1,2).T
    for j,(empty,normal,covered) in enumerate(counts(h,np.flatnonzero(y),L,R),20):
     m=h>h.mean()+ndtri(1-10**(-j/20))*h.std();ab=np.flatnonzero(np.diff(np.r_[0,m,0])).reshape(-1,2)
     assert empty==sum(not y[a:b].any() for a,b in ab) and normal==(m&~y).sum() and covered==sum(m[a:b].any() for a,b in zip(L,R) if b-a<=60)
 print('risk grid brute force PASS',4*4*3*61)
