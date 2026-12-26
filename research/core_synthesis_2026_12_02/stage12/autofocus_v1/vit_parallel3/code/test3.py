from common import *
from ranking import *
import grid,location,localize,stress
assert grid.test()==7
for d in [np.ones(1),np.ones(61),np.arange(80.),np.r_[np.zeros(48),np.ones(6),np.zeros(89)]]:
 q=rank(d);a=protect(d,q,q,q);assert np.all(a[0]>=0) and np.all(a[0]<=a[1]);assert np.array_equal(hcurve(d,'Bi'),hcurve(d,'CAP240'));assert np.array_equal(top(np.ones(len(d)),1),np.arange(len(d))==0)
for f in range(4):assert len(stress.make_stress(7113371,f,f))==20
for n in [60,61,119,120,121,540]:
 d=np.ones(n);q=rank(d);st=np.unique(np.r_[np.arange(0,n-59,60),n-60]);g=dict(s60=st,dual=np.ones((len(st),60)));ctx=context(d,q,q);assert not parents(ctx,d,bounds(d>thresh(d,.1)),'.1');w=SimpleNamespace(a=0,b=n,p=0,i=0);ss,t=location.trial(w,[0,59],g,ctx,{'L4':q});assert [v[2] for v in location.accept(w,ss,t,'SAFE')]==[0,59]
print('PASS flat, ties, empty, grid, geometry, stress fixtures')
