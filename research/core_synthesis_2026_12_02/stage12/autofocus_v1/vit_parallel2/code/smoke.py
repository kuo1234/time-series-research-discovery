from common import *
import predict,explore,localize as loc
from grid import test,far
assert test()==7
for n in [541,601,900,1079,1080,2011,2500]:
 x=np.random.default_rng(n).normal(size=n)
 for j in range(n//60):assert explore.legal(x,j)==(len(far(x,60,j) or [])==2)
for t in range(60):
 st=np.array([0,5]);idx,s,c,a,b=windows(st,t,0,65);assert idx==0 and c==4*(t//4) and t in range(a,b)
assert windows(st,62,60,65)==(1,5,61,60+1,65)
assert explore.adopt((8,10,6,11,False),11,set())==8 and explore.adopt((8,10,6,11,False),10,set())==10
assert explore.adopt((8,10,6,11,True),10,set())==8 and explore.adopt((8,10,6,11,False),10,{10})==8
for n in range(1,10):
 for count in range(1,min(n,4)+1):
  w=loc.NS(i=0,a=0,b=n,p=0);g={'s60':np.array([0]),'dual':np.ones((1,60))};v=loc.refine(w,list(range(count)),g,None,'LOCK2');assert all(a[1]==a[2] for a in v)
print('GEOMETRY OK')
stage=sys.argv[1];predict.registry=predict.inputs([stage]);predict.target=B/sys.argv[2];predict.target.mkdir();keys=sorted(predict.registry,key=lambda k:predict.registry[k][1]['T']);
for k in [keys[0],keys[len(keys)//2],keys[-1]]:
 print('TEST',k,predict.one(k))
print('PASS',stage)
