import sys,csv
from pathlib import Path as P
import numpy as np
sys.path.insert(0,str(P(__file__).resolve().parent));import metrics as m
# No R-MOVE OTHER draws: two strata, one fixed for ALT, both fixed for POS.
b=np.array([0,3]);d=np.array([1,4]);nt=np.array([0,1]);x=np.broadcast_to(b,(len(m.ALL),2)).copy();mv=x!=d;back=mv&(x==b);other=mv&~back
z=m._random_checks(x,b,d,nt,np.array([True,True]),[{},{}],mv,back,other)
assert z['strata']==2 and z['unpermutable'][m.ALL.index('R-POS:0')]==2 and z['unpermutable'][m.ALL.index('R-ALT:0')]==1
print('PASS: multiple strata without OTHER')
