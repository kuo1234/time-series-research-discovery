"""Small constructed counterexamples with no stochastic truth."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from islands import np, scan, BLOCK, CUT, POS, AREA
from allocate import trial, MAIN, BASE
from reserve12 import calibrations, build
from return_floor import witness, gap_cost

y = np.zeros((3,600))
y[:,110:414] = 6
a = scan(y,[155],1)[1]
assert a[5,BLOCK]==1 and a[5,CUT]==0
y[:,245:249] = 0
before = y.copy()
z = scan(y,[155],1)[1]
assert np.array_equal(before,y)
assert z[0,BLOCK] and not z[5,BLOCK] and z[5,CUT] and 249<=z[5,POS]<414
g = witness(y,[155],z)
cost = gap_cost(y,[155],z,g)
assert g[0]>=3 and cost[0]<=.15
print("coarse and split areas",z[0,AREA],z[5,AREA],"centre",int(z[5,POS]))
w,g,cost = (np.repeat(v[None],128,axis=0) for v in (z,g,cost))
cal = calibrations()
counts = np.ones(128,dtype=int)
cap,q = build(w,counts,g,cost,cal)
assert cap[0]==6 and (q["old.off"]<0).all() and (q["old.v8"]>=0).sum()==6
assert (q["main.off"]<0).all()
cap,q = build(w,counts*0,g,cost,cal)
assert cap[0]==0 and all((i<0).all() for i in q.values())
print("OK | same-map controls, 6 seats, zero seats and full abstention")
