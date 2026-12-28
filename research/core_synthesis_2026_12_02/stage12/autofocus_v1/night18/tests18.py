import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from blind18 import rank18, outside18, bridge18, np, trims

def rejects(fn,*args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError("negative control accepted")

for n in (1,2,3,6,7,18,19,59,60,61,62,240,241,242,480,481,482,900):
    x=np.arange(n,dtype=float)%5
    fields=dict.fromkeys(("fine","local","c","c2","deep"),x)
    rows,plans=rank18.predict(fields,x)
    assert all(len(v)==n for v in rows.values())
    for a in plans:
        assert np.array_equal(np.sort(x),np.sort(rows[a]))
    assert (rows["R18_BAND"]>=x).all()
    rejects(rank18.predict,{**fields,"deep":x[:-1]},x)
rejects(rank18.exchange,x,[(1,3),(3,4)])
rejects(rank18.exchange,x,[(0,len(x))])
for gap in (2,3):
    z=np.zeros(305)
    z[60]=3
    z[60+gap]=2
    marks=outside18.marks(z,range(0,305,61))
    assert (60+gap in marks)==(gap==3)
rejects(bridge18.coordinates,[305],305)
rejects(bridge18.coordinates,[2,2],305)
z=np.ones(100,bool)
assert trims(z,~z,z,{0,99})["trim"]==[[0,100]]
print("PASS 18 lengths, missing scales, overlapping swaps, boundary/gap and trim locks")
