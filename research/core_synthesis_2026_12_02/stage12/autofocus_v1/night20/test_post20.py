"""Post-opening invariants on constructed cases."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from native20 import np,m,check_jobs
from tests20 import reject
from shadow20 import admissible,cell,LEVELS


def test():
    y=np.zeros(160,bool)
    y[0]=y[4]=True
    y[6:151]=True
    t=m.alarm13.Truth(y)
    assert len(t.dense)==1
    mask=np.zeros_like(y)
    mask[[0,4,7,140]]=True
    v=np.arange(len(y),dtype=float)
    from alarm19 import measure
    a=measure(t,v,v,mask)
    b=measure(t,v,v,mask & (v!=7))
    same=cell(t,a,a)
    assert all(admissible([same]*4))
    lost=cell(t,a,b)
    assert lost[4]==1 and lost[5]==1
    reject("missing parent edge proof",admissible,[same[:5]]*4)
    reject("missing readout cell",admissible,[same]*3)
    reject("duplicate receipt",check_jobs,None,[("k","a",1),("k","a",1)])
    print("PASS dense pair, boundary, split long event and nested protection",len(LEVELS))


if __name__=="__main__":
    test()
