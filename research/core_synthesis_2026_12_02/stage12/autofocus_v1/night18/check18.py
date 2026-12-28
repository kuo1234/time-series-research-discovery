"""Separate check of the reconstructed blind localization tracks."""
import sys
from pathlib import Path
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/"night17"))
from bind17 import s,B,read

if __name__=="__main__":
    assert __debug__
    ref=read(B/"centers.json",read(B/"visual.json",s.PINS["visual"])["d0"])
    fresh=read(H/"d0.json",sys.argv[1])
    assert len(ref)==870 and ref.keys()==fresh.keys()
    for k,r in ref.items():
        assert all(fresh[k][t]==r[t] for t in ("centers","windows"))
        assert set(fresh[k]["p0"])<=set(r["centers"])
    print("D0 verified",len(ref))
