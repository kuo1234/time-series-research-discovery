"""Optional independent replay from anonymous CSVs only. Requires NumPy."""
from collections import defaultdict
from pathlib import Path
import csv
import sys
import numpy as np


def recheck(root):
    def load(name):
        with (root/(name+".csv")).open(encoding="utf-8",newline="") as stream:
            return list(csv.DictReader(stream))
    def key(row):
        return tuple(row[k] for k in ("policy","arm","reference","metric"))
    groups = defaultdict(list)
    for row in load("b_leave_out"):
        groups[key(row)].append(row)
    paired = load("b_ci")
    if len(groups)!=len(paired) or len(paired)!=724:
        raise ValueError("paired row count")
    draws = np.random.default_rng(15).multinomial(23,[1/23]*23,size=10000)
    bounds = ["arm_low","arm_high","ref_low","ref_high","low","high","macro_low","macro_high"]
    max_error = 0.
    for entry in paired:
        rows = sorted(groups[key(entry)],key=lambda r:r["group"])
        if len(rows)!=23 or sum(int(r["files"]) for r in rows)!=350:
            raise ValueError("source roster")
        x,y,u,v = (np.array([float(r[k]) for r in rows]) for k in ("arm_num","ref_num","arm_den","ref_den"))
        def sampled(values):
            return np.einsum("ij,j->i",draws,values)
        arm,ref = sampled(x)/sampled(u),sampled(y)/sampled(v)
        # Linear percentile interpolation using the two adjacent order statistics.
        obs = np.stack((arm,ref,arm-ref,sampled(x/u-y/v)/23))
        lo,hi = .025*9999,.975*9999
        selected = np.partition(obs,[int(lo),int(lo)+1,int(hi),int(hi)+1],axis=1)
        actual = np.column_stack([selected[:,int(i)]*(1-i%1)+selected[:,int(i)+1]*(i%1)
                                  for i in (lo,hi)]).ravel()
        expected = np.array([float(entry[k]) for k in bounds])
        error = np.max(np.abs(actual-expected))
        if not error<=1e-10:
            raise ValueError("source bootstrap mismatch")
        max_error = max(max_error,error)
    print("paired summaries",len(paired),"bounds",len(bounds)*len(paired),"max error",max_error)


if __name__=="__main__":
    recheck(Path(sys.argv[1]) if len(sys.argv)>1 else Path.cwd())
