"""Isolated hindsight audit of NIGHT30 public group totals. Never import in prediction."""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def load(path):
    table = {}
    sizes = {}
    cols = ("vus_sum", "ap_sum", "f1_sum", "distinct_sum")
    with Path(path).open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            g, key, n = int(r["group"]), r["arm"], int(r["files"])
            v = np.array([float(r[k]) for k in cols])
            if (r["status"] != "OK" or r["panel"] != "All870" or (key,g) in table
                    or n != sizes.setdefault(g,n) or n <= 0 or not ((v>=0)&(v<=n)).all()):
                raise ValueError("group mismatch")
            table[key,g] = v
    keys = sorted(set(k for k,g in table))
    if len(keys)!=43 or len(sizes)!=20 or sum(sizes.values())!=870:
        raise ValueError("requires NIGHT30 43 curves and 20 anonymous groups")
    return {k:np.stack([table[k,g] for g in sorted(sizes)]) for k in keys}


def protected(m, ref):
    # m[g,arm,metric]. Rescale sums to resolve near ties, verify selected totals.
    g,k,_ = m.shape
    a = m.reshape((-1,4))
    ones = np.ones(g)
    per_group = LinearConstraint(np.kron(np.eye(g),np.ones((1,k))), ones, ones)
    floor = LinearConstraint(a[:,1:].T * 1000, ref[1:] * 1000, np.inf)
    r = milp(-a[:,0]*1000, integrality=np.ones(len(a)), bounds=Bounds(0,1),
             constraints=(per_group,floor), options={"mip_rel_gap": 0.0})
    if r.status == 2:
        return None
    if not r.success or r.mip_gap>1e-10:
        raise ValueError("unproved optimum")
    z = np.rint(r.x)
    totals = z @ a
    if (not np.all(z.reshape(g,k).sum(1)==1) or (totals[1:] < ref[1:]-1e-9).any()
            or abs(totals[0]+r.fun/1000)>1e-8):
        raise ValueError("guard violation")
    return totals/870


def main(path):
    x = load(path)
    ref = x['WIDE_RX'].sum(0)
    # Independent exhaustive check for the two-arm feasibility boundary.
    a,b = x['RES_RX'],x['S']
    feasible = 0
    best = -np.inf
    for start in range(0,1<<20,4096):
        mask = (np.arange(start,start+4096)[:,None] >> np.arange(20)) & 1
        sums = a.sum(0) + mask @ (b-a)
        feasible += int((sums[:,1:]>=ref[1:]-1e-9).all(1).sum())
        best = max(best,sums[:,2].max())
    print("two_arm_count",1<<20,"feasible",feasible,"max_standard_f1",f"{best/870:.9f}")
    choices = [["WIDE_RX","R_D","R_L","R_DL"], ["RES_RX","S"],
               ["RES_RX","S","WIDE_RX"], ["RES_RX","S","U_ONLY"],
               ["W_RX","WIDE_RX","RES_RX","S","U_ONLY","J14"], list(x)]
    print("choices  unconstrained_vus  guarded_vus  guarded_ap  guarded_f1  guarded_distinct")
    for row in choices:
        m = np.stack([x[k] for k in row], axis=1)
        values = protected(m,ref)
        if len(row)==2 and (values is not None) != (feasible>0):
            raise ValueError("enumeration disagrees with solver")
        print("+".join(row) if len(row)<6 else str(len(row)),
              f"{m[:,:,0].max(1).sum()/870:.9f}",
              "INFEASIBLE" if values is None else " ".join(f"{v:.9f}" for v in values))


if __name__ == "__main__":
    main(sys.argv[1])
