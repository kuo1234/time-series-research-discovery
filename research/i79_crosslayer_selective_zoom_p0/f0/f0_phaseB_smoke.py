"""Pre-seal smoke of the Phase-B code path on kuo with SYNTHETIC labels (anomalies.csv is never opened: load_labels is
replaced). Prints only shapes/status, no metric of real labels. Usage: python f0_phaseB_smoke.py <RUN> <EREAD_ROOT>"""
import sys, numpy as np
sys.argv = [sys.argv[0], "smoke", sys.argv[1], sys.argv[2], "/tmp/f0_smoke_unused"]
import f0_router_replay as rr
def fake(p, f):
    import pandas as pd; T = len(pd.read_csv(p["data"] / f"{f}.csv")); iv = [(100, 102), (T // 2, T // 2 + 9), (T - 30, T - 1)]
    lab = np.zeros(T, bool)
    for a, b in iv: lab[a:b + 1] = True
    return T, iv, lab
rr.load_labels = fake
for b, f in (("A3", "A3Benchmark-TS1"), ("NAB_Tweets", "Twitter_volume_AAPL")):
    p, x, T, Sc, Sf, A = rr.build(b, f); ah = rr.a_hash(A, Sc, Sf)
    out = rr.worker_B((b, f, ah, {"Z2_DEPTH_MEAN": 0.0, "Z3_MEAN": 0.0}))
    print(b, f, T, out["out"]["status"], "events", len(out["ev"]), "met_rows", len(out["met"]), "cols", len(out["met"][0]),
          "statuses", sorted({k: v for k, v in out["ev"][0].items() if k.endswith("status")}.values()), "hash_mismatch_test", rr.worker_B((b, f, "0" * 64, {})).get("status"))
