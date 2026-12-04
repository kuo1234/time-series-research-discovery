"""EVAL-ART-0 self-test on SYNTHETIC series and labels only (no real label is read). Run: python ea_selftest.py
Checks: NAB-rule window recovery (clean flags, centre), core construction, masked AP, and that a scorer covering only the
17-pt core (peak at the centre) beats a whole-window plateau on core metrics while the plateau wins on window VUS.
Note (found pre-seal): a 1-point spike does NOT beat a plateau on VUS_core, because VUS-PR buffers labels by up to win
points and rewards range coverage; VUS_core is tolerant coverage near the true timestamp, not pure localisation."""
import os, sys, pathlib
sys.argv = ["ea_eval.py"] + ["."] * 7 + ["x", "SMOKE"]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import ea_eval as ea
from scipy.ndimage import uniform_filter1d
rng = np.random.default_rng(20261122); T = 4032; x = np.sin(np.arange(T) / 20) + 0.1 * rng.normal(size=T)
lab = np.zeros(T, int); w = int(0.1 * T / 2)
cent = [1200, 3000]
for a in cent: lab[a - w // 2: a + w // 2 + 1] = 1
spike = np.abs(rng.normal(size=T)) * 0.1
for a in cent: spike[a - 8: a + 9] = 5.0; spike[a] = 6.0                       # 17-pt bump on the core, peak at a
plateau = 0.1 * np.abs(rng.normal(size=T)) + 1.0 * lab                     # covers windows uniformly
sig = {"SPIKE": spike, "PLATEAU": plateau, "MA": uniform_filter1d(spike, 240, mode="nearest")}
rows, erows = ea.metrics("NAB_Art", "syn", x, lab, sig, 100)
R = {r["arm"]: r for r in rows}; n = 0
def ok(c, m):
    global n; assert c, m; n += 1
ok(all(r["all_clean"] and r["n_clean"] == 2 for r in rows), "clean recovery")
ok(sorted({e["center"] for e in erows}) == cent, f"centres {sorted({e['center'] for e in erows})}")
ok(R["PLATEAU"]["VUS"] > R["SPIKE"]["VUS"], "plateau wins window VUS")
ok(R["SPIKE"]["VUS_core"] > R["PLATEAU"]["VUS_core"], "core bump wins core VUS")
ok(R["SPIKE"]["AP_core"] > R["PLATEAU"]["AP_core"], "core bump wins strict core AP")
ok(min(R["SPIKE"]["AP_core_masked"], R["PLATEAU"]["AP_core_masked"]) > 0.99, "masked core AP does not penalise window coverage (by design)")
es = {(e["arm"], e["ev"]): e for e in erows}
ok(all(es[("SPIKE", k)]["peak_to_center"] == 0 for k in (0, 1)), "spike peak at centre")
ok(all(0 <= e["evt_core"] <= 1 for e in erows), "evt_core range")
# rule tolerance: a window 10 points too long is not clean; an edge-touching window is not clean
lab2 = lab.copy(); lab2[cent[0] + w // 2 + 1: cent[0] + w // 2 + 11] = 1
r2, _ = ea.metrics("NAB_Art", "syn", x, lab2, {"S": spike}, 100); ok(r2[0]["n_clean"] == 1 and not r2[0]["all_clean"], "long window not clean")
lab3 = np.zeros(T, int); lab3[0:w // 2] = 1; lab3[3000 - w // 2: 3000 + w // 2 + 1] = 1
r3, _ = ea.metrics("NAB_Art", "syn", x, lab3, {"S": spike}, 100); ok(r3[0]["n_clean"] == 1, "edge window not clean")
r4, _ = ea.metrics("MSL", "syn", x, lab, {"S": spike}, 100); ok(r4[0]["n_clean"] == 0 and "VUS_core" not in r4[0], "non-NAB has no core")
print("EA_SELFTEST_PASS", n)
