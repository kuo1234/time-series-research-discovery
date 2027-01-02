import csv, gzip, sys
V = sys.argv[1]
scale = {(r["id"], r["arm"]): float(r["calibration_scale"]) for r in csv.DictReader(open(V + "/results.csv")) if r["calibration_scale"]}
arms = ("F1_ALL", "ppp_ALL", "F1_Cself_Rself_K1500", "fff_OFFLINE")
best = {a: (float("inf"), None) for a in arms}; near = {a: 0 for a in arms}; near_ev = {a: 0 for a in arms}
for w in csv.DictReader(gzip.open(V + "/windows.csv.gz", "rt")):
    a = w["arm"]
    if a not in arms or w["reason"] != "scoreable":
        continue
    m = abs(float(w["calibrated"]) - float(w["prefix_threshold_z"])) * scale[(w["id"], a)]
    if m < best[a][0]:
        best[a] = (m, (w["id"][:40], w["query_start"], w["alert_class"]))
    if m < 1e-5:
        near[a] += 1
        near_ev[a] += w["alert_class"] in ("in_event", "late_overlap") or False
for a in arms:
    print(a, "min_raw_margin=%.3e" % best[a][0], best[a][1], "windows<1e-5:", near[a], "of which event-overlap alerts:", near_ev[a])
