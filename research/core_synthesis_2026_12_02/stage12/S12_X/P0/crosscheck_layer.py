#!/usr/bin/env python3
"""Cross-check LAYER's own final tables against this replay (stdlib only).

Inputs: in_layer/{events,system_metrics}.csv (copied from kuo S12_X/LAYER after its REPORT.md),
        out/{events,arms}.csv. Writes out/layer_crosscheck.csv (per system x series):
        hit (LAYER vs replay), AP (LAYER TSB AUC-PR vs replay sklearn AP), and LAYER-native
        (test-segment calibrated) fusion hits, which are a different calibration and kept apart.
"""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent


def rows(p):
    with p.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    le = rows(HERE / "in_layer/events.csv")
    lm = rows(HERE / "in_layer/system_metrics.csv")
    me = {(r["system"], r["id"]): r for r in rows(HERE / "out/events.csv")}
    ma = {(r["system"], r["id"]): r for r in rows(HERE / "out/arms.csv")}
    lmd = {(r["system"], r["id"]): r for r in lm}
    out = []
    for r in le:
        s, i = r["system"], r["id"]
        mine = me.get((s, i))
        m = lmd.get((s, i), {})
        out.append({
            "id": i, "system": s, "layer_b0_hit": r["b0_hit"], "replay_b0_hit": me["B0", i]["hit"],
            "layer_hit": r["system_hit"], "replay_hit": mine["hit"] if mine else "",
            "same_calibration": int("/" not in s),
            "layer_ap": m.get("ap", ""), "replay_ap": ma[s, i]["AP"] if (s, i) in ma else "",
            "layer_vus_pr": m.get("vus_pr", ""), "layer_status": r["status"],
        })
    with (HERE / "out/layer_crosscheck.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    same = [o for o in out if o["same_calibration"] == 1]
    print("single-system rows", len(same), "hit mismatches", sum(o["layer_hit"] != o["replay_hit"] for o in same),
          "B0 mismatches", sum(o["layer_b0_hit"] != o["replay_b0_hit"] for o in out))
    d = [abs(float(o["layer_ap"]) - float(o["replay_ap"])) for o in same if o["layer_ap"] and o["replay_ap"]]
    print("AP rows", len(d), "max |LAYER AUC-PR - replay AP|", max(d) if d else None)


if __name__ == "__main__":
    main()
