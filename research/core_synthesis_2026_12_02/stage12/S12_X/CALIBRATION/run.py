"""Re-score the predeclared Part E calibration arms from archived point scores."""

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from calibration import (
    fuse,
    rank_cdf,
    split_ks_reliability,
    weight_from_reliability,
    z_calibrate,
)

HERE = Path(__file__).resolve().parent
XDIR = HERE.parent
EDIR = XDIR.parent / "S12_FUSE" / "E"
SAMPLE_IDS = ("001", "048", "081", "189", "234", "387", "419", "496", "780", "797", "806")
GROUPS = {
    "001": "G001", "048": "G048", "081": "G081_189", "189": "G081_189",
    "234": "G234", "387": "G387_496", "496": "G387_496", "419": "G419",
    "780": "G780", "797": "G797", "806": "G806",
}


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def expected_events(rows):
    return {
        (r["id"], r["system"]): r
        for r in rows
        if r["region"] == "main"
        and r["id"] in SAMPLE_IDS
        and r["system"] in ("B0", "mean+W6")
    }


def id_number(sid):
    return sid.split("::", 1)[1].split("_", 1)[0]


def load_points(path, record):
    with path.open("rb") as f:
        f.seek(record["points_offset"])
        raw = f.read(8 * record["T"])
    assert len(raw) == 8 * record["T"]
    assert hashlib.sha256(raw).hexdigest() == record["points_sha256"], record["id"]
    return np.frombuffer(raw, dtype="<f8").astype(np.float64, copy=True)


def make_arms(b0, w6, cut):
    z0 = z_calibrate(b0, cut)
    if z0 is None:
        return {name: b0.copy() for name in ("Z50", "Z75", "Z25", "R50", "ZR", "RR")}, {
            "fallback": "B0_uncalibratable", "r_B0": 0.0, "r_W6": 0.0,
            "w_W6_ZR": 0.0, "w_W6_RR": 0.0,
        }
    z6 = z_calibrate(w6, cut)
    r0 = rank_cdf(b0, cut)
    r6 = rank_cdf(w6, cut)
    r_b0 = split_ks_reliability(b0, cut)
    r_w6 = split_ks_reliability(w6, cut) if z6 is not None and r6 is not None else 0.0
    w_z = weight_from_reliability(r_b0, r_w6)
    w_r = w_z

    def mix(base, branch, weight):
        return fuse(base, branch, weight) if branch is not None else base.copy()

    arms = {
        "Z50": mix(z0, z6, 0.50),
        "Z75": mix(z0, z6, 0.25),
        "Z25": mix(z0, z6, 0.75),
        "R50": mix(r0, r6, 0.50),
        "ZR": mix(z0, z6, w_z),
        "RR": mix(r0, r6, w_r),
    }
    return arms, {
        "fallback": "none" if z6 is not None else "W6_uncalibratable",
        "r_B0": r_b0, "r_W6": r_w6, "w_W6_ZR": w_z, "w_W6_RR": w_r,
    }


def score_arm(scores, x, y, cut, lo, hi, a, b, evalx):
    test = scores[lo:hi]
    assert np.isfinite(test).all()
    starts = np.arange(cut, hi - 239, 60, dtype=np.int64)
    assert len(starts) > 0
    means = evalx.pooled(test, starts - lo, 240, "mean")
    k = (len(starts) + 99) // 100
    selected = evalx.nms_order(starts, means, 120)[:k]
    over = (starts < b) & (starts + 240 > a)
    hit = int(bool(np.any(over[selected])))
    p = scores[:cut]
    p = p[np.isfinite(p)]
    tau = float(np.quantile(p, .99)) if len(p) else float("nan")
    normal = y[lo:hi] == 0
    fp = (test > tau) & normal
    runs = int(np.sum(fp & ~np.r_[False, fp[:-1]]))
    official = evalx.official(test, y[lo:hi], x[lo:hi])
    return {
        "hit": hit,
        "AP": official["AUC"],
        "VUS_PR": official["VUS"],
        "normal_windows": k - int(over[selected].sum()),
        "K": k,
        "N": len(starts),
        "p99": tau,
        "fp_points": int(fp.sum()),
        "fp_segments": runs,
        "fp_mean_length": float(fp.sum() / runs) if runs else 0.0,
        "selected": " ".join(str(int(starts[i])) for i in selected),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--points", type=Path, default=EDIR / "points.f64")
    parser.add_argument("--output", type=Path, default=HERE / "out")
    args = parser.parse_args()

    sys.path.insert(0, str(XDIR / "A"))
    import xlib as L
    import evalx as E

    meta = json.loads((EDIR / "archive.json").read_text())
    assert L.sha_file(args.points) == meta["points_sha256"], "points archive SHA mismatch"
    records = {
        (r["id"], r["system"]): r
        for r in meta["records"]
        if r["region"] == "main" and r["id"] in SAMPLE_IDS and r["system"] in ("B0", "W6")
    }
    assert len(records) == 2 * len(SAMPLE_IDS), sorted(records)
    old_events = expected_events(read_csv(EDIR / "events.csv"))
    assert len(old_events) == 2 * len(SAMPLE_IDS)
    series = {id_number(r["id"]): r for r in L.rows() if id_number(r["id"]) in SAMPLE_IDS}
    assert set(series) == set(SAMPLE_IDS)
    assert len(set(GROUPS.values())) == 9
    args.output.mkdir(parents=True, exist_ok=True)

    result_rows = []
    weight_rows = []
    for sid in SAMPLE_IDS:
        b0_record = records[(sid, "B0")]
        w6_record = records[(sid, "W6")]
        assert all(b0_record[k] == w6_record[k] for k in ("T", "cut", "lo", "hi", "n", "first"))
        b0 = load_points(args.points, b0_record)
        w6 = load_points(args.points, w6_record)
        row = series[sid]
        x, y = L.load(row["id"])
        cut, lo, hi = (int(b0_record[k]) for k in ("cut", "lo", "hi"))
        a, b = E.event(y, cut)
        assert [len(y), cut, lo, hi] == [b0_record["T"], cut, b0_record["lo"], b0_record["hi"]]
        baseline = score_arm(b0, x, y, cut, lo, hi, a, b, E)
        arms, reliability = make_arms(b0, w6, cut)
        arm_scores = {"B0": b0, **arms}
        group = GROUPS[sid]
        for name, scores in arm_scores.items():
            measured = baseline if name == "B0" else score_arm(scores, x, y, cut, lo, hi, a, b, E)
            old_name = "mean+W6" if name == "Z50" else name
            if name == "B0" or name == "Z50":
                old = old_events[(sid, old_name)]
                assert measured["selected"] == old["selected"], (sid, name, measured["selected"], old["selected"])
                assert measured["hit"] == int(old["hit"]), (sid, name)
                assert abs(measured["AP"] - float(old["AP"])) < 1e-12, (sid, name, measured["AP"], old["AP"])
                assert abs(measured["VUS_PR"] - float(old["VUS"])) < 1e-12, (sid, name)
            result_rows.append({
                "id": sid, "group": group, "arm": name,
                **measured,
                "status_vs_B0": "B0" if name == "B0" else (
                    "保留" if baseline["hit"] and measured["hit"] else
                    "流失" if baseline["hit"] else
                    "補回" if measured["hit"] else "仍漏"
                ),
            })
        prefix0 = b0[:cut][np.isfinite(b0[:cut])]
        prefix6 = w6[:cut][np.isfinite(w6[:cut])]
        weight_rows.append({
            "id": sid, "group": group,
            "prefix_n_B0": len(prefix0), "distinct_B0": len(np.unique(prefix0)),
            "prefix_n_W6": len(prefix6), "distinct_W6": len(np.unique(prefix6)),
            **reliability,
        })

    fields = list(result_rows[0])
    with (args.output / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(result_rows)
    fields = list(weight_rows[0])
    with (args.output / "weights.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(weight_rows)

    summary = []
    by_arm = defaultdict(list)
    for r in result_rows:
        by_arm[r["arm"]].append(r)
    b0_by_id = {r["id"]: r for r in by_arm["B0"]}
    b0_group_rate = np.mean([
        np.mean([int(r["hit"]) for r in by_group])
        for by_group in _group_rows(by_arm["B0"]).values()
    ])
    for name in ("B0", "Z50", "Z75", "Z25", "R50", "ZR", "RR"):
        rows = by_arm[name]
        by_group = _group_rows(rows)
        group_equal_hit_rate = np.mean([
            np.mean([int(r["hit"]) for r in group_rows])
            for group_rows in by_group.values()
        ])
        summary.append({
            "arm": name,
            "series_hit": sum(int(r["hit"]) for r in rows),
            "group_equal_hit_rate": group_equal_hit_rate,
            "delta_vs_B0_pp": 100 * (group_equal_hit_rate - b0_group_rate),
            "group_equal_AP": np.mean([
                np.mean([float(r["AP"]) for r in group_rows])
                for group_rows in by_group.values()
            ]),
            "group_equal_VUS_PR": np.mean([
                np.mean([float(r["VUS_PR"]) for r in group_rows])
                for group_rows in by_group.values()
            ]),
            "rescued": sum(
                not int(b0_by_id[r["id"]]["hit"]) and int(r["hit"]) for r in rows
            ),
            "lost": sum(
                int(b0_by_id[r["id"]]["hit"]) and not int(r["hit"])
                for r in rows
            ),
            "normal_windows": sum(int(r["normal_windows"]) for r in rows),
            "fp_points": sum(int(r["fp_points"]) for r in rows),
            "fp_segments": sum(int(r["fp_segments"]) for r in rows),
        })
    with (args.output / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(summary)
    outputs = ("results.csv", "weights.csv", "summary.csv")
    run_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    manifest = {
        "sample_ids": list(SAMPLE_IDS),
        "groups": GROUPS,
        "arms": ["B0", "Z50", "Z75", "Z25", "R50", "ZR", "RR"],
        "records_verified": 2 * len(SAMPLE_IDS),
        "archive_json_sha256": hashlib.sha256((EDIR / "archive.json").read_bytes()).hexdigest(),
        "events_csv_sha256": hashlib.sha256((EDIR / "events.csv").read_bytes()).hexdigest(),
        "points_sha256_expected_and_verified": meta["points_sha256"],
        "code_sha256": run_sha,
        "manifest_writer_sha256": run_sha,
        "calibration_py_sha256": hashlib.sha256((HERE / "calibration.py").read_bytes()).hexdigest(),
        "evalx_py_sha256": hashlib.sha256((XDIR / "A" / "evalx.py").read_bytes()).hexdigest(),
        "data_identity": {
            "source": "S12_FUSE/E",
            "region": "main",
            "E": 1,
            "systems": ["B0", "W6"],
            "sample_ids": list(SAMPLE_IDS),
            "archive_json_sha256": hashlib.sha256((EDIR / "archive.json").read_bytes()).hexdigest(),
            "events_csv_sha256": hashlib.sha256((EDIR / "events.csv").read_bytes()).hexdigest(),
            "points_sha256": meta["points_sha256"],
        },
        "output_sha256": {
            name: hashlib.sha256((args.output / name).read_bytes()).hexdigest()
            for name in outputs
        },
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"PASS: {len(result_rows)} system-series rows; Z50 and B0 exactly match Part E.")


def _group_rows(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    return groups


if __name__ == "__main__":
    main()
