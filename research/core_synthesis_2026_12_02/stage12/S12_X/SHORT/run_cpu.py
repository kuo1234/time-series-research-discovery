"""Replay B0-preserving CPU residual arms on the predeclared E=1 pool only."""
import argparse
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
S12 = HERE.parents[1]
SYN = HERE.parents[2]
FUSE_SERIES = S12 / "S12_FUSE/L/series.csv"
PERIOD_SERIES = S12 / "S12_PERIOD/series.csv"
sys.path.insert(0, str(SYN / "stage4/harness"))
import s4_metrics

CPU_ARMS = ("C10/mean", "C10/max", "C20/mean", "C20/max")
GPU_ARMS = ("G120/mean", "G120/max", "G60/mean", "G60/max")
ARMS = ("B0",) + CPU_ARMS
W, STRIDE, NMS = 240, 60, 120


def encoding_cost(T, enc, added_views):
    total = enc + added_views
    return {
        "n_encode": total,
        "enc_per_1000": 1000 * total / T,
        "added_enc_per_1000": 1000 * added_views / T,
        "added_views": added_views,
    }


def rolling_max(x, width=60):
    """Trailing max; O(n), with a shorter window at the left edge."""
    from collections import deque

    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    q = deque()
    for i, value in enumerate(x):
        while q and x[q[-1]] <= value:
            q.pop()
        q.append(i)
        while q[0] <= i - width:
            q.popleft()
        out[i] = x[q[0]]
    return out


def calibrate(x, cut):
    prefix = np.asarray(x[:cut], dtype=np.float64)
    prefix = prefix[np.isfinite(prefix)]
    if not len(prefix):
        return None
    q1, med, q3 = np.quantile(prefix, [.25, .5, .75])
    iqr = q3 - q1
    if not np.isfinite(iqr) or iqr <= 0:
        return None
    return (np.asarray(x, dtype=np.float64) - med) / iqr


def fuse_pair(base, local, cut, prefix, weights):
    b, r = calibrate(base, cut), calibrate(local, cut)
    if b is None or r is None:
        return {
            f"{prefix}{tag}/{mode}": base
            for tag in weights for mode in ("mean", "max")
        }, False
    valid = np.isfinite(r)
    fused = {}
    for tag, weight in weights.items():
        fused[f"{prefix}{tag}/mean"] = np.where(valid, (1 - weight) * b + weight * r, b)
        fused[f"{prefix}{tag}/max"] = np.where(valid, np.maximum(b, r), b)
    return fused, True


def select(signal, width=W):
    signal = np.asarray(signal, dtype=np.float64)
    if len(signal) < width:
        return []
    means = np.lib.stride_tricks.sliding_window_view(signal, width)[::STRIDE].mean(axis=1)
    starts = np.arange(len(means), dtype=np.int64) * STRIDE
    budget = math.ceil(.01 * len(starts))
    chosen = []
    for i in np.lexsort((starts, -means)):
        if all(abs(starts[i] - old) >= NMS for old in chosen):
            chosen.append(int(starts[i]))
            if len(chosen) == budget:
                return chosen
    raise ValueError("NMS could not fill the 1% candidate budget")


def gpu_branch(points_dir, sid, key, name, T):
    if points_dir is None:
        return None, None
    path = points_dir / key / f"{name}.npz"
    if not path.is_file():
        return None, None
    with np.load(path, allow_pickle=False) as z:
        points32 = np.asarray(z["points"], dtype=np.float32)
        meta = json.loads(str(z["meta_json"].item()))
    width = 120 if name == "G120" else 60
    expected = {
        "id": sid, "W": width, "T": T, "dtype": "float32",
    }
    if any(meta.get(k) != v for k, v in expected.items()) or len(points32) != T:
        raise ValueError(f"GPU output fingerprint/length mismatch for E=1 key={key}/{name}")
    if hashlib.sha256(np.ascontiguousarray(points32).tobytes()).hexdigest() != meta.get("points_sha256"):
        raise ValueError(f"GPU output score digest mismatch for E=1 key={key}/{name}")
    if not all(meta.get(k) for k in ("starts_sha256", "input_sha256", "encoder", "weights_sha256")):
        raise ValueError(f"GPU output missing fingerprint for E=1 key={key}/{name}")
    return points32.astype(np.float64), meta


def events(y, cut):
    return [(cut + a, cut + b) for a, b in s4_metrics.events_from_label(y[cut:])]


def selected_starts(signal, cut, stop):
    if stop - cut < W:
        return []
    starts = select(np.asarray(signal[cut:stop], dtype=np.float64), W)
    return [int(cut + s) for s in starts]


def window_hits(starts, event_list):
    return [
        any(start < end and start + W > begin for start in starts)
        for begin, end in event_list
    ]


def burden(signal, y, cut, stop):
    starts = selected_starts(signal, cut, stop)
    event_list = events(y, cut)
    hit = window_hits(starts, event_list)
    fully_normal = sum(
        not np.any(y[start : min(start + W, len(y))]) for start in starts
    )
    prefix = np.asarray(signal[:cut], dtype=np.float64)
    tau = float(np.quantile(prefix[np.isfinite(prefix)], .99))
    normal = ~np.asarray(y[cut:], dtype=bool)
    over = normal & (np.asarray(signal[cut:], dtype=np.float64) > tau)
    runs = int(np.sum(over & ~np.r_[False, over[:-1]]))
    return {
        "n_candidates": max(0, int((stop - cut - W) // STRIDE + 1)),
        "k": len(starts),
        "selected_starts": ";".join(map(str, starts)),
        "events": len(event_list),
        "event_hits": sum(hit),
        "false_windows": len(starts) - sum(
            any(start < end and start + W > begin for begin, end in event_list)
            for start in starts
        ),
        "fully_normal_windows": fully_normal,
        "fully_normal_pct": fully_normal / len(starts) if starts else float("nan"),
        "normal_points": int(normal.sum()),
        "prefix_p99": tau,
        "p99_over_points": int(over.sum()),
        "p99_over_runs": runs,
    }, hit


def read_pool(fuse_series=FUSE_SERIES, period_series=PERIOD_SERIES):
    with Path(fuse_series).open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["E"] == "1"]
    rows = [r for r in rows if r["system"] == "FIX240"]
    if len(rows) != 109 or len({r["id"] for r in rows}) != 109:
        raise ValueError(f"expected 109 E=1 FIX240 rows, got {len(rows)}")
    ids = {r["id"] for r in rows}
    meta = {}
    with Path(period_series).open(newline="") as f:
        for r in csv.DictReader(f):
            sid = r["id"]
            if sid in ids:
                meta[sid] = {
                    "T": int(r["T"]),
                    "cut": int(r["train_end"]),
                    "stratum": r["stratum"],
                }
    if set(meta) != ids:
        raise ValueError(f"period metadata missing {len(ids - set(meta))} E=1 ids")
    return {r["id"]: r for r in rows}, meta


def load_array(scores_dir, sid):
    key = hashlib.sha256(sid.encode()).hexdigest()[:24]
    candidates = (
        scores_dir / key / "B0.npy",
        scores_dir / key / "FIX240.npy",
    )
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"no B0/FIX240 point scores for E=1 id key={key}")
    return np.load(path, mmap_mode="r").astype(np.float64, copy=False)


def run(args):
    fuse_rows, metadata = read_pool(args.fuse_series, args.period_series)
    series_rows, event_rows = [], []
    start_time = time.monotonic()
    for n, (sid, fr) in enumerate(sorted(fuse_rows.items()), 1):
        key = hashlib.sha256(sid.encode()).hexdigest()[:24]
        raw_path = args.raw / f"{key}.npz"
        with np.load(raw_path, allow_pickle=False) as z:
            if str(z["id"].item()) != sid:
                raise ValueError(f"raw ID mismatch for key={key}")
            x = np.asarray(z["x"]).reshape(-1)
            y = np.asarray(z["label"]).reshape(-1).astype(bool)
        cut, T = metadata[sid]["cut"], metadata[sid]["T"]
        if len(y) != T or len(x) != T or int(fr["T"]) != T:
            raise ValueError(f"length mismatch for E=1 id key={key}")
        base = load_array(args.scores, sid)
        if len(base) != T or not np.isfinite(base).all():
            raise ValueError(f"B0 length/nonfinite mismatch for E=1 id key={key}")

        # The candidate right edge follows floor(T/60)*60 in absolute time.
        stop = T - T % STRIDE
        local = rolling_max(base)
        cpu_fused, cpu_valid = fuse_pair(base, local, cut, "C", {10: .1, 20: .2})
        signals = {"B0": base, **cpu_fused}
        validity = {arm: cpu_valid for arm in CPU_ARMS}
        gpu_meta = {}
        for name, width in (("G120", 120), ("G60", 60)):
            points, gm = gpu_branch(args.gpu_points, sid, key, name, T)
            usable = points is not None and gm.get("usable_ref") == 1
            if usable:
                extra, branch_valid = fuse_pair(base, points, cut, name, {"": .5})
                signals.update(extra)
                validity[f"{name}/mean"] = validity[f"{name}/max"] = branch_valid
                gpu_meta[name] = gm
            else:
                signals[f"{name}/mean"] = base
                signals[f"{name}/max"] = base
                validity[f"{name}/mean"] = validity[f"{name}/max"] = False
                if gm:
                    gpu_meta[name] = gm
        metric_input = {name: signal[cut:] for name, signal in signals.items()}
        metric_row = SimpleNamespace(
            id=sid,
            dataset=sid.split("::", 1)[0],
            family=metadata[sid]["stratum"],
            train_end=0,
        )
        official = s4_metrics.evaluate_one(
            metric_row, y[cut:].astype(np.int64), x[cut:], metric_input
        )
        metric_values = {}
        for row in official:
            if row["scope"] == "whole_series" and row["metric"] in ("AUC-PR", "VUS-PR"):
                metric_values.setdefault(row["method"], {})[row["metric"]] = row["value"]

        e = events(y, cut)
        stored_hits = fr["hits"]
        base_metrics, base_hit = burden(base, y, cut, stop)
        if "".join("1" if h else "0" for h in base_hit) != stored_hits:
            raise ValueError(f"B0 fixed-grid hit replay mismatch for E=1 key={key}")
        event_by_arm = {"B0": base_hit}
        for arm, signal in signals.items():
            if arm == "B0":
                stats = base_metrics
            else:
                stats, event_by_arm[arm] = burden(signal, y, cut, stop)
            prefix = arm.split("/", 1)[0]
            added_views = int(gpu_meta.get(prefix, {}).get("n_views", 0))
            stats.update({
                "id": sid,
                "group": fr["group"],
                "E": 1,
                "system": arm,
                "T": T,
                "train_end": cut,
                **encoding_cost(T, int(fr["enc"]), added_views),
                "gpu_encode_seconds": float(gpu_meta.get(prefix, {}).get("encode_seconds", 0.)),
                "gpu_score_seconds": float(
                    gpu_meta.get(prefix, {}).get("pcw_seconds", 0.)
                    + gpu_meta.get(prefix, {}).get("knn_seconds", 0.)
                ),
                "token_cache_bytes": int(gpu_meta.get(prefix, {}).get("cache_bytes", 0)),
                "AP": metric_values.get(arm, {}).get("AUC-PR"),
                "VUS_PR": metric_values.get(arm, {}).get("VUS-PR"),
                "calibration": "fallback_B0" if arm != "B0" and not validity.get(arm, False) else "prefix_median_IQR",
            })
            series_rows.append(stats.copy())
            if arm != "B0":
                old = base_hit
                new = event_by_arm[arm]
                for ix, ((a, b), h0, h1) in enumerate(zip(e, old, new), 1):
                    category = (
                        "retained" if h0 and h1 else
                        "rescued" if h1 else
                        "lost" if h0 else
                        "still_missed"
                    )
                    event_rows.append({
                        "id": sid, "group": fr["group"], "E": 1, "system": arm,
                        "event_index": ix, "start": a, "end": b, "B0_hit": int(h0),
                        "system_hit": int(h1), "category": category,
                    })
        print(f"{n}/{len(fuse_rows)}", flush=True)

    for path, rows in (
        (args.out / "series_results.csv", series_rows),
        (args.out / "event_results.csv", event_rows),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    meta = {
        "pool": "S12_FUSE/L/series.csv rows filtered to E==1 and system==FIX240",
        "n_series": len(fuse_rows),
        "n_groups": len({r["group"] for r in fuse_rows.values()}),
            "arms": sorted({r["system"] for r in series_rows}, key=lambda x: (x != "B0", x)),
        "candidate": {"W": W, "stride": STRIDE, "NMS_distance": NMS, "budget": "ceil(1% * candidates)"},
        "calibration": "each branch separately on prefix: (score - median)/IQR; IQR<=0 disables fusion and falls back to B0",
        "cpu_branch": "trailing rolling maximum of the B0 point stream, width=60",
        "ap_vus": "s4_metrics.evaluate_one on test-only points, TSB-AD 1.5",
        "elapsed_seconds": time.monotonic() - start_time,
        "disk_token_cache": False,
        "GPU_arms": "evaluated from private scored-point files" if args.gpu_points else "not run",
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {len(series_rows)} series rows, {len(event_rows)} event rows")


def self_test():
    base = encoding_cost(12000, 197, 0)
    plus = encoding_cost(12000, 197, 400)
    assert round(base["enc_per_1000"], 2) == 16.42
    assert plus["n_encode"] == 597 == base["n_encode"] + plus["added_views"]
    assert math.isclose(plus["enc_per_1000"], base["enc_per_1000"] + plus["added_enc_per_1000"])
    x = np.array([1., 3., 2., 4.])
    assert np.array_equal(rolling_max(x, 3), [1., 3., 3., 4.])
    scores = np.zeros(600)
    scores[:240] = np.arange(240)
    scores[300:305] = 100
    got, valid = fuse_pair(scores, rolling_max(scores), 240, "C", {10: .1, 20: .2})
    assert valid and set(got) == set(CPU_ARMS)
    fallback, valid = fuse_pair(scores, np.ones_like(scores), 240, "G120", {"": .5})
    assert not valid and np.array_equal(fallback["G120/mean"], scores)
    missing = np.arange(600, dtype=float)
    missing[300] = np.nan
    fused, valid = fuse_pair(scores, missing, 240, "G60", {"": .5})
    base_cal = calibrate(scores, 240)
    assert valid and fused["G60/mean"][300] == base_cal[300]
    # Synthetic impulse must influence the next 59 points, not past points.
    r = rolling_max(np.r_[np.zeros(60), 10., np.zeros(60)], 60)
    assert r[60] == 10 and r[119] == 10 and r[120] == 0
    assert len(select(np.arange(600, dtype=float), W)) == 1
    print("synthetic CPU checks passed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", type=Path, required=False,
                        default=Path.home() / "core2612/S7/out/S7_A3_G1_PILOT025_20261210/scores")
    parser.add_argument("--raw", type=Path, required=False,
                        default=Path.home() / "core2612/S4_BENCH/data/series")
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--gpu-points", type=Path)
    parser.add_argument("--fuse-series", type=Path, default=FUSE_SERIES)
    parser.add_argument("--period-series", type=Path, default=PERIOD_SERIES)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        run(args)


if __name__ == "__main__":
    main()
