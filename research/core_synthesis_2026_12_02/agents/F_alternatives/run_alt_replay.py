"""Small, label-free score transform replay on the exposed I102 DEV cache.

The experiment keeps the original LMP score as an anchor and adds a
per-window, robustly normalized residual channel before overlap stitching.
No model, encoder, adapter, or CONFIRM data are used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
I94_CODE = ROOT / "research/i96_r1_temporal_refinement_2026_11_27/code/vendor_i94"
sys.path.insert(0, str(I94_CODE))
import i94_eval as ev  # noqa: E402

STARTS = np.arange(0, 1201, 60)
WIN, T, FAR, BOOT, BOOT_SEED = 240, 1440, 0.01, 20_000, 2026120201
ARMS = ("LMP_OEWK", "BASE_P", "TILE_P")
METHODS = ("LMP", "OVL_MED", "OVL_MIN", "BASE_P", "TILE_P", "CTX_LOCAL", "CTX_ANCHOR")
GENERATORS = ("AR2", "SEAS", "RWS")
GAPS = {"SAME": 24, "NEAR": 120, "FAR": 300}
EXPECTED_BASES = {
    f"{gen}_{seed}"
    for gen in GENERATORS
    for seed in (202612010001, 202612010002)
}
DEFAULT_CACHE = Path(
    "/Users/kuo/Desktop/code/tsrd-i102/research/"
    "i102_temporal_evidence_attribution_2026_12_01/results/factorial"
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stitch(v: np.ndarray) -> np.ndarray:
    out, count = np.zeros(T, dtype=float), np.zeros(T, dtype=float)
    for i, start in enumerate(STARTS):
        out[start:start + WIN] += v[i]
        count[start:start + WIN] += 1
    return out / count


def overlap_reduce(v: np.ndarray, reducer: str) -> np.ndarray:
    x = np.full((len(STARTS), T), np.nan)
    for i, start in enumerate(STARTS):
        x[i, start:start + WIN] = v[i]
    if reducer == "median":
        return np.nanmedian(x, axis=0)
    if reducer == "min":
        return np.nanmin(x, axis=0)
    raise ValueError(reducer)


def local_residual(v: np.ndarray) -> np.ndarray:
    """Per-view median-centred score in per-view IQR units; no labels or fit."""
    v = np.asarray(v, dtype=float)
    med = np.median(v, axis=1, keepdims=True)
    q25, q75 = np.quantile(v, [0.25, 0.75], axis=1)
    scale = q75 - q25
    positive = scale[scale > 1e-12]
    fallback = float(np.median(positive)) if positive.size else 1.0
    scale = np.where(scale > 1e-12, scale, fallback)
    return (v - med) / scale[:, None]


def robust_location_scale(arrays: list[np.ndarray]) -> tuple[float, float]:
    values = np.concatenate([np.asarray(x, dtype=float).ravel() for x in arrays])
    med, q25, q75 = np.quantile(values, [0.5, 0.25, 0.75])
    scale = float(q75 - q25)
    return float(med), scale if scale > 1e-12 else 1.0


def rng_for(seed: int, namespace: str) -> np.random.Generator:
    digest = hashlib.sha256(f"i94:{namespace}".encode()).digest()
    return np.random.default_rng(np.random.SeedSequence([
        int(seed), int.from_bytes(digest[:4], "little"), int.from_bytes(digest[4:8], "little")
    ]))


def condition_labels(base_name: str, cond: str, sorted_seeds: list[int]) -> dict:
    gen, seed_text = base_name.split("_", 1)
    seed = int(seed_text)
    idx = sorted_seeds.index(seed) * len(GENERATORS) + GENERATORS.index(gen)
    phase = idx % 4
    pos_rng = rng_for(seed, f"{gen}:pos")
    weak_center = 4 * int(pos_rng.integers(150, 211)) + phase
    side = int(pos_rng.choice([-1, 1]))
    events = []

    def span(spec: str, center: int) -> tuple[int, int]:
        m = re.fullmatch(r"(?:SPIKE|BUMP|SHIFT|VAR)(\d+)_a([0-9.]+)", spec)
        if not m:
            raise ValueError(f"unknown event spec: {spec}")
        length = int(m.group(1))
        start = center - length // 2
        return start, start + length

    def append_event(cls: str, spec: str, center: int) -> None:
        a, b = span(spec, center)
        events.append({"id": f"{cls[0]}{len(events)}", "cls": cls, "start": a, "end": b})

    p = cond.split("|")
    if p[0] in ("N0", "N1", "BEN_LVL", "BEN_AMP"):
        kind = "benign" if p[0].startswith("BEN_") else "normal"
    elif p[0] == "W":
        kind = "anomalous"
        append_event("weak", p[1], weak_center)
    elif p[0] == "S":
        kind = "anomalous"
        m = re.fullmatch(r"(?:SPIKE|BUMP|SHIFT|VAR)(\d+)_a([0-9.]+)", p[1])
        if not m:
            raise ValueError(f"unknown event spec: {p[1]}")
        length = int(m.group(1))
        center = weak_center + side * (32 + GAPS[p[2]] + (length + 1) // 2)
        append_event("strong", p[1], center)
    elif p[0] == "WS":
        kind = "anomalous"
        append_event("weak", p[1], weak_center)
        m = re.fullmatch(r"(?:SPIKE|BUMP|SHIFT|VAR)(\d+)_a([0-9.]+)", p[2])
        if not m:
            raise ValueError(f"unknown event spec: {p[2]}")
        length = int(m.group(1))
        center = weak_center + side * (32 + GAPS[p[3]] + (length + 1) // 2)
        append_event("strong", p[2], center)
    else:
        raise ValueError(f"unknown condition {cond}")
    return {"T": T, "kind": kind, "events": events}


def raw_outputs(z: np.lib.npyio.NpzFile, conds: list[str]) -> dict[str, dict[str, np.ndarray]]:
    out = {}
    for cond in conds:
        lmp = z[f"self|OEWK|LMP_OEWK|{cond}"].astype(float)
        lmp_s = stitch(lmp)
        local_s = stitch(local_residual(lmp))
        d = {
            "LMP": lmp_s,
            "OVL_MED": overlap_reduce(lmp, "median"),
            "OVL_MIN": overlap_reduce(lmp, "min"),
            "CTX_LOCAL": local_s,
        }
        for arm in ("BASE_P", "TILE_P"):
            key = f"self|OEWK|{arm}|{cond}"
            if key in z.files:
                d[arm] = stitch(z[key].astype(float))
        out[cond] = d
    return out


def event_coverage(scores: np.ndarray, labels: dict, cls: str, tau: float) -> float:
    spans = [(e["start"], e["end"]) for e in labels["events"] if e["cls"] == cls]
    if not spans:
        return float("nan")
    hits = np.concatenate([scores[a:b] > tau for a, b in spans])
    return float(hits.mean())


def event_recall(scores: np.ndarray, labels: dict, cls: str, tau: float, tol: int = 8) -> float:
    spans = [(e["start"], e["end"]) for e in labels["events"] if e["cls"] == cls]
    if not spans:
        return float("nan")
    return float(np.mean([scores[max(0, a - tol):min(T, b + tol)].max() > tau for a, b in spans]))


def percentile_ci(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    x = np.asarray(values, dtype=float)
    if len(x) < 2:
        return float("nan"), float("nan")
    idx = rng.integers(0, len(x), size=(BOOT, len(x)))
    means = x[idx].mean(axis=1)
    return tuple(map(float, np.quantile(means, [0.025, 0.975])))


def validate_inventory(names: set[str]) -> None:
    if names != EXPECTED_BASES:
        raise RuntimeError(
            f"refusing cache inventory other than the six prelisted DEV bases; "
            f"expected={sorted(EXPECTED_BASES)}, found={sorted(names)}"
        )


def base_summaries(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics = [
        "ws_weak_local_ap", "ws_weak_recall", "ws_strong_coverage",
        "ws_outside_far", "s_strong_local_ap", "s_strong_coverage", "s_long_coverage",
        "normal_far", "benign_far",
    ]
    base = rows.groupby(["method", "base"], as_index=False)[metrics].mean()
    rng = np.random.default_rng(BOOT_SEED)
    summary = []
    for (method, metric), g in base.melt(
        id_vars=["method", "base"], value_vars=metrics, var_name="metric", value_name="value"
    ).groupby(["method", "metric"]):
        x = g.value.dropna().to_numpy(float)
        lo, hi = percentile_ci(x, rng)
        summary.append({
            "method": method, "metric": metric, "mean": float(x.mean()) if x.size else np.nan,
            "ci95_lo": lo, "ci95_hi": hi, "n_base": len(x),
        })
    summary = pd.DataFrame(summary)
    contrasts = []
    for metric in metrics:
        wide = base.pivot(index="base", columns="method", values=metric)
        for control in ("LMP", "BASE_P", "TILE_P", "OVL_MIN", "OVL_MED"):
            if control not in wide or "CTX_ANCHOR" not in wide:
                continue
            d = (wide["CTX_ANCHOR"] - wide[control]).dropna().to_numpy(float)
            lo, hi = percentile_ci(d, rng)
            contrasts.append({
                "metric": metric, "contrast": f"CTX_ANCHOR - {control}",
                "mean_diff": float(d.mean()) if d.size else np.nan, "ci95_lo": lo, "ci95_hi": hi,
                "n_pos_base": int((d > 0).sum()), "n_neg_base": int((d < 0).sum()),
                "n_zero_base": int((d == 0).sum()), "n_base": len(d),
            })
    return summary, pd.DataFrame(contrasts)


def run(cache_dir: Path, out_dir: Path) -> None:
    files = sorted(cache_dir.glob("*.npz"))
    inventory = {p.stem for p in files}
    validate_inventory(inventory)
    if len(files) != len(EXPECTED_BASES):
        raise RuntimeError("duplicate cache base stems are not allowed")
    cache = {p.stem: np.load(p, allow_pickle=False) for p in files}
    seeds = sorted({int(name.split("_", 1)[1]) for name in cache})
    all_raw, labels_by_base = {}, {}
    all_conds = {}
    for name, z in cache.items():
        conds = sorted({
            k.split("|", 3)[3] for k in z.files
            if k.startswith("self|OEWK|LMP_OEWK|")
        })
        if not {"N0", "N1"}.issubset(conds):
            raise RuntimeError(f"{name}: missing N0/N1 calibration scores")
        for arm in ARMS:
            missing = [c for c in conds if f"self|OEWK|{arm}|{c}" not in z.files]
            if missing:
                raise RuntimeError(f"{name}: {arm} missing {missing[:3]}")
        all_conds[name] = conds
        all_raw[name] = raw_outputs(z, conds)
        labels_by_base[name] = {c: condition_labels(name, c, seeds) for c in conds}

    base_names = sorted(cache)
    metric_rows = []
    for held in base_names:
        train = [b for b in base_names if b != held]
        normal_conds = ("N0", "N1")
        lmp_center, lmp_scale = robust_location_scale([
            all_raw[b][c]["LMP"] for b in train for c in normal_conds
        ])
        local_center, local_scale = robust_location_scale([
            all_raw[b][c]["CTX_LOCAL"] for b in train for c in normal_conds
        ])

        def scores_for(base_name: str, cond: str, method: str) -> np.ndarray:
            d = all_raw[base_name][cond]
            if method == "CTX_ANCHOR":
                # Fixed unit-IQR fusion. The original LMP channel remains an explicit anchor.
                return (d["LMP"] - lmp_center) / lmp_scale + (d["CTX_LOCAL"] - local_center) / local_scale
            return d[method]

        thresholds = {}
        for method in METHODS:
            calibration = [scores_for(b, c, method) for b in train for c in normal_conds]
            thresholds[method] = ev.calibrate_threshold(calibration, FAR)["tau"]

        for cond in all_conds[held]:
            labels = labels_by_base[held][cond]
            kind = cond.split("|", 1)[0]
            for method in METHODS:
                score = scores_for(held, cond, method)
                tau = thresholds[method]
                row = {"base": held, "heldout_base": held, "cond": cond, "method": method,
                       "tau_lobo_1pct": tau}
                if kind == "WS":
                    row["ws_weak_local_ap"] = ev._local_ap(score, labels, "weak", 16, 240)
                    row["ws_weak_recall"] = event_recall(score, labels, "weak", tau)
                    row["ws_strong_coverage"] = event_coverage(score, labels, "strong", tau)
                    outside = np.ones(T, dtype=bool)
                    for event in labels["events"]:
                        a, b = event["start"], event["end"]
                        outside[max(0, a - 8):min(T, b + 8)] = False
                    row["ws_outside_far"] = float((score[outside] > tau).mean())
                elif kind == "S":
                    row["s_strong_local_ap"] = ev._local_ap(score, labels, "strong", 16, 240)
                    row["s_strong_coverage"] = event_coverage(score, labels, "strong", tau)
                    if "SHIFT128_a3" in cond:
                        row["s_long_coverage"] = event_coverage(score, labels, "strong", tau)
                elif kind in ("N0", "N1"):
                    row["normal_far"] = float((score > tau).mean())
                elif kind in ("BEN_LVL", "BEN_AMP"):
                    row["benign_far"] = float((score > tau).mean())
                metric_rows.append(row)

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = pd.DataFrame(metric_rows)
    rows.to_csv(out_dir / "condition_metrics.csv", index=False)
    summary, contrasts = base_summaries(rows)
    summary.to_csv(out_dir / "metric_summary.csv", index=False)
    contrasts.to_csv(out_dir / "paired_contrasts.csv", index=False)
    manifest = {
        "experiment": "per-view centered/IQR residual plus unmodified LMP anchor",
        "cache_dir": str(cache_dir),
        "cache_files": [{"name": p.name, "sha256": sha256(p)} for p in files],
        "base_names": base_names,
        "n_base": len(base_names),
        "n_conditions_by_base": {k: len(v) for k, v in all_conds.items()},
        "methods": list(METHODS),
        "calibration": "LOBO: pooled N0/N1 scores from other five bases; strict >; FAR=1%",
        "candidate": "z_train-pool(LMP stitch) + z_train-pool(stitch(per-view (v-median(v))/IQR(v)))",
        "no_new_encode": True,
        "no_training": True,
        "confirm_accessed": False,
        "bootstrap": {"unit": "base", "draws": BOOT, "seed": BOOT_SEED, "ci": "percentile 95%"},
        "script_sha256": sha256(Path(__file__)),
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({
        "bases": len(base_names), "conditions_per_base": manifest["n_conditions_by_base"],
        "rows": len(rows), "out_dir": str(out_dir),
    }, indent=2))


def self_test() -> None:
    x = np.arange(21 * 240, dtype=float).reshape(21, 240)
    assert stitch(x).shape == (T,)
    assert overlap_reduce(x, "min").shape == (T,)
    r = local_residual(x)
    assert np.allclose(np.median(r, axis=1), 0)
    # Positive affine transforms of each view leave the per-view residual unchanged.
    x2 = 4 * x + np.arange(21)[:, None] * 13
    assert np.allclose(local_residual(x), local_residual(x2))
    assert ev.calibrate_threshold([np.arange(100.0)], 0.01)["tau"] == 99.0
    print("self_test: 5 assertions passed")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=Path(os.environ.get("I102_FACTORIAL_DIR", DEFAULT_CACHE)))
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        run(args.cache_dir, args.out_dir)


if __name__ == "__main__":
    main()
