#!/usr/bin/env python3
"""CPU-only descriptive decomposition of cached E22 rows and grids."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


ARMS = [
    f"{ref}_{geom}_{stat}"
    for ref in ("SELF", "PREF")
    for geom in ("RAW", "PCWs", "PCWp")
    for stat in ("k3", "x30")
]
RHO_PAIRS = [
    ("PREF_minus_SELF_RAW", "PREF_RAW", "SELF_RAW"),
    ("PREF_minus_SELF_PCWs", "PREF_PCWs", "SELF_PCWs"),
    ("PREF_minus_SELF_PCWp", "PREF_PCWp", "SELF_PCWp"),
    ("PCWp_minus_PCWs_SELF", "SELF_PCWp", "SELF_PCWs"),
    ("PCWp_minus_PCWs_PREF", "PREF_PCWp", "PREF_PCWs"),
]
N_BOOT = 10_000
SEED = 202712090101


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 4 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def rho_values(frame: pd.DataFrame, indices: np.ndarray | None = None) -> dict[str, float]:
    if indices is None:
        block = frame
    else:
        block = frame.iloc[indices]
    x = block["event_len_median"].to_numpy(dtype=float)
    return {
        geomref: corr(x, block[f"{geomref}_delta"].to_numpy(dtype=float))
        for geomref in [f"{ref}_{geom}" for ref in ("SELF", "PREF") for geom in ("RAW", "PCWs", "PCWp")]
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=Path, required=True)
    p.add_argument("--grids", type=Path, required=True)
    p.add_argument("--list", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    items = pd.read_csv(a.list)
    expected = set(items["name"].astype(str))
    row_files = sorted(a.rows.glob("*.json"))
    found = {f.stem for f in row_files}
    if found != expected:
        raise RuntimeError(
            f"row identity mismatch: expected={len(expected)} found={len(found)} "
            f"missing={len(expected-found)} extra={len(found-expected)}"
        )

    rows = [json.loads(f.read_text()) for f in row_files]
    df = pd.DataFrame(rows)
    if not set(df["code_sha"].dropna()) <= {"b2af845e18d5dd85"}:
        raise RuntimeError("Unexpected E22 code_sha in cached rows")
    # The E22 list is authoritative for split/group/stratum/crop identity.
    df = df.drop(columns=["group", "stratum", "split", "crop"], errors="ignore").merge(
        items[["name", "group", "stratum", "split", "crop"]],
        left_on="series",
        right_on="name",
        how="left",
        validate="one_to_one",
    )
    manifest = pd.read_csv(a.manifest)
    manifest = manifest[manifest["id"].astype(str).str.startswith("TSBADU::")].copy()
    manifest["series"] = manifest["id"].astype(str).str[8:]
    manifest = manifest.set_index("series")
    df["event_len_median"] = df["series"].map(manifest["event_len_median"])
    if df.loc[df["status"].eq("ok"), "event_len_median"].isna().any():
        raise RuntimeError("Missing event_len_median for an E22 eligible series")

    # Export a stable per-series table with all 12 E22 arm rows and provenance.
    arm_cols = [f"{arm}|VUS_PR" for arm in ARMS]
    export_cols = [
        "series", "group", "stratum", "split", "crop", "status", "n_pre",
        "n_query", "train_end", "event_len_median", "prefix_pos", "test_pos",
        *arm_cols,
    ]
    df[export_cols].sort_values(["split", "series"]).to_csv(
        a.out / "e22_per_series_12_arm_rows.csv", index=False
    )

    ok = df[df["status"].eq("ok")].copy()
    metric_rows: list[dict] = []
    diff_frames: dict[str, pd.DataFrame] = {}
    for split in ("DEV-A", "DEV-B"):
        # E22 P2 is explicitly a MULTI-stratum association.
        sub = ok[ok["split"].eq(split) & ok["stratum"].eq("MULTI")].copy()
        sub["event_len_median"] = sub["event_len_median"].astype(float)
        for ref in ("SELF", "PREF"):
            for geom in ("RAW", "PCWs", "PCWp"):
                arm = f"{ref}_{geom}"
                sub[f"{arm}_delta"] = (
                    sub[f"{arm}_x30|VUS_PR"] - sub[f"{arm}_k3|VUS_PR"]
                )
        grouped = sub.groupby("group", sort=True).agg(
            event_len_median=("event_len_median", "mean"),
            **{
                f"{ref}_{geom}_delta": (f"{ref}_{geom}_delta", "mean")
                for ref in ("SELF", "PREF")
                for geom in ("RAW", "PCWs", "PCWp")
            },
        ).reset_index(drop=True)
        rhos = rho_values(grouped)
        metric_rows.extend(
            {
                "split": split,
                "contrast": key,
                "n_series": int(len(sub)),
                "n_groups": int(len(grouped)),
                "rho": value,
            }
            for key, value in rhos.items()
        )

        rng = np.random.default_rng(SEED)
        n = len(grouped)
        bootstrap_rhos: dict[str, list[float]] = {k: [] for k in rhos}
        bootstrap_diffs: dict[str, list[float]] = {name: [] for name, _, _ in RHO_PAIRS}
        for _ in range(N_BOOT):
            take = rng.integers(0, n, size=n)
            sampled = grouped.iloc[take]
            boot = rho_values(sampled)
            for key, value in boot.items():
                bootstrap_rhos[key].append(value)
            for name, left, right in RHO_PAIRS:
                lval, rval = boot[left], boot[right]
                bootstrap_diffs[name].append(lval - rval)

        for name, left, right in RHO_PAIRS:
            values = np.asarray(bootstrap_diffs[name], dtype=float)
            valid = values[np.isfinite(values)]
            metric_rows.append(
                {
                    "split": split,
                    "contrast": name,
                    "n_series": int(len(sub)),
                    "n_groups": int(n),
                    "rho": rhos[left] - rhos[right],
                    "rho_left": rhos[left],
                    "rho_right": rhos[right],
                    "ci_low": float(np.percentile(valid, 2.5)) if len(valid) else np.nan,
                    "ci_high": float(np.percentile(valid, 97.5)) if len(valid) else np.nan,
                    "bootstrap_replicates": N_BOOT,
                    "bootstrap_valid": int(len(valid)),
                    "bootstrap_seed": SEED,
                    "bootstrap_estimand": f"rho({left}) - rho({right})",
                }
            )
        diff_frames[split] = grouped
    pd.DataFrame(metric_rows).to_csv(a.out / "e22b_rho_results.csv", index=False)

    # B2: query-level legal-reference counts from existing E22 grids.
    # Restrict to eligible MULTI rows with fewer than ten prefix windows.
    short = ok[(ok["stratum"] == "MULTI") & (ok["n_pre"] < 10)].copy()
    prefix_records: list[dict] = []
    used_grid_hashes: dict[str, str] = {}
    for r in short.itertuples(index=False):
        grid_path = a.grids / f"{r.series}.npz"
        if not grid_path.exists():
            raise RuntimeError(f"Missing cached E22 grid: {grid_path.name}")
        used_grid_hashes[grid_path.name] = sha256(grid_path)
        with np.load(grid_path) as z:
            qn = len(z["query"])
            for ref in ("SELF", "PREF"):
                counts = z[f"{ref}_c"].astype(int)
                if len(counts) != qn:
                    raise RuntimeError(f"query/c count mismatch for {r.series}:{ref}")
                for query_i, c in enumerate(counts):
                    prefix_records.append(
                        {
                            "series": r.series,
                            "group": r.group,
                            "split": r.split,
                            "ref": ref,
                            "query_index": query_i,
                            "c_legal_refs": int(c),
                            "x30_neighbors": int(math.ceil(0.30 * c)) if c > 0 else 0,
                            "valid_reference": bool(c >= 1),
                        }
                    )
    pref = pd.DataFrame(prefix_records)
    pref.to_csv(a.out / "e22b_short_prefix_query_reference_counts.csv", index=False)

    prefix_summary: list[dict] = []
    freq_rows: list[dict] = []
    for (split, ref), d in pref.groupby(["split", "ref"], sort=True):
        valid = d[d["valid_reference"]]
        c = valid["c_legal_refs"].to_numpy(dtype=int)
        k = valid["x30_neighbors"].to_numpy(dtype=int)
        prefix_summary.append(
            {
                "split": split,
                "reference": ref,
                "short_prefix_series": int(short[short["split"].eq(split)].series.nunique()),
                "short_prefix_groups": int(short[short["split"].eq(split)].group.nunique()),
                "query_count": int(len(d)),
                "queries_without_legal_reference": int((~d["valid_reference"]).sum()),
                "valid_query_count": int(len(valid)),
                "c_min": int(c.min()) if len(c) else None,
                "c_median": float(np.median(c)) if len(c) else None,
                "c_mean": float(c.mean()) if len(c) else None,
                "c_p25": float(np.percentile(c, 25)) if len(c) else None,
                "c_p75": float(np.percentile(c, 75)) if len(c) else None,
                "x30_neighbors_mean": float(k.mean()) if len(k) else None,
                "x30_neighbors_median": float(np.median(k)) if len(k) else None,
                "x30_neighbors_min": int(k.min()) if len(k) else None,
                "x30_neighbors_max": int(k.max()) if len(k) else None,
            }
        )
        for val, count in d["c_legal_refs"].value_counts().sort_index().items():
            freq_rows.append(
                {"split": split, "reference": ref, "quantity": "legal_reference_c",
                 "value": int(val), "query_count": int(count)}
            )
        for val, count in d.loc[d["valid_reference"], "x30_neighbors"].value_counts().sort_index().items():
            freq_rows.append(
                {"split": split, "reference": ref, "quantity": "x30_neighbor_count",
                 "value": int(val), "query_count": int(count)}
            )
    pd.DataFrame(prefix_summary).to_csv(a.out / "e22b_short_prefix_summary.csv", index=False)
    pd.DataFrame(freq_rows).to_csv(a.out / "e22b_short_prefix_frequencies.csv", index=False)

    fp = {
        "analysis_script_sha256": sha256(Path(__file__)),
        "e21_list_sha256": sha256(a.list),
        "manifest_sha256": sha256(a.manifest),
        "row_files_n": len(row_files),
        "row_files_fingerprint_sha256": hashlib.sha256(
            b"".join(f.name.encode() + f.read_bytes() for f in row_files)
        ).hexdigest(),
        "grid_files_used_for_short_prefix_counts_n": len(used_grid_hashes),
        "grid_files_used_sha256": used_grid_hashes,
        "status_counts": {
            f"{split}|{status}": int(count)
            for (split, status), count in df.groupby(["split", "status"]).size().items()
        },
        "eligible_ok_counts": {
            split: {
                "series": int(len(s)),
                "groups": int(s["group"].nunique()),
            }
            for split, s in ok.groupby("split")
        },
        "short_prefix_multi_counts": {
            split: {
                "series": int(s["series"].nunique()),
                "groups": int(s["group"].nunique()),
            }
            for split, s in short.groupby("split")
        },
        "bootstrap_replicates": N_BOOT,
        "bootstrap_seed": SEED,
        "compute": "CPU-only; cached rows and cached grids; no model encoding",
    }
    (a.out / "e22b_provenance.json").write_text(json.dumps(fp, indent=2) + "\n")
    print(json.dumps({"status": "ok", **fp}, indent=2))


if __name__ == "__main__":
    main()
