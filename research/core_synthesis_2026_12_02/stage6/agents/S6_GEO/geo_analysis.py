#!/usr/bin/env python3
"""S6_GEO analysis (PREREG_GEO v1 §3-§5): group-equal means, group bootstrap, P1/P2 verdict.

Metric: official harness VUS-PR (whole-series).  Per-sequence value -> mean within group -> equal-weight mean
over groups.  Bootstrap: 10,000 resamples of groups, seed 202712110901, percentile 95% two-sided CI (a fresh
``default_rng(seed)`` per (contrast, stratum), so every interval is reproducible on its own).  P1/P2 are two
primary contrasts and are NOT multiplicity-corrected.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

SEED = 202712110901
N_BOOT = 10_000
STRATA = ("ALL", "UCR", "MULTI", "NONUCR")
THREE = ("UCR", "MULTI", "NONUCR")
MIN_GAIN = 0.01
MAX_STRATUM_LOSS = -0.02


def group_means(frame: pd.DataFrame, value_cols: list[str]) -> pd.DataFrame:
    """Series -> group mean (NaN-free rows only, i.e. paired complete cases); returns one row per group."""
    complete = frame.dropna(subset=value_cols)
    return complete.groupby("group_id", sort=True)[value_cols].mean()


def bootstrap_mean_ci(values: np.ndarray, seed: int = SEED, n_boot: int = N_BOOT) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(0, len(values), size=(n_boot, len(values)))].mean(axis=1)
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def contrast(frame: pd.DataFrame, plus: str, minus: str, stratum: str) -> dict:
    subset = frame if stratum == "ALL" else frame[frame.stratum == stratum]
    groups = group_means(subset, [plus, minus])
    if groups.empty:
        return {"stratum": stratum, "groups": 0, "difference": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    diff = (groups[plus] - groups[minus]).to_numpy(dtype=np.float64)
    low, high = bootstrap_mean_ci(diff)
    return {"stratum": stratum, "groups": int(len(diff)), "level_plus": float(groups[plus].mean()),
            "level_minus": float(groups[minus].mean()), "difference": float(diff.mean()),
            "ci_low": low, "ci_high": high,
            "series_used": int(subset.dropna(subset=[plus, minus]).shape[0])}


def criterion(table: dict[str, dict]) -> dict:
    """P1/P2 rule: ALL difference >= +.01, CI lower > 0, and all three stratum point estimates >= -.02."""
    allrow = table["ALL"]
    strata_points = {s: table[s]["difference"] for s in THREE}
    passed = bool(
        allrow["difference"] >= MIN_GAIN and allrow["ci_low"] > 0
        and all(v >= MAX_STRATUM_LOSS for v in strata_points.values())
    )
    return {"pass": passed, "difference": allrow["difference"], "ci": [allrow["ci_low"], allrow["ci_high"]],
            "strata_points": strata_points,
            "parts": {"gain_ge_.01": bool(allrow["difference"] >= MIN_GAIN), "ci_low_gt_0": bool(allrow["ci_low"] > 0),
                      "strata_ge_-.02": bool(all(v >= MAX_STRATUM_LOSS for v in strata_points.values()))}}


def verdict(p1: dict, p2: dict) -> dict:
    """Apply PREREG §4 as amended by GEO-A1, preserving its explicit priority order."""
    harmful = bool(p1["ci"][1] < 0)
    both_include_zero = bool(p1["ci"][0] <= 0 <= p1["ci"][1] and p2["ci"][0] <= 0 <= p2["ci"][1])
    positive_small_arms = []
    if not p1["pass"] and not p2["pass"]:
        for arm, contrast_result in (("G3", p1), ("G1", p2)):
            criterion_not_met = (
                contrast_result["difference"] < MIN_GAIN
                or any(value < MAX_STRATUM_LOSS for value in contrast_result["strata_points"].values())
            )
            if contrast_result["ci"][0] > 0 and criterion_not_met:
                positive_small_arms.append(arm)
    if p1["pass"]:
        label = "GEO_FUSION_PROMISING"
    elif p2["pass"]:
        label = "GEO_SINGLE_PROMISING"
    elif positive_small_arms:
        label = "GEO_POSITIVE_SMALL"
    elif harmful:
        label = "GEO_HARMFUL"
    elif both_include_zero:
        label = "GEO_NO_GAIN"
    else:
        label = "NO_LISTED_ROW"
    return {"verdict": label, "flags": {"p1_pass": p1["pass"], "p2_pass": p2["pass"], "g3_minus_g0_ci_upper_lt_0": harmful,
                                         "both_ci_include_0": both_include_zero,
                                         "positive_small_arms": positive_small_arms}}


def build_frame(out_dir: Path, pool: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in pool.itertuples(index=False):
        record = json.loads((out_dir / "metrics" / f"{r.series}.json").read_text())
        row = {"series": r.series, "group_id": str(r.group_id), "stratum": str(r.stratum), "T": int(r.T),
               "n_events": record["n_events"], "spearman_G0_G1_x30": record["spearman_G0_G1_x30"],
               "spearman_G0_G1_k3": record["spearman_G0_G1_k3"]}
        for key, values in record["metrics"].items():
            row[f"vus_{key}"] = values.get("VUS-PR", float("nan"))
            row[f"ap_{key}"] = values.get("AUC-PR", float("nan"))
            row[f"rec_{key}"] = values.get("event_recall", float("nan"))
            row[f"covlong_{key}"] = values.get("coverage_long", float("nan"))
            row[f"covall_{key}"] = values.get("coverage_all", float("nan"))
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame["vus_oracle_x30"] = frame[["vus_G0_x30", "vus_G1_x30"]].max(axis=1, skipna=False)
    frame["vus_oracle_k3"] = frame[["vus_G0_k3", "vus_G1_k3"]].max(axis=1, skipna=False)
    frame["g1_gt_g0_x30"] = (frame["vus_G1_x30"] > frame["vus_G0_x30"]).astype(float).where(
        frame[["vus_G0_x30", "vus_G1_x30"]].notna().all(axis=1))
    return frame


def run_analysis(out_dir: Path, pool: pd.DataFrame) -> dict:
    frame = build_frame(out_dir, pool)
    result: dict = {"n_series": int(len(frame)), "n_groups": int(frame.group_id.nunique()),
                    "strata_series": frame.stratum.value_counts().to_dict(),
                    "strata_groups": {s: int(frame[frame.stratum == s].group_id.nunique()) for s in THREE},
                    "undefined_vus_x30": {k: int(frame[f"vus_{k}_x30"].isna().sum()) for k in ("G0", "G1", "G2", "G3", "G4")}}
    # ---- primary (x30 VUS-PR)
    primary = {}
    for name, plus in (("P1_G3_minus_G0", "G3"), ("P2_G1_minus_G0", "G1")):
        table = {s: contrast(frame, f"vus_{plus}_x30", "vus_G0_x30", s) for s in STRATA}
        primary[name] = {"table": table, "criterion": criterion(table)}
    result["primary"] = primary
    result["verdict"] = verdict(primary["P1_G3_minus_G0"]["criterion"], primary["P2_G1_minus_G0"]["criterion"])
    # ---- secondary (descriptive): other arms / k3, AP, recall, coverage
    secondary: dict = {}
    for stat in ("x30", "k3"):
        for plus in ("G1", "G2", "G3", "G4"):
            for metric, prefix in (("VUS", "vus"), ("AP", "ap"), ("recall1pct", "rec"), ("coverage_long", "covlong")):
                if stat == "x30" and plus in ("G1", "G3") and metric == "VUS":
                    continue  # already primary
                key = f"{metric}|{plus}-G0|{stat}"
                secondary[key] = {s: contrast(frame, f"{prefix}_{plus}_{stat}", f"{prefix}_G0_{stat}", s) for s in STRATA}
        secondary[f"VUS|G0_k3-G0_x30|-"] = {s: contrast(frame, "vus_G0_k3", "vus_G0_x30", s) for s in STRATA}
    secondary["VUS|G3-G1|x30"] = {s: contrast(frame, "vus_G3_x30", "vus_G1_x30", s) for s in STRATA}
    result["secondary_contrasts"] = secondary
    levels = {}
    for stat in ("x30", "k3"):
        for arm in ("G0", "G1", "G2", "G3", "G4"):
            levels[f"{arm}_{stat}"] = {
                "VUS": {s: float(group_means(frame if s == "ALL" else frame[frame.stratum == s], [f"vus_{arm}_{stat}"]).iloc[:, 0].mean()) for s in STRATA},
                "AP": {s: float(group_means(frame if s == "ALL" else frame[frame.stratum == s], [f"ap_{arm}_{stat}"]).iloc[:, 0].mean()) for s in STRATA},
                "recall1pct": {s: float(group_means(frame if s == "ALL" else frame[frame.stratum == s], [f"rec_{arm}_{stat}"]).iloc[:, 0].mean()) for s in STRATA},
                "coverage_long": {s: float(group_means(frame if s == "ALL" else frame[frame.stratum == s], [f"covlong_{arm}_{stat}"]).iloc[:, 0].mean()) for s in STRATA},
            }
    result["levels"] = levels
    # ---- complementarity (descriptive): Spearman and oracle gap, x30
    comp = {}
    for s in STRATA:
        sub = frame if s == "ALL" else frame[frame.stratum == s]
        g = group_means(sub, ["vus_G0_x30", "vus_G1_x30", "vus_G3_x30", "vus_oracle_x30"])
        sp = group_means(sub, ["spearman_G0_G1_x30"]).iloc[:, 0]
        win = group_means(sub, ["g1_gt_g0_x30"]).iloc[:, 0]
        comp[s] = {"groups": int(len(g)), "spearman_G0_G1_mean_over_groups": float(sp.mean()),
                   "spearman_G0_G1_median_series": float(sub["spearman_G0_G1_x30"].median()),
                   "oracle_max(G0,G1)": float(g["vus_oracle_x30"].mean()),
                   "oracle_minus_G0": float((g["vus_oracle_x30"] - g["vus_G0_x30"]).mean()),
                   "oracle_minus_G1": float((g["vus_oracle_x30"] - g["vus_G1_x30"]).mean()),
                   "oracle_minus_G3": float((g["vus_oracle_x30"] - g["vus_G3_x30"]).mean()),
                   "share_series_G1_beats_G0": float(sub["g1_gt_g0_x30"].mean()),
                   "share_groups_G1_beats_G0": float(win.mean())}
    result["complementarity_x30"] = comp
    return {"result": result, "frame": frame}


def markdown_tables(result: dict) -> str:
    def fmt(x):
        return "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:+.4f}"

    lines = ["# S6_GEO result tables (auto-generated)\n", f"Verdict: **{result['verdict']['verdict']}**  flags={result['verdict']['flags']}\n",
             f"n_series={result['n_series']} n_groups={result['n_groups']} strata_groups={result['strata_groups']}\n"]
    lines.append("## Primary (x30 VUS-PR, group-equal mean difference, 95% group-bootstrap CI)\n")
    lines.append("| contrast | stratum | groups | level(plus) | level(G0) | diff | CI low | CI high |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for name, block in result["primary"].items():
        for s in STRATA:
            r = block["table"][s]
            lines.append(f"| {name} | {s} | {r['groups']} | {r.get('level_plus', float('nan')):.4f} | {r.get('level_minus', float('nan')):.4f} | "
                         f"{fmt(r['difference'])} | {fmt(r['ci_low'])} | {fmt(r['ci_high'])} |")
        lines.append(f"| {name} criterion | | | | | pass={block['criterion']['pass']} | {block['criterion']['parts']} | |")
    lines.append("\n## Levels (group-equal mean)\n")
    lines.append("| arm | metric | ALL | UCR | MULTI | NONUCR |")
    lines.append("|---|---|---|---|---|---|")
    for arm, metrics in result["levels"].items():
        for metric, vals in metrics.items():
            lines.append(f"| {arm} | {metric} | " + " | ".join(f"{vals[s]:.4f}" for s in STRATA) + " |")
    lines.append("\n## Secondary contrasts vs G0 (descriptive)\n")
    lines.append("| contrast | ALL diff [CI] | UCR | MULTI | NONUCR |")
    lines.append("|---|---|---|---|---|")
    for key, table in result["secondary_contrasts"].items():
        cells = []
        for s in STRATA:
            r = table[s]
            cells.append(f"{fmt(r['difference'])} [{fmt(r['ci_low'])},{fmt(r['ci_high'])}]" if s == "ALL" else fmt(r["difference"]))
        lines.append(f"| {key} | " + " | ".join(cells) + " |")
    lines.append("\n## Complementarity of G0 and G1 (x30, descriptive)\n")
    lines.append("| stratum | groups | Spearman(G0,G1) mean over groups | oracle | oracle-G0 | oracle-G1 | oracle-G3 | share series G1>G0 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for s, c in result["complementarity_x30"].items():
        lines.append(f"| {s} | {c['groups']} | {c['spearman_G0_G1_mean_over_groups']:.4f} | {c['oracle_max(G0,G1)']:.4f} | {c['oracle_minus_G0']:.4f} | "
                     f"{c['oracle_minus_G1']:.4f} | {c['oracle_minus_G3']:.4f} | {c['share_series_G1_beats_G0']:.3f} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", type=str, default="", help="restrict to these series (smoke)")
    parser.add_argument("--tag", type=str, default="GEO")
    args = parser.parse_args()
    from geo_run import load_pool

    pool = load_pool()
    if args.only:
        pool = pool[pool.series.isin([s for s in args.only.split(",") if s])]
    done = run_analysis(args.out, pool)
    done["frame"].to_csv(args.out / f"{args.tag}_per_series.csv", index=False)
    (args.out / f"{args.tag}_analysis.json").write_text(json.dumps(done["result"], indent=2, sort_keys=True, default=str))
    (args.out / f"{args.tag}_result_tables.md").write_text(markdown_tables(done["result"]))
    print(json.dumps({"verdict": done["result"]["verdict"], "n_series": done["result"]["n_series"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
