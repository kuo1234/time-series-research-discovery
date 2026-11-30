"""Evaluate Stage C real-data scores.  Labels: closed index intervals from anomalies.csv clipped to the scored prefix [0, Tc).
Metrics per (series, arm): tie-aware point AP, TSB-AD VUS-PR (window 16 -> +-8 buffer), and length-bucket masked APs
(positives = points of events of that length bucket, negatives = points outside every event +-16).
Statistics: series = unit; paired percentile bootstrap within benchmark (B=4000), macro = mean of benchmark means."""
from __future__ import annotations

import json
import multiprocessing as mp
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

import i96_core  # noqa: F401
import i94_eval as ev
from stageC_real import load_events

BUCKETS = {"short_le4": (1, 4), "mid_5_64": (5, 64), "long_gt64": (65, 10 ** 9)}


def _job(args):
    root, s, info, extra = args
    S = dict(np.load(root / "scores" / f"{s}.npz"))
    for e in extra:
        S.update(dict(np.load(e / "scores" / f"{s}.npz")))
    Tc = info["Tc"]
    evs = [(a, min(b, Tc)) for a, b in load_events(info["dir"], s) if a < Tc]
    rows = []
    if not evs:
        return rows
    y = np.zeros(Tc, int)
    for a, b in evs:
        y[a:b] = 1
    excl = np.zeros(Tc, bool)
    for a, b in evs:
        excl[max(0, a - 16):b + 16] = True
    for arm in S:
        sc = S[arm]
        r = {"series": s, "bench": info["bench"], "arm": arm, "T": info["T"], "Tc": Tc, "n_events": len(evs),
             "ap_all": ev.ap_tieaware(y, sc), "vus_pr": ev.vus_pr(y, sc, 16)}
        for name, (lo, hi) in BUCKETS.items():
            pos = np.zeros(Tc, bool)
            for a, b in evs:
                if lo <= b - a <= hi:
                    pos[a:b] = True
            if pos.any():
                sel = pos | ~excl
                r[f"ap_{name}"] = ev.ap_tieaware(pos[sel].astype(int), sc[sel])
        rows.append(r)
    return rows


def boot(d, B=4000, seed=202612990096):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return np.nan, np.nan, np.nan, 0
    m = d[np.random.default_rng(seed).integers(0, len(d), (B, len(d)))].mean(1)
    return float(d.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975)), len(d)


def main():
    ap = ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--refs", nargs="+", default=["BASE_LMP", "BASE_P"])
    ap.add_argument("--extra", nargs="*", type=Path, default=[], help="extra score dirs merged by series name")
    a = ap.parse_args()
    run = json.loads((a.root / "run_summary.json").read_text())
    with mp.get_context("spawn").Pool(16) as pool:
        rows = [r for rs in pool.imap_unordered(_job, [(a.root, s, i, a.extra) for s, i in run["series"].items()]) for r in rs]
    df = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out / "real_eval.csv.gz", index=False, compression="gzip")
    metrics = ["ap_all", "vus_pr"] + [f"ap_{b}" for b in BUCKETS]
    lines = ["| bench | metric | arm | level | n | " + " | ".join(f"Δ vs {r}" for r in a.refs) + " |",
             "|---|---|---|---|---|" + "---|" * len(a.refs)]
    recs = []
    for bench in sorted(df.bench.unique()) + ["MACRO"]:
        for m in metrics:
            if m not in df:
                continue
            if bench == "MACRO":
                piv = None
            else:
                piv = df[df.bench == bench].pivot_table(index="series", columns="arm", values=m)
            for arm in sorted(df.arm.unique()):
                if bench == "MACRO":
                    lv = np.nanmean([df[(df.bench == b) & (df.arm == arm)][m].mean() for b in df.bench.unique()])
                    cells = []
                    for ref in a.refs:
                        ds = []
                        for b in df.bench.unique():
                            p = df[df.bench == b].pivot_table(index="series", columns="arm", values=m)
                            if arm in p and ref in p:
                                ds.append((p[arm] - p[ref]).mean())
                        cells.append(f"{np.mean(ds):+.4f}" if ds else "")
                    lines.append(f"| {bench} | {m} | {arm} | {lv:.4f} | – | " + " | ".join(cells) + " |")
                    continue
                if arm not in piv:
                    continue
                cells = []
                for ref in a.refs:
                    if ref == arm or ref not in piv:
                        cells.append("")
                        continue
                    mu, lo, hi, n = boot((piv[arm] - piv[ref]).values)
                    recs.append({"bench": bench, "metric": m, "arm": arm, "ref": ref, "mean": mu, "lo": lo, "hi": hi, "n": n})
                    cells.append(f"{mu:+.4f} [{lo:+.4f}, {hi:+.4f}]")
                lines.append(f"| {bench} | {m} | {arm} | {piv[arm].mean():.4f} | {piv[arm].notna().sum()} | " + " | ".join(cells) + " |")
    pd.DataFrame(recs).to_csv(a.out / "real_contrasts.csv", index=False)
    (a.out / "REAL_SUMMARY.md").write_text("\n".join(lines) + "\n")
    print(a.out / "REAL_SUMMARY.md", df.shape)


if __name__ == "__main__":
    main()
