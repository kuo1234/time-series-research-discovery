"""Base-level summaries and paired bootstrap contrasts from an eval CSV (eval_scores.py)."""
from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

import i96_core  # noqa: F401
import i94_eval as ev

MAIN = ("ap_weak_local", "ap_weak_halo", "ap_strong_masked", "ap_strong_local", "ap_all", "vus_pr_all",
        "recall_weak@0.01", "joint_recall@0.01", "cover_strong@0.01")


def md(df, floatfmt=".4f", index=False):
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    def f(v):
        return format(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(f(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join(lines)


def base_means(df, metric, mask=None):
    d = df if mask is None else df[mask]
    d = d[np.isfinite(d[metric].astype(float))]
    return d.groupby(["arm", "base"])[metric].mean().unstack(0)


def contrast(tab, a, b):
    if a not in tab or b not in tab:
        return {"mean": np.nan, "lo": np.nan, "hi": np.nan, "n_bases": 0}
    x, y = tab[a].dropna().to_dict(), tab[b].dropna().to_dict()
    return ev.paired_bootstrap(x, y)


def fmt(r):
    return f"{r['mean']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]"


def level_table(df, arms, mask, metrics=MAIN):
    rows = []
    for arm in arms:
        row = {"arm": arm}
        for m in metrics:
            if m not in df:
                continue
            t = base_means(df, m, mask)
            row[m] = float(t[arm].mean()) if arm in t else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def contrast_table(df, arms, refs, mask, metrics=MAIN):
    rows = []
    for m in metrics:
        if m not in df:
            continue
        t = base_means(df, m, mask)
        for ref in refs:
            for arm in arms:
                if arm == ref:
                    continue
                r = contrast(t, arm, ref)
                rows.append({"metric": m, "arm": arm, "ref": ref, **r})
    return pd.DataFrame(rows)


def main():
    ap = ArgumentParser()
    ap.add_argument("csv", type=Path)
    ap.add_argument("outdir", type=Path)
    ap.add_argument("--refs", nargs="+", default=["BASE_LMP", "BASE_P"])
    ap.add_argument("--arms", nargs="*")
    a = ap.parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(a.csv)
    arms = a.arms or sorted(df.arm.unique())
    ws = df.kind_c == "WS"
    out = []
    out.append("## WS (all weak x strong x pos), base-level means\n")
    out.append(md(level_table(df, arms, ws)))
    ct = contrast_table(df, arms, a.refs, ws)
    ct.to_csv(a.outdir / "contrast_ws.csv", index=False)
    out.append("\n\n## WS paired contrasts (arm - ref), 95% base bootstrap\n")
    piv = ct.assign(txt=ct.apply(fmt, axis=1)).pivot_table(index=["ref", "arm"], columns="metric", values="txt", aggfunc="first")
    out.append(md(piv, index=True))
    # slices: weak type, strong type, position (weak local AP and strong masked AP)
    for key in ("weak", "strong", "pos"):
        for m in ("ap_weak_local", "ap_strong_masked", "ap_all"):
            rows = []
            for lvl in sorted(df.loc[ws, key].dropna().unique()):
                mask = ws & (df[key] == lvl)
                t = base_means(df, m, mask)
                for arm in arms:
                    if arm not in t:
                        continue
                    r = {"slice": lvl, "arm": arm, "level": float(t[arm].mean())}
                    for ref in a.refs:
                        c = contrast(t, arm, ref)
                        r[f"d_vs_{ref}"] = fmt(c) if arm != ref else ""
                    rows.append(r)
            out.append(f"\n\n## WS by {key}: {m}\n")
            out.append(md(pd.DataFrame(rows)))
    # W-only and S-only
    for kc, ms in (("W", ("ap_weak_local", "ap_all", "vus_pr_all", "recall_weak@0.01")),
                   ("S", ("ap_strong_local", "ap_all", "vus_pr_all", "cover_strong@0.01", "recall_strong@0.01"))):
        mask = df.kind_c == kc
        out.append(f"\n\n## {kc}-only levels\n")
        out.append(md(level_table(df, arms, mask, ms)))
        ctab = contrast_table(df, arms, a.refs, mask, ms)
        ctab.to_csv(a.outdir / f"contrast_{kc}.csv", index=False)
        piv = ctab.assign(txt=ctab.apply(fmt, axis=1)).pivot_table(index=["ref", "arm"], columns="metric", values="txt", aggfunc="first")
        out.append(f"\n\n## {kc}-only contrasts\n")
        out.append(md(piv, index=True))
    # realised FAR on normal / benign series
    if "far_point@0.01" in df:
        rows = []
        for arm in arms:
            r = {"arm": arm}
            for kc in ("N0", "N1", "BEN_LVL", "BEN_AMP"):
                t = base_means(df, "far_point@0.01", df.kind_c == kc)
                r[kc] = float(t[arm].mean()) if arm in t else np.nan
            rows.append(r)
        out.append("\n\n## realised point FAR at nominal 1% (other-base N0/N1 calibration)\n")
        out.append(md(pd.DataFrame(rows)))
    (a.outdir / "SUMMARY.md").write_text("\n".join(out) + "\n")
    print((a.outdir / "SUMMARY.md"))


if __name__ == "__main__":
    main()
