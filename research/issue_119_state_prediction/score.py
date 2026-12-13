"""Read labels only after saving all prediction arrays for both empirical tracks."""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from io_data import ARCHIVE, day_files, digest, read_day, roster
from metrics import COLS, ap, budget, event_flags, summarize, vector
from model import ALL, ARMS, W


def dev_score(load, dest):
    rows, details, events, errors = [], [], [], []
    paired = []
    with zipfile.ZipFile(ARCHIVE) as z:
        for i, (name, n, group, _) in enumerate(roster()):
            r = load(f"dev{i}")
            with z.open("TSB-AD-U/" + name + ".csv") as f:
                labels = np.loadtxt(f, delimiter=",", skiprows=1, usecols=1)[:n]
            assert np.isin(labels, [0, 1]).all()
            step = int(r["cut"])
            a = labels[W * step : n // W * W].astype(int)
            starts = np.where(np.diff(np.r_[0, a]) == 1)[0]
            ends = np.where(np.diff(np.r_[a, 0]) == -1)[0] + 1
            y = a.reshape(-1, W).any(1)
            scores = r["score"]
            assert len(y) == len(scores)
            alert = scores > r["q"]
            ranked = budget(scores)
            correct = r["observed"] == r["expected"]
            meta = {"idx": i, "family": name.split("_")[1], "group": group}
            rows.append(
                dict(
                    **meta,
                    windows=len(y),
                    pos=y.sum(),
                    states=int(r["k"]),
                    events=len(starts),
                    suffix_positive=a.sum(),
                    **vector(ap(y, scores)),
                )
            )
            stats = {"fp": alert[~y].sum(0), "tp": alert[y].sum(0)}
            for title, action in [("cal", alert), ("top", ranked)]:
                overlap, timely = event_flags(starts, ends, len(y), action, W)
                for criterion, mask in [("overlap", overlap), ("timely", timely)]:
                    stats[title + "_" + criterion] = mask.sum(0)
                    b3, b4 = mask[:, 3], mask[:, 4]
                    paired.append(
                        {
                            "policy": title,
                            "criterion": criterion,
                            "both": (b3 & b4).sum(),
                            "only3": (b3 & ~b4).sum(),
                            "only4": (b4 & ~b3).sum(),
                            "neither": (~b3 & ~b4).sum(),
                        }
                    )
            for j, m in enumerate(ALL):
                events.append(
                    dict(
                        idx=i,
                        group=group,
                        model=m,
                        neg=(~y).sum(),
                        pos=y.sum(),
                        n_events=len(starts),
                        **{k: v[j] for k, v in stats.items()},
                    )
                )
            for mask, kind in [(correct, "same"), (~correct, "different")]:
                details.append(
                    dict(
                        **meta,
                        kind=kind,
                        n=mask.sum(),
                        pos=y[mask].sum(),
                        repeat_ok=np.sum(mask & (r["observed"] == r["previous"])),
                        mode_ok=np.sum(mask & (r["observed"] == r["marginal"])),
                        b3only_pos=np.sum(mask & y & alert[:, 3] & ~alert[:, 4]),
                        b4only_pos=np.sum(mask & y & alert[:, 4] & ~alert[:, 3]),
                        b3only_neg=np.sum(mask & ~y & alert[:, 3] & ~alert[:, 4]),
                        b4only_neg=np.sum(mask & ~y & alert[:, 4] & ~alert[:, 3]),
                        **{
                            f"top{a}only_{key}": np.sum(
                                mask & target & ranked[:, a] & ~ranked[:, b]
                            )
                            for a, b in [(3, 4), (4, 3)]
                            for key, target in [("pos", y), ("neg", ~y)]
                        },
                        **{m + "_n": np.sum(alert[mask, j]) for j, m in enumerate(ARMS[:6])},
                    )
                )
            for t in np.flatnonzero((~correct) & (alert[:, 3] != alert[:, 4]))[:2]:
                errors.append(
                    {
                        "idx": i,
                        "start": (step + t) * W,
                        "observed": int(r["observed"][t]),
                        "forecast": int(r["expected"][t]),
                        "positive": int(y[t]),
                        "B3": scores[t, 3],
                        "B3limit": r["q"][3],
                        "B4": scores[t, 4],
                        "B4limit": r["q"][4],
                    }
                )
    pd.DataFrame(paired).groupby(["policy", "criterion"]).sum().to_csv(
        dest / "dev_event_pairs.csv"
    )
    frame = pd.DataFrame(rows)
    frame.to_csv(dest / "dev_series.csv", index=False, float_format="%.8f")
    pd.DataFrame(errors).to_csv(dest / "dev_examples.csv", index=False, float_format="%.6f")
    primary = summarize(frame, "dev", dest)
    print(
        "DEV total",
        frame[["windows", "pos", "events"]].sum().to_dict(),
        "no positive",
        sum(frame.pos == 0),
        "only positive",
        sum(frame.pos == frame.windows),
    )
    fam = frame.dropna(subset=["B3"]).groupby(["family", "group"])[COLS].mean()
    table = fam.groupby(level=0).mean()
    table["groups"] = fam.groupby(level=0).size()
    table["delta"] = table.B4 - table.B3
    for family in table.index:
        held_out = frame[frame.family != family].groupby("group")[COLS].mean()
        table.loc[family, "without_family"] = (held_out.B4 - held_out.B3).mean()
    table.to_csv(dest / "dev_families.csv", float_format="%.8f")
    print(table[["groups", "delta", "without_family"]].round(5))
    route = pd.DataFrame(details)
    route.groupby(["family", "kind"]).sum(numeric_only=True).drop(columns="idx").to_csv(
        dest / "dev_routes.csv"
    )
    print("Routes", route.groupby("kind").sum(numeric_only=True).drop(columns="idx").to_string())
    e = pd.DataFrame(events)
    num = e.groupby("model").sum(numeric_only=True).drop(columns=["idx"])
    for k in ["cal_overlap", "cal_timely", "top_overlap", "top_timely"]:
        e["rec"] = e[k] / e.n_events.replace(0, np.nan)
        num[k + "_macro"] = e.groupby(["model", "group"]).rec.mean().groupby(level=0).mean()
    num["fp_per_1000"] = 1000 * num.fp / num.neg
    num["window_AP"] = primary
    num.loc["shuffle_mean"] = num.loc[ALL[len(ARMS) :]].mean()
    num.loc["shuffle_mean", "window_AP"] = primary["shuffle_mean"]
    num.to_csv(dest / "dev_summary.csv", float_format="%.8f")
    print(
        num.loc[
            COLS,
            [
                "fp_per_1000",
                "cal_overlap_macro",
                "cal_timely_macro",
                "top_overlap_macro",
                "window_AP",
            ],
        ].round(5)
    )


def day_score(load, dest, hashes):
    """Part labels are attached only after scoring, using part at command onset."""
    table, ops = [], []
    for i, path in enumerate(day_files()[1:], 2):
        assert digest(path) == hashes[i - 1]
        r = load(f"day{i}")
        df = read_day(path, True)
        ix = r["idx"]
        part = df.part_id.to_numpy()[ix]
        assert (part > 0).all()
        signals = r["score"]
        flags = signals > r["q"]
        fallback = flags[:, 4].copy()
        fallback[0] = flags[0, 3]  # post hoc diagnostic only, no modification to primary scores
        assert np.allclose(
            signals[r["observed"] == r["expected"], 3],
            signals[r["observed"] == r["expected"], ALL.index("history_only")],
        )

        for j, v in enumerate(part):
            ops.append(
                dict(
                    batch=i,
                    part=int(v),
                    decision_ms=r["deadline"][j],
                    observed=r["observed"][j],
                    expected=r["expected"][j],
                    prior_penalty=0.25 * r["surprise"][j],
                    fallback=int(fallback[j]),
                    **{m: int(flags[j, k]) for k, m in enumerate(ARMS[:6])},
                )
            )
        for p, g in df[df.part_id > 0].groupby("part_id"):
            inj = g[g.anomaly.isin([1, 2, 3])]
            code = int(inj.anomaly.iloc[0]) if len(inj) else int(g.anomaly.max())
            start = int(inj.t.min() if len(inj) else g.t.min())
            end = int(g.t.max())
            owned = part == p
            eligible = owned & (r["deadline"] >= start) & (r["deadline"] <= end)
            assert owned.any()
            for k, m in enumerate(ALL):
                t = r["deadline"][eligible & flags[:, k]]
                table.append(
                    {
                        "batch": i,
                        "part": p,
                        "model": m,
                        "code": code,
                        "fault": int(g.fault.max()),
                        "score": signals[owned, k].max(),
                        "alert": int(flags[owned, k].any()),
                        "eligible_max": signals[eligible, k].max(initial=-1.0),
                        "fallback_alert": int(fallback[owned].any()),
                        "fallback_timely": int(fallback[eligible].any()),
                        "timely": int(len(t) > 0),
                        "lag": (int(t.min() - start) if len(t) and len(inj) else None),
                    }
                )
    pieces = pd.DataFrame(table)
    movements = pd.DataFrame(ops)
    movements.to_csv(dest / "day_ops.csv", index=False, float_format="%.8f")
    print(
        "DAY decisions",
        len(movements),
        "correct",
        (movements.observed == movements.expected).mean(),
    )
    d = pieces[pieces.code != 4].copy()
    d["y"] = d.code != 0
    stats = []
    # Diagnostic only. Outcome labels determine these thresholds. Ties never
    # break the budget because the decision rule uses strict greater-than.
    matched = []
    for m, v in d.groupby("model"):
        pos = v[v.y]
        neg = v[~v.y]
        for cap in (0, 3, 8):
            threshold = np.sort(neg.score.to_numpy())[::-1][cap]
            matched.append(
                {
                    "model": m,
                    "cap": cap,
                    "threshold": threshold,
                    "FP": (neg.score > threshold).sum(),
                    "timely": (pos.eligible_max > threshold).sum(),
                }
            )
        stats.append(
            {
                "model": m,
                "AP": ap(v.y.to_numpy(), v.score.to_numpy()[:, None])[0],
                "direct": len(pos),
                "timely": pos.timely.sum(),
                "sensor": pos[pos.code == 1].timely.sum(),
                "valve": pos[pos.code == 2].timely.sum(),
                "combined": pos[pos.code == 3].timely.sum(),
                "median_ms": pos.lag.median(),
                "normal": len(neg),
                "FP": neg.alert.sum(),
                "first_FP": neg[neg.part == 1].alert.sum(),
                "other_FP": neg[neg.part > 1].alert.sum(),
            }
        )
    pd.DataFrame(matched).to_csv(
        dest / "day_budget_oracle.csv", index=False, float_format="%.10f"
    )
    base = d[d.model == "B4"]
    cf = base.groupby(["batch", "y"]).agg(
        n=("part", "size"),
        B4_alert=("alert", "sum"),
        first_to_B3_alert=("fallback_alert", "sum"),
        B4_timely=("timely", "sum"),
        first_to_B3_timely=("fallback_timely", "sum"),
    )
    cf.to_csv(dest / "day_first_step.csv")
    print("Fallback", cf.groupby("y").sum().to_string())
    stats = pd.DataFrame(stats).set_index("model")
    stats.loc["shuffle_mean"] = stats.loc[ALL[len(ARMS) :]].mean()
    stats.to_csv(dest / "day_summary.csv", float_format="%.8f")
    pieces[pieces.model.isin(["B3", "B4"])].drop(
        columns=["fallback_alert", "fallback_timely"]
    ).to_csv(dest / "day_parts.csv", index=False, float_format="%.7f")
    print(stats.loc[COLS].round(4).to_string())


def score(out, dest):
    base = out / "predictions"
    receipt = json.loads((out / "receipt.json").read_text())
    assert receipt["arms"] == ALL and len(receipt["files"]) == 521
    assert receipt["day_hash"] == [digest(f) for f in day_files()]
    for key, value in receipt["files"].items():
        assert digest(base / (key + ".npz")) == value

    def load(key):
        with np.load(base / (key + ".npz"), allow_pickle=False) as f:
            return dict(f)

    dest.mkdir(parents=True, exist_ok=True)
    dev_score(load, dest)
    day_score(load, dest, receipt["day_hash"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("out119"))
    p.add_argument("--dest", type=Path, default=Path("out119/results"))
    args = p.parse_args()
    score(args.out, args.dest)
