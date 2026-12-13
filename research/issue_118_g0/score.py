"""Offline scoring of sealed prediction files. Evaluation alone reads labels."""

import argparse
import itertools
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from common import digest, dump, read_day
from pulse import ARMS, area


def day_scores(day, raw, dest):
    stats, outcomes, alarms = [], [], []
    for batch, r in enumerate(day, 1):
        file = raw / "day" / r["file"]
        assert digest(file) == r["sha"]
        z = read_day(file, True)
        parts = {}
        for part, rows in z[z.part_id > 0].groupby("part_id"):
            direct = rows[rows.anomaly.isin([1, 2, 3])]
            code = int(direct.anomaly.iloc[0]) if len(direct) else int(rows.anomaly.max())
            parts[part] = {
                "part": int(part),
                "code": code,
                "fault": int(rows.fault.max()),
                "start": int(rows.t.min()),
                "end": int(rows.t.max()),
                "first": int(direct.t.min()) if len(direct) else None,
            }
        # Assign each elapsed interval once, excluding all intervals that
        # also intersect annotated parts. Do not sum overlapping part spans.
        cuts = sorted({p[k] for p in parts.values() for k in ["start", "end"]})
        clean = []
        for a, b in itertools.pairwise(cuts):
            if {p["code"] for p in parts.values() if p["start"] <= a and p["end"] >= b} == {0}:
                clean.append((a, b))
        for mode in ("primary", "wide"):
            flags = defaultdict(list)
            row = Counter(clean_alarms=0)
            for sensor in r[mode]:
                stat = sensor["stats"]
                row.update(
                    {k: stat[k] for k in ["n", "overlap", "shared", "empty", "holes", "deficit"]}
                )
                row.update(
                    {
                        "raw_n": sensor["raw"]["n"],
                        "raw_overlap": sensor["raw"]["overlap"],
                        "skipped": sum(sensor["skipped"].values()),
                    }
                )
                for name in ["strict", "count", "edf", "match", "edit", "timeout"]:
                    row[name + "_streams"] += int(name in stat["first"])
                for op in sensor["ops"]:
                    if op["response"]:
                        continue
                    t = op["deadline"]
                    part = int(z.part_id.iloc[op["row"]])
                    assert part in parts
                    flags[part].append(t)
                    row["clean_alarms"] += int(any(a <= t < b for a, b in clean))
                    alarms.append(
                        {
                            "batch": batch,
                            "mode": mode,
                            "cmd": sensor["cmd"],
                            "part": part,
                            "deadline": t,
                            "start": op["begin"],
                            "code": parts[part]["code"],
                            "fault": parts[part]["fault"],
                        }
                    )
            for j, p in parts.items():
                ontime = [
                    t for t in flags[j] if p["first"] is not None and p["first"] <= t <= p["end"]
                ]
                outcomes.append(
                    dict(
                        batch=batch,
                        mode=mode,
                        **p,
                        alarm=int(bool(flags[j])),
                        timely=int(bool(ontime)),
                        lag_ms=min(ontime) - p["first"] if ontime else None,
                    )
                )
            stats.append(
                dict(
                    batch=batch,
                    mode=mode,
                    **row,
                    clean_ms=sum(b - a for a, b in clean),
                    duration_ms=r["duration"],
                )
            )
    df = pd.DataFrame(stats)
    df.to_csv(dest / "day_batches.csv", index=False)
    z = pd.DataFrame(outcomes)
    z.to_csv(dest / "day_parts.csv", index=False)
    pd.DataFrame(alarms).to_csv(dest / "day_alerts.csv", index=False)
    for mode in ("primary", "wide"):
        print(
            "DAY test",
            mode,
            df[(df.batch > 1) & (df["mode"] == mode)]
            .drop(columns=["batch", "mode"])
            .sum()
            .to_dict(),
        )
        w = z[(z.batch > 1) & (z["mode"] == mode)]
        print(
            w.groupby("code").agg(
                n=("part", "size"),
                alarms=("alarm", "sum"),
                on_time=("timely", "sum"),
                med_ms=("lag_ms", "median"),
                faults=("fault", "sum"),
            )
        )
        print(
            "direct latency",
            w.lag_ms.median(),
            "ms. Fault overlap",
            w[w.fault == 1][["alarm", "timely"]].sum().to_dict(),
        )


def intervals(y):
    assert np.isin(y, [0, 1]).all()
    edges = np.diff(np.r_[0, y, 0].astype(int))
    return np.where(edges == 1)[0], np.where(edges == -1)[0]


def hits(starts, a, b):
    return set().union(*(set(np.where((a < s + 240) & (b > s))[0]) for s in starts))


def dev_scores(out, raw, core, dest):
    pool = json.loads((core / "stage8/agents/S8_VLM/G0P_REPORT.json").read_bytes())[
        "per_sequence"
    ]
    assert len(pool) == 511
    by_series, swap_rows, alerts = [], [], []
    with zipfile.ZipFile(raw / "TSB-AD-U.zip") as z, (out / "pulse.jsonl").open() as f:
        for idx, (truth, line) in enumerate(zip(pool, f, strict=True)):
            r = json.loads(line)
            assert r["idx"] == idx
            name = truth["series_id"]
            group = truth["group_id"]
            family = name.split("_")[1]
            with z.open("TSB-AD-U/" + name + ".csv") as stream:
                y = np.loadtxt(stream, skiprows=1, delimiter=",", usecols=1)[: truth["length"]]
            a, b = intervals(y)
            n = len(a)
            assert n == truth["event_count"], (name, n, truth["event_count"])
            starts = [c["start"] for c in truth["candidates"]]
            h = starts[: truth["k_fixed"]]
            old = hits(h, a, b)
            full = hits(starts, a, b)
            assert len(old) == truth["h0_hit_events"]
            for c in truth["candidates"]:
                ids = sorted(hits([c["start"]], a, b))
                assert ([ids[0], ids[-1]] if ids else None) == c["event_index_range"]
            meta = {"idx": idx, "family": family, "group": group}
            for arm in ARMS:
                data = Counter()
                for block in r["blocks"]:
                    if not block["fit"]:
                        continue
                    stat = block["fit"]["arms"][arm]
                    data["eligible"] += 1
                    for k in (
                        "n",
                        "overlap",
                        "shared",
                        "empty",
                        "holes",
                        "deficit",
                        "active_holes",
                        "edf_gap_any_mode",
                        "order_gap_any_mode",
                    ):
                        data[k] += stat[k]
                    data.update(stat["first"].keys())
                    if "strict" in stat["first"]:
                        start = block["start"]
                        t = start + stat["first"]["strict"]
                        e = stat["evidence"]
                        point = set(np.where((a <= t) & (b > t))[0])
                        band = set(np.where((a <= t) & (b > start))[0])
                        alerts.append(
                            dict(
                                **meta,
                                arm=arm,
                                start=start,
                                t=t,
                                hidden=int("hidden" in stat["first"]),
                                at_point=len(point),
                                block_to_t=len(band),
                                outside_point=len(point - full),
                                period=block["fit"]["period"],
                                sign=block["fit"]["sign"],
                                speeds=block["fit"]["modes"],
                                anchor_options=json.dumps(e, separators=(",", ":")),
                            )
                        )
                by_series.append(dict(**meta, arm=arm, blocks=len(r["blocks"]), **data))
            for key, desc in r["offers"].items():
                j = desc["swap"]
                selected = h if j is None else h[:-1] + [j]
                assert len(set(selected)) == len(h) and area(selected) == area(h)
                assert all(v - u >= 120 for u, v in zip(sorted(selected), sorted(selected)[1:]))
                new = hits(selected, a, b)
                swap_rows.append(
                    dict(
                        **meta,
                        model=key,
                        events=n,
                        alarms=len(desc["alarms"]),
                        old=len(old),
                        changed=int(j is not None),
                        new_start=j,
                        gained=len(new - old),
                        outside=len(new - full),
                        inside=len((new - old) & full),
                        lost=len(old - new),
                        delta=(len(new) - len(old)) / n,
                    )
                )
    per = pd.DataFrame(by_series).fillna(0)
    counts = [k for k in per if k not in ["idx", "group", "family", "arm"]]
    per[counts] = per[counts].astype(int)
    per.to_csv(dest / "dev_series.csv", index=False)
    per["eligible_series"] = (per.eligible > 0).astype(int)
    per["series"] = 1
    summary = per.groupby(["arm", "family"])[counts + ["series", "eligible_series"]].sum()
    summary.to_csv(dest / "dev_family.csv")
    print("DEV", summary.groupby(level=0).sum().T.to_string())
    alarms = pd.DataFrame(alerts)
    alarms.to_csv(dest / "dev_alerts.csv", index=False)
    print(
        "Alert overlap", alarms.groupby("arm")[["at_point", "block_to_t", "outside_point"]].sum()
    )
    swaps = pd.DataFrame(swap_rows)
    rows = []
    for name, v in swaps.groupby("model"):
        group_delta = v.groupby("group").delta.mean()
        assert len(group_delta) == 381
        rows.append(
            dict(
                model=name,
                **v[["alarms", "changed", "gained", "outside", "inside", "lost"]].sum().to_dict(),
                delta_pp=100 * group_delta.mean(),
                better=int((group_delta > 0).sum()),
                worse=int((group_delta < 0).sum()),
            )
        )
    table = pd.DataFrame(rows)
    table.to_csv(dest / "dev_swaps.csv", index=False, float_format="%.6f")
    swaps[(swaps.model.str.endswith(".strict")) & (swaps.alarms > 0)].to_csv(
        dest / "dev_strict_swaps.csv", index=False, float_format="%.6f"
    )
    print(
        table[table.model.str.endswith((".strict", ".match", ".timeout"))]
        .round(4)
        .to_string(index=False)
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, default=Path("raw"))
    p.add_argument("--core", type=Path, default=Path("research/core_synthesis_2026_12_02"))
    p.add_argument("--out", type=Path, default=Path("out"))
    p.add_argument("--dest", type=Path, default=Path("results"))
    args = p.parse_args()
    receipt = json.loads((args.out / "receipt.json").read_bytes())
    assert set(receipt) == {"plc.json", "pulse.jsonl"}
    for name, value in receipt.items():
        assert digest(args.out / name) == value
    args.dest.mkdir(exist_ok=True, parents=True)
    day_scores(json.loads((args.out / "plc.json").read_bytes()), args.raw, args.dest)
    dev_scores(args.out, args.raw, args.core, args.dest)
    dump(args.dest / "receipt.json", receipt)


if __name__ == "__main__":
    main()
