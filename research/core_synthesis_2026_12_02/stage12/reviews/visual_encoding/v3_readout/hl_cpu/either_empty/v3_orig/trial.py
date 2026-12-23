"""Offline P0. Read only ORIG from the sealed point archive."""

import argparse
import importlib.util
import io
import sys
import zipfile
from pathlib import Path

import multiscale
import numpy as np
import pandas as pd
from encode import HERE, cohort
from scipy.special import ndtri

sys.path.insert(0, str(HERE.parent / "review"))
from points import HASH, count, ew, intervals, marked, metrics, peaks, score

EVALUATOR = "1bc86c8475c303c9232e96d3aaa0812ecd3908f3ddec391ec7caf962044626ae"
KEYS = ["cohort", "source", "mode", "arm"]
ALPHAS = (0.1, 0.01, 0.001)
COUNTS = [
    "TP",
    "FP",
    "FN",
    "alerts",
    "points",
    "one",
    "two60",
    "one_peak",
    "two60_peak",
    "normal_fp",
    "normal_alerted",
]


def load_eu(path):
    if cohort.digest(path) != EVALUATOR:
        raise ValueError("Wrong upstream evaluator")
    spec = importlib.util.spec_from_file_location("eu", path)
    eu = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eu)
    return eu


def save(df, path):
    df.to_csv(path, index=False, float_format="%.10g")


def extract(args, eu):
    args.vectors.mkdir(exist_ok=True, parents=True)
    for m, x, y in cohort.inputs(args.data):
        if (m["source"] if m["cohort"] == "external" else "stress") not in args.sets:
            continue
        name = m["key"] + "_" + args.view
        path = args.cache / (name + ".npy")
        if args.available and not path.with_suffix(".sha256").exists():
            continue
        out = multiscale.run(path, m, args.view, eu)
        np.savez(args.vectors / (name + ".npz"), **out)
        print("scored", name, flush=True)


def records(m, y, scores, eu):
    truth = intervals(y)
    a, b = truth.T
    lengths = b - a
    gold = (truth - [0, 1]).tolist()
    ledger = []
    hits = {}
    markers = []
    for arm, raw in scores.items():
        assert raw.shape == y.shape and np.isfinite(raw).all()
        span = max(1, len(y) // 100)
        f = ew(raw, span)
        for mode, sm in (("forward", f), ("both", (f + ew(raw[::-1], span)[::-1]) / 2)):
            for alpha in ALPHAS:
                found, _, actual = eu.compute_detection_intervals(
                    raw if mode == "forward" else sm, alpha, smoothing=mode == "forward"
                )
                np.testing.assert_array_equal(actual, sm)
                ix = intervals(sm > sm.mean() + ndtri(1 - alpha) * sm.std())
                np.testing.assert_array_equal(
                    np.array(found, dtype=int).reshape(-1, 2) + [0, 1], ix
                )
                peak = peaks(raw, ix)
                v = metrics(ix, peak, truth)
                reference = eu.window_wise_metrics(gold, found)
                assert v[:3] == [reference[k] for k in ("TP", "FP", "FN")]
                ledger.append(
                    [
                        m["cohort"],
                        m["source"],
                        mode,
                        arm,
                        m["key"],
                        alpha,
                        *v,
                        v[1] if not len(truth) else 0,
                        int(not len(truth) and v[1] > 0),
                    ]
                )
                if alpha == 0.1:
                    if "align_P" in scores and arm in (
                        "ORIG",
                        "v3_MS",
                        "align_M",
                        "align_MS",
                        "full_M",
                        "overview_M",
                    ):
                        for marker in dict.fromkeys(
                            [arm, "align_P", "local_P", "overview_P"]
                        ):
                            loc = peaks(scores[marker], ix)
                            vmark = metrics(ix, loc, truth)
                            assert vmark[:7] == v[:7]
                            markers.append(
                                [
                                    m["cohort"],
                                    m["source"],
                                    mode,
                                    arm,
                                    marker,
                                    *vmark[-2:],
                                ]
                            )
                    hits[mode, arm] = (count(ix, truth)[1], marked(peak, truth))
    changes = []
    for (mode, arm), (hit, peak) in hits.items():
        for ref in (("forward", "ORIG"), ("both", "ORIG"), ("forward", "v3_MS")):
            if ref not in hits or (mode, arm) == ref:
                continue
            old, mark = hits[ref]
            for kind, keep in (
                ("one", lengths == 1),
                ("two60", (lengths >= 2) & (lengths <= 60)),
                ("long", lengths > 60),
            ):
                changes.append(
                    [
                        m["cohort"],
                        m["source"],
                        mode,
                        arm,
                        *ref,
                        kind,
                        int(keep.sum()),
                        int((hit & ~old & keep).sum()),
                        int((old & ~hit & keep).sum()),
                        int((peak & ~mark & keep).sum()),
                        int((mark & ~peak & keep).sum()),
                    ]
                )
    return ledger, changes, markers


def compare(args, eu):
    assert cohort.digest(args.archive) == HASH
    args.out.mkdir(parents=True, exist_ok=False)
    rows, events, checks, markers = [], [], [], []
    totals = 0
    shared = set(args.full).intersection(args.v3).difference({"stress"})
    with zipfile.ZipFile(args.archive) as z:
        for m, _, y in cohort.inputs(args.data, True):
            key = m["key"]
            if m["source"] in shared:
                totals += len(intervals(y))
            with np.load(
                io.BytesIO(z.read("local/" + key + ".npz")), allow_pickle=False
            ) as f:
                orig = f["ORIG"]
            scores = {"ORIG": orig}
            for view, sets in (("full", args.full), ("v3", args.v3)):
                if (m["source"] if m["cohort"] == "external" else "stress") not in sets:
                    continue
                with np.load(
                    args.vectors / (key + "_" + view + ".npz"), allow_pickle=False
                ) as f:
                    scores.update({k: f[k] for k in f.files})
            if "full_MS" in scores:
                fresh = scores["full_MS"]
                diff = np.abs(orig - fresh)
                same = [
                    eu.compute_detection_intervals(orig, a)[0]
                    == eu.compute_detection_intervals(fresh, a)[0]
                    for a in ALPHAS
                ]
                checks.append([key, len(y), diff.max(), diff.mean(), *same])
            u, v, w = records(m, y, scores, eu)
            markers += w
            rows += u
            events += v
    s = pd.DataFrame(rows, columns=[*KEYS, "key", "alpha", *COUNTS])
    per = score(s.groupby(KEYS + ["alpha"], as_index=False)[COUNTS].sum())
    ref = pd.read_csv(HERE.parent / "review" / "tables" / "fusion_sources.csv").query(
        "arm=='ORIG'"
    )
    pd.testing.assert_frame_equal(
        per.query("arm=='ORIG'")[ref.columns].reset_index(drop=True),
        ref.reset_index(drop=True),
        check_exact=False,
        atol=1e-9,
        rtol=1e-9,
    )
    fixed = per[per.alpha == 0.1].copy().drop(columns=["alpha"])
    best = per.groupby(KEYS).F1.max().rename("F1max")
    by = fixed.join(best, on=KEYS)
    # Restrict the pilot summary to complete external sources for BOTH views.
    if shared:
        paired = by[by.source.isin(shared)].copy()
        grouped = paired.groupby(["mode", "arm"])
        assert grouped.source.nunique().eq(len(shared)).all()
        summary = grouped[COUNTS[:9]].sum().join(grouped[["F1", "F1max"]].mean())
        summary["distinct"] = totals - summary.FN
        summary["additional_pairs"] = summary.TP - summary.distinct
        assert (summary.additional_pairs >= 0).all()
        save(summary.reset_index(), args.out / "paired.csv")
    save(by, args.out / "source.csv")
    save(per, args.out / "thresholds.csv")
    save(s[(s.cohort == "external") & (s.alpha == 0.1)], args.out / "channels.csv")
    orig = by.query("arm=='ORIG'").groupby(["cohort", "mode"])
    summary = orig[COUNTS].sum().join(orig[["F1", "F1max"]].mean())
    save(summary.reset_index(), args.out / "original.csv")
    names = KEYS + ["ref_mode", "ref_arm", "duration"]
    changes = pd.DataFrame(
        events, columns=names + ["events", "gain", "lost", "peak_gain", "peak_lost"]
    )
    save(changes.groupby(names, as_index=False).sum(), args.out / "events.csv")
    if markers:
        names = KEYS + ["marker"]
        marks = pd.DataFrame(markers, columns=names + ["one_peak", "two60_peak"])
        save(marks.groupby(names, as_index=False).sum(), args.out / "markers.csv")
    if checks:
        save(
            pd.DataFrame(
                checks,
                columns=[
                    "key",
                    "T",
                    "max_abs",
                    "mean_abs",
                    "same_1",
                    "same_01",
                    "same_001",
                ],
            ),
            args.out / "parity.csv",
        )
    print(summary.to_string())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("evaluator", type=Path)
    parser.add_argument("vectors", type=Path)
    cmd = parser.add_subparsers(dest="action", required=True)
    choices = [*cohort.SOURCES, "stress"]
    ext = cmd.add_parser("extract")
    ext.add_argument("cache", type=Path)
    ext.add_argument("--sets", nargs="+", choices=choices, required=True)
    ext.add_argument("--view", choices=["full", "v3"], required=True)
    ext.add_argument(
        "--available",
        action="store_true",
        help="Process only finalized caches while encoding",
    )
    cmp = cmd.add_parser("compare")
    cmp.add_argument("archive", type=Path)
    cmp.add_argument("out", type=Path)
    for option in ("--full", "--v3"):
        cmp.add_argument(option, nargs="+", choices=choices, default=[])
    args = parser.parse_args()
    eu = load_eu(args.evaluator)
    if args.action == "extract":
        extract(args, eu)
    else:
        compare(args, eu)


if __name__ == "__main__":
    main()
