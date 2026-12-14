"""CPU-only second process. Run with --synthetic first, then without it."""
import argparse
from local_alignment import BASE, OUT, REF, SHIFTS, SEED, run, read, save, require, route, np
import pandas as pd

METRICS = ("VUS-PR", "AUC-PR")
PAIRS = (("ROUTE", SHIFTS[0]), ("ROUTE", SHIFTS[1]), (SHIFTS[0], "M"))
VARS = ["between", "within", "total"]


def evaluate(src, dest, info, dry):
    rows = info["records"]
    if dry:
        import p4_synthetic
        _, _, labels, raw, _, _ = p4_synthetic.fixture()
        harness = run.s7_a4_data.load_s4_metrics_module(run.CODE / "stage4/harness").module
    else:
        provenance = read(run.POOL / "s7_data_receipt_source_repair_20261212_retry3.json")
        checked = run.s7_a4_data.load_s4_metrics_module(run.CODE / "stage4/harness",
                        expected_sha256=provenance["s4_metrics_module_sha256"])
        loader = run.s7_a4_data.VerifiedRecordLoader(run.CORE / "S4_BENCH/data/series",
                                                     checked, provenance)
        harness = checked.module
        labels, raw = {}, {}
        for row in rows:
            sid = row["id"]
            rec = loader(sid)
            labels[sid], raw[sid] = rec["label"].reshape(-1), rec["x"].reshape(-1)
    scores = {}
    for a in (*REF, *SHIFTS):
        path = src / f"{REF[a]}.npz" if a in REF else dest / f"{a}.npz"
        with np.load(path) as z:
            scores[a] = dict(z)
    for s, n in info["counts"].items():
        if n < 8:
            require(all(np.array_equal(scores["ROUTE"][s], scores[a][s]) for a in SHIFTS),
                    f"short series changed: {s}")
    # Existing baseline metrics come from these same files and the same harness.
    # Re-evaluate both baselines on the fixture, only new arms on exposed DEV.
    print("official metrics", len(rows))
    new = scores if dry else {a: scores[a] for a in SHIFTS}
    results = run.s7_parallel_metrics.official_metrics_by_id(records=rows, scores_by_method=new,
            labels_by_id=labels, raw_x_by_id=raw, s4_metrics=harness, max_workers=8)
    old = read(src / "s7_p4_oof_evaluation.json")
    for a, baseline in (("ROUTE", old["per_id_metrics"][route.ARM]),
                        ("M", old["mean_gate_control"]["per_id_metrics"])):
        require(set(baseline) == set(labels) == set(scores[a]), a)
        if dry:
            for s in labels:
                for m in METRICS:
                    require(abs(results[a][s][m]-baseline[s][m]) < 1e-9, f"{a}/{s}/{m}")
        results[a] = baseline
    save(dest / "metrics.json", results)
    return results


def summarize(dest, info, metrics, dry):
    frame = pd.DataFrame(info["records"]).set_index("id", verify_integrity=True)
    if dry:
        frame["family"] = "synthetic"
    frame["n"] = pd.Series(info["counts"])
    for j, arm in enumerate(SHIFTS):
        frame[arm] = [info["shifts"][s][j] for s in frame.index]
    for m in METRICS:
        for a in (*REF, *SHIFTS):
            frame[f"{a}_{m}"] = [metrics[a][s][m] for s in frame.index]
    moments = pd.read_csv(dest / "weight_moments.csv", dtype={"id": str})
    require(not moments.duplicated(["id", "seed", "expert"]).any() and
            len(moments) == len(frame)*len(info["seeds"])*7 and
            (moments["count"] == moments.id.map(frame.n)*15).all(), "incomplete moments")
    by_id = moments.groupby(["id", "expert"])[VARS].mean().unstack()
    by_id.columns = [f"{e}_{v}" for v, e in by_id.columns]
    frame = frame.join(by_id)
    frame.to_csv(dest / "local_alignment_series.csv")
    subsets = {"overall": frame, **{s: frame[frame.stratum == s] for s in route.p3_eval.STRATA},
               "without_OPPORTUNITY": frame[frame.family != "OPPORTUNITY"],
               "shiftable": frame[frame.n >= 8]}
    result = dict(post_hoc=True, seed=SEED, replay=info["max_abs_error"], seeds=info["seeds"],
                  scopes={})
    for scope, df in subsets.items():
        if dry and df.empty:
            continue
        grouped = df.groupby("group_id").mean(numeric_only=True).mean()
        summary = dict(n_series=len(df), n_groups=df.group_id.nunique(), variance={}, metrics={})
        for e in route.EXPERTS:
            summary["variance"][e] = {v: float(grouped[f"{e}_{v}"]) for v in VARS}
        for m in METRICS:
            contrasts = {}
            for a, b in PAIRS:
                diffs = df[f"{a}_{m}"] - df[f"{b}_{m}"]
                stat, _ = route.p3_eval._group_bootstrap_summary(diffs.to_dict(),
                        df[["group_id"]].to_dict("index"), name=scope, seed=SEED)
                require(stat["bootstrap_replicates"] == 10000, "replicates")
                if a == "ROUTE":
                    stat["supports_alignment"] = stat["ci95_low"] > 0
                contrasts[f"{a} - {b}"] = stat
            summary["metrics"][m] = dict(contrasts=contrasts,
                means={a: float(grouped[f"{a}_{m}"]) for a in (*REF, *SHIFTS)})
        result["scopes"][scope] = summary
    save(dest / "local_alignment.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true")
    dry = parser.parse_args().synthetic
    src, dest = (BASE / "synthetic_par", OUT / "synthetic") if dry else (BASE, OUT)
    info = read(dest / "verification.json")
    summarize(dest, info, evaluate(src, dest, info, dry), dry)
