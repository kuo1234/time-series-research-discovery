"""A8.1: fresh CPU process for the official S4 metrics and group bootstrap."""
import argparse
from decomposition import ARMS, DEST, BASE, run, read, save, route, require, np
import pandas as pd

SEED = 202712151145
METRICS = ("VUS-PR", "AUC-PR")
PAIRS = (("T12", "T1"), ("T13", "T1"), ("FULL", "T1"),
         ("FULL", "T12"), ("FULL", "T13"), ("T13", "T12"))


def evaluate(dest, rows, dry, arms=ARMS):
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
    for a in arms:
        with np.load(dest / f"{a}.npz") as z:
            scores[a] = dict(z)
    print("official metrics", len(rows), arms)
    metrics = run.s7_parallel_metrics.official_metrics_by_id(records=rows,
        scores_by_method=scores, labels_by_id=labels, raw_x_by_id=raw,
        s4_metrics=harness, max_workers=8)
    save(dest / "metrics.json", metrics)
    return metrics


def summarize(dest, info, metrics, dry):
    src = BASE / "synthetic_par" if dry else BASE
    old = read(src / "s7_p4_oof_evaluation.json")
    frame = pd.DataFrame(info["records"]).set_index("id", verify_integrity=True)
    if dry:
        frame["family"] = "synthetic"
    for seed in info["seeds"]:
        frame[f"logit_max_abs_error_{seed}"] = [info["by_id"][s][str(seed)] for s in frame.index]
    for a in ARMS:
        for m in METRICS:
            frame[f"{a}_{m}"] = [metrics[a][s][m] for s in frame.index]
    check = {}
    for a, ref in (("T1", old["mean_gate_control"]["per_id_metrics"]),
                   ("FULL", old["per_id_metrics"][route.ARM])):
        check[a] = max(abs(metrics[a][s][m]-ref[s][m]) for s in frame.index for m in METRICS)
        require(check[a] < 1e-9, f"{a} metric mismatch")
    bad = frame.family.isin(["OPPORTUNITY", "SMD", "Exathlon"])
    frame["keep_three_family_group_filter"] = ~frame.group_id.isin(frame.loc[bad, "group_id"])
    slices = {"all": frame, "no_OPPORTUNITY": frame[frame.family != "OPPORTUNITY"],
              "exclude_related_groups": frame[frame.keep_three_family_group_filter]}
    if not dry:
        require([(len(f), f.group_id.nunique()) for f in slices.values()] ==
                [(586, 286), (559, 260), (488, 215)], "unexpected sensitivity cohort")
    frame.to_csv(dest / "decomposition_series.csv")
    result = dict(post_hoc=True, bootstrap_seed=SEED, replicates=10000, metric_errors=check,
                  verification={k: v for k, v in info.items() if k not in ("records", "by_id")},
                  scopes={})
    for name, subset in slices.items():
        for stratum in ("overall", *route.p3_eval.STRATA):
            df = subset if stratum == "overall" else subset[subset.stratum == stratum]
            scope = f"{name}/{stratum}"
            records = df[["group_id"]].to_dict("index")
            means = df.groupby("group_id").mean(numeric_only=True).mean()
            out = dict(n_series=len(df), n_groups=df.group_id.nunique(), metrics={})
            for m in METRICS:
                contrasts = {}
                for a, b in PAIRS:
                    d = df[f"{a}_{m}"]-df[f"{b}_{m}"]
                    stat, _ = route.p3_eval._group_bootstrap_summary(
                        d.to_dict(), records, name=scope, seed=SEED)
                    require(stat["bootstrap_replicates"] == 10000, "wrong bootstrap")
                    contrasts[f"{a}-{b}"] = stat
                out["metrics"][m] = dict(means={a: float(means[f"{a}_{m}"]) for a in ARMS},
                                         contrasts=contrasts)
            result["scopes"][scope] = out
    save(dest / "decomposition.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true")
    dry = parser.parse_args().synthetic
    dest = DEST / "synthetic" if dry else DEST
    info = read(dest / "verification.json")
    require(info["logit_error"] < 1e-9, "reconstruction not verified")
    summarize(dest, info, evaluate(dest, info["records"], dry), dry)
