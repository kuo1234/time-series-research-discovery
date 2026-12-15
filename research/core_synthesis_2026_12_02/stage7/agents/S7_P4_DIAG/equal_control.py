"""P4-A9.2–3: native 1/7 weights and a separate float64 precision audit."""
import argparse
import hashlib
from decomposition import (ARMS, DEST, BASE, terms, points, verified_cache, pipe, p2,
                           route, read, save, require, run, np, torch)
from evaluate_decomposition import evaluate, METRICS
import pandas as pd

SEED = 202712151230
OE_SHA = "0b4bdf70e3c6293aa3a9a3b68e4df299dba4aff2519cddf4f374227fcc48ce32"
EXTRA = ("EQ", *(a+"_64" for a in ARMS))


def stitch64(windows, item):
    # Match P2's 240/60 overlap mean and linear tail, omitting both f32 casts.
    require(windows.shape == (len(item.starts), 240) and
            np.array_equal(item.starts, np.arange(0, item.length-239, 60)), "geometry")
    end = int(item.starts[-1])+240
    total = np.zeros(end, dtype=np.float64)
    count = np.zeros(end, dtype=np.int32)
    for i, row in zip(item.starts, windows):
        total[i:i+240] += row
        count[i:i+240] += 1
    y = total/count
    return np.r_[y, y[-1]+(y[-1]-y[-2])*np.arange(1, item.length-end+1)]


@torch.no_grad()
def replay(src, base, dest, dry):
    if dry:
        import p4_synthetic
        rows, tokens, _, _, streams, _ = p4_synthetic.fixture()
        items = {s: route.series(t, streams[s]) for s, t in tokens.items()}
    else:
        rows, items, *_ = run.load_formal(read(run.P2_STATUS))
    previous = read(base / "verification.json")
    require(rows == previous["records"] and previous["logit_error"] < 1e-9, "A8 input mismatch")
    pred = {seed: {} for seed in pipe.SEEDS}
    audit = {a: {} for a in ARMS}
    by_id = {s: {} for s in items}
    logit_error = 0.
    with verified_cache(src, rows, items, dry) as (cache, device, guard, errors):
        for (fold, sid, seed), (w, x) in cache.items():
            guard()
            item = items[sid]
            w, x = w.to(device), x.to(device)
            wm, a, b, c, err = terms(w, x)
            logit_error = max(logit_error, err)
            pred[seed][sid] = points((torch.full_like(w, 1/7)*x).sum(-1), item)
            native = ((wm.float()*x).sum(-1), (a+b).float(), (a+c).float(), (w*x).sum(-1))
            for arm, z, original in zip(ARMS, (a, a+b, a+c, a+b+c), native):
                windows = z.sigmoid().repeat_interleave(16, 1).cpu().numpy()
                y = stitch64(windows, item)
                if dry:
                    assert np.array_equal(stitch64(windows.astype("f"), item).astype("f"),
                                          p2.stitch_window_probabilities(windows, item.starts, item.length))
                diff = np.abs(y-points(original, item))
                row = by_id[sid]
                for field, value in (("logit", (z-original.double()).abs().max().item()),
                                     ("seed_point", float(diff.max()))):
                    key = f"{arm}_{field}_max"
                    row[key] = max(row.get(key, 0.), value)
                if sid in audit[arm]:
                    audit[arm][sid] += y
                else:
                    audit[arm][sid] = y
    pipe._save_score(dest / "EQ.npz", p2.mean_seed_probabilities(pred))
    for arm in ARMS:
        with np.load(base / f"{arm}.npz") as ref:
            for sid, y in audit[arm].items():
                y /= len(pipe.SEEDS)
                diff = np.abs(y-ref[sid])
                by_id[sid][f"{arm}_point_max"] = float(diff.max())
                by_id[sid][f"{arm}_point_mae"] = float(diff.mean())
        np.savez(dest / f"{arm}_64.npz", **audit[arm])
    save(dest / "verification.json", dict(point_errors=errors, logit_error=logit_error,
                                          by_id=by_id))


def score(base, dest, dry):
    info = read(dest / "verification.json")
    rows = read(base / "verification.json")["records"]
    metrics = evaluate(dest, rows, dry, EXTRA)
    df = pd.read_csv(base / "decomposition_series.csv", float_precision="round_trip").set_index(
        "id", verify_integrity=True)
    df = df.join(pd.DataFrame.from_dict(info["by_id"], orient="index"))
    if dry:
        oe = df.rename(columns={f"T1_{m}": f"OE__{m}" for m in METRICS})
    else:
        path = run.CORE / "S7_P4_MSAD_20261214/gpu/per_series.csv"
        require(hashlib.sha256(path.read_bytes()).hexdigest() == OE_SHA, "OE identity")
        oe = pd.read_csv(path, float_precision="round_trip").set_index("id", verify_integrity=True)
        require(set(df.index) == set(oe.index) and all(
            df[k].equals(oe.loc[df.index, k]) for k in ("group_id", "stratum", "family", "fold")),
            "OE cohort mismatch")
    for m in METRICS:
        df[f"OE_{m}"] = oe[f"OE__{m}"]
        for a in EXTRA:
            df[f"{a}_{m}"] = [metrics[a][s][m] for s in df.index]
    require(np.isfinite(df.select_dtypes("number")).all().all(), "nonfinite results")
    df.to_csv(dest / "decomposition_series.csv")
    result = dict(seed=SEED, oe_sha256=OE_SHA if not dry else None,
                  point_errors=info["point_errors"], logit_error=info["logit_error"],
                  precision={}, scopes={})
    for a in ARMS:
        p = {k: float(df[f"{a}_{k}"].max()) for k in ("logit_max", "seed_point_max", "point_max")}
        p["point_mae"] = float(np.average(df[f"{a}_point_mae"], weights=df["T"]))
        for m in METRICS:
            d = df[f"{a}_64_{m}"]-df[f"{a}_{m}"]
            p[m] = dict(max_abs=float(d.abs().max()), group_delta=float(d.groupby(df.group_id).mean().mean()))
        result["precision"][a] = p
    scopes = {"overall": df, **{s: df[df.stratum == s] for s in route.p3_eval.STRATA},
              "no_OPPORTUNITY": df[df.family != "OPPORTUNITY"]}
    for scope, f in scopes.items():
        summary = dict(n_series=len(f), n_groups=f.group_id.nunique(), metrics={})
        means = f.groupby("group_id").mean(numeric_only=True).mean()
        for m in METRICS:
            contrasts = {}
            for a, b in (("FULL", "EQ"), ("EQ", "OE"), ("EQ", "T1")):
                d = f[f"{a}_{m}"]-f[f"{b}_{m}"]
                stat, _ = route.p3_eval._group_bootstrap_summary(
                    d.to_dict(), f[["group_id"]].to_dict("index"), name=scope, seed=SEED)
                require(stat["bootstrap_replicates"] == 10000, "bootstrap")
                contrasts[f"{a}-{b}"] = stat
            summary["metrics"][m] = dict(contrasts=contrasts, means={
                a: float(means[f"{a}_{m}"]) for a in ("FULL", "EQ", "OE", "T1")})
        result["scopes"][scope] = summary
    save(dest / "equal_control.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    src, base = (BASE / "synthetic_par", DEST / "synthetic") if args.synthetic else (BASE, DEST)
    dest = base / "equal"
    dest.mkdir(exist_ok=True)
    require((base / "decomposition.json").is_file(), "A8 incomplete")
    if args.score:
        score(base, dest, args.synthetic)
    else:
        replay(src, base, dest, args.synthetic)
