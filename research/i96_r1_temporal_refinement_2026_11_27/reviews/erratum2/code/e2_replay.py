"""I96 P1 erratum 2: offline replay on the frozen P1 inference cache (0 encode, 0 training).

E2-A  identity check: INDEP_VIEW grid == (TINT grid + TILE grid) / 2 (independent OEWK per branch, same eligibility/k).
E2-B  fusion 2x2 at fixed equal weights (no tuning, no label-based choice):
        raw  x pre-readout  = INDEP_VIEW (V)
        raw  x post-stitch  = RAWFUSE_TINT = (TINT_P + TILE_P) / 2      ; also RAWFUSE_P = (BASE_P + TILE_P) / 2
        rz   x pre-readout  = ZGRID_TINT  = project((rz(TINT grid) + rz(TILE grid)) / 2), rz over the condition's whole grid
        rz   x post-stitch  = ZFUSE_TINT (P1 arm, unchanged)
      evaluated with the original P1 evaluator, LOBO N0/N1 thresholds, base bootstrap.
E2-C  matched in-series FAR (descriptive, label-defined operating point): per series and arm, tau = 99th percentile of the
      score on non-event points (outside +-tol=8 of every event, same set as the evaluator's far_point); then recall/coverage.
E2-D  OWN compression: kappa = ptp(detrend(x_cond)) / ptp(detrend(x_N0 of the same base)).
All original P1 files are read-only inputs; outputs go to ./out.
"""
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

R = Path.home() / "i96_r1"
P1 = R / "p1"
sys.path.insert(0, str(P1 / "code"))
sys.path.insert(0, str(R / "code_v5"))

import numpy as np
import pandas as pd

NEW_ARMS = ("RAWFUSE_P", "RAWFUSE_TINT", "ZGRID_TINT")
V, J = "INDEP_VIEW", "SHARED_TOKEN"
E2_PAIRS = (
    (V, "ZFUSE_P"), (V, "ZFUSE_TINT"), (V, "RAWFUSE_TINT"), ("RAWFUSE_TINT", "ZFUSE_TINT"),
    (V, "ZGRID_TINT"), ("ZGRID_TINT", "ZFUSE_TINT"), ("RAWFUSE_P", "ZFUSE_P"), (J, "RAWFUSE_TINT"),
    (V, "TILE_P"), (V, "TINT_P"),
)
TOL = 8


def matched_job(args):
    store, name = args
    import i94_eval as ev
    z = np.load(store / "scores" / f"{name}.npz")
    meta = json.loads((store / "meta" / f"{name}.json").read_text())
    rows = []
    for key in z.files:
        arm, cond = key.split("|", 1)
        kind = cond.split("|")[0]
        if kind not in ("W", "S", "WS"):
            continue
        s = z[key]
        lab = meta[cond]["labels"]
        nonev = ~ev._point_mask(len(s), ev._spans(lab), TOL)
        tau = float(np.quantile(s[nonev], 0.99))
        r = ev.evaluate(s, lab, thresholds={0.01: tau}, far=(0.01,), compute_vus=False)
        m = meta[cond]["meta"]
        rows.append({"base": name, "cond": cond, "kind_c": kind, "arm": arm, "weak": m.get("weak"),
                     "strong": m.get("strong"), "pos": m.get("pos"), "tau_matched": tau,
                     **{k: r.get(f"{k}@0.01") for k in ("recall_weak", "cover_weak", "recall_strong", "cover_strong",
                                                         "joint_recall", "far_point")}})
    return rows


def replay(out):
    import torch
    from scipy.signal import detrend
    from p1_cache import core, file_sha, load_json, tasks
    from p1_score import project

    run, sf = P1 / "run", P1 / "scoring_final"
    store = out / "store"
    (store / "scores").mkdir(parents=True, exist_ok=True)
    (store / "meta").mkdir(parents=True, exist_ok=True)
    entries = load_json(run / "cache_manifest.json")["entries"]
    eligible = core.disjoint_sets(core.STARTS60)
    assert eligible == [[j for j in range(21) if abs(i - j) > 3] for i in range(21)]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    new, ident, kap, n0_ptp = {}, [], [], {}
    t0 = time.monotonic()
    for (base, cond, raw, meta), e in zip(tasks(R / "stageA"), entries, strict=True):
        i = e["index"]
        assert (e["base"], e["cond"]) == (base.name, cond)
        tf = run / e["cache_path"]
        assert file_sha(tf) == e["cache_sha256"], tf
        with np.load(tf) as z:
            p = torch.from_numpy(z["global"]).to(dev)
            t = torch.from_numpy(z["tile"]).to(dev)
        g = core.interp_cols(p, core.coarse_centres(), core.tile_centres())
        n = g.shape[0]
        tint = core.oewk(g.reshape(n, -1, g.shape[-1]), eligible).view(n, 15, 60)
        tile = core.oewk(t.reshape(n, -1, t.shape[-1]), eligible).view(n, 15, 60)
        with np.load(sf / "grids" / f"{i:03d}.npz") as gz:
            v_grid = torch.from_numpy(gz["INDEP_VIEW"]).to(dev)
        with np.load(run / "replay" / f"{i:03d}.npz") as rp:
            rep = {k: rp[k] for k in rp.files}
        with np.load(sf / "scores" / f"{base.name}.npz") as sz:
            v_stitched = sz[f"INDEP_VIEW|{cond}"]
        tint_p, tile_p = project(tint), project(tile)
        v_from_branches = project(0.5 * (tint + tile))
        tn = core.robust_z(tint.cpu().numpy().ravel()).reshape(tint.shape)
        ln = core.robust_z(tile.cpu().numpy().ravel()).reshape(tile.shape)
        zgrid = project(torch.from_numpy(0.5 * (tn + ln)))
        ident.append(dict(index=i, base=base.name, cond=cond,
                          v_grid_vs_branch_mean_max_abs=float((v_grid - 0.5 * (tint + tile)).abs().max()),
                          v_stitched_vs_branch_mean_max_abs=float(np.abs(v_stitched - v_from_branches).max()),
                          tint_p_replay_max_abs=float(np.abs(tint_p - rep["TINT_P"]).max()),
                          tile_p_replay_max_abs=float(np.abs(tile_p - rep["TILE_P"]).max()),
                          v_minus_rawfuse_post_max_abs=float(np.abs(v_stitched - 0.5 * (rep["TINT_P"] + rep["TILE_P"])).max())))
        d = detrend(np.asarray(raw, float))
        ptp = float(d.max() - d.min())
        if cond == "N0":
            n0_ptp[base.name] = ptp
        kap.append(dict(base=base.name, cond=cond, kind_c=cond.split("|")[0], ptp_detrended=ptp,
                        kappa=ptp / n0_ptp[base.name]))
        b = new.setdefault(base.name, {})
        b[f"RAWFUSE_P|{cond}"] = 0.5 * (rep["BASE_P"] + rep["TILE_P"])
        b[f"RAWFUSE_TINT|{cond}"] = 0.5 * (rep["TINT_P"] + rep["TILE_P"])
        b[f"ZGRID_TINT|{cond}"] = zgrid
        print(i, base.name, cond, f"{ident[-1]['v_grid_vs_branch_mean_max_abs']:.3g}", flush=True)
    for name, arrays in new.items():
        with np.load(sf / "scores" / f"{name}.npz") as sz:
            merged = {k: sz[k] for k in sz.files}
        assert not set(merged) & set(arrays)
        merged.update(arrays)
        np.savez_compressed(store / "scores" / f"{name}.npz", **merged)
        (store / "meta" / f"{name}.json").write_bytes((sf / "meta" / f"{name}.json").read_bytes())
    pd.DataFrame(ident).to_csv(out / "identity_checks.csv", index=False)
    pd.DataFrame(kap).to_csv(out / "own_kappa.csv", index=False)
    print("replay seconds", time.monotonic() - t0, flush=True)
    return store


def evaluate(store, out):
    import p1_eval
    import eval_scores
    import i94_fixture as fx
    p1_eval.ARMS = p1_eval.ARMS + NEW_ARMS
    p1_eval.PAIRS = E2_PAIRS
    normals = p1_eval.validate_store(store, fx)
    thresholds, calibration = p1_eval.calibrate(normals, eval_scores.ev)
    jobs = [(store, name, thresholds[name], set(p1_eval.ARMS)) for name in normals]
    with mp.get_context("spawn").Pool(6) as pool:
        batches = pool.map(eval_scores._job, jobs)
        matched = pool.map(matched_job, [(store, name) for name in normals])
    rows = pd.DataFrame(r for batch in batches for r in batch).sort_values(["base", "cond", "arm"])
    assert len(rows) == 6 * 24 * len(p1_eval.ARMS) and not rows.duplicated(["base", "cond", "arm"]).any()
    arms, paired, by_base = p1_eval.summaries(rows, eval_scores.ev, list(normals))
    for fname, frame in (("e2_eval_conditions.csv.gz", rows), ("e2_eval_calibration.csv", calibration),
                         ("e2_eval_arm_summary.csv", arms), ("e2_eval_paired.csv", paired),
                         ("e2_eval_paired_bases.csv.gz", by_base),
                         ("e2_matched_far_conditions.csv.gz", pd.DataFrame(r for b in matched for r in b))):
        comp = {"method": "gzip", "mtime": 0} if fname.endswith(".gz") else None
        frame.to_csv(out / fname, index=False, compression=comp)
        print(fname, len(frame), flush=True)


if __name__ == "__main__":
    out = Path("out")
    out.mkdir(exist_ok=True)
    store = replay(out)
    evaluate(store, out)
