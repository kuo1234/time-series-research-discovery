"""clip_context_v1 TSB-AD-U scoring after unseal (agent C). CPU only, never -O.

Order (all commands read $WORK/env.sh variables; nothing here runs inference):
  evaluate.py seal --stage U         verify private/pred/U/SEAL.json (+ 1,400 / 2,800 / 8,400 counts below)
  evaluate.py ksel --stage U         freeze matched-K order from predictions only
  evaluate_u.py bundles              first read of U labels: y, w, H, segments+peaks -> private/eval/U/bundles/U350
  (scoring: start_scoring_ctx.sh -> tsb_worker_ctx.py parts -> merge_u_ctx.py -> scores/DONE)
  evaluate_u.py events [--procs N]   per-file risk / events / matched K / swap from sealed alarms and y
  aggregate.py u                     public/u tables, paired bootstrap, V/F1/R/L
  aggregate.py decide                public/decision.json
Scopes: U350 (all), U279 (= U350 minus the 71 frozen keys of the previous round, by key), U281 (descriptive,
U279 plus u0044, u0047). All subsets slice the same per-file results.
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import evaluate as ev
from evaluate import ALPHAS, BINS, DIRS, METHODS, check

import numpy as np
import pandas as pd

KEYS = [f"u{i:04d}" for i in range(1, 351)]
SETTINGS = [(m, d) for m in METHODS for d in DIRS]
CONSTANT_ONLY = ("u0044", "u0047")
FROZEN_BY_DATASET = {"YAHOO": 30, "NAB": 18, "SMAP": 16, "MSL": 7}
REQUIRED = dict(methods_by_file=1400, curves=2800, thresholds=8400)


def paths():
    W = ev.work()
    up = Path(os.environ["U_PREV"]).resolve()
    E = W / "private" / "eval" / "U"
    return dict(W=W, pred=W / "private" / "pred" / "U", E=E, B=E / "bundles" / "U350", S=E / "scores" / "U350",
                prev=up, prev_priv=up / "private", prev_pub=up / "public" / "tsb_u_detector_v1",
                pub=W / "public" / "u")


def check_frozen(fr, pub, overlap=None):
    """Cross-check the previous round's frozen overlap set. The 71 KEYS come only from the previous public roster
    (overlap == 1). freeze.json stores counts: frozen_list (int 71; a key list is also accepted and must equal the
    roster keys), frozen_by_dataset, constant_run_only, verified_whole_or_subsegment (69), classes. No truth."""
    check(list(pub["key"]) == KEYS, "previous roster keys/order")
    check(pub["order"].astype(int).tolist() == list(range(1, 351)), "previous roster order column")
    if "status" in pub:
        check((pub["status"] == "OK").all(), "previous roster status")
    ov = pub["overlap"].astype(int)
    vf = pub["overlap_verified"].astype(int)
    check(set(ov) <= {0, 1} and set(vf) <= {0, 1} and bool((vf <= ov).all()), "overlap flags")
    frozen = sorted(pub.loc[ov == 1, "key"])
    fl = fr["frozen_list"]
    if isinstance(fl, bool) or not isinstance(fl, (int, list)):
        raise ValueError(f"freeze.json frozen_list has unexpected type {type(fl).__name__}")
    if isinstance(fl, int):
        check(fl == 71 == len(frozen), f"frozen count: freeze {fl}, roster {len(frozen)}")
    else:
        check(sorted(fl) == frozen and len(frozen) == 71, "freeze frozen_list keys differ from roster overlap keys")
    by = pub[ov == 1].groupby("dataset").size().to_dict()
    check(dict(fr["frozen_by_dataset"]) == FROZEN_BY_DATASET == by,
          f"frozen by dataset: freeze {fr['frozen_by_dataset']}, roster {by}")
    check(sorted(fr["constant_run_only"]) == list(CONSTANT_ONLY), "constant_run_only")
    cr = pub[pub["key"].isin(CONSTANT_ONLY)]
    check((cr["overlap"].astype(int) == 1).all() and (cr["overlap_verified"].astype(int) == 0).all(),
          "u0044/u0047 must be frozen but unverified")
    check(int(vf.sum()) == 69 and set(pub.loc[(ov == 1) & (vf == 0), "key"]) == set(CONSTANT_ONLY),
          "69 verified overlaps")
    if "verified_whole_or_subsegment" in fr:
        check(int(fr["verified_whole_or_subsegment"]) == 69, "freeze verified count")
    if isinstance(fr.get("classes"), dict):
        check(sum(int(v) for v in fr["classes"].values()) == 71, "freeze overlap classes total")
    if overlap is not None:
        check(sorted(overlap["key"]) == frozen and not overlap["key"].duplicated().any(), "overlap.csv keys vs roster")
        if "dataset" in overlap:
            m = dict(zip(pub["key"], pub["dataset"]))
            check(all(m[k] == d for k, d in zip(overlap["key"], overlap["dataset"])), "overlap.csv datasets")
    return frozen


def frozen_roster():
    """Previous round's per-key roster: dataset, overlap flags, the frozen 71 keys (by key, from roster.csv)."""
    p = paths()
    fr = json.loads((p["prev_priv"] / "freeze.json").read_bytes())["overlap"]
    pub = pd.read_csv(p["prev_pub"] / "roster.csv", dtype={"key": str, "dataset": str}, keep_default_na=False)
    overlap = pd.read_csv(p["prev_pub"] / "overlap.csv", dtype={"key": str}, keep_default_na=False)
    frozen = check_frozen(fr, pub, overlap)
    r = pub[["order", "key", "dataset", "T", "dropped", "w"]].copy()
    r["frozen71"] = r["key"].isin(frozen).astype(int)
    r["U350"] = 1
    r["U279"] = 1 - r["frozen71"]
    r["U281"] = ((r["frozen71"] == 0) | r["key"].isin(CONSTANT_ONLY)).astype(int)
    check((r["U281"] == 1 - pub["overlap_verified"].astype(int)).all(), "U281 = not verified overlap")
    check(int(r["U279"].sum()) == 279 and int(r["U281"].sum()) == 281, "subset sizes")
    check(r["dataset"].nunique() == 23 and r.loc[r["U279"] == 1, "dataset"].nunique() == 21, "group counts")
    return r


def seal_counts():
    """1,400 method-file keys, 2,800 curves and 8,400 thresholds, all finite and replayable (no truth)."""
    p = paths()
    rec = json.loads((p["E"] / "seal_check.json").read_bytes())
    check(rec["seal_sha256"] == ev.sha_file(p["pred"] / "SEAL.json"), "seal changed since check")
    tot = np.zeros(3, dtype=int)
    issues = []
    for k in KEYS:
        pred, iss = ev.load_pred(p["pred"] / f"{k}.npz")
        tot += ev.count_pred_keys(pred)
        issues += [f"{k} {i}" for i in iss]
    got = dict(zip(REQUIRED, tot.tolist()))
    check(got == REQUIRED, f"U seal counts {got}")
    return got, issues


# ----------------------------------------------------------------------------- bundles (first U truth read)
def bundles():
    p = paths()
    got, issues = seal_counts()
    check(not issues, f"replay issues before unseal: {issues[:5]}")
    kraw = (p["E"] / "ksel.json").read_bytes()
    check(ev.sha_bytes(kraw) == (p["E"] / "ksel.sha256").read_text().strip(), "ksel frozen before truth")
    from tsb_score_ctx import window_for
    roster = frozen_roster()
    inputs = pd.read_csv(p["prev_priv"] / "inputs.csv", dtype={"key": str}).set_index("key")
    p["B"].mkdir(parents=True, exist_ok=True)
    first = ev.utc()
    rows = []
    for k, ro in zip(KEYS, roster.itertuples(index=False)):
        x = np.load(p["prev_priv"] / "inputs" / f"{k}.npy", allow_pickle=False)
        check(ev.array_sha(x) == inputs.loc[k, "input_sha256"], "input sha " + k)
        w = window_for(x)
        check(int(ro.w) == w and int(ro.T) == len(x), "w/T vs previous roster " + k)
        y = np.load(p["prev_priv"] / "truth" / f"{k}.npy", allow_pickle=False)
        check(y.shape == x.shape and set(np.unique(y).tolist()) <= {0, 1}, "y " + k)
        y8 = y.astype(np.int8)
        pred, _ = ev.load_pred(p["pred"] / f"{k}.npz", T=len(x), replay=False)
        arr = dict(y=y8, w=np.int64(w))
        for m, d in SETTINGS:
            arr[f"H__{m}__{d}"] = pred[m]["H"][d]
            for a in ALPHAS:
                seg, pk = pred[m]["seg"][d, a], pred[m]["peak"][d, a]
                arr[f"S__{m}__{d}__{a}"] = np.column_stack([seg, pk]).astype(np.int64).reshape(-1, 3)
        path = p["B"] / f"{k}.npz"
        tmp = p["B"] / f".{k}.npz.tmp{os.getpid()}"
        with open(tmp, "xb") as f:
            np.savez(f, **arr)
        os.replace(tmp, path)
        npos = int(y8.sum())
        rows.append(dict(key=k, T=len(x), w=w, n_positive=npos, two_class=int(0 < npos < len(x)),
                         bundle_sha256=ev.sha_file(path), pred_sha256=ev.sha_file(p["pred"] / f"{k}.npz")))
    man = pd.DataFrame(rows)
    ev.write_csv(man, p["B"] / "manifest.csv")
    ev.write_csv(pd.DataFrame([dict(method=m, direction=d, has_curve=1) for m, d in SETTINGS]), p["B"] / "settings.csv")
    ev.dump_json(dict(first_truth_read_utc=first, counts=got, keys=len(rows), ready_utc=ev.utc(),
                      tsb_score_ctx_sha256=ev.sha_file(HERE / "tsb_score_ctx.py"),
                      tsb_protocol_ctx_sha256=ev.sha_file(HERE / "tsb_protocol_ctx.json")), p["B"] / "prepare_checks.json")
    ev.atomic_write(p["B"] / "READY", f"{len(rows)} {ev.sha_file(p['B'] / 'manifest.csv')}\n".encode())
    print("READY", len(rows))


# ----------------------------------------------------------------------------- per-file events
def _events_one(k):
    p = paths()
    ksel = json.loads((p["E"] / "ksel.json").read_bytes())[k]
    with np.load(p["B"] / f"{k}.npz", allow_pickle=False) as z:
        y = z["y"].astype(np.int64)
        w = int(z["w"])
    pred, _ = ev.load_pred(p["pred"] / f"{k}.npz", T=len(y), replay=False)
    with np.load(p["B"] / f"{k}.npz", allow_pickle=False) as z:
        for m, d in SETTINGS:
            check(np.array_equal(z[f"H__{m}__{d}"], pred[m]["H"][d]), "bundle H " + k)
            for a in ALPHAS:
                s = z[f"S__{m}__{d}__{a}"]
                check(np.array_equal(s[:, :2], pred[m]["seg"][d, a]) and np.array_equal(s[:, 2], pred[m]["peak"][d, a]),
                      "bundle S " + k)
    return ev.series_eval(k, y, pred, ksel, None, dict(T=len(y), w=w))


def events(procs):
    import multiprocessing as mp
    p = paths()
    check((p["S"] / "DONE").is_file(), "official scores not merged")
    risk, evs, mk, sw = [], [], [], []
    with mp.get_context("fork").Pool(procs) as pool:
        for r, e, k_, s_ in pool.imap(_events_one, KEYS):
            risk += r
            evs += e
            mk += k_
            sw += s_
    for name, rows in (("risk_file", risk), ("events_file", evs), ("matched_k_file", mk), ("swap_file", sw)):
        ev.write_csv(pd.DataFrame(rows), p["E"] / f"{name}.csv.gz")
    ev.dump_json(dict(done_utc=ev.utc(), keys=len(KEYS), risk_rows=len(risk), event_rows=len(evs)), p["E"] / "events_done.json")
    print("EVENTS", len(risk), len(evs))


def official_long():
    """Merged per-key official rows (33 per setting) -> long frame with string alpha."""
    p = paths()
    done = (p["S"] / "DONE").read_text()
    frames = [pd.read_csv(p["S"] / f"{k}.csv.gz", dtype={"key": str, "alpha": str}, keep_default_na=False) for k in KEYS]
    off = pd.concat(frames, ignore_index=True)
    check(len(off) == 350 * 8 * 33, f"official rows {len(off)}")
    off["value"] = pd.to_numeric(off["value"], errors="coerce")      # "" (non-OK status) -> NaN
    return off, done


# ----------------------------------------------------------------------------- aggregation
def u_roster():
    p = paths()
    r = frozen_roster()
    man = pd.read_csv(p["B"] / "manifest.csv", dtype={"key": str})
    r = r.merge(man[["key", "n_positive", "two_class"]], on="key", validate="one_to_one")
    r["unit"] = r["dataset"]
    return r


def design_u(roster_scope):
    import aggregate as ag
    names = sorted(roster_scope["dataset"].unique(), key=lambda s: s.encode("utf-8"))
    W, _ = ag.weights_u(len(names))
    return ag.Design(names, names, W)


def aggregate_u(dry_root=None):
    """Write public/u tables. dry_root: use a fake work tree (tests) instead of $WORK."""
    import aggregate as ag
    p = paths()
    off, done = official_long()
    roster = u_roster()
    E = p["E"]
    risk = pd.read_csv(E / "risk_file.csv.gz", dtype={"key": str, "alpha": str}, keep_default_na=False)
    mk = pd.read_csv(E / "matched_k_file.csv.gz", dtype={"key": str, "alpha": str}, keep_default_na=False)
    sw = pd.read_csv(E / "swap_file.csv.gz", dtype={"key": str, "alpha": str}, keep_default_na=False)
    evs = pd.read_csv(E / "events_file.csv.gz", dtype={"key": str, "alpha": str}, keep_default_na=False)
    file_metrics = [("rank", "", m) for m in ag.RANK] + [("oracle", "", m) for m in ag.ORACLE] + \
        [("fixed", "0.1", m) for m in ag.FIXED]
    out = dict(paired=[], drops=[], metrics=[], risk=[], J={}, scope_meta={})
    for scope in ("U350", "U279", "U281"):
        rs_ = roster[roster[scope] == 1].reset_index(drop=True)
        design = design_u(rs_)
        if scope == "U281":                     # descriptive only: no resampling
            design.W = np.zeros((0, len(design.units)))
        o = off[off["key"].isin(rs_["key"])]
        rk = risk[risk["key"].isin(rs_["key"])]
        sums, per_unit = ag.risk_sums(rk, rs_, scope, "dataset", "unit")
        mk2 = mk[mk["key"].isin(rs_["key"])].merge(rs_[["key", "unit"]], on="key")
        mk_unit = mk2.groupby(["unit", "method", "direction", "side"])[ag.MK_METRICS + ["K", "K_zero"]].sum()
        prs, drops = ag.paired_scope("U", scope, design, rs_, o, per_unit, mk_unit, "unit", file_metrics)
        out["paired"] += prs
        out["drops"] += drops
        out["metrics"] += ag.metric_rows(o, rs_, scope, "dataset")
        out["metrics"] += ag.author_rows(sums[sums["group"] != "ALL"], scope, design.groups)
        # per-file rows are published once (U350); subsets are flags on the roster
        out["risk"].append(ag.level_concat(sums, rk if scope == "U350" else rk.iloc[0:0], rs_, "U"))
        tot = sums[(sums["group"] == "ALL") & (sums["method"] == "ctx_flank") & (sums["direction"] == "Bi")
                   & (sums["alpha"] == "0.1")].iloc[0]
        if scope != "U281":
            out["J"][scope] = ag.u_judgement(prs, tot, scope)
        out["scope_meta"][scope] = dict(files=len(rs_), groups=len(design.groups), two_class=int(rs_["two_class"].sum()),
                                        bootstrap_draws=int(design.W.shape[0]))
    pub = p["pub"]
    (pub / "official").mkdir(parents=True, exist_ok=True)
    ev.write_csv(pd.DataFrame(out["paired"]), pub / "paired.csv")
    ev.write_csv(pd.DataFrame(out["drops"]), pub / "drop_one.csv")
    ev.write_csv(pd.DataFrame(out["metrics"]), pub / "metrics.csv")
    ev.write_csv(pd.concat(out["risk"], ignore_index=True), pub / "risk.csv")
    ev.write_csv(evs.assign(stage="U"), pub / "events.csv.gz")
    ev.write_csv(mk.assign(stage="U"), pub / "matched_k.csv")
    ev.write_csv(sw.assign(stage="U"), pub / "swap_peaks.csv")
    ev.write_csv(off.drop(columns=[c for c in ("host",) if c in off]).assign(stage="U"), pub / "series.csv.gz")
    ev.write_csv(roster.drop(columns=["unit"]).assign(stage="U"), pub / "roster.csv")
    official_tables(off, pub / "official")
    if (E / "references.csv").is_file():
        ev.write_csv(pd.read_csv(E / "references.csv", dtype={"key": str}, keep_default_na=False), pub / "references.csv")
    overlap = pd.read_csv(p["prev_pub"] / "overlap.csv", dtype={"key": str}, keep_default_na=False)
    check(sorted(overlap["key"]) == sorted(roster.loc[roster["frozen71"] == 1, "key"]), "overlap.csv keys")
    overlap["constant_run_only"] = overlap["key"].isin(CONSTANT_ONLY).astype(int)
    ev.write_csv(overlap, pub / "overlap.csv")
    n0_replay(pd.concat(out["risk"], ignore_index=True), pd.DataFrame(out["metrics"]), pub / "n0_replay.csv")
    ev.dump_json(dict(judgement=out["J"], scopes=out["scope_meta"], scores_done=done.split(), utc=ev.utc()),
                 E / "agg.json")
    print("AGG_U", {s: {k: (v.get("positive", v.get("ok"))) for k, v in j.items()} for s, j in out["J"].items()})


def official_tables(off, dest):
    times = timing()
    for m, d in SETTINGS:
        t = off[(off["method"] == m) & (off["direction"] == d) & (off["mode"].isin(["rank", "oracle"]))]
        wide = t.pivot(index="key", columns="metric", values="value").reindex(KEYS)
        cols = ["AUC-PR", "AUC-ROC", "VUS-PR", "VUS-ROC", "Standard-F1", "PA-F1", "Event-based-F1",
                "R-based-F1", "Affiliation-F"]
        tab = wide[cols].reset_index().rename(columns={"key": "file"})
        tab.insert(1, "Time", [times.get((k, m), np.nan) for k in KEYS])
        ev.write_csv(tab, dest / f"Uni_{m}_{d}.csv")


def timing():
    """Official Time (s) per key: the predictor's per-series 'seconds' (encode + readout + CPU, measured once per
    series in logs/predict_U.jsonl). The four methods share one encode and one run, so all four get the same
    joint time (shared cost counted once; never summed across methods or directions). Last ok record wins."""
    p = paths()
    f = p["W"] / "logs" / "predict_U.jsonl"
    out = {}
    if f.is_file():
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r.get("event") == "series" and r.get("status") == "ok" and "seconds" in r:
                for m in METHODS:
                    out[r["key"], m] = float(r["seconds"])
    return out


HIST_MAP = {"VUS-PR": ("metric", "rank", "", "VUS-PR"), "AUC-PR": ("metric", "rank", "", "AUC-PR"),
            "Standard-F1": ("metric", "fixed", "A", "Standard-F1"), "R-based-F1": ("metric", "fixed", "A", "R-based-F1"),
            "VUS-F": ("metric", "fixed", "A", "VUS-F"), "author_F1max": ("author", "max", "", "author_F1max"),
            "match_F1max": ("author", "max", "", "match_F1max"), "author_F1": ("author", "fixed", "A", "author_F1"),
            "match_F1": ("author", "fixed", "A", "match_F1")}
HIST_COUNTS = {"series": "series", "TP": "TP", "repeated": "repeated", "tp11": "tp11", "FP": "FP", "FN": "FN",
               "alerts": "alerts", "outside": "outside", "normal_points": "normal_points", "missed_all": "missed_all",
               "empty": "empty"}
for _b in ("one", "two60", "long", "short", "all"):
    HIST_COUNTS.update({f"{_b}_N": f"{_b}_N", f"{_b}_C": f"{_b}_C", f"{_b}_P": f"{_b}_E"})


def n0_replay(risk, metrics, dest):
    """This round's N0 (same batch) against the previous round's published N0 (methods.csv)."""
    hist = pd.read_csv(Path(os.environ["UFINAL"]) / "review" / "evidence" / "methods.csv", keep_default_na=False,
                       dtype={"alpha": str, "scope": str, "direction": str, "method": str, "dataset": str})
    check(set(hist["alpha"]) <= set(ALPHAS), "methods.csv alpha strings")
    hist = hist[(hist["method"] == "N0") & (hist["dataset"] == "ALL")]
    rows = []
    for h in hist.itertuples(index=False):
        hd = h._asdict()
        scope, d, al = hd["scope"], hd["direction"], hd["alpha"]
        rk = risk[(risk["scope"] == scope) & (risk["level"] == "ALL") & (risk["method"] == "N0")
                  & (risk["direction"] == d) & (risk["alpha"] == al)]
        for q, col in HIST_COUNTS.items():
            ref = hd.get(q, "")
            now = int(rk.iloc[0][col]) if len(rk) else None
            refv = int(float(ref)) if ref not in ("", None) else None
            rows.append(dict(check="history", scope=scope, direction=d, alpha=al, quantity=q, this_round=now,
                             reference=refv, diff=None if now is None or refv is None else now - refv,
                             match=int(now is not None and refv is not None and now == refv), reason=""))
        for q, (kind, mode, a, met) in HIST_MAP.items():
            ref = hd.get(q, "")
            aa = al if a == "A" else a
            sel = metrics[(metrics["scope"] == scope) & (metrics["group"] == "ALL") & (metrics["method"] == "N0")
                          & (metrics["direction"] == d) & (metrics["mode"] == mode) & (metrics["alpha"] == aa)
                          & (metrics["metric"] == met)]
            now = float(sel.iloc[0]["value"]) if len(sel) else None
            refv = float(ref) if ref not in ("", None) else None
            diff = None if now is None or refv is None else now - refv
            rows.append(dict(check="history", scope=scope, direction=d, alpha=al, quantity=q, this_round=now,
                             reference=refv, diff=diff, match=int(diff is not None and abs(diff) <= 1e-9), reason=""))
    rep = paths()["pred"] / "n0_replay.csv"
    if rep.is_file():
        t = pd.read_csv(rep, keep_default_na=False)
        for c in t.columns:
            if c.lower() in ("match", "equal", "identical", "ok"):
                ok = t[c].astype(str).str.strip().str.lower().isin(["1", "true"])
                rows.append(dict(check="same_batch_replay", scope="U350", direction="", alpha="", quantity=c,
                                 this_round=int(ok.sum()), reference=len(t), diff=None,
                                 match=int(bool(ok.all()) and len(t) == len(KEYS)),
                                 reason="predictor replay table (private/pred/U/n0_replay.csv)"))
            elif c.lower() == "max_abs":
                v = pd.to_numeric(t[c], errors="coerce")
                rows.append(dict(check="same_batch_replay", scope="U350", direction="", alpha="", quantity=c,
                                 this_round=float(v.max()), reference=0.0, diff=float(v.max()),
                                 match=int(bool((v == 0).all())), reason="max |a_N0 - stored A| over keys"))
    else:
        rows.append(dict(check="same_batch_replay", scope="U350", quantity="table", this_round=None, reference=None,
                         diff=None, match=0, reason="predictor replay table missing"))
    df = pd.DataFrame(rows)
    df.loc[(df["match"] == 0) & (df["reason"] == ""), "reason"] = "unexplained_until_reviewed"
    ev.write_csv(df, dest)


# ----------------------------------------------------------------------------- release gate
def release_gate(freeze):
    """u/release_gate.json: U may start only if the confirm M and D gates passed. Points to the synthetic
    decision (confirm agg.json digest) and the original lock (freeze.json digest). Run before U predict."""
    W = ev.work()
    agg = W / "private" / "eval" / "confirm" / "agg.json"
    check(agg.is_file(), "confirm synthetic evaluation missing")
    a = json.loads(agg.read_bytes())
    fz = Path(freeze)
    check(fz.is_file(), "freeze.json missing")
    ok = bool(a["M"]["passed"]) and a["D"]["status"] == "PASS"
    rec = dict(utc=ev.utc(), released=ok, M_passed=bool(a["M"]["passed"]), D_status=a["D"]["status"],
               confirm_agg_sha256=ev.sha_file(agg), freeze_sha256=ev.sha_file(fz),
               seal_confirm_sha256=ev.sha_file(W / "private" / "pred" / "confirm" / "SEAL.json"),
               rule="protocol.json u.run_if = valid_and_M_and_D")
    ev.dump_json(rec, W / "public" / "u" / "release_gate.json")
    print("RELEASE_GATE", "RELEASED" if ok else "BLOCKED")
    if not ok:
        sys.exit(2)


# ----------------------------------------------------------------------------- decision
def decide():
    import aggregate as ag
    W = ev.work()
    E = W / "private" / "eval"
    pub = W / "public"
    res = dict(id="clip-context-v1", utc=ev.utc(), missing=[], warnings=[])
    syn = {}
    for st in ("dev", "confirm"):
        f = E / st / "agg.json"
        syn[st] = json.loads(f.read_bytes()) if f.is_file() else None
    conf = syn["confirm"]
    res["synthetic_dev"] = None if syn["dev"] is None else dict(exploratory=True, M=syn["dev"]["M"], D=syn["dev"]["D"])
    if conf is None:
        res["missing"].append("confirm synthetic evaluation")
        res.update(M=None, D=None)
    else:
        res["M"] = dict(conf["M"], split="confirm")
        res["D"] = dict(conf["D"], split="confirm")
    m_pass = bool(conf and conf["M"]["passed"])
    d_status = conf["D"]["status"] if conf else None
    fu = E / "U" / "agg.json"
    u = json.loads(fu.read_bytes()) if fu.is_file() else None
    complete = conf is not None and d_status != "INCOMPLETE"
    insufficient = d_status == "INSUFFICIENT"
    if conf and m_pass and d_status == "PASS":
        if u is None:
            res["missing"].append("U scoring")
            complete = False
        else:
            J = u["judgement"]
            for s in ("U350", "U279"):
                for k in ("V", "F1"):
                    if not J[s][k]["complete"]:
                        complete = False
                        res["missing"].append(f"{s} {k} denominator")
                if J[s]["L"]["zero_denominator"]:
                    insufficient = True
            res["U"] = dict(J, stable_both=all(J[s][k]["positive"] for s in ("U350", "U279") for k in ("V", "F1")))
            prs = pd.read_csv(pub / "u" / "paired.csv", keep_default_na=False)
            for ref in ("ctx_center", "ctx_swap"):
                sel = prs[(prs["direction"] == "Bi") & (prs["method"] == "ctx_flank") & (prs["ref_method"] == ref)
                          & prs["metric"].isin(["VUS-PR", "author_F1max"]) & prs["scope"].isin(["U350", "U279"])]
                if (pd.to_numeric(sel["delta_pp"]) <= 0).any():
                    res["warnings"].append(f"C does not beat {ref} on U (VUS-PR or author F1-max): mechanism not "
                                           "supported on this distribution; gains over N0 are not attributed to context")
            pw = prs[(prs["direction"] == "Bi") & (prs["method"] == "ctx_flank") & (prs["ref_method"] == "N0")]
            for s in ("U350", "U279"):
                a = pw[(pw["scope"] == s) & (pw["metric"] == "author_F1max")]
                b = pw[(pw["scope"] == s) & (pw["metric"] == "match_F1max")]
                if len(a) and len(b) and float(a.iloc[0]["delta_pp"]) > 0 and float(b.iloc[0]["delta_pp"]) < 0:
                    res["warnings"].append(f"PAIRING_WARNING {s}: author F1-max up, one-to-one down")
    else:
        res["U"] = None
        res["U_status"] = "NOT_RUN"
        res["U_reason"] = "synthetic gate not passed or not evaluated"
    U = res.get("U")
    res["decision"] = ag.final_state(complete, insufficient, m_pass, d_status == "PASS", U)
    ev.dump_json(res, pub / "decision.json")
    print("DECISION", res["decision"])
    return res


def main():
    if not __debug__:
        raise RuntimeError("run without -O")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("gate", "bundles", "events", "aggregate", "decide", "counts"))
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--freeze", help="freeze.json written before confirm (gate only)")
    a = ap.parse_args()
    os.umask(0o077)
    if a.cmd == "gate":
        release_gate(a.freeze)
    elif a.cmd == "bundles":
        bundles()
    elif a.cmd == "events":
        events(a.procs)
    elif a.cmd == "aggregate":
        aggregate_u()
    elif a.cmd == "decide":
        decide()
    else:
        print(seal_counts())


if __name__ == "__main__":
    main()
