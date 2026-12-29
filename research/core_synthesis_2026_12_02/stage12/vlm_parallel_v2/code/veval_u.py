"""vlm_parallel_v1 TSB-AD-U scoring after unseal (agent VE). CPU only, never -O. Released tasks only.

Order (nothing here runs inference; $VWORK/env.sh loaded):
  vaggregate.py release              confirm gates -> private/eval/release.json (R and/or P released)
  veval.py seal --stage U            verify private/pred/U/SEAL.json
  veval.py ksel --stage U            freeze matched-K order from predictions only
  veval_u.py counts                  method-file / curve / threshold counts of the released arms (no truth)
  veval_u.py bundles                 FIRST read of U labels: y, w, H, segments+peaks -> private/eval/U/bundles/U350
  (scoring: start_scoring_vlm.sh -> tsb_worker_vlm.py parts -> merge_vlm.py -> scores/U350/DONE)
  veval_u.py events [--procs N]      per-file risk / events / matched K / rank effects / veto / peaks / ceiling
  vaggregate.py u                    public tables (stage U rows), paired bootstrap, U decisions
  vaggregate.py decide               public/decision.json
Scopes: U350 (all), U279 (= U350 minus the previous round's 71 frozen keys, by key from the previous public
roster overlap == 1), U281 (descriptive: U279 + u0044, u0047). All subsets slice the same per-file results.
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import veval as ev
from veval import ALPHAS, DIRS, METHODS, check

import numpy as np
import pandas as pd

KEYS = [f"u{i:04d}" for i in range(1, 351)]
CONSTANT_ONLY = ("u0044", "u0047")
FROZEN_BY_DATASET = {"YAHOO": 30, "NAB": 18, "SMAP": 16, "MSL": 7}


def paths():
    W = ev.work()
    up = Path(os.environ["U_PREV"]).resolve()
    E = W / "private" / "eval" / "U"
    return dict(W=W, pred=W / "private" / "pred" / "U", n0=W / "private" / "n0" / "U", E=E,
                B=E / "bundles" / "U350", S=E / "scores" / "U350", prev=up, prev_priv=up / "private",
                prev_pub=up / "public" / "tsb_u_detector_v1", pub=W / "public")


def released():
    """private/eval/release.json written by `vaggregate.py release` from the CONFIRM gates."""
    f = ev.work() / "private" / "eval" / "release.json"
    check(f.is_file(), "release.json missing: U is allowed only after the confirm gates")
    r = json.loads(f.read_bytes())
    agg=f.parent/"confirm"/"agg.json"
    seal=ev.work()/"private"/"pred"/"confirm"/"SEAL.json"
    frozen=ev.work()/"public"/"freeze.json"
    check(r["confirm_agg_sha256"]==ev.sha_file(agg) and r["freeze_sha256"]==ev.sha_file(frozen)
          and r["freeze_sha256"]==(ev.work()/"private"/"freeze.sha256").read_text().split()[0]
          and r["seal_confirm_sha256"]==ev.sha_file(seal), "release receipt digest mismatch")
    a=json.loads(agg.read_bytes())
    check(a["stage"]=="confirm" and all(r[t+"_released"] is (a[t]["status"]=="PASS") for t in ("R","P"))
          and r["V_released"]==r["R_released"] and (r["R_released"] or r["P_released"]), "no valid release")
    return dict(R=r["R_released"], P=r["P_released"], sha256=ev.sha_file(f))


def arms(rel):
    """Continuous arms scored on U: R released -> N0 + all R replays; P only -> N0 (official baseline)."""
    return METHODS if rel["R"] else ("N0",)


# ----------------------------------------------------------------------------- previous roster (copied)
def check_frozen(fr, pub, overlap=None):
    """The 71 KEYS come only from the previous public roster (overlap == 1). freeze.json stores counts:
    frozen_list (int 71; a key list is also accepted and must equal the roster keys), frozen_by_dataset,
    constant_run_only, verified_whole_or_subsegment (69), classes. No truth."""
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


# ----------------------------------------------------------------------------- counts (no truth)
def seal_counts():
    p = paths()
    rel = released()
    m = arms(rel)
    rec = ev.side_unchanged("U")
    tot = np.zeros(3, dtype=int)
    issues = []
    for k in KEYS:
        n0 = ev.load_n0(p["n0"] / f"{k}.npz")
        pred, iss, extra = ev.load_pred(p["pred"] / f"{k}.npz", n0["a"], methods=m, n0=n0)
        tot += ev.count_pred_keys(pred)
        issues += [f"{k} {i}" for i in iss]
        issues += [f"{k} {i}" for i in ev.check_branches(pred,extra,rec["tasks"])]
        for mm in m[1:]:
            for d in DIRS:
                issues += [f"{k} {mm} {d} {i}" for i in ev.tile_effects(pred[mm]["H"][d], pred["N0"]["H"][d])[1]]
        if rel["P"]:
            miss = [x for x in ev.P_METHODS if f"peaks__{x}" not in extra]
            if miss:
                issues.append(f"{k} P marks missing {miss}")
    req = dict(methods_by_file=350 * len(m), curves=700 * len(m), thresholds=2100 * len(m))
    got = dict(zip(req, tot.tolist()))
    check(got == req, f"U seal counts {got} != {req}")
    return got, issues, rec


# ----------------------------------------------------------------------------- bundles (first U truth read)
def bundles():
    p = paths()
    rel = released()
    check(not (p["B"]/"READY").exists() and not p["S"].exists(), "U bundles already prepared")
    got, issues, rec = seal_counts()
    check(not issues, f"replay issues before unseal: {issues[:5]}")
    import subprocess
    src=Path(os.environ["TSB_SRC"])
    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=src,text=True).strip()
    check(head=="2d7471eb05d94061bdb5ffbbc38741201124e9e9", "upstream commit")
    listing="Datasets/File_List/TSB-AD-U-Eva.csv"
    check((src/listing).read_bytes()==subprocess.check_output(["git","show","HEAD:"+listing],cwd=src),"Eva listing")
    for line in (Path(os.environ["TSB_SPEC"])/"upstream.sha256").read_text().splitlines():
        digest,relpath=line.split()
        check(ev.sha_file(src/relpath)==digest,"upstream digest")
    kraw = (p["E"] / "ksel.json").read_bytes()
    check(ev.sha_bytes(kraw) == (p["E"] / "ksel.sha256").read_text().strip(), "ksel frozen before truth")
    from tsb_score_vlm import window_for
    m = arms(rel)
    settings = [(mm, d) for mm in m for d in DIRS]
    roster = frozen_roster()
    inputs = pd.read_csv(p["prev_priv"] / "inputs.csv", dtype={"key": str}).set_index("key")
    p["B"].mkdir(parents=True, exist_ok=True)
    ns=json.loads((p["n0"]/"SEAL.json").read_bytes())
    check(inputs.index.tolist()==KEYS and inputs.input_sha256.to_dict()==ns["counts"]["inputs"],"input roster vs N0")
    stamp=p["B"]/"truth_opened.json"
    if not stamp.exists(): ev.dump_json(dict(utc=ev.utc(),seal=rec["seal_sha256"]),stamp)
    first=json.loads(stamp.read_bytes())["utc"]
    rows = []
    for k, ro in zip(KEYS, roster.itertuples(index=False)):
        x = np.load(p["prev_priv"] / "inputs" / f"{k}.npy", allow_pickle=False)
        check(ev.array_sha(x) == inputs.loc[k, "input_sha256"], "input sha " + k)
        w = window_for(x)
        check(int(ro.w) == w and int(ro.T) == len(x), "w/T vs previous roster " + k)
        y = np.load(p["prev_priv"] / "truth" / f"{k}.npy", allow_pickle=False)
        check(y.shape == x.shape and set(np.unique(y).tolist()) <= {0, 1}, "y " + k)
        y8 = y.astype(np.int8)
        n0 = ev.load_n0(p["n0"] / f"{k}.npz")
        pred, _, _ = ev.load_pred(p["pred"] / f"{k}.npz", n0["a"], methods=m, replay=False)
        arr = dict(y=y8, w=np.int64(w))
        for mm, d in settings:
            arr[f"H__{mm}__{d}"] = pred[mm]["H"][d]
            for a in ALPHAS:
                seg, pk = pred[mm]["seg"][d, a], pred[mm]["peak"][d, a]
                arr[f"S__{mm}__{d}__{a}"] = np.column_stack([seg, pk]).astype(np.int64).reshape(-1, 3)
        path = p["B"] / f"{k}.npz"
        tmp = p["B"] / f".{k}.npz.tmp{os.getpid()}"
        with open(tmp, "xb") as f:
            np.savez(f, **arr)
        os.replace(tmp, path)
        npos = int(y8.sum())
        rows.append(dict(key=k, T=len(x), w=w, n_positive=npos, two_class=int(0 < npos < len(x)),
                         truth_sha256=ev.array_sha(y8), bundle_sha256=ev.sha_file(path), pred_sha256=ev.sha_file(p["pred"] / f"{k}.npz")))
    ev.write_csv(pd.DataFrame(rows), p["B"] / "manifest.csv")
    ev.write_csv(pd.DataFrame([dict(method=mm, direction=d, has_curve=1) for mm, d in settings]), p["B"] / "settings.csv")
    ev.dump_json(dict(first_truth_read_utc=first, counts=got, keys=len(rows), ready_utc=ev.utc(), released=rel,
                      pred_seal=rec["seal_sha256"],ksel_sha256=ev.sha_bytes(kraw),upstream=head,
                      listing_sha256=ev.sha_file(src/listing), settings_sha256=ev.sha_file(p["B"]/"settings.csv"),
                      tsb_score_vlm_sha256=ev.sha_file(HERE / "tsb_score_vlm.py"),
                      tsb_protocol_vlm_sha256=ev.sha_file(HERE / "tsb_protocol_vlm.json")), p["B"] / "prepare_checks.json")
    ev.atomic_write(p["B"] / "READY", f"{len(rows)} {ev.sha_file(p['B'] / 'manifest.csv')} {ev.sha_file(p['B']/'prepare_checks.json')}\n".encode())
    print("READY", len(rows), "settings", len(settings))


# ----------------------------------------------------------------------------- per-file events
def verify_ready(merged=False):
    p=paths(); b=p["B"]; s=p["S"]
    rec=ev.side_unchanged("U")
    rel=released()
    ready=(b/"READY").read_text().split()
    check(ready==["350",ev.sha_file(b/"manifest.csv"),ev.sha_file(b/"prepare_checks.json")],"READY mismatch")
    cfg=json.loads((b/"prepare_checks.json").read_bytes())
    check(cfg["released"]==rel and cfg["pred_seal"]==rec["seal_sha256"] and
          cfg["ksel_sha256"]==ev.sha_file(p["E"]/"ksel.json") and cfg["settings_sha256"]==ev.sha_file(b/"settings.csv"),
          "bundle provenance mismatch")
    for name in ("tsb_score_vlm.py","tsb_protocol_vlm.json"):
        check(cfg[Path(name).stem+"_sha256"]==ev.sha_file(HERE/name),"scorer drift")
    sets=ev.read_csv(b/"settings.csv")
    check(list(zip(sets.method,sets.direction))==[(m,d) for m in arms(rel) for d in DIRS],"settings mismatch")
    man=ev.read_csv(b/"manifest.csv")
    check(list(man.key)==KEYS,"bundle roster")
    for r in man.itertuples():
        check(ev.sha_file(b/(r.key+".npz"))==r.bundle_sha256,"bundle digest mismatch")
    if merged:
        done=(s/"DONE").read_text()
        listing=s/"FILES.sha256"
        check("files_sha256="+ev.sha_file(listing) in done,"merged listing digest")
        check(listing.read_text().splitlines()==[k+" "+ev.sha_file(s/(k+".csv.gz")) for k in KEYS],"merged score digest")
    return p


def _events_one(k):
    p = paths()
    rel = released()
    m = arms(rel)
    ksel = json.loads((p["E"] / "ksel.json").read_bytes())[k]
    with np.load(p["B"] / f"{k}.npz", allow_pickle=False) as z:
        y = z["y"].astype(np.int64)
        w = int(z["w"])
        n0 = ev.load_n0(p["n0"] / f"{k}.npz")
        pred, _, extra = ev.load_pred(p["pred"] / f"{k}.npz", n0["a"], methods=m, replay=False)
        ev.check_branches(pred,extra,tuple(t for t in ("R","P") if rel[t]))
        for mm in m:
            for d in DIRS:
                check(np.array_equal(z[f"H__{mm}__{d}"], pred[mm]["H"][d]), "bundle H " + k)
                for a in ALPHAS:
                    s = z[f"S__{mm}__{d}__{a}"]
                    check(np.array_equal(s[:, :2], pred[mm]["seg"][d, a]) and np.array_equal(s[:, 2], pred[mm]["peak"][d, a]),
                          "bundle S " + k)
    pinfo = vinfo = None
    issues = []
    if rel["P"]:
        qp = [r for r in ev.queue_records("U", "P") if r.get("key") == k and ev._first(r, "variant", default="main") == "main"]
        pinfo, issues = ev.p_marks_info(extra, n0["a"], pred["N0"]["seg"]["Bi", "0.1"], pred["N0"]["peak"]["Bi", "0.1"], qp, k)
    if rel["R"]:
        vinfo = {n: extra[f"veto__{n}" if n != "ctrl" else "veto_ctrl"] for n in ev.V_SETS
                 if (f"veto__{n}" if n != "ctrl" else "veto_ctrl") in extra} or None
    res = ev.series_eval(k, y, pred, ksel if rel["R"] else {}, dict(T=len(y), w=w), pinfo, vinfo, None, methods=m)
    return k, res, issues


def events(procs):
    import multiprocessing as mp
    p = verify_ready(merged=True)
    out = {t: [] for t in ev.TABLES}
    errs = []
    with mp.get_context("fork").Pool(procs) as pool:
        for k, res, iss in pool.imap(_events_one, KEYS):
            for t, r in zip(ev.TABLES, res):
                out[t].extend(r)
            errs += [dict(stage="U", key=k, step="P_inputs", detail=i) for i in iss]
    for t in ev.TABLES:
        if out[t]: ev.write_csv(pd.DataFrame(out[t]), p["E"] / f"{t}_file.csv.gz")
    ev.write_csv(pd.DataFrame(errs, columns=["stage", "key", "step", "detail"]), p["E"] / "errors.csv")
    ev.dump_json(dict(done_utc=ev.utc(), keys=len(KEYS), **{t: len(v) for t, v in out.items()}, errors=len(errs)),
                 p["E"] / "events_done.json")
    print("EVENTS", {t: len(v) for t, v in out.items()}, "errors", len(errs))


def official_long():
    p = paths()
    done = (p["S"] / "DONE").read_text()
    n_set = len(pd.read_csv(p["B"] / "settings.csv"))
    frames = [ev.read_csv(p["S"] / f"{k}.csv.gz") for k in KEYS]
    off = pd.concat(frames, ignore_index=True)
    check(len(off) == 350 * n_set * 33, f"official rows {len(off)}")
    off["value"] = off["value"].replace("",np.nan).astype(float)
    off["subset"] = "all"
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
    import vaggregate as ag
    names = sorted(roster_scope["dataset"].unique(), key=lambda s: s.encode("utf-8"))
    W, _ = ag.weights_u(len(names))
    return ag.Design(names, names, W)


def aggregate_u():
    import vaggregate as ag
    p = verify_ready(merged=True)
    rel = released()
    m = arms(rel)
    off, done = official_long()
    roster = u_roster()
    E = p["E"]
    rd = lambda n: ev.read_csv(E / n) if (E / n).is_file() else None
    risk, mk, evs = rd("risk_file.csv.gz"), rd("matched_k_file.csv.gz"), rd("events_file.csv.gz")
    peaks, ceil, veto, rk = rd("peaks_file.csv.gz"), rd("ceiling_file.csv.gz"), rd("veto_file.csv.gz"), rd("rank_effects_file.csv.gz")
    file_metrics = [("rank", "", x) for x in ag.RANK] + [("oracle", "", x) for x in ag.ORACLE] + \
        [("fixed", "0.1", x) for x in ag.FIXED]
    pairs = ev.PAIRS if rel["R"] else ()
    out = dict(paired=[], drops=[], metrics=[], risk=[], p_rows=[], scope_meta={}, risk_tot={})
    if peaks is not None and len(peaks):
        for c in ag.P_COUNT + [f"{b}_N" for b in ev.SUMBINS] + ["short_E_N0"]:
            peaks[c] = pd.to_numeric(peaks[c])
    for scope in ("U350", "U279", "U281"):
        rs_ = roster[roster[scope] == 1].reset_index(drop=True)
        design = design_u(rs_)
        if scope == "U281":
            design.W = np.zeros((0, len(design.units)))
        o = off[off["key"].isin(rs_["key"])]
        rk_ = risk[risk["key"].isin(rs_["key"])]
        sums, per_unit = ag.risk_sums(rk_, rs_, scope, "dataset", "unit")
        mk_unit = None
        if rel["R"]:
            for c in ev.RISK_KEYS:
                mk[c] = pd.to_numeric(mk[c])
            mk2 = mk[mk["key"].isin(rs_["key"])].drop(columns=["unit"], errors="ignore").merge(rs_[["key", "unit"]], on="key")
            mk_unit = mk2.groupby(["unit", "method", "direction", "side"])[ag.MK_METRICS + ["K", "K_zero"]].sum()
        prs, drops = ag.paired_scope("U", scope, design, rs_, o, per_unit, mk_unit, "unit", file_metrics, pairs=pairs)
        out["paired"] += prs
        out["drops"] += drops
        if peaks is not None and len(peaks):
            pk = peaks[peaks["key"].isin(rs_["key"])].drop(columns=["unit"], errors="ignore").merge(rs_[["key", "unit"]], on="key")
            a, b = ag.p_paired("U", scope, design, pk, "unit")
            out["p_rows"] += a
            out["drops"] += b
        out["metrics"] += ag.metric_rows(o, rs_, scope, "dataset")
        out["metrics"] += ag.author_rows(sums[sums["group"] != "ALL"], scope, design.groups)
        out["risk"].append(ag.level_concat(sums, rk_ if scope == "U350" else rk_.iloc[0:0], "U"))
        tot = sums[(sums["group"] == "ALL") & (sums["method"] == m[-1 if len(m) == 1 else 1]) & (sums["direction"] == "Bi")
                   & (sums["alpha"] == "0.1")].iloc[0]
        out["risk_tot"][scope] = tot
        out["scope_meta"][scope] = dict(files=len(rs_), groups=len(design.groups), two_class=int(rs_["two_class"].sum()),
                                        bootstrap_draws=int(design.W.shape[0]))
    dec = ag.u_decision(out["paired"], out["risk_tot"], out["p_rows"], veto, rel, roster)
    if rel["P"]:
        dec["P"]["single_candidate"] = {s: ag.single_candidate(ceil[ceil["key"].isin(roster.loc[roster[s] == 1, "key"])])
                                        for s in ("U350", "U279")}
    tech=ev.tech_table("U")
    ev.write_csv(tech,E/"tech.csv")
    E.mkdir(parents=True, exist_ok=True)
    ev.write_csv(ag.int_cols(pd.DataFrame(out["paired"] + out["p_rows"])), E / "pub_paired.csv")
    ev.write_csv(ag.int_cols(pd.DataFrame(out["drops"])), E / "pub_drop_one.csv")
    ev.write_csv(pd.DataFrame(out["metrics"]), E / "pub_metrics.csv")
    ev.write_csv(pd.concat(out["risk"], ignore_index=True), E / "pub_risk.csv")
    for name, df in (("events", evs), ("rank_effects", rk), ("veto", veto), ("peaks", peaks), ("ceiling", ceil)):
        if df is not None:
            ev.write_csv(df.assign(stage="U"), E / f"pub_{name}.csv.gz")
    if mk is not None:
        ev.write_csv(mk.assign(stage="U"), E / "pub_matched_k.csv")
    ev.write_csv(off.drop(columns=[c for c in ("host",) if c in off]).assign(stage="U"), E / "pub_series.csv.gz")
    pub = p["pub"]
    ev.write_csv(roster.drop(columns=["unit"]).assign(stage="U"), E / "pub_roster.csv")
    official_tables(off, pub / "u" / "official", m)
    overlap = pd.read_csv(p["prev_pub"] / "overlap.csv", dtype={"key": str}, keep_default_na=False)
    check(sorted(overlap["key"]) == sorted(roster.loc[roster["frozen71"] == 1, "key"]), "overlap.csv keys")
    overlap["constant_run_only"] = overlap["key"].isin(CONSTANT_ONLY).astype(int)
    ev.write_csv(overlap, pub / "u" / "overlap.csv")
    history_ok=n0_replay(pd.concat(out["risk"], ignore_index=True), pd.DataFrame(out["metrics"]), pub / "u" / "n0_replay.csv")
    errs=ev.read_csv(E/"errors.csv")
    for task in ("R","P"):
        if not rel[task]: continue
        t=tech[(tech.task==task)&(tech.denominator=="full_sequence")].iloc[0]
        dec[task].update(history_ok=history_ok,technical_failure=dict(n=int(t.n_main),fail=int(t.tech_fail),rate=t.rate))
        if not history_ok or (task=="P" and len(errs)) or t.tech_fail*50>t.n_main:
            dec[task]["status"]="INCOMPLETE"
        elif not t.n_main: dec[task]["status"]="INSUFFICIENT"
        if task=="R" and (not history_ok or t.tech_fail*50>t.n_main or not t.n_main):
            dec["V"]["status"]=dec[task]["status"]
    ev.dump_json(ev.clean(dict(decision=dec, released=rel, scopes=out["scope_meta"], scores_done=done.split(),
                               utc=ev.utc())), E / "agg.json")
    print("AGG_U", {k: v["status"] for k, v in dec.items()})


def official_tables(off, dest, methods):
    """u/official/Uni_<method>_<direction>.csv: 350 anonymous rows, Time + nine official metrics."""
    times = timing()
    dest.mkdir(parents=True, exist_ok=True)
    for m in methods:
        for d in DIRS:
            t = off[(off["method"] == m) & (off["direction"] == d) & (off["mode"].isin(["rank", "oracle"]))]
            wide = t.pivot(index="key", columns="metric", values="value").reindex(KEYS)
            cols = ["AUC-PR", "AUC-ROC", "VUS-PR", "VUS-ROC", "Standard-F1", "PA-F1", "Event-based-F1",
                    "R-based-F1", "Affiliation-F"]
            tab = wide[cols].reset_index().rename(columns={"key": "file"})
            tab.insert(1, "Time", [times.get(k, np.nan) if m != "N0" else np.nan for k in KEYS])
            ev.write_csv(tab, dest / f"Uni_{m}_{d}.csv")


def timing():
    """Per-key R model time: sum of latency over every attempt of the key's R questions (U answers jsonl). All R
    arms share it (shared cost counted once). N0 is the previous round's stored A (no new compute): empty."""
    f = ev.work() / "private" / "answers" / "U" / "R.jsonl"
    out = {}
    for r in ev.read_jsonl(f):
        qid = str(r.get("question_id", ""))
        if qid.startswith("R/") and r.get("latency_s") is not None:
            k = qid.split("/")[1]
            out[k] = out.get(k, 0.0) + float(r["latency_s"])
    return out


HIST_MAP = {"VUS-PR": ("rank", "", "VUS-PR"), "AUC-PR": ("rank", "", "AUC-PR"),
            "Standard-F1": ("fixed", "A", "Standard-F1"), "R-based-F1": ("fixed", "A", "R-based-F1"),
            "VUS-F": ("fixed", "A", "VUS-F"), "author_F1max": ("max", "", "author_F1max"),
            "match_F1max": ("max", "", "match_F1max"), "author_F1": ("fixed", "A", "author_F1"),
            "match_F1": ("fixed", "A", "match_F1")}
HIST_COUNTS = {"series": "series", "TP": "TP", "repeated": "repeated", "tp11": "tp11", "FP": "FP", "FN": "FN",
               "alerts": "alerts", "outside": "outside", "normal_points": "normal_points", "missed_all": "missed_all",
               "empty": "empty"}
for _b in ("one", "two60", "long", "short", "all"):
    HIST_COUNTS.update({f"{_b}_N": f"{_b}_N", f"{_b}_C": f"{_b}_C", f"{_b}_P": f"{_b}_E"})


def n0_replay(risk, metrics, dest):
    """This round's N0 (same batch, previous round's A) against the previous round's published N0 (methods.csv)."""
    hist = pd.read_csv(Path(os.environ["UFINAL"]) / "review" / "evidence" / "methods.csv", keep_default_na=False,
                       dtype={"alpha": str, "scope": str, "direction": str, "method": str, "dataset": str})
    hist = hist[(hist["method"] == "N0") & (hist["dataset"] == "ALL")]
    rows = []
    for hd in hist.to_dict("records"):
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
        for q, (mode, a, met) in HIST_MAP.items():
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
    expected={(s,d,a) for s in ("U350","U279") for d in DIRS for a in ALPHAS}
    actual=set(zip(hist.scope,hist.direction,hist.alpha))
    rows.append(dict(check="history",scope="both",quantity="inventory",this_round=len(hist),reference=len(expected),
                     match=int(len(hist)==len(expected) and actual==expected),reason=""))
    t=ev.read_csv(paths()["n0"]/"n0_history.csv")
    cols=["input_ok","receipt_ok","H_F","H_Bi"]+[f"S_{d}_{a}" for d in DIRS for a in ALPHAS]
    for c in cols:
        ok=t[c].astype(str).isin(["1","True"])
        rows.append(dict(check="same_batch_replay",scope="U350",direction="",alpha="",quantity=c,
                         this_round=int(ok.sum()),reference=len(KEYS),diff=int(ok.sum())-len(KEYS),
                         match=int(ok.all() and list(t.key)==KEYS),reason="VP N0 history"))
    df = pd.DataFrame(rows)
    df.loc[(df["match"] == 0) & (df["reason"] == ""), "reason"] = "unexplained_until_reviewed"
    ev.write_csv(df, dest)
    return bool(df["match"].all())


def main():
    if not __debug__:
        raise RuntimeError("run without -O")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("counts", "bundles", "events", "aggregate"))
    ap.add_argument("--tasks",choices=("R","P","R,P"))
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    os.umask(0o077)
    ev.stage_tasks("U",a.tasks)
    if a.cmd == "bundles":
        bundles()
    elif a.cmd == "events":
        events(a.procs)
    elif a.cmd == "aggregate":
        aggregate_u()
    else:
        got, issues, _ = seal_counts()
        print("COUNTS", got, "issues", len(issues), issues[:5])
        check(not issues,"replay issues")


if __name__ == "__main__":
    main()
