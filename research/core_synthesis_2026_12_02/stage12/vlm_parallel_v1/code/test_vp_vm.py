"""Preflight integration regression VP -> VM -> VP (CPU only, no HTTP, no GPU, no model).

    set -a; . $VWORK/env.sh; set +a; CUDA_VISIBLE_DEVICES='' $PY -B test_vp_vm.py

Everything runs in a fresh temporary root (VWORK is pointed there for VM's modules); no production
file is read or written except the code and prompt texts. Steps:
mock series + crafted N0 -> propose.build/write_queue -> render.render_queue (R main, R_far far,
R audit_swap, P main, P audit_cycle) + a smokeR/smokeP image -> fake attempt logs built with
ask_local.build/cache_key and parse.parse_text -> parse.write_index -> apply.run_stage -> checks.
Second part: U task gating (--tasks R / P) on mock U keys.
"""

import csv
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("MPLBACKEND", "Agg")
import vp_common as C
import propose as PR
import apply as AP
from vp_testlib import record, finish

F = "test_vp_vm.py"
NF = C.load_nf()
MM_NO = '{"b1":"match","b2":"match","extra":"no"}'
XX_YES = '{"b1":"mismatch","b2":"mismatch","extra":"yes"}'
SPLIT = '{"b1":"match","b2":"mismatch","extra":"unsure"}'


# ------------------------------------------------------------------ mock data
def mock_x(T, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    x = 0.5 + 0.12 * np.sin(2 * np.pi * t / 180) + 0.01 * rng.standard_normal(T)
    x[90::180] += 0.2
    return x


def mock_a(T, seed, kind):
    rng = np.random.default_rng(seed)
    t = np.arange(T, dtype=float)
    if kind == "smooth":                                  # unimodal bumps: no P candidates
        a = np.zeros(T)
        for c in (400, 1300, 2500):
            a += np.exp(-((t - c) ** 2) / (2 * 12.0 ** 2))
        return a
    a = 0.1 * np.abs(rng.standard_normal(T))
    for c in rng.choice(np.arange(100, T - 100), 5, replace=False):
        for off, h in ((0, 3.0), (9, 2.2), (-14, 1.8)):   # sub-peaks inside one alarm
            a[c + off] += h
    a[5] += 6.0                                          # first tile (target view hatched on the left)
    a[(T // 60) * 60 - 30] += 5.5 if T % 60 else 0.0     # last full tile when there is a tail
    a[T - 3] += 7.0                                      # incomplete tail tile (never sent) / last tile
    return a


def stage_root(root, stage, keys, kinds, tasks=("P", "R"), xdir=None, synthetic=True):
    """x files, crafted N0 + SEAL, sealed queue. Returns (n0dir, qdir, R, P, far, rows)."""
    xdir = xdir or root / "inputs" / "synth" / stage / "T"
    xdir.mkdir(parents=True, exist_ok=True)
    n0dir = root / "private" / "n0" / stage
    n0dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for i, (k, (T, kind)) in enumerate(zip(keys, kinds)):
        np.save(xdir / (k + ".npy"), mock_x(T, i))
        C.atomic_npz(n0dir / (k + ".npz"), C.curves(NF, mock_a(T, 100 + i, kind)))
        files[f"n0/{stage}/{k}.npz"] = C.sha_file(n0dir / (k + ".npz"))
    C.atomic_bytes(n0dir / "SEAL.json", C.dump(dict(files=files)))
    R, P, far, rows = PR.build(stage, keys, n0dir, lambda k: ("x/" + k + ".npy", xdir / (k + ".npy")),
                               None, synthetic, tasks)
    qdir = root / "private" / "queue" / stage
    PR.write_queue(stage, qdir, R, P, far, rows, dict(keys=len(keys)), tasks)
    return n0dir, qdir, R, P, far, rows


# ------------------------------------------------------------------ fake attempts
def rec(AL, PA, task, row, variant, attempt, text, http=200, kind="ok"):
    digest, _ = AL.build(task, row)
    ck = AL.cache_key(digest, variant)
    ids = json.loads(row["ids"]) if row["ids"] else []
    r = dict(question_id=row["question_id"], task=task, variant=variant, attempt=attempt, cache_key=ck,
             request=digest, http_status=http, raw_text=None, parsed=None, status=None, detail="")
    if kind in ("no_http", "timeout"):
        r.update(http_status=None, status=kind)
        return r
    obj, st, det = PA.parse_text(text, task, ids)
    r.update(raw_text=text, parsed=obj, status=st, detail=det)
    return r


def r_plan(i):
    """main R reply plan -> (attempt specs, expected e, expected status)."""
    m = i % 8
    if m == 0:
        return [("ok", MM_NO)], -1, "ok"
    if m == 1:
        return [("ok", XX_YES)], 1, "ok"
    if m == 2:
        return [("ok", SPLIT)], 0, "abstain_valid"
    if m == 3:
        return [("ok", "Sure: " + MM_NO)], 0, "invalid"
    if m == 4:
        return [], 0, "unsent"
    if m == 5:
        return [("no_http", None), ("no_http", None)], 0, "no_http"
    if m == 6:
        return [("no_http", None)], 0, "unsent"                       # unfinished flow: no primary
    return [("ok", '{"b1":"match","b1":"match","b2":"match","extra":"no"}')], 0, "invalid"


def p_plan(i, ids):
    m = i % 6
    if m == 0:
        return [("ok", json.dumps({"choice": ids[0], "recovery": "yes"}))], ids[0], "ok"
    if m == 1:
        return [("ok", '{"choice":"none","recovery":"no"}')], None, "ok"
    if m == 2:
        return [("ok", json.dumps({"choice": ids[0], "recovery": "no"}))], None, "ok"
    if m == 3:
        bad = "b3" if len(ids) < 3 else "A"
        return [("ok", json.dumps({"choice": bad, "recovery": "yes"}))], None, "invalid"
    if m == 4:
        return [("timeout", None), ("timeout", None)], None, "timeout"
    return [("ok", json.dumps({"choice": ids[-1], "recovery": "yes"}))], ids[-1], "ok"


def write_attempts(root, stage, recs):
    d = root / "private" / "answers" / stage
    d.mkdir(parents=True, exist_ok=True)
    by = {}
    for r in recs:
        by.setdefault(r["task"], []).append(r)
    for task, rs in by.items():
        with open(d / f"{task}.jsonl", "w", encoding="utf-8") as f:
            for r in rs:
                f.write(json.dumps(r, sort_keys=True) + "\n")
    return d


def index_of(root, stage):
    p = root / "private" / "render" / stage / "render_index.csv"
    with open(p, newline="", encoding="utf-8") as f:
        return {(r["question_id"], r["variant"]): r for r in csv.DictReader(f)}


# ------------------------------------------------------------------ main dev flow
def dev_flow(td):
    import render as RD
    import parse as PA
    import ask_local as AL
    root = td / "main"
    os.environ["VWORK"] = str(root)
    keys = ["T-dev-0000000a", "T-dev-0000000b", "T-dev-0000000c", "T-dev-0000000d", "T-dev-0000000e"]
    kinds = [(3600, "noisy"), (3617, "noisy"), (3659, "noisy"), (3600, "smooth"), (1234, "noisy")]
    n0dir, qdir, R, P, far, rows = stage_root(root, "dev", keys, kinds)
    perkey = {k: sum(q["key"] == k for q in P) for k in keys}
    record(F, "fixture_sizes", len(R) >= 30 and len(P) >= 8 and len(far) >= 10 and perkey[keys[3]] == 0
           and all(perkey[k] > 0 for k in keys if k != keys[3]) and any(len(q["cands"]) >= 2 for q in P),
           dict(R=len(R), P=len(P), far=len(far), P_per_key=perkey))
    tails = [r for r in rows if r["task"] == "R" and r["reason"] == "incomplete_tile"]
    first = [q for q in R if q["j"] == 0]
    record(F, "fixture_tails_and_first_tile", len(tails) == 3 and bool(first) and
           all(r["in_pool"] == 0 for r in tails), dict(tails=len(tails), first=len(first)))
    nocand = [r for r in rows if r["task"] == "P" and r["key"] == keys[3]]
    record(F, "no_candidate_series_listed", len(nocand) > 0 and all(r["reason"] == "no_candidates" for r in nocand),
           len(nocand))

    # ---- render (VM)
    audit_R = sorted(q["question_id"] for q in R)[:6]
    audit_P = sorted(q["question_id"] for q in P)[:6]
    RD.render_queue("dev", "R", "main", 1)
    RD.render_queue("dev", "R_far", "far", 1)
    RD.render_queue("dev", "R", "audit_swap", 1, set(audit_R))
    RD.render_queue("dev", "P", "main", 1)
    RD.render_queue("dev", "P", "audit_cycle", 1, set(audit_P))
    rng = np.random.default_rng(0)
    q3 = [0.5 + 0.01 * rng.standard_normal(180) for _ in range(3)]
    smk = []
    png = RD.render_r(*q3)
    path, h = RD.write_png(root, "dev", "smoke", "S-R-01", "smoke", png)
    smk.append(RD._row("dev", "smokeR", "S-R-01", "smoke", path, h, [], {"B1": "b1", "B2": "b2"}, None,
                       RD._digest_inputs(*q3)))
    xs = 0.5 + 0.01 * rng.standard_normal(300)
    idm = RD.id_map("S-P-01", 0, [150, 170])
    png = RD.render_p(xs, [115, 196], 132, idm)
    path, h = RD.write_png(root, "dev", "smoke", "S-P-01", "smoke", png)
    smk.append(RD._row("dev", "smokeP", "S-P-01", "smoke", path, h, sorted(idm), idm, None, RD._digest_inputs(xs)))
    RD.merge_index(root, "dev", smk)
    idx = index_of(root, "dev")
    z = {k: RD.normalize(np.load(root / "inputs" / "synth" / "dev" / "T" / (k + ".npy"))) for k in keys}

    bad = []
    for q in R:
        row = idx[(q["question_id"], "main")]
        m = json.loads(row["id_map"])
        if m != {"B1": q["B1"], "B2": q["B2"]} or bool(int(row["order_swap"])) != q["order_swap"]:
            bad.append(("main_map", q["question_id"]))
        ref = RD.render_r(RD.view(z[q["key"]], *q["view"]), RD.view(z[q["key"]], *q["B1"]), RD.view(z[q["key"]], *q["B2"]))
        if C.sha(ref) != row["image_sha256"]:
            bad.append(("main_img", q["question_id"]))
    record(F, "render_R_main_refs_and_order", not bad, bad[:5])
    bad = []
    for q in far:
        row = idx[(q["question_id"], "far")]
        m = json.loads(row["id_map"])
        prim = {tuple(v) for v in q["refs"]}
        shown = {tuple(m["B1"]), tuple(m["B2"])}
        if m != {"B1": q["B1"], "B2": q["B2"]} or shown != {tuple(v) for v in q["spares"]} or shown & prim:
            bad.append(("far_map", q["question_id"]))
        ref = RD.render_r(RD.view(z[q["key"]], *q["view"]), RD.view(z[q["key"]], *q["B1"]), RD.view(z[q["key"]], *q["B2"]))
        if C.sha(ref) != row["image_sha256"] or row["image_sha256"] == idx[(q["question_id"], "main")]["image_sha256"]:
            bad.append(("far_img", q["question_id"]))
    record(F, "render_R_far_uses_spares", not bad and len(far) > 0, bad[:5])
    bad = []
    for qid in audit_R:
        a, m = json.loads(idx[(qid, "audit_swap")]["id_map"]), json.loads(idx[(qid, "main")]["id_map"])
        if a != {"B1": m["B2"], "B2": m["B1"]}:
            bad.append(qid)
    record(F, "render_R_audit_swap", not bad, bad)
    bad = []
    byq = {q["question_id"]: q for q in P}
    for q in P:
        row = idx[(q["question_id"], "main")]
        m = {k: int(v) for k, v in json.loads(row["id_map"]).items()}
        if m != q["id_map"] or json.loads(row["ids"]) != q["ids"]:
            bad.append(("P_map", q["question_id"]))
        ref = RD.render_p(z[q["key"]], q["seg"], q["anchor"], q["id_map"])
        if C.sha(ref) != row["image_sha256"]:
            bad.append(("P_img", q["question_id"]))
    for qid in audit_P:
        a = {k: int(v) for k, v in json.loads(idx[(qid, "audit_cycle")]["id_map"]).items()}
        if a != RD.cycle_map(byq[qid]["id_map"]) or (len(a) > 1 and a == byq[qid]["id_map"]):
            bad.append(("P_cycle", qid))
    record(F, "render_P_exact_id_map_and_cycle", not bad, bad[:5])

    # ---- fake attempts (no HTTP)
    recs, exp_e, exp_st, exp_far, exp_add = [], {}, {}, {}, {}
    for i, q in enumerate(sorted(R, key=lambda q: q["question_id"])):
        row = idx[(q["question_id"], "main")]
        plan, e, st = r_plan(i)
        exp_e[q["question_id"]], exp_st[q["question_id"]] = e, st
        for n, (kind, text) in enumerate(plan, 1):
            recs.append(rec(AL, PA, "R", row, "main", n, text, kind=kind))
        recs.append(rec(AL, PA, "R", row, "audit_repeat", 1, XX_YES if e != 1 else MM_NO))
        if q["question_id"] in audit_R:                    # opposite of main
            recs.append(rec(AL, PA, "R", idx[(q["question_id"], "audit_swap")], "audit_swap", 1,
                            XX_YES if e != 1 else MM_NO))
    for i, q in enumerate(sorted(far, key=lambda q: q["question_id"])):
        text, e = ((MM_NO, -1), (XX_YES, 1), (SPLIT, 0))[i % 3]
        exp_far[q["question_id"]] = e
        recs.append(rec(AL, PA, "R", idx[(q["question_id"], "far")], "far", 1, text))
    for i, q in enumerate(sorted(P, key=lambda q: q["question_id"])):
        row = idx[(q["question_id"], "main")]
        plan, ch, st = p_plan(i, q["ids"])
        exp_add[q["question_id"]] = q["id_map"][ch] if ch else -1
        exp_st[q["question_id"]] = st
        for n, (kind, text) in enumerate(plan, 1):
            recs.append(rec(AL, PA, "P", row, "main", n, text, kind=kind))
        recs.append(rec(AL, PA, "P", row, "audit_repeat", 1, json.dumps({"choice": q["ids"][0], "recovery": "yes"})))
        if q["question_id"] in audit_P:
            recs.append(rec(AL, PA, "P", idx[(q["question_id"], "audit_cycle")], "audit_cycle", 1,
                            json.dumps({"choice": q["ids"][-1], "recovery": "yes"})))
    recs.append(rec(AL, PA, "smokeR", idx[("S-R-01", "smoke")], "smoke", 1, MM_NO))
    recs.append(rec(AL, PA, "smokeP", idx[("S-P-01", "smoke")], "smoke", 1, '{"choice":"b1","recovery":"yes"}'))
    write_attempts(root, "dev", recs)
    PA.write_index("dev", vwork=root)
    ans_path = root / "private" / "answers" / "dev" / "answers_index.csv"
    with open(ans_path, newline="") as f:
        arows = list(csv.DictReader(f))
    variants = sorted({(r["task"], r["variant"]) for r in arows})
    record(F, "index_has_audit_smoke_far_rows", {("R", "audit_swap"), ("R", "audit_repeat"), ("R", "far"),
                                                 ("P", "audit_cycle"), ("smokeR", "smoke"), ("smokeP", "smoke")}
           <= set(variants), variants)

    # ---- apply (VP)
    outd = root / "private" / "pred" / "dev"
    s = AP.run_stage("dev", keys, n0dir, qdir, ans_path, outd, True)
    bad = []
    with open(outd / "actions_R.csv", newline="") as f:
        act_R = {r["question_id"]: r for r in csv.DictReader(f)}
    with open(outd / "actions_P.csv", newline="") as f:
        act_P = {r["question_id"]: r for r in csv.DictReader(f)}
    vm_e = {r["question_id"]: r["e"] for r in arows if r["task"] == "R" and r["variant"] == "main"}
    vm_add = {r["question_id"]: r["add_t"] for r in arows if r["task"] == "P" and r["variant"] == "main"}
    for k in keys:
        n0 = C.load_npz(n0dir / (k + ".npz"))
        pr = C.load_npz(outd / (k + ".npz"))
        fa = C.load_npz(outd / "far" / (k + ".npz"))
        for q in R:
            if q["key"] != k:
                continue
            qid, j = q["question_id"], q["j"]
            if pr["e__R"][j] != exp_e[qid] or int(act_R[qid]["e_R"]) != exp_e[qid] or act_R[qid]["status"] != exp_st[qid]:
                bad.append(("e", qid, int(pr["e__R"][j]), exp_e[qid], act_R[qid]["status"], exp_st[qid]))
            if qid in vm_e and int(vm_e[qid]) != exp_e[qid]:
                bad.append(("vm_e", qid))
        for q in far:
            if q["key"] == k and (fa["e__R_far"][q["j"]] != exp_far[q["question_id"]] or
                                  fa["e__R_near"][q["j"]] != exp_e[q["question_id"]]):
                bad.append(("far_e", q["question_id"]))
        nonfar = np.ones(len(fa["e__R_near"]), bool)
        nonfar[fa["tiles_far"]] = False
        if fa["e__R_near"][nonfar].any() or fa["e__R_far"][nonfar].any():
            bad.append(("far_outside", k))
        for q in P:
            if q["key"] != k:
                continue
            qid = q["question_id"]
            if pr["padd__P"][q["alarm_id"]] != exp_add[qid] or act_P[qid]["status"] != exp_st[qid]:
                bad.append(("P", qid, int(pr["padd__P"][q["alarm_id"]]), exp_add[qid], act_P[qid]["status"]))
            if qid in vm_add and (int(vm_add[qid]) if vm_add[qid] != "" else -1) != exp_add[qid]:
                bad.append(("vm_add", qid))
        # N0 unchanged, every method identical outside changed tiles, P keeps anchors
        for d in C.DIRECTIONS:
            if not np.array_equal(pr[f"H__N0__{d}"], n0["H__" + d]):
                bad.append(("N0_H", k, d))
            for s_ in ("0.1", "0.01", "0.001"):
                if not (np.array_equal(pr[f"seg__N0__{d}__{s_}"], n0[f"seg__{d}__{s_}"]) and
                        np.array_equal(pr[f"peak__N0__{d}__{s_}"], n0[f"peak__{d}__{s_}"]) and
                        pr[f"thr__N0__{d}__{s_}"] == n0[f"thr__{d}__{s_}"]):
                    bad.append(("N0_alarm", k, d, s_))
            for m in AP.METHODS[1:]:
                mask = np.zeros(int(n0["T"]), bool)
                for j in np.flatnonzero(pr["e__" + m]):
                    mask[60 * j:60 * j + 60] = True
                if not np.array_equal(pr[f"H__{m}__{d}"][~mask], n0["H__" + d][~mask]):
                    bad.append(("outside", k, m, d))
        if not set(n0["peak__Bi__0.1"].tolist()) <= set(pr["peaks__P"].tolist()):
            bad.append(("anchors", k))
        if k == keys[3] and ((pr["padd__P"] >= 0).any() or not np.array_equal(pr["peaks__P"], np.sort(n0["peak__Bi__0.1"]))):
            bad.append(("nocand", k))
    record(F, "apply_e_P_fallback_N0_unchanged", not bad, dict(bad=bad[:8], counts=s["counts"]))
    fall = {st: sum(r["status"] == st for r in act_R.values()) for st in ("unsent", "invalid", "no_http", "abstain_valid")}
    record(F, "fallback_statuses_present_and_zero", all(v > 0 for v in fall.values()) and
           all(int(r["e_R"]) == 0 for r in act_R.values() if r["status"] not in ("ok",)), fall)

    # ---- independence from audit and smoke rows: rebuild the index from main/far attempts only
    alt = td / "alt"
    write_attempts(alt, "dev", [r for r in recs if r["variant"] in ("main", "far")])
    PA.write_index("dev", vwork=alt)
    out2 = td / "alt_pred"
    AP.run_stage("dev", keys, n0dir, qdir, alt / "private" / "answers" / "dev" / "answers_index.csv", out2, True)
    diff = []
    for k in keys:
        for sub in ("", "far"):
            a1, a2 = C.load_npz(outd / sub / (k + ".npz")), C.load_npz(out2 / sub / (k + ".npz"))
            if set(a1) != set(a2) or any(not np.array_equal(a1[n], a2[n]) for n in a1):
                diff.append((k, sub))
    for t in ("actions_R.csv", "actions_P.csv", "veto.csv", "flips.csv"):
        if (outd / t).read_bytes() != (out2 / t).read_bytes():
            diff.append(t)
    record(F, "decisions_independent_of_audit_and_smoke", not diff, diff)
    os.environ.pop("VWORK", None)


# ------------------------------------------------------------------ U task gating
def u_flow(td):
    import render as RD
    import parse as PA
    import ask_local as AL
    keys = ["u0001", "u0002", "u0003"]
    kinds = [(3600, "noisy"), (2417, "noisy"), (1234, "noisy")]
    ok_args = True
    for stage, arg, exp in (("U", "R", ("R",)), ("U", "P", ("P",)), ("U", "R,P", ("P", "R")), ("U", "P, R", ("P", "R")),
                            ("dev", None, ("P", "R")), ("dev", "R,P", ("P", "R")), ("confirm", None, ("P", "R"))):
        ok_args &= PR.parse_tasks(stage, arg) == exp
    errs = 0
    for stage, arg in (("U", None), ("U", ""), ("U", "V"), ("dev", "R"), ("confirm", "P")):
        try:
            PR.parse_tasks(stage, arg)
        except ValueError:
            errs += 1
    record(F, "U_tasks_argument_rules", ok_args and errs == 5)
    for tasks in (("R",), ("P",)):
        root = td / ("u_" + "".join(tasks))
        os.environ["VWORK"] = str(root)
        xdir = root / "inputs" / "U"
        n0dir, qdir, R, P, far, rows = stage_root(root, "U", keys, kinds, tasks, xdir=xdir, synthetic=False)
        files = sorted(p.name for p in qdir.iterdir())
        seal = json.loads((qdir / "QUEUE_SEAL.json").read_text())
        other = "P" if tasks == ("R",) else "R"
        ok = seal["tasks"] == list(tasks) and f"{other}.jsonl" not in files and not any(r["task"] == other for r in rows)
        ok &= (len(R) > 0 and not P and not far and "R_far.jsonl" in files) if tasks == ("R",) else \
            (len(P) > 0 and not R and "R_far.jsonl" not in files)
        try:
            RD.render_queue("U", other, "main", 1, None, xdir)
            blocked = False
        except FileNotFoundError:
            blocked = True
        record(F, f"U_only_{tasks[0]}_queue_and_render_block", ok and blocked, dict(files=files))
        RD.render_queue("U", tasks[0], "main", 1, None, xdir)
        idx = index_of(root, "U")
        recs = []
        for (qid, var), row in idx.items():
            text = MM_NO if tasks == ("R",) else json.dumps({"choice": json.loads(row["ids"])[0], "recovery": "yes"})
            recs.append(rec(AL, PA, tasks[0], row, "main", 1, text))
        write_attempts(root, "U", recs)
        PA.write_index("U", vwork=root)
        ans = root / "private" / "answers" / "U" / "answers_index.csv"
        outd = root / "private" / "pred" / "U"
        s = AP.run_stage("U", keys, n0dir, qdir, ans, outd, False, tasks)
        names = set(C.load_npz(outd / (keys[0] + ".npz")))
        tables = sorted(p.name for p in outd.iterdir())
        if tasks == ("R",):
            ok = all(f"H__{m}__Bi" in names for m in AP.METHODS) and "veto__protected" in names and \
                not any(n.startswith(("peaks__", "padd__")) for n in names) and "actions_P.csv" not in tables \
                and not (outd / "far").exists() and s["methods"] == list(AP.METHODS)
        else:
            ok = {n.split("__")[1] for n in names if n.startswith("H__")} == {"N0"} and \
                not any(n.startswith(("veto", "e__")) for n in names) and "peaks__P" in names and \
                tables == ["SEAL.json", "actions_P.csv"] + [k + ".npz" for k in keys] and \
                s["methods"] == ["N0"] + list(AP.P_METHODS)
        record(F, f"U_only_{tasks[0]}_apply_outputs", ok, dict(tables=tables, methods=s["methods"]))
        n0 = C.load_npz(n0dir / (keys[0] + ".npz"))
        pr = C.load_npz(outd / (keys[0] + ".npz"))
        record(F, f"U_only_{tasks[0]}_N0_unchanged",
               all(np.array_equal(pr[f"H__N0__{d}"], n0["H__" + d]) for d in C.DIRECTIONS))
        # mismatched task set and answers for the unreleased task must abort
        errs = 0
        try:
            AP.run_stage("U", keys, n0dir, qdir, ans, root / "p_both", False, ("P", "R"))
        except ValueError:
            errs += 1
        with open(ans, "a", newline="") as f:
            f.write(f"{other},{other}/u0001/0,main,x,1,1,ok,,200,,,,,,none,no,,,\n")
        try:
            AP.run_stage("U", keys, n0dir, qdir, ans, root / "p_stray", False, tasks)
        except ValueError:
            errs += 1
        try:
            PR.write_queue("U", root / "q2", R or [dict(question_id="R/u0001/1")], P or [dict(question_id="P/u0001/0")],
                           [], [], dict(keys=1), ("P",) if tasks == ("R",) else ("R",))
        except ValueError:
            errs += 1
        record(F, f"U_only_{tasks[0]}_refuses_unreleased", errs == 3, errs)
    os.environ.pop("VWORK", None)


def main():
    with tempfile.TemporaryDirectory(prefix="vp_vm_") as d:
        td = Path(d)
        dev_flow(td)
        u_flow(td)
    finish()


if __name__ == "__main__":
    main()
