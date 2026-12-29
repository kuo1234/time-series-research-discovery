"""Tests for apply.py (RUN.md section 5, PROMPTS.md section 3). CPU only, fake answers, no real data.

    set -a; . $VWORK/env.sh; set +a; CUDA_VISIBLE_DEVICES='' $PY -B test_apply.py
"""

import csv
import itertools
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vp_common as C
import propose as PR
import apply as AP
from vp_testlib import record, finish

F = "test_apply.py"
NF = C.load_nf()


def t_ramp():
    w = AP.W_RAMP
    exp = np.array([min(1, (l + 1) / 8, (60 - l) / 8) for l in range(60)])
    ok = np.array_equal(w, exp) and w[0] == 1 / 8 and w[7] == 1 and w[52] == 1 and w[59] == 1 / 8 and np.array_equal(w, w[::-1])
    record(F, "ramp_edges", ok, w.tolist())


def t_bump():
    rng = np.random.default_rng(3)
    T = 610
    a = rng.random(T)
    H = np.ascontiguousarray(NF.smooth(a, "Bi"))
    s = float(np.std(H))
    e = np.zeros(11, np.int8)
    e[2], e[3], e[7] = 1, 1, -1
    out = AP.bump(H, e)
    exp = H.copy()
    for j, v in ((2, 1), (3, 1), (7, -1)):
        exp[60 * j:60 * j + 60] = H[60 * j:60 * j + 60] + 0.5 * s * AP.W_RAMP * v
    mask = np.zeros(T, bool)
    for j in (2, 3, 7):
        mask[60 * j:60 * j + 60] = True
    ok = np.array_equal(out, exp) and np.array_equal(out[~mask], H[~mask]) and \
        (out[120:240] > H[120:240]).all() and (out[420:480] < H[420:480]).all()
    ok &= np.isclose(out[180] - H[180], 0.5 * s / 8) and np.isclose(out[179] - H[179], 0.5 * s / 8)  # adjacent tiles, own ramps
    record(F, "bump_signs_tiles_no_overlap_outside_bitwise", bool(ok))
    record(F, "bump_lambda0_bitwise", np.array_equal(AP.bump(H, e, 0.0), H) and AP.bump(H, e, 0.0).tobytes() == H.tobytes())
    Hc = np.full(T, 0.25)
    record(F, "bump_s0_unchanged", np.array_equal(AP.bump(Hc, e), Hc))
    record(F, "bump_no_negative_clip", (AP.bump(np.r_[np.zeros(60), np.ones(60)], np.array([-1, 0], np.int8)) < 0).any())


def t_threshold_recompute():
    rng = np.random.default_rng(9)
    T = 1200
    a = rng.random(T) * 0.1
    a[900:960] += 0.5                       # an alarm outside the tile that will be bumped
    a[300:360] += 0.45
    n0 = C.curves(NF, a)
    e = np.zeros(20, np.int8)
    e[5] = 1                                # big bump at tile 5 raises mean/std -> threshold rises
    f = AP.method_fields(NF, n0, e, "R")
    changed = any(f[f"thr__R__{d}__{s}"] != n0[f"thr__{d}__{s}"] for d in C.DIRECTIONS for s in ("0.1", "0.01", "0.001"))
    rows = AP.flips(n0, f, e, "R", "k")
    flips_out = sum(r["on_out"] + r["off_out"] for r in rows)
    same_out = np.array_equal(f["H__R__Bi"][:300], n0["H__Bi"][:300])
    exp = {}
    for d in C.DIRECTIONS:
        H = AP.bump(n0["H__" + d], e)
        for al in C.ALPHAS:
            thr = H.mean() + __import__("scipy.special", fromlist=["ndtri"]).ndtri(1 - al) * H.std()
            exp[(d, al)] = thr == f[f"thr__R__{d}__{C.ASTR[al]}"]
    record(F, "threshold_recomputed_outside_mask_flips", changed and flips_out > 0 and same_out and all(exp.values()),
           dict(flips_out=flips_out, exp=exp))
    # old-q diagnostic uses N0 thresholds
    sg, pk = C.runs_at(f["H__R__Bi"], a, n0["thr__Bi__0.1"])
    record(F, "old_q_diagnostic", np.array_equal(sg, f["segq0__R__Bi__0.1"]) and np.array_equal(pk, f["peakq0__R__Bi__0.1"]))
    # peaks from original A
    ok = all(a[p] == a[s:t].max() and p == s + int(np.argmax(a[s:t]))
             for (s, t), p in zip(f["seg__R__Bi__0.1"].tolist(), f["peak__R__Bi__0.1"].tolist()))
    record(F, "peaks_from_original_A", ok)


def t_decisions():
    combos = list(itertools.product(*AP.R_ENUM.values()))
    got = {c: AP.r_decision(("ok", dict(zip(AP.R_ENUM, c))))[1] for c in combos}
    nz = {c: v for c, v in got.items() if v}
    ok = nz == {("match", "match", "no"): -1, ("mismatch", "mismatch", "yes"): 1} and len(combos) == 27
    record(F, "R_action_map_only_two_combos", ok, nz)
    bad = [None, ("invalid", None), ("no_http", None), ("timeout", None), ("other", None),
           ("ok", {"b1": "match", "b2": "match"}), ("ok", {"b1": "match", "b2": "match", "extra": "no", "x": 1}),
           ("ok", {"b1": "Match", "b2": "match", "extra": "no"}), ("ok", None)]
    record(F, "R_unsent_failed_invalid_zero", all(AP.r_decision(b)[1] == 0 for b in bad),
           [AP.r_decision(b)[:2] for b in bad])
    ids = ["b1", "b2"]
    cases = {("b1", "yes"): "b1", ("b2", "yes"): "b2", ("b1", "no"): None, ("b1", "unsure"): None, ("none", "no"): None,
             ("unsure", "yes"): None, ("b3", "yes"): "invalid", ("A", "yes"): "invalid", ("none", "maybe"): "invalid"}
    ok = True
    for (ch, rc), exp in cases.items():
        st, got, _ = AP.p_decision(("ok", {"choice": ch, "recovery": rc}), ids)
        ok &= (st == "invalid_schema") if exp == "invalid" else (got == exp)
    ok &= AP.p_decision(None, ids)[1] is None and AP.p_decision(("timeout", None), ids)[1] is None
    ok &= AP.p_decision(("ok", {"choice": "b1", "recovery": "yes", "extra": 1}), ids)[0] == "invalid_schema"
    record(F, "P_action_map_shown_id_and_recovery_yes", ok)


def t_load_answers():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "a.csv"
        p.write_text('question_id,variant,status,parsed\nR/k/1,main,ok,"{""b1"":""match"",""b2"":""match"",""extra"":""no""}"\n'
                     'P/k/0,main,timeout,\n')
        a = AP.load_answers(p)
        ok = a[("R/k/1", "main")] == ("ok", {"b1": "match", "b2": "match", "extra": "no"}) and a[("P/k/0", "main")] == ("timeout", None)
        p.write_text("question_id,variant,status,b1,b2,extra,choice,recovery\nR/k/1,main,ok,mismatch,mismatch,yes,,\n"
                     "P/k/0,main,abstain_valid,,,,unsure,unsure\n")
        a = AP.load_answers(p)
        ok &= a[("R/k/1", "main")][1] == {"b1": "mismatch", "b2": "mismatch", "extra": "yes"} and \
            a[("P/k/0", "main")][1] == {"choice": "unsure", "recovery": "unsure"}
        # agent VM's answers_index.csv layout (parse.INDEX_COLS): per-field columns, no `parsed`
        cols = ("task question_id variant cache_key attempts final_attempt status detail http_status b1 b2 extra e "
                "consistent choice recovery add_t id_map image_sha256").split()
        rows = [dict(task="R", question_id="R/k/1", variant="far", status="ok", b1="match", b2="match", extra="no"),
                dict(task="R", question_id="R/k/2", variant="main", status="invalid"),
                dict(task="P", question_id="P/k/0", variant="main", status="ok", choice="b2", recovery="yes")]
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, cols, lineterminator="\n")
            w.writeheader()
            for r in rows:
                w.writerow({c: r.get(c, "") for c in cols})
        a = AP.load_answers(p)
        ok &= AP.r_decision(a[("R/k/1", "far")])[1] == -1 and AP.r_decision(a[("R/k/2", "main")])[:2] == ("invalid", 0)
        ok &= AP.p_decision(a[("P/k/0", "main")], ["b1", "b2"])[1] == "b2"
        errs = 0
        for body in ("question_id,variant,status,parsed\nR/k/1,main,ok,\nR/k/1,main,ok,\n",
                     "question_id,variant,status,parsed\nR/k/1,main,weird,\n"):
            p.write_text(body)
            try:
                AP.load_answers(p)
            except ValueError:
                errs += 1
        record(F, "answers_reader_columns_duplicates_unknown_status", ok and errs == 2)


def fake_n0(a, segs_bi01=None):
    n0 = C.curves(NF, a)
    if segs_bi01 is not None:                 # override for direct V/P unit tests
        n0["seg__Bi__0.1"] = np.asarray(segs_bi01, np.int64).reshape(-1, 2)
        n0["peak__Bi__0.1"] = np.asarray([s + int(np.argmax(a[s:e])) for s, e in segs_bi01], np.int64)
    return n0


def t_veto():
    T = 600
    a = np.zeros(T)
    a[130] = 1
    n0 = fake_n0(a, [(125, 170), (170, 200), (230, 250), (400, 430)])
    n0["H__Bi"] = np.zeros(T)
    n0["H__Bi"][125:170] = 1.0
    n0["H__Bi"][170:200] = 0.5
    n0["H__Bi"][230:250] = 0.7
    n0["H__Bi"][400:430] = 0.6
    n0["thr__Bi__0.01"] = np.float64(0.9)     # segment 0 touches the 0.01 mask
    e = np.zeros(10, np.int8)
    e[[2, 3]] = -1                            # tiles 2,3 = [120,240): segments 0,1 fully, segment 2 half
    rev = np.zeros(10, bool)
    rev[[2, 3, 4, 6, 7]] = True               # 4 = [240,300) reviewed with e=0; 6,7 = [360,480)
    vp, vu, vc, rows = AP.veto(n0, e, rev)
    ok = vu.tolist() == [0, 1] and vp.tolist() == [1] and 2 not in vu.tolist()
    ok &= [r["population"] for r in rows] == [0, 1, 1, 1] and len(vc) == len(vp) and vc.tolist() == [1]
    record(F, "V_whole_segment_only_protection_half_reviewed", ok, rows)
    e2 = e.copy()
    e2[[6, 7]] = -1
    vp, vu, vc, rows = AP.veto(n0, e2, rev)
    record(F, "V_ctrl_equal_count_lowest_maxH", vp.tolist() == [1, 3] and vc.tolist() == [1, 3] and len(vc) == 2, rows)
    e3 = np.zeros(10, np.int8)
    vp, vu, vc, _ = AP.veto(n0, e3, rev)
    record(F, "V_zero_deletions", len(vp) == len(vu) == len(vc) == 0)


def p_setup():
    T = 1200
    a = np.zeros(T)
    segs = [(100, 160), (300, 360), (500, 560), (700, 760)]
    for s, e in segs:
        a[s + 10] = 10
    a[125], a[140] = 6, 5                    # seg 0: two candidates (same event if truth says so)
    a[320] = 7                               # seg 1: one candidate
    a[515], a[530], a[545] = 3, 8, 3         # seg 2: three
    n0 = fake_n0(a, segs)
    qs, _ = PR.p_questions("T-dev-0000000a", a, n0["seg__Bi__0.1"], n0["peak__Bi__0.1"], {})
    return a, n0, qs


def t_p():
    a, n0, qs = p_setup()
    ans = {}
    for q in qs:
        if q["alarm_id"] == 0:               # chooses the lower candidate (not the top)
            cid = [i for i, t in q["id_map"].items() if t == 140][0]
            ans[(q["question_id"], "main")] = ("ok", {"choice": cid, "recovery": "yes"})
        if q["alarm_id"] == 1:
            ans[(q["question_id"], "main")] = ("ok", {"choice": "none", "recovery": "no"})
        if q["alarm_id"] == 2:
            ans[(q["question_id"], "main")] = ("timeout", None)
    add, rows = AP.p_methods(n0, qs, ans)
    nP = (add["P"] >= 0).sum()
    ok = add["P"].tolist() == [140, -1, -1, -1] and add["P_all"].tolist() == [125, 320, 530, -1]
    ok &= add["P_same"].tolist() == [125, -1, -1, -1]
    ok &= ((add["P_same"] >= 0) == (add["P"] >= 0)).all() and (add["P_count"] >= 0).sum() == nP
    ok &= add["P_count"].tolist() == [-1, -1, 530, -1]          # highest top-candidate A among sendable segments
    pk = AP.marked(n0, add["P"])
    ok &= set(n0["peak__Bi__0.1"].tolist()) <= set(pk.tolist()) and len(pk) == 5
    record(F, "P_add_one_anchor_kept_controls", bool(ok), dict(add={k: v.tolist() for k, v in add.items()}))
    # all wrong / anchor already hit / ID reorder: the ID map is fixed per question, decisions map through it
    for q in qs:
        rev = {t: i for i, t in q["id_map"].items()}
        assert all(q["id_map"][rev[t]] == t for t in q["cands"])
    record(F, "P_id_map_roundtrip", True)
    # each segment at most one addition; addition legal (one of its candidates)
    ok = all((add["P"][q["alarm_id"]] in q["cands"]) or add["P"][q["alarm_id"]] == -1 for q in qs)
    record(F, "P_at_most_one_legal", ok)
    # H, segments unchanged by P: apply_file keeps N0 fields; checked in integration


def integration():
    """Tiny end-to-end on a temporary stage: fake N0 -> queue -> fake answers -> apply -> SEAL."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        rng = np.random.default_rng(17)
        keys = [f"T-dev-{i:08x}" for i in range(4)]
        n0dir = tmp / "private" / "n0" / "dev"
        n0dir.mkdir(parents=True)
        xs = tmp / "x"
        xs.mkdir()
        files = {}
        for i, k in enumerate(keys):
            T = (3600, 3617, 3659, 600)[i]
            a = np.abs(rng.standard_normal(T))
            a[rng.integers(0, T, 8)] += 5
            np.save(xs / (k + ".npy"), rng.standard_normal(T))
            C.atomic_npz(n0dir / (k + ".npz"), C.curves(NF, a))
            files[f"n0/dev/{k}.npz"] = C.sha_file(n0dir / (k + ".npz"))
        C.atomic_bytes(n0dir / "SEAL.json", C.dump(dict(files=files)))
        R, P, far, rows = PR.build("dev", keys, n0dir, lambda k: ("x", xs / (k + ".npy")), None, True)
        qdir = tmp / "private" / "queue" / "dev"
        PR.write_queue("dev", qdir, R, P, far, rows, dict(keys=len(keys)))
        combos = [{"b1": "match", "b2": "match", "extra": "no"}, {"b1": "mismatch", "b2": "mismatch", "extra": "yes"},
                  {"b1": "match", "b2": "mismatch", "extra": "unsure"}]
        lines = [["question_id", "variant", "status", "parsed"]]
        for n, q in enumerate(R):
            if n % 5 == 4:
                continue                                              # unsent
            st = "timeout" if n % 7 == 6 else "ok"
            lines.append([q["question_id"], "main", st, json.dumps(combos[n % 3]) if st == "ok" else ""])
        for n, q in enumerate(far):
            lines.append([q["question_id"], "far", "ok", json.dumps(combos[(n + 1) % 3])])
        for n, q in enumerate(P):
            ch = q["ids"][0] if n % 2 == 0 else "none"
            lines.append([q["question_id"], "main", "ok", json.dumps({"choice": ch, "recovery": "yes" if n % 2 == 0 else "no"})])
        lines.append(["FR-dev-00000001", "main", "ok", json.dumps(combos[0])])   # fixed questions are ignored
        ap = tmp / "answers_index.csv"
        with open(ap, "w", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows(lines)
        outd = tmp / "private" / "pred" / "dev"
        s = AP.run_stage("dev", keys, n0dir, qdir, ap, outd, True)
        ok = True
        det = {}
        for k in keys:
            n0 = C.load_npz(n0dir / (k + ".npz"))
            pr = C.load_npz(outd / (k + ".npz"))
            fa = C.load_npz(outd / "far" / (k + ".npz"))
            ok &= all(np.array_equal(pr[f"H__N0__{d}"], n0["H__" + d]) for d in C.DIRECTIONS)
            ok &= all(np.array_equal(pr[f"seg__N0__{d}__{s_}"], n0[f"seg__{d}__{s_}"]) for d in C.DIRECTIONS for s_ in ("0.1", "0.01", "0.001"))
            # outside changed tiles H identical for every method
            for m in AP.METHODS[1:]:
                e = pr["e__" + m]
                mask = np.zeros(int(n0["T"]), bool)
                for j in np.flatnonzero(e):
                    mask[60 * j:60 * j + 60] = True
                ok &= all(np.array_equal(pr[f"H__{m}__{d}"][~mask], n0["H__" + d][~mask]) for d in C.DIRECTIONS)
                ok &= set(np.flatnonzero(e).tolist()) <= set(pr["tiles_sendable"].tolist())
            # R_down / R_up partition, R_perm same multiset
            eR = pr["e__R"]
            ok &= np.array_equal(pr["e__R_down"] + pr["e__R_up"], eR)
            ok &= sorted(pr["e__R_perm"][pr["tiles_sendable"]].tolist()) == sorted(eR[pr["tiles_sendable"]].tolist())
            # far files only touch far tiles; near equals R there
            ok &= set(np.flatnonzero(fa["e__R_near"]).tolist()) <= set(fa["tiles_far"].tolist())
            ok &= np.array_equal(fa["e__R_near"][fa["tiles_far"]], eR[fa["tiles_far"]])
            # P: anchors kept, <= 1 per segment, P_same == P per segment
            ok &= set(n0["peak__Bi__0.1"].tolist()) <= set(pr["peaks__P"].tolist())
            ok &= np.array_equal(pr["padd__P"] >= 0, pr["padd__P_same"] >= 0)
            ok &= (pr["padd__P_count"] >= 0).sum() == (pr["padd__P"] >= 0).sum()
            det[k] = dict(T=int(n0["T"]), sendable=len(pr["tiles_sendable"]))
        nR = len(R)
        rows_R = list(csv.DictReader(open(outd / "actions_R.csv")))
        ok &= len(rows_R) == nR and sum(r["status"] == "unsent" for r in rows_R) > 0 and \
            sum(r["status"] == "timeout" for r in rows_R) > 0
        modes = {oct(os.stat(p).st_mode & 0o777) for p in outd.rglob("*") if p.is_file()}
        ok &= modes == {"0o400"} and bool(C.check_seal(outd / "SEAL.json", outd))
        det["counts"] = s["counts"]
        record(F, "integration_tiny_stage", bool(ok), det)
        try:
            AP.run_stage("dev", keys, n0dir, qdir, ap, outd, True)
            again = False
        except FileExistsError:
            again = True
        record(F, "pred_seal_refuses_rerun", again)
        # stray answer for an unknown question must abort (cross-task / cache mixing)
        with open(ap, "a") as f:
            f.write("R/T-dev-ffffffff/3,main,ok,\n")
        try:
            AP.run_stage("dev", keys, n0dir, qdir, ap, tmp / "p2", True)
            stray = False
        except ValueError:
            stray = True
        record(F, "stray_answers_abort", stray)


def t_perm_vit():
    T = 1200
    a = np.zeros(T)
    q = dict(middle=[600, 660], ref_tiles=[7, 13])
    for (c, r1, r2), exp in (((5, 1, 2), 1), ((1, 5, 2), -1), ((3, 3, 1), 0), ((3, 1, 3), 0), ((3, 5, 1), 0), ((2, 2, 2), 0)):
        a[:] = 0
        a[630], a[450], a[810] = c, r1, r2
        a[a == 0] = -1
        ok = AP.r_vit(a, q) == exp
        if not ok:
            break
    record(F, "R_vit_strict_both", ok)
    # R_perm via apply_file on a fake queue: cyclic shift backwards by one over sorted j; single tile flag
    a = np.abs(np.random.default_rng(2).standard_normal(1800))
    n0 = C.curves(NF, a)
    rq = [dict(question_id=f"R/k/{j}", j=j, middle=[60 * j, 60 * j + 60], ref_tiles=[j - 3 if j >= 4 else j + 3, j + 6])
          for j in (5, 9, 12)]
    ans = {("R/k/5", "main"): ("ok", {"b1": "match", "b2": "match", "extra": "no"}),
           ("R/k/9", "main"): ("ok", {"b1": "mismatch", "b2": "mismatch", "extra": "yes"})}
    out, _, t = AP.apply_file(NF, "k", n0, rq, [], [], ans, False)
    ok = out["e__R"][[5, 9, 12]].tolist() == [-1, 1, 0] and out["e__R_perm"][[5, 9, 12]].tolist() == [0, -1, 1]
    out1, _, _ = AP.apply_file(NF, "k", n0, rq[:1], [], [], ans, False)
    ok &= bool(out1["perm_no_discrimination"]) and out1["e__R_perm"][5] == -1 and not bool(out["perm_no_discrimination"])
    record(F, "R_perm_cyclic_single_flag", ok, dict(e=out["e__R"][[5, 9, 12]].tolist(), p=out["e__R_perm"][[5, 9, 12]].tolist()))
    # no questions at all: file still produces N0-identical curves for every method
    out0, _, _ = AP.apply_file(NF, "k", n0, [], [], [], {}, False)
    ok = all(np.array_equal(out0[f"H__{m}__{d}"], n0["H__" + d]) for m in AP.METHODS for d in C.DIRECTIONS)
    record(F, "no_questions_file_equals_N0", ok)


def main():
    t_ramp()
    t_bump()
    t_threshold_recompute()
    t_decisions()
    t_load_answers()
    t_veto()
    t_p()
    t_perm_vit()
    integration()
    finish()


if __name__ == "__main__":
    main()
