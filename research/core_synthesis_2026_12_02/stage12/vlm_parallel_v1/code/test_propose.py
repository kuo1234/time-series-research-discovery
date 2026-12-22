"""Tests for propose.py (RUN.md section 5). CPU only, no real data.

    set -a; . $VWORK/env.sh; set +a; CUDA_VISIBLE_DEVICES='' $PY -B test_propose.py
"""

import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vp_common as C
import propose as PR
from vp_testlib import record, finish

F = "test_propose.py"


def literal_tiles(T):
    return [(j, 60 * j, min(T, 60 * j + 60)) for j in range((T + 59) // 60)]


def t_tiles():
    for T in (60, 61, 119, 120, 3600, 3617, 3659):
        tl = PR.tiles(T)
        ok = tl == literal_tiles(T) and tl[-1][2] == T and all(b - a == 60 for _, a, b in tl[:-1])
        rng = np.random.default_rng(T)
        a = rng.random(T)
        a[-1] = 100.0                                   # extreme peak in the (maybe incomplete) last tile
        sel = PR.select_tiles("T-dev-00000000", a, T)
        js = [j for j, _, _ in sel]
        full = [j for j, s, e in tl if e - s == 60]
        ok2 = all(j in full for j in js) and len(js) == len(set(js)) <= 8
        if T % 60:
            ok2 &= (len(tl) - 1) not in js
        else:
            ok2 &= js[0] == len(tl) - 1                 # extreme peak tile ranked first when complete
        record(F, "tiles_and_selection_T", ok and ok2, dict(T=T, sel=sel))


def t_rank_rules():
    T = 60 * 20
    a = np.zeros(T)
    for j, v in enumerate([5, 1, 9, 9, 3, 7, 2, 8, 0, 4, 6, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 0.5]):
        a[60 * j + 30] = v
    rank = PR.tile_rank(a, T)
    exp = sorted(range(20), key=lambda j: (-a[60 * j:60 * j + 60].max(), j))
    sel = PR.select_tiles("T-dev-0000abcd", a, T)
    top = [j for j, n, _ in sel if n == "top"]
    rest = rank[4:]
    h = math.ceil(len(rest) / 2)
    up = sorted(rest[:h], key=lambda j: (C.sha_key(f"R|T-dev-0000abcd|{j}|62101"), j))[:2]
    lo = sorted(rest[h:], key=lambda j: (C.sha_key(f"R|T-dev-0000abcd|{j}|62101"), j))[:2]
    ok = rank == exp and top == rank[:4] and top[:2] == [2, 3] and \
        [j for j, n, _ in sel if n == "upper"] == up and [j for j, n, _ in sel if n == "lower"] == lo
    record(F, "rank_ties_early_top4_halves_sha", ok, dict(sel=sel))
    # SHA string format: ASCII, no leading zeros
    ok = C.sha_key("R|k|7|62101") == int(__import__("hashlib").sha256(b"R|k|7|62101").hexdigest(), 16)
    record(F, "sha_key_ascii_bigendian", ok)
    # constant A: ties -> earliest tiles on top
    a = np.full(T, 0.3)
    sel = PR.select_tiles("T-dev-00000001", a, T)
    record(F, "constant_A_ties_earliest", [j for j, n, _ in sel if n == "top"] == [0, 1, 2, 3], sel)
    # small files: fewer than 4 complete tiles, halves empty
    for T, n in ((60, 1), (119, 1), (240, 4), (300, 5), (330, 5)):
        sel = PR.select_tiles("k", np.arange(T, dtype=float), T)
        record(F, "short_file_selection", len(sel) == min(n, 8), dict(T=T, sel=sel))


def t_refs():
    # touching allowed, overlap forbidden, both sides, ordering by centre distance then earlier
    T = 60 * 20
    prim, spare = PR.references(10, T)
    ok = prim == [7, 13] and spare == [4, 16]
    record(F, "refs_nearest_nonoverlap_touching", ok, dict(prim=prim, spare=spare))
    for j in range(20):
        prim, spare = PR.references(j, T)
        vs = [PR.view(i) for i in prim + spare]
        ok = all(v[0] >= 0 and v[1] <= T for v in vs) and not any(PR.overlap(v, PR.view(j)) for v in vs) and \
            not any(PR.overlap(vs[x], vs[y]) for x in range(len(vs)) for y in range(x))
        if not ok:
            break
    record(F, "refs_complete_disjoint_all_tiles", ok, dict(j=j))
    prim, spare = PR.references(0, T)                 # first tile: only right side
    record(F, "refs_first_tile", prim == [3, 6] and spare == [9, 12], dict(prim=prim, spare=spare))
    prim, spare = PR.references(19, T)                # last tile (target view runs past T)
    record(F, "refs_last_tile", prim == [16, 13] and spare == [10, 7], dict(prim=prim, spare=spare))
    # missing refs: T=300 -> complete views i=1..3; j=0 -> only i=3
    prim, spare = PR.references(0, 300)
    record(F, "refs_missing", prim == [3] and spare == [], dict(prim=prim))
    T = 300
    a = np.random.default_rng(1).random(T)
    qs, rows = PR.r_questions("k", a, T, {})
    nr = [r for r in rows if r["reason"] == "no_refs"]
    record(F, "no_refs_not_sendable_but_listed", len(qs) == 0 and len(nr) == 5 and len(rows) == 5, rows)
    qs, rows = PR.r_questions("k", np.zeros(60), 60, {})
    record(F, "single_tile_file", qs == [] and len(rows) == 1 and rows[0]["reason"] == "no_refs", rows)
    qs, rows = PR.r_questions("k", np.zeros(59), 59, {})
    record(F, "incomplete_only_file", qs == [] and rows[0]["reason"] == "incomplete_tile", rows)
    # refs touching the query view exactly on both sides (half-open: touching is not overlap)
    prim, spare = PR.references(4, 600)
    record(F, "refs_touch_both_sides", prim == [1, 7] and spare == [] and PR.view(1)[1] == PR.view(4)[0]
           and PR.view(7)[0] == PR.view(4)[1], dict(prim=prim, spare=spare))


def t_order_far():
    T = 3600
    a = np.random.default_rng(5).random(T)
    qs, rows = PR.r_questions("T-dev-12345678", a, T, {})
    ok = True
    for q in qs:
        swap = __import__("hashlib").sha256(f"order|T-dev-12345678|{q['j']}|62101".encode()).digest()[0] % 2 == 1
        exp = (q["ref_tiles"][::-1] if swap else q["ref_tiles"])
        ok &= [q["B1_tile"], q["B2_tile"]] == exp and q["order_swap"] == swap and q["question_id"] == f"R/T-dev-12345678/{q['j']}"
        ok &= q["middle"] == [60 * q["j"], 60 * q["j"] + 60] and q["view"] == [60 * q["j"] - 60, 60 * q["j"] + 120]
    record(F, "order_flag_display_qid", ok and len(qs) == 8, len(qs))
    many = []
    for i in range(12):
        a = np.random.default_rng(100 + i).random(T)
        many += PR.r_questions(f"T-dev-{i:08x}", a, T, {})[0]
    far = PR.far_subset(many)
    el = [q for q in many if q["far_eligible"]]
    exp = sorted(el, key=lambda q: (C.sha_key(f"far|{q['question_id']}|62101"), q["question_id"]))[:64]
    ok = [q["question_id"] for q in far] == [q["question_id"] for q in exp] and len(far) == 64 and \
        all(q["variant"] == "far" and sorted([q["B1_tile"], q["B2_tile"]]) == sorted(q["spare_tiles"]) for q in far)
    record(F, "far_subset_sha_top64_spares", ok, dict(n=len(far), eligible=len(el)))


def t_p():
    a = np.array([0, 1, 1, 0, 3, 0, 5, 5, 2, 9, 4, 4, 4, 1, 2.0])
    lm = PR.local_maxima(a, 0, len(a))
    record(F, "p_localmax_plateau_earliest_tails", lm == [1, 4, 6, 9, 14], lm)
    lm = PR.local_maxima(a, 2, 9)                      # segment edges: outside = -inf
    record(F, "p_localmax_segment_edges", lm == [2, 4, 6], lm)
    # candidates: height desc / time asc, distance >= 2 from p and chosen, <= 96 from p, <= 3
    T = 400
    a = np.zeros(T)
    p = 150
    a[p] = 10
    for t, v in ((152, 9), (148, 9), (154, 8.5), (40, 9.5), (300, 9.9), (160, 7), (170, 6)):
        a[t] = v
    c = PR.p_candidates(a, 0, T, p)
    record(F, "p_candidates_order_dist_cap", c == [148, 152, 154], c)
    a2 = a.copy()
    a2[151] = 9.5                                      # now 151 (dist 1 from p) is a max? its neighbour 150 is higher -> no
    record(F, "p_distance_one_never_candidate", 151 not in PR.p_candidates(a2, 0, T, p), PR.p_candidates(a2, 0, T, p))
    # explicit distance-1 via plateau: 2-point plateau keeps only earliest
    a3 = np.zeros(20); a3[5] = 5; a3[10] = 4; a3[11] = 4
    record(F, "p_plateau_two_points", PR.p_candidates(a3, 0, 20, 5) == [10], PR.p_candidates(a3, 0, 20, 5))
    a4 = np.zeros(300); a4[0] = 5; a4[97] = 4; a4[96] = 0; a4[99] = 3
    record(F, "p_maxdist_96", PR.p_candidates(a4, 0, 300, 0) == [], PR.p_candidates(a4, 0, 300, 0))
    a4[96] = 3.5; a4[97] = 0
    record(F, "p_maxdist_96_inclusive", PR.p_candidates(a4, 0, 300, 0) == [96], PR.p_candidates(a4, 0, 300, 0))
    # ID map: SHA order, independent of candidate list order; re-keying reorders
    m1 = PR.id_map("T-dev-00000001", 3, [10, 20, 30])
    m2 = PR.id_map("T-dev-00000001", 3, [30, 10, 20])
    exp = sorted([10, 20, 30], key=lambda t: C.sha_key(f"id|T-dev-00000001|3|{t}|62101"))
    maps = {tuple(PR.id_map(f"T-dev-{i:08x}", 0, [10, 20, 30]).values()) for i in range(30)}
    record(F, "p_id_map_sha", m1 == m2 and list(m1.values()) == exp and list(m1) == ["b1", "b2", "b3"] and len(maps) > 1,
           dict(m1=m1, distinct=len(maps)))
    # segments: <= 4 per file by SHA; no-candidate and single-candidate segments
    T = 2000
    a = np.zeros(T)
    segs, peaks = [], []
    for k in range(7):
        s = 100 + 250 * k
        e = s + 40
        a[s + 5] = 10
        if k != 2:
            a[s + 20] = 5
        if k == 4:
            a[s + 30] = 4
        segs.append((s, e))
        peaks.append(s + 5)
    qs, rows = PR.p_questions("T-dev-00000009", a, np.array(segs), np.array(peaks), {})
    withc = [k for k in range(7) if k != 2]
    exp = sorted(withc, key=lambda k: (C.sha_key(f"P|T-dev-00000009|{k}|62101"), k))[:4]
    ok = sorted(q["alarm_id"] for q in qs) == sorted(exp) and len(rows) == 7 and rows[2]["reason"] == "no_candidates" \
        and all(q["question_id"] == f"P/T-dev-00000009/{q['alarm_id']}" for q in qs)
    ok &= all(q["anchor"] == peaks[q["alarm_id"]] and q["anchor"] not in q["cands"] for q in qs)
    record(F, "p_segments_sha_max4_rows", ok, dict(q=[q["alarm_id"] for q in qs], exp=exp))
    qs, rows = PR.p_questions("k", a, np.zeros((0, 2), np.int64), np.zeros(0, np.int64), {})
    record(F, "p_no_alarms", qs == [] and rows == [])
    # single-point segment
    qs, rows = PR.p_questions("k", a, np.array([[105, 106]]), np.array([105]), {})
    record(F, "p_single_point_segment", qs == [] and rows[0]["reason"] == "no_candidates")


def make_stage(tmp, keys, rng, truth=True):
    n0 = tmp / "n0"
    xs = tmp / "x"
    for d in (n0, xs, tmp / "truth"):
        d.mkdir(parents=True, exist_ok=True)
    nf = C.load_nf()
    for k in keys:
        T = 3600 + int(rng.integers(0, 60))
        x = rng.standard_normal(T)
        a = np.abs(rng.standard_normal(T))
        a[rng.integers(0, T, 6)] += 6
        np.save(xs / (k + ".npy"), x)
        C.atomic_npz(n0 / (k + ".npz"), C.curves(nf, a))
        if truth:
            np.save(tmp / "truth" / (k + ".npy"), (rng.random(T) < 0.01).astype(np.int8))
    return n0, xs


def t_build_invariance():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        keys = [f"T-dev-{i:08x}" for i in (3, 1, 2)]
        n0, xs = make_stage(tmp, keys, np.random.default_rng(7))
        b1 = PR.build("dev", keys, n0, lambda k: (f"inputs/synth/dev/T/{k}.npy", xs / (k + ".npy")), None, True)
        # shuffle / replace the truth and rename an unrelated "source name" file: no effect
        for k in keys:
            np.save(tmp / "truth" / (k + ".npy"), np.zeros(10, np.int8))
        (tmp / "names.txt").write_text("YAHOO\nNAB\n")
        b2 = PR.build("dev", keys, n0, lambda k: (f"inputs/synth/dev/T/{k}.npy", xs / (k + ".npy")), None, True)
        same = all(PR.jsonl(x) == PR.jsonl(y) for x, y in zip(b1[:3], b2[:3])) and PR.pool_csv(b1[3]) == PR.pool_csv(b2[3])
        record(F, "labels_names_do_not_change_proposals", same)
        # key order independence of per-key questions
        b3 = PR.build("dev", sorted(keys), n0, lambda k: (f"inputs/synth/dev/T/{k}.npy", xs / (k + ".npy")), None, True)
        record(F, "key_order_independent_questions",
               sorted(PR.jsonl([q]) for q in b1[0]) == sorted(PR.jsonl([q]) for q in b3[0]))
        R, P, far, rows = b1
        s = PR.write_queue("dev", tmp / "queue", R, P, far, rows, dict(keys=len(keys)))
        modes = {n: oct(os.stat(tmp / "queue" / n).st_mode & 0o777) for n in s["files"]}
        try:
            PR.write_queue("dev", tmp / "queue", R, P, far, rows, dict(keys=len(keys)))
            again = False
        except FileExistsError:
            again = True
        ok = again and all(m == "0o400" for m in modes.values()) and C.check_seal(tmp / "queue" / "QUEUE_SEAL.json", tmp / "queue")
        ok = bool(ok) and all("question_id" in q and q["prompt_version"] for q in R + P)
        record(F, "queue_sealed_immutable", ok, dict(modes=modes, counts=s["counts"]))
        txt = (tmp / "queue" / "R.jsonl").read_text() + (tmp / "queue" / "P.jsonl").read_text()
        record(F, "queue_has_no_host_paths", "/home" not in txt and str(tmp) not in txt)


def t_static():
    """Prediction-side code must not reference truth, names or CLIP results."""
    bad = re.compile(r"truth|answers_FR|answers_FP|events_T|manifest|generator\.json|private/synth|"
                     r"clip-ctx|CLIP_CODE|tr_|1st_|roster|label", re.I)
    import ast
    hits = {}
    for f in ("n0.py", "propose.py", "apply.py", "vp_common.py"):
        tree = ast.parse((HERE / f).read_text())
        docs = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and node.body and \
                    isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
                docs.add(id(node.body[0].value))
        for node in ast.walk(tree):
            txt = None
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs:
                txt = node.value
            elif isinstance(node, ast.Name):
                txt = node.id
            elif isinstance(node, ast.Attribute):
                txt = node.attr
            if txt and bad.search(txt):
                hits.setdefault(f, []).append((node.lineno, txt[:60]))
    record(F, "no_truth_name_or_clip_access_in_prediction_code", not hits, hits)


def t_renderer_rules():
    """Cross-agent check: VM's render.py applies the same SHA rules to the queue records."""
    if not (HERE / "render.py").exists():
        record(F, "renderer_sha_rules_agree", True, "render.py absent: skipped")
        return
    import render
    ok = True
    for i in range(200):
        key = f"T-dev-{i:08x}"
        for j in range(0, 60, 7):
            ok &= render.order_swap(key, j) == PR.order_swap(key, j)
        c = [10 + i, 40 + i, 77 + i][: 1 + i % 3]
        ok &= render.id_map(key, i % 5, c) == PR.id_map(key, i % 5, c)
    record(F, "renderer_sha_rules_agree", ok)


def main():
    t_renderer_rules()
    t_tiles()
    t_rank_rules()
    t_refs()
    t_order_far()
    t_p()
    t_build_invariance()
    t_static()
    finish()


if __name__ == "__main__":
    main()
