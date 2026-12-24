"""Token-level and window/order tests for readout.py (IMPLEMENT.md section 5, rows 1-3).

    $PY -B test_readout.py [--device cuda]
Appends one JSON line per check to $WORK/logs/tests_A.jsonl (param, expected, observed, error, status).
Tokens are hand-made tensors; nothing here renders or encodes images.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import readout as ro

LOG = HERE.parent / "logs" / "tests_A.jsonl"
FAILS = []


def record(test, param, expected, observed, error=None, ok=None):
    ok = bool(ok)
    row = dict(utc=datetime.now(timezone.utc).isoformat(), file="test_readout.py", test=test, param=param,
               expected=expected, observed=observed, error=error, status="PASS" if ok else "FAIL")
    LOG.parent.mkdir(exist_ok=True)
    with LOG.open("a") as f:
        f.write(json.dumps(row, default=float) + "\n")
    print(row["status"], test, json.dumps(param, default=float), flush=True)
    if not ok:
        FAILS.append(test)


def flat(grid):
    """[N,15,15,C] (i=row, j=col) -> row-major [N,225,C]."""
    return grid.reshape(grid.shape[0], 225, -1)


def run_search(X, q, refs, dev, chunk=32):
    Xn = ro.unit(torch.as_tensor(X).to(dev))
    ridx = np.full((len(q), 16), -1)
    for a, r in enumerate(refs):
        ridx[a, :len(r)] = r
    return ro.search(Xn, q, ridx, chunk)


def t_values(dev):
    C = 8
    e0, e1 = np.eye(C, dtype=np.float32)[:2]
    X = np.zeros((4, 15, 15, C), np.float32)
    X[0], X[1], X[2], X[3] = e0 * 3, e0 * 0.5, e1 * 2, -e0
    res = run_search(flat(X), [0], [[1, 2, 3]], dev)
    cost = res["G"]["cost"][0, :, :].numpy()           # [j,3] sorted
    exp = np.array([0.0, 0.5, 1.0])
    err = float(np.abs(cost - exp).max())
    record("distance_same_orth_opposite", dict(C=C), exp.tolist(), cost[5].tolist(), err, err == 0.0)
    slots = res["G"]["slot"][0].numpy()
    record("distance_order_slots", {}, [0, 1, 2], slots[5].tolist(), None, (slots == [0, 1, 2]).all())
    # all-zero vector: normalised to 0 (eps), cosine 0 -> 0.5, no NaN
    X[1] = 0
    res = run_search(flat(X), [0], [[1, 2, 3]], dev)
    c = res["G"]["cost"][0, 5].numpy()
    record("zero_vector_no_nan", {}, "finite, zero ref -> 0.5", c.tolist(), None,
           np.isfinite(c).all() and 0.5 in c.tolist())


def t_centre_change(dev):
    rng = np.random.default_rng(1)
    X = rng.standard_normal((4, 15, 15, 16)).astype(np.float32)
    a = run_search(flat(X), [0], [[1, 2, 3]], dev)
    X2 = X.copy()
    X2[0, :, 7] = rng.standard_normal((15, 16))
    b = run_search(flat(X2), [0], [[1, 2, 3]], dev)
    j = 7 - 2
    same = all(torch.equal(a["C"][n][0, j], b["C"][n][0, j]) for n in ("slot", "k", "cost"))
    record("centre_change_C_selection_unchanged", dict(j=7), True, same, None, same)
    gch = not torch.equal(a["G"]["cost"][0, j], b["G"]["cost"][0, j])
    pch = not torch.equal(a["C"]["P"][0, j], b["C"]["P"][0, j])
    record("centre_change_G_and_centre_distance_change", dict(j=7), [True, True], [gch, pch], None, gch and pch)
    # direct: c(j=7,k;r) for every fixed (r,k) does not depend on query column 7
    sa, sb = ro.slow_query(flat(X), 0, [1, 2, 3]), ro.slow_query(flat(X2), 0, [1, 2, 3])
    ca = np.stack([sum(sa["D"][:, 7 + u, k + u] for u in ro.FLANK) for k in range(2, 13)])
    cb = np.stack([sum(sb["D"][:, 7 + u, k + u] for u in ro.FLANK) for k in range(2, 13)])
    ga, gb = sa["D"][:, 7, 2:13], sb["D"][:, 7, 2:13]
    ok = np.array_equal(ca, cb) and not np.array_equal(ga, gb)
    record("centre_change_all_rk_slow", dict(j=7), "c equal, g differs", [bool(np.array_equal(ca, cb)),
           bool(not np.array_equal(ga, gb))], float(np.abs(ca - cb).max()), ok)


def t_orientation(dev):
    rng = np.random.default_rng(2)
    C = 64
    X = rng.standard_normal((4, 15, 15, C)).astype(np.float32)
    v = rng.standard_normal((15, C)).astype(np.float32) * 10
    X[0, :, 5] = v                     # query column j=5 (all rows i)
    X[2, ::-1, 8] = v                  # reference slot 1, column k=8, rows flipped (max over h)
    res = run_search(flat(X), [0], [[1, 2, 3]], dev)
    j = 5 - 2
    got = (int(res["G"]["slot"][0, j, 0]), int(res["G"]["k"][0, j, 0]), float(res["G"]["cost"][0, j, 0]))
    ok = got[0] == 1 and got[1] == 8 and got[2] < 1e-6
    record("row_col_orientation", dict(q="i rows, j=5", r="h flipped, k=8"), [1, 8, "<1e-6"], got, got[2], ok)
    # the transposed layout must not match: put v in query ROW 5 instead
    Y = X.copy()
    Y[0, :, 5] = rng.standard_normal((15, C))
    Y[0, 5, :] = v
    res = run_search(flat(Y), [0], [[1, 2, 3]], dev)
    c = float(res["G"]["cost"][0, j, 0])
    record("row_col_orientation_transposed_no_match", {}, ">0.1", c, None, c > 0.1)


def t_flank_shared_shift(dev):
    """C uses one (r,k) for all four flank columns: build refs where each flank column alone
    is best matched by a different ref/shift and check the joint choice and its cost."""
    rng = np.random.default_rng(3)
    C = 32
    X = rng.standard_normal((5, 15, 15, C)).astype(np.float32)
    # ref 1 matches query flanks u=-2,-1 at shift k=j+1; ref 2 matches u=+1,+2 at k=j-1; ref 3 matches all 4 weakly
    j = 7
    for u in (-2, -1):
        X[1, :, j + u + 1] = X[0, :, j + u]
    for u in (1, 2):
        X[2, :, j + u - 1] = X[0, :, j + u]
    for u in (-2, -1, 1, 2):
        X[3, :, j + u] = X[0, :, j + u] + 0.9 * rng.standard_normal((15, C))
    res = run_search(flat(X), [0], [[1, 2, 3, 4]], dev)
    s = ro.slow_query(flat(X), 0, [1, 2, 3, 4])
    jj = j - 2
    r, k, cost = int(res["C"]["slot"][0, jj, 0]), int(res["C"]["k"][0, jj, 0]), float(res["C"]["cost"][0, jj, 0])
    joint = float(sum(float(s["D"][r, j + u, k + u]) for u in ro.FLANK) / 4)
    sel = s["sel"]["C"][jj][0]
    ok = (r == sel[3] and k == sel[2] and abs(cost - joint) <= 1e-6)
    record("flank_same_window_same_k", dict(j=j), dict(slot=sel[3], k=sel[2], cost=sel[0]),
           dict(slot=r, k=k, cost=cost), abs(cost - joint), ok)


def t_swap(dev):
    exp = [7, 8, 9, 10, 11, 12, 2, 3, 4, 5, 6]
    got = [int(ro.kprime(k)) for k in range(2, 13)]
    record("swap_kprime_map", dict(k=list(range(2, 13))), exp, got, None, got == exp)
    rng = np.random.default_rng(4)
    X = rng.standard_normal((6, 15, 15, 24)).astype(np.float32)
    res = run_search(flat(X), [0], [[1, 2, 3, 4, 5]], dev)
    s = ro.slow_query(flat(X), 0, [1, 2, 3, 4, 5])
    ok, err = True, 0.0
    for jj, j in enumerate(range(2, 13)):
        for t in range(3):
            r, k, kp = (int(res["S"][n][0, jj, t]) for n in ("slot", "k", "kprime"))
            ok &= (r, k) == (int(res["C"]["slot"][0, jj, t]), int(res["C"]["k"][0, jj, t])) and kp == ro.kprime(k)
        exp_P = np.mean([s["d"][sl[3], :, j, ro.kprime(sl[2])] for sl in s["sel"]["C"][jj]], 0)
        err = max(err, float(np.abs(res["S"]["P"][0, jj].numpy() - exp_P).max()))
    record("swap_reads_kprime_same_rk", {}, "S uses C's (r,k), reads k'", ok, err, ok and err <= 1e-6)


def t_references():
    cases = {}
    for W, w, n_exp, R_exp in [(1, 0, 0, []), (5, 0, 1, []), (5, 4, 1, []), (9, 0, 2, []), (9, 4, 2, []),
                               (13, 0, 3, [4, 8, 12]), (13, 6, 2, []), (13, 12, 3, [0, 4, 8]),
                               (14, 5, 3, [1, 9, 13]), (17, 8, 4, [0, 4, 12, 16]),
                               (65, 0, 16, list(range(4, 65, 4))),
                               (69, 0, 17, [list(range(4, 69, 4))[t * 16 // 15] for t in range(16)]),
                               (69, 68, 17, [list(range(0, 68, 4))[t * 16 // 15] for t in range(16)])]:
        n, R = ro.references(w, W)
        cases[f"W{W}_w{w}"] = (n == n_exp and R == R_exp, n, R)
    ok = all(v[0] for v in cases.values())
    record("references_n_0_1_2_3_16_17_first_mid_last", {k: v[1] for k, v in cases.items()}, "as listed",
           {k: v[2] for k, v in cases.items() if not v[0]}, None, ok)
    # every chosen reference is legal (start differs by a positive multiple of 240, no overlap), distinct
    bad = []
    for W in range(1, 90):
        for w in range(W):
            n, R = ro.references(w, W)
            if R and (len(set(R)) != len(R) or any(r == w or (r - w) % 4 or not 0 <= r < W for r in R)
                      or len(R) != min(n, 16) or R != sorted(R)):
                bad.append((W, w))
            if any(abs(60 * r - 60 * w) < 240 for r in R):
                bad.append((W, w, "overlap"))
    record("references_legal_distinct_no_overlap", dict(W="1..89 all w"), [], bad[:5], None, not bad)
    adj = 4 in ro.references(0, 13)[1]
    record("references_adjacent_allowed", dict(s=0, ref_start=240), True, adj, None, adj)


def t_ties(dev):
    X = np.ones((13, 225, 8), np.float32)           # duplicate fragments: every cost equal
    r = ro.series(X, dev)
    q = 0
    st, k = r["start"]["C"][q], r["k"]["C"][q]
    ok = (st == np.array([240, 480, 720])).all() and (k == 2).all()
    record("equal_costs_smaller_start_then_k", dict(W=13, q=0), dict(start=[240, 480, 720], k=2),
           dict(start=st[0].tolist(), k=sorted(set(k.ravel().tolist()))), None, ok)
    rng = np.random.default_rng(5)
    Y = rng.standard_normal((21, 225, 16)).astype(np.float32)
    Y[9] = Y[5]                                     # duplicate references for query 1
    Y[13] = Y[5]
    r = ro.series(Y, dev)
    s = r["start"]["G"][1]
    dup = [tuple(x) for x in s]                    # per centre column j: the three starts
    ok = all(len(set(t)) == 3 for t in dup)
    # where the duplicates win, the earlier start comes first
    ok2 = all([v for v in t if v in (300, 540, 780)] == sorted(v for v in t if v in (300, 540, 780)) for t in dup)
    record("duplicate_fragments_distinct_and_ordered", dict(W=21, q=1), "3 distinct, ties by start",
           dict(first=dup[:3]), None, ok and ok2)


def t_chunk(dev):
    rng = np.random.default_rng(6)
    X = rng.standard_normal((41, 225, 32)).astype(np.float32)
    outs = {c: ro.series(X, dev, chunk=c) for c in (1, 3, 7, 32, 64)}
    ref = outs[32]
    same_idx = all(np.array_equal(o["start"][x], ref["start"][x]) and np.array_equal(o["k"][x], ref["k"][x])
                   for o in outs.values() for x in "GC")
    err = max(float(np.nanmax(np.abs(o["P_new"][m] - ref["P_new"][m]))) for o in outs.values() for m in ro.METHODS)
    bit = all(np.array_equal(o["P_new"][m], ref["P_new"][m], equal_nan=True) for o in outs.values() for m in ro.METHODS)
    record("chunk_order_invariance", dict(W=41, chunks=[1, 3, 7, 32, 64]), "identical indices, |dP|<=1e-6",
           dict(identical_indices=same_idx, bitwise=bit), err, same_idx and err <= 1e-6)
    perm = rng.permutation(np.flatnonzero(ref["valid"]))
    Xn = ro.unit(torch.as_tensor(X).to(dev))
    res = ro.search(Xn, perm, ref["refs"][perm], 5)
    st = 60 * np.take_along_axis(ref["refs"][perm][:, None, :], res["C"]["slot"].numpy().reshape(len(perm), 1, -1), 2).reshape(len(perm), 11, 3)
    ok = np.array_equal(st, ref["start"]["C"][perm])
    record("query_order_invariance", dict(order="random permutation", chunk=5), True, bool(ok), None, ok)


def t_slow(dev):
    rng = np.random.default_rng(7)
    for C, W, qs in ((896, 21, [0, 6, 20]), (48, 69, [0, 34, 68])):
        X = rng.standard_normal((W, 225, C)).astype(np.float32)
        X[3] += 0.5 * X[0]                         # some structure so costs differ more
        r = ro.series(X, dev)
        err, same = 0.0, True
        for q in qs:
            n, R = ro.references(q, W)
            s = ro.slow_query(X, q, R, [60 * v for v in R])
            for x in "GC":
                for jj in range(11):
                    exp = [(sel[1], sel[2]) for sel in s["sel"][x][jj]]
                    got = list(zip(r["start"][x][q, jj].tolist(), r["k"][x][q, jj].tolist()))
                    same &= exp == got
                    err = max(err, float(np.abs(np.array([sel[0] for sel in s["sel"][x][jj]]) - r["cost"][x][q, jj]).max()))
            for m, x in zip(ro.METHODS, "GCS"):
                err = max(err, float(np.abs(r["P_new"][m][q][:, 2:13] - s["P"][x]).max()))
        record("chunked_vs_slow", dict(C=C, W=W, queries=qs, device=dev), "identical (start,k); max|diff|<=1e-6",
               dict(identical=same), err, same and err <= 1e-6)


def t_mix_edges():
    rng = np.random.default_rng(8)
    W = 9
    p = torch.as_tensor(rng.random((W, 225)).astype(np.float32))
    Pn = np.full((W, 15, 15), np.nan, np.float32)
    Pn[:, :, 2:13] = rng.random((W, 15, 11))
    valid = np.array([True, False] * 4 + [True])
    mx = ro.mix(p, Pn, valid).view(W, 15, 15)
    pv = p.view(W, 15, 15)
    edges = torch.equal(mx[:, :, [0, 1, 13, 14]], pv[:, :, [0, 1, 13, 14]])
    fb = torch.equal(mx[~torch.as_tensor(valid)], pv[~torch.as_tensor(valid)])
    exp = 0.5 * pv[valid][:, :, 2:13] + 0.5 * torch.as_tensor(Pn[valid][:, :, 2:13])
    mid = float((mx[valid][:, :, 2:13] - exp).abs().max())
    record("mix_edge_columns_and_fallback_copy_p", dict(W=W), "edges/fallback == p; centre = 0.5p+0.5Pnew",
           dict(edges=edges, fallback=fb), mid, edges and fb and mid <= 1e-7)
    z = ro.mix(p, Pn, valid, lam=0.0)
    record("zero_mix_equals_p", dict(lam=0), True, bool(torch.equal(z, p)), None, torch.equal(z, p))
    nf = ro.mix(p, Pn, np.zeros(W, bool))
    record("all_fallback_equals_p", {}, True, bool(torch.equal(nf, p)), None, torch.equal(nf, p))
    r = ro.series(np.ones((9, 225, 8), np.float32), "cpu")
    ok = (~r["valid"]).all() and all(np.isnan(r["P_new"][m]).all() for m in ro.METHODS)
    record("W9_all_fallback", dict(W=9), "all windows n<3", r["n"].tolist(), None, ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    for t in (t_values, t_centre_change, t_orientation, t_flank_shared_shift, t_swap, t_ties, t_chunk, t_slow):
        t(a.device)
    t_references()
    t_mix_edges()
    print("FAILED:" if FAILS else "ALL PASS", FAILS)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
