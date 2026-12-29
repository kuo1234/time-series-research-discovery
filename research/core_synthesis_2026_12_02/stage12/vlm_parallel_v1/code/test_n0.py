"""Tests for n0.py (RUN.md sections 1 and 5). CPU only: no GPU, no real U data.

    set -a; . $VWORK/env.sh; set +a; CUDA_VISIBLE_DEVICES='' $PY -B test_n0.py [--encode-T 480,559]

- alarms: vp_common.curves (pinned nf) vs a literal RUN.md section 1 implementation on edge cases
- contract: member names, dtypes, ordering for T not a multiple of 60
- encode (CPU copy of the pinned loop, test-only): A == old scores.project(raw, W, T, eu, False)["A"]
  bit for bit, CPU encoding deterministic, T < 240 rejected
- U path on a FAKE previous-round tree (temp dir): pinned scores.store/read receipts, input digest,
  history bit-identity; tampering is detected
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from scipy.special import ndtri

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vp_common as C
import n0 as N
from vp_testlib import record, finish

F = "test_n0.py"


def literal(H, a, alpha):
    thr = H.mean() + ndtri(1 - alpha) * H.std(ddof=0)
    pos = H > thr
    segs, t = [], 0
    while t < len(H):
        if pos[t]:
            s = t
            while t < len(H) and pos[t]:
                t += 1
            seg = a[s:t]
            segs.append((s, t, s + int(np.flatnonzero(seg == seg.max())[0])))
        else:
            t += 1
    return thr, segs


def t_alarms(nf):
    rng = np.random.default_rng(11)
    cases = {}
    for T in (480, 541, 3617):
        cases[f"random{T}"] = rng.random(T)
    T = 600
    cases["constant"] = np.full(T, 0.3)
    x = np.zeros(T); x[0] = 5; cases["first_point"] = x
    x = np.zeros(T); x[-1] = 5; cases["last_point"] = x
    x = np.zeros(T); x[100:103] = 5; x[300] = 5; x[302] = 5; cases["ties"] = x
    x = np.zeros(T); x[200] = 1; x[201] = 1 + 1e-12; cases["near_tie"] = x
    x = np.zeros(T); x[250] = 1e12; cases["extreme_peak"] = x
    bad = []
    for name, a in cases.items():
        out = C.curves(nf, a)
        for d in C.DIRECTIONS:
            H = out["H__" + d]
            exp_H = __import__("pandas").Series(a).ewm(span=max(1, len(a) // 100), adjust=True).mean().to_numpy()
            if d == "Bi":
                exp_H = (exp_H + __import__("pandas").Series(a[::-1]).ewm(span=max(1, len(a) // 100), adjust=True).mean().to_numpy()[::-1]) / 2
            if not np.array_equal(H, exp_H):
                bad.append((name, d, "H"))
            for al in C.ALPHAS:
                thr, segs = literal(H, a, al)
                s = C.ASTR[al]
                got = [(int(b), int(e), int(p)) for (b, e), p in zip(out[f"seg__{d}__{s}"], out[f"peak__{d}__{s}"])]
                if thr != out[f"thr__{d}__{s}"] or got != segs:
                    bad.append((name, d, s))
    record(F, "alarms_literal_vs_pinned_nf", not bad, bad)
    H = np.array([0.0, 1.0, 1.0, 0.0])
    thr = C.load_nf().q(H, 0.5)
    record(F, "strict_greater_than", not (H[H == thr] > thr).any() and thr == 0.5)
    out = C.curves(nf, np.zeros(400))
    ok = all(out[f"seg__{d}__{s}"].shape == (0, 2) and out[f"peak__{d}__{s}"].shape == (0,)
             for d in C.DIRECTIONS for s in ("0.1", "0.01", "0.001"))
    record(F, "constant_A_no_alarms_shapes", ok)


def check_contract(out, T):
    names = {"a", "T", "H__F", "H__Bi"} | {f"{p}__{d}__{s}" for p in ("thr", "seg", "peak")
                                           for d in C.DIRECTIONS for s in ("0.1", "0.01", "0.001")}
    bad = [] if set(out) == names else ["names"]
    if out["a"].dtype != np.float64 or out["a"].shape != (T,) or int(out["T"]) != T:
        bad.append("a/T")
    for d in C.DIRECTIONS:
        for s in ("0.1", "0.01", "0.001"):
            sg, pk = out[f"seg__{d}__{s}"], out[f"peak__{d}__{s}"]
            if sg.dtype != np.int64 or pk.dtype != np.int64 or sg.ndim != 2 or pk.shape != (len(sg),):
                bad.append(d + s)
            elif len(sg) and not ((sg[:, 0] < sg[:, 1]).all() and (sg[:, 0] <= pk).all() and (pk < sg[:, 1]).all()
                                  and sg[0, 0] >= 0 and sg[-1, 1] <= T and (sg[1:, 0] > sg[:-1, 1]).all()):
                bad.append(d + s + ":order")
    return bad


def formula(T, seed):
    t = np.arange(T)
    rng = np.random.default_rng(seed)
    x = 0.5 + 0.15 * np.sin(2 * np.pi * t / 180) + 0.005 * rng.standard_normal(T)
    x[T // 3] += 0.2
    return x


def t_encode(old, nf, Ts):
    import torch
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    try:
        N.windows(239)
        rej = False
    except ValueError:
        rej = True
    record(F, "reject_T_below_240", rej)
    eu = old.trial.load_eu(C.env("NF_EU"))
    weights = old.encode.load(C.env("VIT_MODEL"), "cpu")
    with torch.inference_mode(), ThreadPoolExecutor(1) as renderer:
        for T in Ts:
            x = formula(T, T)
            raw = N.encode_series(old, x, weights, renderer, "cpu")
            a = N.n0_a(old, eu, raw, T)
            a_old = old.scores.project(raw, len(raw), T, eu, False)["A"]
            record(F, "cpu_n0_A_equals_old_project", np.array_equal(a, a_old), dict(T=T, W=len(raw)))
            raw2 = N.encode_series(old, x, weights, renderer, "cpu")
            record(F, "cpu_encode_deterministic", np.array_equal(raw, raw2), dict(T=T))
            out = C.curves(nf, a)
            bad = check_contract(out, T)
            record(F, "n0_contract_tail", not bad, dict(T=T, tail=T % 60, bad=bad))


def fake_prev(tmp, old, nf, key, x):
    """Build a fake previous-round tree with the pinned scores.store (29 named arrays)."""
    T = len(x)
    W = N.windows(T)
    rng = np.random.default_rng(1)
    pts = {k: np.ascontiguousarray(rng.random(T), dtype="<f8") for k in old.scores.NAMES}
    for k, alias in (("A", "A11"), ("B", "B11"), ("D", "D111")):
        pts[alias] = pts[k].copy()
    meta = dict(cohort="U350", key=key, T=T, windows=W, input_sha256=C.sha(x.tobytes()))
    u = tmp / "private"
    (u / "inputs").mkdir(parents=True)
    (u / "encode").mkdir()
    (u / "pred").mkdir()
    np.save(u / "inputs" / (key + ".npy"), x)
    old.scores.store(u / "encode", meta, pts)
    cur = C.curves(nf, pts["A"])
    hist = {}
    for d in C.DIRECTIONS:
        hist[f"H__N0__0__{d}"] = cur["H__" + d]
        for s in ("0.1", "0.01", "0.001"):
            hist[f"S__N0__0__{d}__{s}"] = np.concatenate([cur[f"seg__{d}__{s}"], cur[f"peak__{d}__{s}"][:, None]], 1)
    C.atomic_npz(u / "pred" / (key + ".npz"), hist)
    job = dict(key=key, path=str(u / "inputs" / (key + ".npy")), T=T, W=W, sha=meta["input_sha256"])
    return u, job, pts


def t_u(old, nf):
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        x = formula(720, 5)
        u, job, pts = fake_prev(tmp, old, nf, "u0001", x)
        eu = None
        ctx = dict(u_encode=u / "encode", u_pred=u / "pred", device="cpu")
        out, info = N.process(old, eu, job, ctx)
        ok = np.array_equal(out["a"], pts["A"]) and all(info["history"].values()) and not check_contract(out, 720)
        record(F, "U_read_stored_A_history_identical", ok, info.get("history"))
        bad = dict(job, sha="0" * 64)
        try:
            N.process(old, eu, bad, ctx)
            r1 = False
        except ValueError:
            r1 = True
        record(F, "U_input_digest_mismatch_rejected", r1)
        h = C.load_npz(u / "pred" / "u0001.npz")
        h["H__N0__0__Bi"] = h["H__N0__0__Bi"].copy()
        h["H__N0__0__Bi"][3] += 1e-15
        C.atomic_npz(u / "pred" / "u0001.npz", h)
        try:
            N.process(old, eu, job, ctx)
            r2 = False
        except ValueError:
            r2 = True
        record(F, "U_history_mismatch_rejected", r2)
        os.chmod(u / "encode" / "local" / "u0001.npz", 0o600)
        with np.load(u / "encode" / "local" / "u0001.npz") as f:
            arr = {k: f[k] for k in f.files}
        arr["A"] = arr["A"].copy()
        arr["A"][0] += 1.0
        arr["A11"] = arr["A"].copy()
        with open(u / "encode" / "local" / "u0001.npz", "wb") as f:
            np.savez_compressed(f, **arr)
        try:
            N.process(old, eu, job, ctx)
            r3 = False
        except ValueError:
            r3 = True
        record(F, "U_stored_A_receipt_mismatch_rejected", r3)


def t_dev_cpu(old, nf, n):
    """CPU dry run on the first n DEV keys (not the pinned GPU N0; nothing written to the stage):
    encode -> A (== old project) -> curves -> propose.build -> apply.run_stage with no answers."""
    import time
    import torch
    import propose as PR
    import apply as AP
    base = C.WORK / "inputs" / "synth" / "dev"
    keys = (base / "keys_T.txt").read_text().split()[:n]
    eu = old.trial.load_eu(C.env("NF_EU"))
    weights = old.encode.load(C.env("VIT_MODEL"), "cpu")
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    with tempfile.TemporaryDirectory(dir=C.WORK / "private") as td, torch.inference_mode(), \
            ThreadPoolExecutor(1) as renderer:
        tmp = Path(td)
        n0dir = tmp / "n0" / "dev"
        n0dir.mkdir(parents=True)
        files = {}
        for k in keys:
            job = dict(key=k, path=str(base / "T" / (k + ".npy")), T=None, W=None, sha=None)
            t0 = time.monotonic()
            out, info = N.process(old, eu, job, dict(device="cpu", weights=weights, renderer=renderer))
            secs = round(time.monotonic() - t0, 1)
            x = N.load_x(job)
            raw = N.encode_series(old, x, weights, renderer, "cpu")
            same = np.array_equal(out["a"], old.scores.project(raw, len(raw), len(x), eu, False)["A"])
            record(F, "dev_cpu_A_equals_old_project", same and not check_contract(out, len(x)),
                   dict(W=info["windows"], seconds=secs))
            C.atomic_npz(n0dir / (k + ".npz"), out)
            files[f"n0/dev/{k}.npz"] = C.sha_file(n0dir / (k + ".npz"))
        C.atomic_bytes(n0dir / "SEAL.json", C.dump(dict(files=files)))
        R, P, far, rows = PR.build("dev", keys, n0dir, lambda k: PR.x_source("dev", k), None, True)
        qdir = tmp / "queue" / "dev"
        s = PR.write_queue("dev", qdir, R, P, far, rows, dict(keys=len(keys)))
        p = AP.run_stage("dev", keys, n0dir, qdir, None, tmp / "pred" / "dev", True)
        ok = p["counts"]["R_status"] == ({"unsent": len(R)} if R else {}) and p["counts"]["P_added"] == 0
        record(F, "dev_cpu_propose_apply_dryrun", ok, dict(queue=s["counts"], pred_V=p["counts"]["V_protected"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encode-T", default="480,559")
    ap.add_argument("--dev-keys", type=int, default=0, help="CPU dry run on the first N DEV keys")
    a = ap.parse_args()
    old = N.load_old()
    nf = old.nf
    t_alarms(nf)
    t_u(old, nf)
    Ts = [int(t) for t in a.encode_T.split(",") if t]
    if Ts:
        t_encode(old, nf, Ts)
    if a.dev_keys:
        t_dev_cpu(old, nf, a.dev_keys)
    finish()


if __name__ == "__main__":
    main()
