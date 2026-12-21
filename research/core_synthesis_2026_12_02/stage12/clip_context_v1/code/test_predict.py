"""Pipeline tests for predict.py (IMPLEMENT.md section 5 rows 3-4; SYNTH.md section 1 M mode).

    set -a; . $WORK/env.sh; set +a; $PY -B test_predict.py [--u-keys 5] [--dev-keys 3]
Needs the GPU (encoding). Appends results to $WORK/logs/tests_A.jsonl.
- alarms: pinned nf.alarms_from vs a literal EVALUATION section 2 implementation (edge cases)
- windows: tails 0/1/59, T<240 rejected, complete pred/diag contract on formula series
- N0 replay: new a__N0 vs old scores.project(raw, W, T, eu, False)["A"] on the same tokens (DEV keys if
  present, else formula series), zero-mix and full fallback give N0 exactly
- U replay: new a__N0 vs the previous round's stored "A" (pinned scores.read; no labels)
- M mode on a formula M file: one encode per query, equal digests across banks, legal slots
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import predict as P
import readout as ro
from scipy.special import ndtri

LOG = P.WORK / "logs" / "tests_A.jsonl"
FAILS = []


def record(test, param, expected, observed, error=None, ok=None):
    ok = bool(ok)
    row = dict(utc=datetime.now(timezone.utc).isoformat(), file="test_predict.py", test=test, param=param,
               expected=expected, observed=observed, error=error, status="PASS" if ok else "FAIL")
    with LOG.open("a") as f:
        f.write(json.dumps(row, default=lambda v: v.item() if hasattr(v, "item") else str(v)) + "\n")
    print(row["status"], test, json.dumps(param, default=str), flush=True)
    if not ok:
        FAILS.append(test)


def literal_alarms(H, a, alpha):
    thr = H.mean() + ndtri(1 - alpha) * H.std(ddof=0)
    pos = H > thr
    segs, t = [], 0
    while t < len(H):
        if pos[t]:
            s = t
            while t < len(H) and pos[t]:
                t += 1
            segs.append((s, t, s + int(np.argmax(a[s:t]))))
        else:
            t += 1
    return thr, segs


def t_alarms(old):
    rng = np.random.default_rng(11)
    T = 500
    cases = {"random": rng.random(T), "constant": np.full(T, 0.3)}
    x = np.zeros(T); x[0] = 5; cases["first_point"] = x
    x = np.zeros(T); x[-1] = 5; cases["last_point"] = x
    x = np.zeros(T); x[100:103] = 5; x[300] = 5; x[302] = 5; cases["ties_and_one_gap"] = x
    x = np.zeros(T); x[200] = 1; x[201] = 1 + 1e-12; cases["near_tie_single_step"] = x
    bad = []
    for name, a in cases.items():
        for d in ("F", "Bi"):
            H = np.ascontiguousarray(old.nf.smooth(a, d), dtype="<f8")
            got = old.nf.alarms_from(H, a, P.ALPHAS)
            for alpha in P.ALPHAS:
                thr, segs = literal_alarms(H, a, alpha)
                g_thr, g_segs = got[alpha]
                if not (thr == g_thr and segs == [tuple(map(int, s)) for s in g_segs]):
                    bad.append((name, d, alpha))
    # direct threshold equality: H exactly equal to thr is not an alarm (strict >)
    H = np.array([0.0, 1.0, 1.0, 0.0])
    thr = H.mean() + ndtri(1 - 0.5) * H.std()
    strict = not (H[H == thr] > thr).any()
    record("alarms_nf_vs_literal", dict(cases=list(cases), alphas=P.ALPHAS, dirs=["F", "Bi"]),
           "identical thr, half-open maximal runs, first argmax of a", bad, None, not bad and strict)
    a = np.array([0.0, 2.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    H = np.array([0.0, 5.0, 5.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    thr, segs = old.nf.alarms_from(H, a, (0.1,))[0.1]
    record("peak_first_argmax_in_run", dict(H=H.tolist(), a=a.tolist()), [(1, 4, 1)],
           [tuple(map(int, s)) for s in segs], None, [tuple(map(int, s)) for s in segs] == [(1, 4, 1)])
    E = np.zeros(400)
    pred = P.alarm_arrays(old.nf, np.ascontiguousarray(E), "N0")
    ok = all(pred[f"seg__N0__{d}__{s}"].shape == (0, 2) and pred[f"peak__N0__{d}__{s}"].shape == (0,)
             for d in P.DIRECTIONS for s in ("0.1", "0.01", "0.001"))
    record("constant_score_zero_alarms", dict(T=400), "seg [0,2], peak [0]", ok, None, ok)


def formula(T, seed):
    t = np.arange(T)
    rng = np.random.default_rng(seed)
    x = np.sin(2 * np.pi * t / 97) + 0.3 * np.sin(2 * np.pi * t / 13) + 0.05 * rng.standard_normal(T)
    x[T // 3] += 3
    return x


def check_contract(pred, diag, T):
    bad = []
    if pred["T"].shape != () or int(pred["T"]) != T:
        bad.append("T")
    names = {"T"}
    for m in P.METHODS:
        names.add("a__" + m)
        if pred["a__" + m].shape != (T,) or pred["a__" + m].dtype != np.float64:
            bad.append("a__" + m)
        for d in P.DIRECTIONS:
            names.add(f"H__{m}__{d}")
            if pred[f"H__{m}__{d}"].shape != (T,) or not np.isfinite(pred[f"H__{m}__{d}"]).all():
                bad.append(f"H__{m}__{d}")
            for s in ("0.1", "0.01", "0.001"):
                k = f"{m}__{d}__{s}"
                names |= {"thr__" + k, "seg__" + k, "peak__" + k}
                sg, pk = pred["seg__" + k], pred["peak__" + k]
                if (pred["thr__" + k].shape != () or sg.dtype != np.int64 or sg.ndim != 2 or sg.shape[1] != 2
                        or pk.shape != (len(sg),) or pk.dtype != np.int64):
                    bad.append(k)
                elif len(sg) and not ((sg[:, 0] < sg[:, 1]).all() and (sg[:, 0] <= pk).all() and (pk < sg[:, 1]).all()
                                      and (sg[0, 0] >= 0) and sg[-1, 1] <= T and (sg[1:, 0] > sg[:-1, 1]).all()):
                    bad.append(k + ":order")
    if set(pred) != names:
        bad.append("names")
    W = int(diag["W"])
    for k in ("p", "P_new__ctx_center", "P_mix__ctx_flank"):
        if diag[k].shape != (W, 225) or diag[k].dtype != np.float32:
            bad.append(k)
    return bad


def process(old, eu, weights, renderer, x):
    raw = P.encode_series(old, x, weights, renderer)
    r = ro.series(raw, "cuda", 32)
    pred, diag = P.score_series(old, eu, raw, len(x), r)
    return raw, r, pred, diag


def t_windows(old, eu, weights, renderer):
    try:
        P.windows(239)
        rej = False
    except ValueError:
        rej = True
    record("reject_T_below_240", dict(T=239), "ValueError", rej, None, rej)
    for T in (240, 241, 299, 300, 240 + 60 * 20 + 1, 240 + 60 * 20 + 59, 720):
        x = formula(T, T)
        raw, r, pred, diag = process(old, eu, weights, renderer, x)
        W = 1 + (T - 240) // 60
        bad = check_contract(pred, diag, T)
        record("pipeline_tail_contract", dict(T=T, tail=(T - 240) % 60), dict(W=W, contract="complete"),
               dict(W=int(diag["W"]), raw=list(raw.shape), problems=bad), None, int(diag["W"]) == W and not bad)


def replay_series(old, eu, weights, renderer, keys_x):
    import torch
    for key, x in keys_x:
        raw, r, pred, diag = process(old, eu, weights, renderer, x)
        T, W = len(x), len(raw)
        a_old = old.scores.project(raw, W, T, eu, False)["A"]
        same = np.array_equal(pred["a__N0"], a_old)
        record("n0_replay_vs_old_project", dict(key=key, T=T, W=W), "bitwise identical", same,
               float(np.abs(pred["a__N0"] - a_old).max()), same)
        with torch.inference_mode():
            p, m, large, _ = old.sg.distances(torch.from_numpy(raw), False)
            z = ro.mix(p, r["P_new"]["ctx_flank"], r["valid"], lam=0.0)
            az = np.ascontiguousarray(old.sg.vectors(z, m, large, None, T, eu)["A"], dtype="<f8")
        record("zero_mix_equals_N0", dict(key=key), "bitwise", np.array_equal(az, pred["a__N0"]), None,
               np.array_equal(az, pred["a__N0"]))
        raw2 = P.encode_series(old, x, weights, renderer)
        record("encode_deterministic", dict(key=key), "bitwise tokens", np.array_equal(raw, raw2), None,
               np.array_equal(raw, raw2))
        fb = float((~r["valid"]).mean())
        diff = {m: float(np.abs(pred["a__" + m] - pred["a__N0"]).max()) for m in ro.METHODS}
        record("methods_differ_from_N0_when_valid", dict(key=key, fallback_share=fb), "nonzero if any valid",
               diff, None, fb == 1.0 or all(v > 0 for v in diff.values()))


def t_fallback(old, eu, weights, renderer):
    x = formula(720, 3)
    x[360] += 4
    raw, r, pred, diag = process(old, eu, weights, renderer, x)
    same = all(np.array_equal(pred[k.replace("N0", m)], pred[k]) for m in ro.METHODS for k in pred if "N0" in k)
    record("full_fallback_T720_all_methods_equal_N0", dict(T=720, W=len(raw), n=r["n"].tolist()),
           "all windows fallback; every a/H/thr/seg/peak identical", dict(fallback=bool((~r["valid"]).all()), same=same),
           None, (~r["valid"]).all() and same)


def t_m(old, weights, renderer, scratch):
    rng = np.random.default_rng(21)
    t = np.arange(240)
    v = (t - 120) / 48

    def piece(flag, sign, pulse):
        rr = np.clip((np.abs(v) - 0.3) / 0.5, 0, 1)
        e = np.clip((1.45 - np.abs(v)) / 0.45, 0, 1)
        y = 0.5 + 0.15 * e * (sign * rr if flag else 0 * rr) + 0.005 * rng.standard_normal(240)
        if pulse:
            y[120] += 0.18
        return y
    q = np.stack([piece(1, 1, 1), piece(1, 1, 0), piece(1, -1, 1), piece(1, -1, 0)])
    b0 = np.stack([piece(1, 1 if i % 2 else -1, i % 2) for i in range(16)])
    b1 = np.stack([piece(1, 1 if i % 2 else -1, 1 - i % 2) for i in range(16)])
    q[0, 5] = 1.2                                  # one out-of-range value, must be counted
    path = scratch / "M-test-00000000.npz"
    np.savez(path, query=q, bank0=b0, bank1=b1)
    arrays = P.load_m(path)
    raw, imgs = P.encode_m(old, arrays, weights, renderer)
    raw_q = P.encode_m(old, arrays[:4], weights, renderer)[0]
    res = P.search_m(raw, 32)
    rows = P.m_rows(old, "M-test-00000000", raw, imgs, arrays, res)
    ok_n = len(rows) == 4 * 2 * 4
    dig = {}
    for row in rows:
        dig.setdefault(row["query_idx"], set()).add((row["query_img_sha256"], row["query_tok_sha256"]))
    one = all(len(s) == 1 for s in dig.values())
    slots_ok = all(0 <= row[f"r{t}"] <= 15 and 2 <= row[f"k{t}"] <= 12 for row in rows if row["method"] != "N0" for t in (1, 2, 3))
    distinct = all(len({row["r1"], row["r2"], row["r3"]}) == 3 for row in rows if row["method"] != "N0")
    kp = all(row["kprime1"] == ro.kprime(row["k1"]) for row in rows if row["method"] == "ctx_swap")
    same_rk = all((a["r1"], a["k1"], a["r2"], a["k2"]) == (b["r1"], b["k1"], b["r2"], b["k2"])
                  for a, b in zip([r for r in rows if r["method"] == "ctx_flank"], [r for r in rows if r["method"] == "ctx_swap"]))
    oor = rows[0]["query_out_of_range"] == 1
    # batch composition independence for the query tokens (4 alone vs 36 together)
    bq = float(np.abs(raw_q - raw[:4]).max())
    record("M_mode_rows", dict(rows=len(rows)), "32 rows, one digest per query, legal distinct slots, S=C (r,k)+k'",
           dict(rows=ok_n, digest_equal_across_banks=one, slots=slots_ok, distinct=distinct, kprime=kp,
                swap_same_rk=same_rk, out_of_range_counted=oor, query_tokens_batch_maxdiff=bq),
           bq, ok_n and one and slots_ok and distinct and kp and same_rk and oor and bq == 0.0)
    csvb = P.rows_csv(rows)
    back = list(csv.DictReader(csvb.decode().splitlines()))
    record("M_csv_roundtrip", {}, len(rows), len(back), None, len(back) == len(rows) and list(back[0]) == list(P.M_COLS))
    path.unlink()


def t_u(old, eu, weights, renderer, n):
    u = P.env("U_PREV") / "private"
    with open(u / "inputs.csv") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: int(r["windows"]))
    pick = [rows[0], rows[1], rows[len(rows) // 4], rows[len(rows) // 2], rows[(3 * len(rows)) // 4]][:n]
    for r in pick:
        job = dict(key=r["key"], path=str(u / "inputs" / (r["key"] + ".npy")), T=int(r["T"]), sha=r["input_sha256"])
        x = P.load_x(None, job)
        raw, rr, pred, diag = process(old, eu, weights, renderer, x)
        meta = dict(cohort="U350", key=r["key"], T=int(r["T"]), windows=int(r["windows"]), input_sha256=r["input_sha256"])
        a_old = old.scores.read(u / "encode", meta)["A"]
        same = np.array_equal(pred["a__N0"], a_old)
        record("u_n0_replay_vs_stored_A", dict(key=r["key"], T=meta["T"], W=meta["windows"]), "bitwise identical",
               same, float(np.abs(pred["a__N0"] - a_old).max()), same)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--u-keys", type=int, default=5)
    ap.add_argument("--dev-keys", type=int, default=3)
    a = ap.parse_args()
    import torch
    old = P.load_old()
    old.predict.cuda_setup()
    eu = old.trial.load_eu(P.env("NF_EU"))
    weights = old.encode.load(P.env("VIT_MODEL"), "cuda")
    scratch = P.WORK / "private" / "test_A"
    scratch.mkdir(parents=True, exist_ok=True)
    t_alarms(old)
    with torch.inference_mode(), ThreadPoolExecutor(1) as renderer:
        t_windows(old, eu, weights, renderer)
        t_fallback(old, eu, weights, renderer)
        dev = P.WORK / "inputs" / "synth" / "dev" / "keys_D.txt"
        if dev.exists():
            keys = dev.read_text().split()[:a.dev_keys]
            kx = [(k, np.load(dev.parent / "D" / (k + ".npy"))) for k in keys]
        else:
            kx = [(f"formula{T}", formula(T, T)) for T in (5760, 5761, 5819)]
        replay_series(old, eu, weights, renderer, kx)
        t_m(old, weights, renderer, scratch)
        if a.u_keys:
            t_u(old, eu, weights, renderer, a.u_keys)
    print("FAILED:" if FAILS else "ALL PASS", FAILS)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
