"""CPU-only tests for audit_synth_windows.py on small formula fixtures.

    set -a; . $WORK/env.sh; set +a; cd $WORK/code
    CUDA_VISIBLE_DEVICES='' MPLBACKEND=Agg $PY -B test_audit_windows.py
Uses the real pinned normalize/full() renderer and a deterministic fake encoder (patch statistics), so
token hashes are computed here; no GPU, no sealed data. Results: $WORK/logs/tests_audit_windows.jsonl.
"""

from datetime import datetime, timezone
from itertools import islice
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit_synth_windows as A
import predict as P

LOG = A.WORK / "logs" / "tests_audit_windows.jsonl"
FAILS = []


def record(test, param, expected, observed, error=None, ok=None):
    ok = bool(ok)
    row = dict(utc=datetime.now(timezone.utc).isoformat(), file="test_audit_windows.py", test=test, param=param,
               expected=expected, observed=observed, error=error, status="PASS" if ok else "FAIL")
    with LOG.open("a") as f:
        f.write(json.dumps(row, default=str) + "\n")
    print(row["status"], test, flush=True)
    if not ok:
        FAILS.append(test)


def fake_encoder(images, W):
    out = []
    for im in islice(images, W):
        g = im.reshape(3, 15, 16, 15, 16)
        f = np.concatenate([g.mean((2, 4)), g.min((2, 4)), g.std((2, 4))]).reshape(9, 225).T
        out.append(f)
    return np.ascontiguousarray(np.stack(out), dtype=np.float32)


def t_geometry():
    cases = {
        "first_sample": (A.affected(0, 1, 0), (0, 1, 0, 4, 0, 0)),
        "last_sample": (A.affected(239, 240, 0)[4:], (14, 14)),
        "before_window": (A.affected(59, 60, 60), None),
        "after_window": (A.affected(300, 301, 60), None),
        "straddle_start": (A.affected(50, 70, 60)[:2], (60, 70)),
        "straddle_end": (A.affected(290, 310, 60)[:2], (290, 300)),
        "centre_120": (A.affected(120, 121, 0)[4:], (7, 7)),
    }
    bad = {k: v for k, v in cases.items() if v[0] != v[1]}
    record("geometry_affected", list(cases), "as listed", {k: str(v) for k, v in bad.items()}, None, not bad)
    cov = [w for w in range(93) if A.affected(2400, 2401, 60 * w)]
    record("coverage_2400_four_windows", dict(t=2400), [37, 38, 39, 40], cov, None, cov == [37, 38, 39, 40])
    cov0 = [w for w in range(93) if A.affected(0, 1, 60 * w)]
    record("coverage_first_point_one_window", dict(t=0), [0], cov0, None, cov0 == [0])


def t_renderer_mapping(old):
    """Real pinned full() on one 240-point window: changed pixels lie inside the predicted range."""
    t = np.arange(240)
    z = 0.5 + 0.1 * np.sin(2 * np.pi * t / 61) + 0.003 * np.random.default_rng(9).standard_normal(240)
    base = np.rint(next(old.predict.full(z)) * 255).astype(np.uint8)
    bad = []
    for s0 in (0, 1, 57, 119, 120, 200, 238, 239):
        for w in (1, 3):
            if s0 + w > 240:
                continue
            zc = z.copy()
            zc[s0:s0 + w] += 0.2
            im = np.rint(next(old.predict.full(zc)) * 255).astype(np.uint8)
            xs = np.flatnonzero((im != base).any((0, 1)))
            lo, hi, pl, ph, cl, ch = A.affected(s0, s0 + w, 0)
            if not len(xs) or xs[0] < pl or xs[-1] > ph:
                bad.append(dict(t=s0, w=w, observed=[int(xs[0]), int(xs[-1])] if len(xs) else None, predicted=[pl, ph]))
    record("renderer_pixel_range_within_prediction", dict(t=[0, 1, 57, 119, 120, 200, 238, 239], w=[1, 3], noise=0.003),
           "observed diff x-range inside predicted [px_lo,px_hi]", bad, None, not bad)
    # Noiseless curves: Agg path simplification (threshold 1/9) can move pixels far from the change.
    # Not a failure; the audit flags it as nonlocal_pixels_changed. Recorded as an observation.
    zs = 0.5 + 0.1 * np.sin(2 * np.pi * t / 61)
    b0 = np.rint(next(old.predict.full(zs)) * 255).astype(np.uint8)
    zc = zs.copy(); zc[119] += 0.2
    xs = np.flatnonzero((np.rint(next(old.predict.full(zc)) * 255).astype(np.uint8) != b0).any((0, 1)))
    record("observation_noiseless_simplify_spill", dict(t=119, noise=0), "may exceed prediction (flagged in audit)",
           [int(xs[0]), int(xs[-1])], None, True)


def fixture(tmp, old):
    T = 5819                                     # W = 93, tail 59: samples 5760..5818 not in any full window
    rng = np.random.default_rng(5)
    t = np.arange(T)
    x0 = 0.5 + 0.1 * np.sin(2 * np.pi * t / 240) + 0.004 * rng.standard_normal(T)
    x0[[600, 3000]] += 0.15                      # normal pulses; 3000 gets removed in "D2"
    x0[100], x0[5000] = 1.2, -0.2                # fix global min/max far from the changes
    xs = {"D0": x0}
    inj = {}
    x = x0.copy(); x[2400] += 0.15; xs["D1"] = x
    inj["D1"] = [dict(injection_id="i0", kind="extra", shape="pulse", start=2400, end=2401, event_ids="E0")]
    x = x0.copy(); x[3000] -= 0.15; xs["D2"] = x
    inj["D2"] = [dict(injection_id="i0", kind="missing", shape="remove", start=3000, end=3001, event_ids="E0")]
    x = x0.copy(); x[0] += 0.15; x[T - 1] += 0.15; xs["D7"] = x
    inj["D7"] = [dict(injection_id="i0", kind="edge_first", shape="pulse", start=0, end=1, event_ids="E0"),
                 dict(injection_id="i1", kind="edge_last", shape="pulse", start=T - 1, end=T, event_ids="E1")]
    xs["SAME"] = x0.copy(); inj["SAME"] = []
    xs["BADHASH"] = xs["D1"].copy(); inj["BADHASH"] = inj["D1"]
    xs["WRONGSUP"] = xs["D1"].copy()
    inj["WRONGSUP"] = [dict(injection_id="i0", kind="extra", shape="pulse", start=2410, end=2411, event_ids="")]
    (tmp / "D").mkdir()
    ent = {}
    for v, x in xs.items():
        key = f"D-test-{v}"
        np.save(tmp / "D" / (key + ".npy"), x)
        _, _, tok = A.render_encode(old, x, fake_encoder)
        ent[v] = dict(key=key, variant=v, T=T, x_sha256=P.sha(x.tobytes()),
                      token_sha256=P.sha(tok.tobytes()), fallback=np.zeros(93, bool))
    ent["BADHASH"]["token_sha256"] = "0" * 64
    dns = [ent[v] for v in ("D1", "D2", "D7", "SAME", "BADHASH", "WRONGSUP")]
    job = dict(stage="test", inputs=str(tmp), base_id="test-b0", family_index=0, base_index=0, d0=ent["D0"],
               dns=dns, injections={ent[v]["key"]: inj[v] for v in inj})
    return job, xs


def t_audit(old):
    tmp = Path(tempfile.mkdtemp(dir=A.WORK / "private", prefix="test_audit_"))
    try:
        job, xs = fixture(tmp, old)
        w, c, k = A.audit_base(job, old, fake_encoder)
        by = lambda v: [r for r in w if r["variant"] == v]
        kk = {r["variant"]: r for r in k}
        record("rows_and_unique_joins", dict(dns=len(job["dns"])), dict(windows=93 * 6, keys=7),
               dict(windows=len(w), keys=len(k), unique_w=len({(r["key"], r["window"]) for r in w}),
                    unique_c=len({(r["key"], r["injection_id"], r.get("window")) for r in c})), None,
               len(w) == 93 * 6 and len(k) == 7 and len({(r["key"], r["window"]) for r in w}) == len(w)
               and len({(r["key"], r["injection_id"], r.get("window")) for r in c}) == len(c))
        s = by("SAME")
        ok = all(r["img_equal"] and r["tok_equal"] and r["raw_equal"] and r["n_cells_tok_diff"] == 0 for r in s)
        record("identical_copy_zero_deltas", {}, "all equal", ok, None, ok and kk["SAME"]["n_x_diff"] == 0)
        d1 = [r for r in c if r["variant"] == "D1"]
        ok = ([r.get("window") for r in d1] == [37, 38, 39, 40] and all(r["n_windows_covering"] == 4 for r in d1)
              and [r["patch_col_lo"] for r in d1] == [11, 7, 3, 0] and d1[-1]["edge_col"] and d1[0]["centre_only"]
              and all(not r["local_img_equal"] for r in d1))
        record("D1_four_windows_patch_columns", dict(t=2400), dict(windows=[37, 38, 39, 40], cols=[11, 7, 3, 0]),
               [(r["window"], r["patch_col_lo"], r["patch_col_hi"], r["local_img_equal"]) for r in d1], None, ok)
        wv = {r["window"]: r for r in by("D1")}
        ok = all(wv[i]["has_change"] for i in (37, 38, 39, 40)) and not wv[36]["has_change"] and not wv[41]["has_change"]
        loc_ok = all(wv[i]["local_tok_l2_max"] > 0 for i in (37, 38, 39, 40))
        record("D1_window_flags_and_local_token_delta", {}, "has_change only 37..40; local token delta > 0",
               dict(has=ok, local=loc_ok), None, ok and loc_ok)
        d7 = {r["injection_id"]: r for r in c if r["variant"] == "D7" and r["injection_id"] == "i1"}
        first = [r for r in c if r["variant"] == "D7" and r["injection_id"] == "i0"]
        ok = (d7["i1"].get("window") is None and not d7["i1"]["observable"] and "tail_uncovered" in d7["i1"]["flags"]
              and d7["i1"]["uncovered_samples"] == 1 and kk["D7"]["n_injections_uncovered"] == 1
              and [r["window"] for r in first] == [0] and first[0]["patch_col_lo"] == 0 and first[0]["edge_col"])
        record("D7_tail_uncovered_and_first_point", dict(T=5819, last=5818), "last: no window, flagged; first: w0 col0",
               dict(last=d7["i1"]["flags"], first=[(r["window"], r["patch_col_lo"]) for r in first]), None, ok)
        d2 = [r for r in c if r["variant"] == "D2"]
        record("D2_removal_covered", dict(t=3000), [47, 48, 49, 50], [r["window"] for r in d2], None,
               [r["window"] for r in d2] == [47, 48, 49, 50] and all(not r["local_img_equal"] for r in d2))
        bh = by("BADHASH")
        ok = (not kk["BADHASH"]["token_accepted"] and kk["BADHASH"]["status"] == "token_hash_mismatch"
              and all(r.get("tok_l2_max") is None and not r["observable"] and "token_hash_mismatch_dn" in r["flags"]
                      and r["img_equal"] is not None for r in bh)
              and all(r["token_accepted"] for r in by("D1")))
        record("token_hash_mismatch_dn_rejected", {}, "token fields empty, flagged, pixels kept; others accepted",
               dict(status=kk["BADHASH"]["status"], flags=bh[0]["flags"]), None, ok)
        record("x_diff_outside_support", {}, dict(D1=0, WRONGSUP=1),
               dict(D1=kk["D1"]["n_x_diff_outside_support"], WRONGSUP=kk["WRONGSUP"]["n_x_diff_outside_support"]), None,
               kk["D1"]["n_x_diff_outside_support"] == 0 and kk["WRONGSUP"]["n_x_diff_outside_support"] == 1)
        # direct recompute for one window
        _, im0, t0 = A.render_encode(old, xs["D0"], fake_encoder)
        _, im1, t1 = A.render_encode(old, xs["D1"], fake_encoder)
        d = t1[40].astype(np.float64) - t0[40]
        l2 = np.sqrt((d * d).sum(-1))
        err = abs(l2.max() - wv[40]["tok_l2_max"])
        npx = int((im0[40] != im1[40]).any(0).sum())
        record("token_and_pixel_stats_recompute", dict(window=40), dict(l2_max=float(l2.max()), n_px=npx),
               dict(l2_max=wv[40]["tok_l2_max"], n_px=wv[40]["n_px_diff"]), err, err == 0 and npx == wv[40]["n_px_diff"])
        # D0 mismatch: every Dn token field rejected
        job["d0"] = dict(job["d0"], token_sha256="f" * 64)
        job["dns"] = job["dns"][:1]
        w2, c2, k2 = A.audit_base(job, old, fake_encoder)
        ok = (not k2[0]["token_accepted"] and all(not r["observable"] and "token_hash_mismatch_d0" in r["flags"]
                                                  and r.get("tok_l2_max") is None for r in w2)
              and all("token_hash_mismatch_d0" in r["flags"] for r in c2))
        record("token_hash_mismatch_d0_rejects_all", {}, "all token fields empty, flagged", ok, None, ok)
        # parts: write, verify, tamper
        out = tmp / "out"
        A.write_part(out, "test-b0", w, c, k)
        done = A.part_done(out, "test-b0")
        p = out / "parts" / "test-b0.windows.csv"
        p.write_bytes(p.read_bytes() + b"x\n")
        record("part_receipt_and_tamper", {}, [True, False], [done, A.part_done(out, "test-b0")], None,
               done and not A.part_done(out, "test-b0"))
        data = A.csv_bytes(A.WIN_COLS, w)
        record("gzip_deterministic", {}, True, A.gz(data) == A.gz(data), None, A.gz(data) == A.gz(data))
    finally:
        shutil.rmtree(tmp)


def main():
    import torch
    assert not torch.cuda.is_available(), "run CPU-only: CUDA_VISIBLE_DEVICES=''"
    old = P.load_old()
    t_geometry()
    t_renderer_mapping(old)
    t_audit(old)
    print("FAILED:" if FAILS else "ALL PASS", FAILS)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
