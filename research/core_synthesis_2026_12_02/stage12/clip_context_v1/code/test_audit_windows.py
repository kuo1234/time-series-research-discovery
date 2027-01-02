"""CPU-only tests for audit_synth_windows.py on small formula fixtures and one real DEV base.

    set -a; . $WORK/env.sh; set +a; cd $WORK/code
    $PY -B test_audit_windows.py                 # forces CUDA_VISIBLE_DEVICES='' and MPLBACKEND=Agg itself
Uses the real pinned normalize/full() renderer and a deterministic fake encoder (patch statistics), so
token hashes are computed here; no GPU. Fixture input digests are the generator's own make_synth.sha().
The production checks are read-only: plan() of dev and confirm (every D0..D7 array vs manifest and
digests.txt), then one real DEV base through audit_base() with the fake encoder; SHA-256 of every file
read is compared before/after. Only $WORK/logs/tests_audit_windows.jsonl is appended (plus a temp dir
under $WORK/private for the formula fixtures, removed afterwards).
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["MPLBACKEND"] = "Agg"

import copy
import csv
from datetime import datetime, timezone
import io
from itertools import islice
import json
from pathlib import Path
import pickle
import shutil
import sys
import tempfile
from time import monotonic

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit_synth_windows as A
import make_synth as MS          # generator: only its sha() is used (import has no side effects)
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
        ent[v] = dict(key=key, variant=v, T=T, x_sha256=MS.sha(x),             # generator-native digest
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
        # parts: write, verify, tamper; receipts of other audit code are not resumed
        out = tmp / "out"
        A.write_part(out, "test-b0", w, c, k)
        done = A.part_done(out, "test-b0")
        rj = out / "parts" / "test-b0.json"
        rec = json.loads(rj.read_text())
        rj.write_text(json.dumps(dict(rec, audit_sha256="0" * 64)))
        other_code = A.part_done(out, "test-b0")
        rj.write_text(json.dumps({n: v for n, v in rec.items() if n != "audit_sha256"}))
        old_receipt = A.part_done(out, "test-b0")
        rj.write_text(json.dumps(rec))
        p = out / "parts" / "test-b0.windows.csv"
        p.write_bytes(p.read_bytes() + b"x\n")
        got = [done, other_code, old_receipt, A.part_done(out, "test-b0")]
        record("part_receipt_code_digest_and_tamper", {}, [True, False, False, False], got, None,
               got == [True, False, False, False])
        data = A.csv_bytes(A.WIN_COLS, w)
        record("gzip_deterministic", {}, True, A.gz(data) == A.gz(data), None, A.gz(data) == A.gz(data))
        t_input_fail_closed(old, tmp)
        t_verify(old, tmp)
    finally:
        shutil.rmtree(tmp)


# ------------------------------------------------------------------ digest regression + input rejection
def t_digest_regression(tmp):
    """The failed replay hashed x.tobytes(); the manifest holds make_synth.sha(). Both must be pinned."""
    rng = np.random.default_rng(11)
    arrs = [rng.standard_normal(240), rng.standard_normal(5819), np.zeros(240), np.full(5760, 0.5),
            rng.standard_normal(600)[::2]]                                  # non-contiguous view
    gen = [MS.sha(a) for a in arrs]
    mine = [A.x_digest(a) for a in arrs]
    raw = [P.sha(np.ascontiguousarray(a).tobytes()) for a in arrs]
    ok = gen == mine and all(g != r for g, r in zip(gen, raw)) and all(A.is_digest(h) for h in mine)
    record("x_digest_equals_make_synth_sha", dict(n=len(arrs)), "x_digest == make_synth.sha != sha(tobytes)",
           dict(equal=gen == mine, raw_differs=all(g != r for g, r in zip(gen, raw))), None, ok)
    # known vector: '<f8' + '(3,)' + bytes of [0,1,2] float64
    x = np.arange(3, dtype="<f8")
    want = __import__("hashlib").sha256(b"<f8" + b"(3,)" + x.tobytes()).hexdigest()
    record("x_digest_known_vector", dict(x=[0.0, 1.0, 2.0]), want, A.x_digest(x), None, A.x_digest(x) == want)
    # load_x: generator digest accepted, the failed run's raw-bytes digest rejected
    d = tmp / "D"
    d.mkdir(exist_ok=True)
    x = rng.standard_normal(300)
    np.save(d / "D-reg.npy", x)
    acc = A.load_x(dict(key="D-reg", T="300", x_sha256=MS.sha(x)), tmp)
    rej = A.load_x(dict(key="D-reg", T="300", x_sha256=P.sha(x.tobytes())), tmp)
    ok = acc[1] is None and np.array_equal(acc[0], x) and rej[0] is None and "x_digest" in rej[1]
    record("load_x_generator_digest_accepted_raw_rejected", {}, ["accepted", "x_digest mismatch"],
           [acc[1] or "accepted", rej[1]], None, ok)


def t_load_x_rejects(tmp):
    """Malformed, missing and zero/empty data: (None, reason), never an exception, never accepted."""
    d = tmp / "D"
    d.mkdir(exist_ok=True)
    rng = np.random.default_rng(12)
    good = rng.standard_normal(300)
    cases = {}

    def put(name, arr=None, raw=None, **np_kw):
        p = d / f"D-{name}.npy"
        if raw is not None:
            p.write_bytes(raw)
        elif arr is not None:
            np.save(p, arr, **np_kw)
        return p

    def row(name, T=300, h=None, arr=None):
        return dict(key=f"D-{name}", T=str(T), x_sha256=h if h is not None else MS.sha(arr if arr is not None else good))

    put("good", good)
    cases["missing_file"] = (row("absent"), "missing file")
    put("zero_bytes", raw=b"")
    cases["zero_byte_file"] = (row("zero_bytes"), "unreadable")
    put("truncated", raw=(lambda b: b.getvalue()[:100])(_npy_bytes(good)))
    cases["truncated_file"] = (row("truncated"), "unreadable")
    e = np.zeros(0)
    put("empty", e)
    cases["zero_length_array"] = (row("empty", arr=e), "empty")
    f32 = good.astype(np.float32)
    put("f32", f32)
    cases["float32"] = (row("f32", arr=f32), "dtype")
    be = good.astype(">f8")
    put("bigendian", be)
    cases["big_endian"] = (row("bigendian", arr=be), "dtype")
    two = good.reshape(3, 100)
    put("twod", two)
    cases["two_d"] = (row("twod", arr=two), "not 1-D")
    nan = good.copy(); nan[7] = np.nan
    put("nan", nan)
    cases["nan"] = (row("nan", arr=nan), "non-finite")
    inf = good.copy(); inf[7] = np.inf
    put("inf", inf)
    cases["inf"] = (row("inf", arr=inf), "non-finite")
    obj = np.array([good, None], dtype=object)
    put("pickled", obj, allow_pickle=True)
    cases["pickled_object"] = (row("pickled"), "unreadable")
    npz = io.BytesIO(); np.savez(npz, x=good)
    put("npz", raw=npz.getvalue())
    cases["npz_named_npy"] = (row("npz"), "not an array")
    cases["wrong_length"] = (row("good", T=299), "length")
    cases["T_below_240"] = (row("good", T=239), "< 240")
    cases["T_malformed"] = (dict(key="D-good", T="abc", x_sha256=MS.sha(good)), "T malformed")
    cases["T_missing"] = (dict(key="D-good", x_sha256=MS.sha(good)), "T malformed")
    cases["digest_empty"] = (row("good", h=""), "x_sha256 malformed")
    cases["digest_short"] = (row("good", h=MS.sha(good)[:63]), "x_sha256 malformed")
    cases["digest_upper"] = (row("good", h=MS.sha(good).upper()), "x_sha256 malformed")
    cases["digest_raw_bytes"] = (row("good", h=P.sha(good.tobytes())), "x_digest")
    cases["digest_other_array"] = (row("good", h=MS.sha(good + 1e-12)), "x_digest")
    cases["key_path"] = (dict(key="../D-good", T="300", x_sha256=MS.sha(good)), "key malformed")
    cases["key_empty"] = (dict(key="", T="300", x_sha256=MS.sha(good)), "key malformed")
    bad = {}
    for name, (r, frag) in cases.items():
        try:
            x, why = A.load_x(r, tmp)
        except Exception as exc:
            bad[name] = f"raised {type(exc).__name__}: {exc}"
            continue
        if x is not None or not why or frag not in why:
            bad[name] = dict(x=None if x is None else "ARRAY", why=why, want=frag)
    ok_good = A.load_x(row("good"), tmp)[1] is None
    record("load_x_rejects_malformed_missing_empty", sorted(cases), "all (None, reason); good accepted",
           dict(bad=bad, good_accepted=ok_good), None, not bad and ok_good)


def _npy_bytes(a):
    b = io.BytesIO()
    np.save(b, a)
    return b


def t_input_fail_closed(old, tmp):
    """audit_base writes no rows for a base whose D0 or any Dn input is not as generated."""
    job, xs = fixture_job_small(tmp, old)
    out = {}
    for name, mut in (("dn_digest", lambda j: j["dns"][0].__setitem__("x_sha256", P.sha(xs["D1"].tobytes()))),
                      ("d0_digest", lambda j: j["d0"].__setitem__("x_sha256", P.sha(xs["D0"].tobytes()))),
                      ("dn_missing", lambda j: j["dns"][1].__setitem__("key", "D-test-absent")),
                      ("dn_T", lambda j: j["dns"][2].__setitem__("T", 5818))):
        j = copy.deepcopy(job)
        mut(j)
        try:
            A.audit_base(j, old, fake_encoder)
            out[name] = "no exception (rows written)"
        except A.InputError as exc:
            out[name] = "InputError: " + str(exc)[:120]
    record("audit_base_input_mismatch_raises", sorted(out), "InputError for each", out, None,
           all(v.startswith("InputError") for v in out.values()))


_SMALL = {}


def fixture_job_small(tmp, old):
    """D0 + D1, D2, D7 of fixture() with generator digests, as a plan() job (every Dn has injections).
    Built once; callers get deep copies."""
    if "job" not in _SMALL:
        sub = tmp / "small"
        sub.mkdir()
        job, xs = fixture(sub, old)
        job = dict(job, dns=[d for d in job["dns"] if d["variant"] in ("D1", "D2", "D7")])
        job["injections"] = {d["key"]: job["injections"][d["key"]] for d in job["dns"]}
        _SMALL.update(job=job, xs=xs)
    return copy.deepcopy(_SMALL["job"]), _SMALL["xs"]


def as_csv_rows(cols, rows):
    return list(csv.DictReader(io.StringIO(A.csv_bytes(cols, rows).decode())))


def t_verify(old, tmp):
    job, xs = fixture_job_small(tmp, old)
    w, c, k = A.audit_base(job, old, fake_encoder)
    W_, C_, K_ = as_csv_rows(A.WIN_COLS, w), as_csv_rows(A.CHG_COLS, c), as_csv_rows(A.KEY_COLS, k)
    E, fail = A.verify([job], K_, W_, C_)
    want = dict(bases=1, keys=4, windows=3 * 93, changes=4 + 4 + 2, windows_with_change=4 + 4 + 1, injections=4)
    record("verify_clean_fixture", want, dict(expected=want, failures=[]), dict(expected=E, failures=fail), None,
           E == want and not fail and A.stage_status(fail, []) == "OK")
    # token mismatch only: not an integrity failure, status TOKEN_HASH_MISMATCH
    jt = copy.deepcopy(job)
    jt["dns"][0]["token_sha256"] = "0" * 64
    wt, ct, kt = A.audit_base(jt, old, fake_encoder)
    Kt = as_csv_rows(A.KEY_COLS, kt)
    Et, ft = A.verify([jt], Kt, as_csv_rows(A.WIN_COLS, wt), as_csv_rows(A.CHG_COLS, ct))
    tm = [r["key"] for r in Kt if r["token_accepted"] != "1"]
    record("verify_token_mismatch_only", {}, dict(failures=[], status="TOKEN_HASH_MISMATCH"),
           dict(failures=ft, status=A.stage_status(ft, tm)), None,
           not ft and A.stage_status(ft, tm) == "TOKEN_HASH_MISMATCH")
    # the failed replay 1 shape: every key x_sha256_ok 0 / input_mismatch, token accepted, zero rows
    K1 = [dict(r, x_sha256_ok="0", status="input_mismatch", n_x_diff="", n_x_diff_outside_support="",
               n_injections="", n_windows_with_change="") for r in K_]
    E1, f1 = A.verify([job], K1, [], [])
    tm1 = [r["key"] for r in K1 if r["token_accepted"] != "1"]
    record("verify_failed_run1_shape_is_FAIL", dict(keys=len(K1), windows=0, changes=0),
           "FAIL (old code said OK)", dict(status=A.stage_status(f1, tm1), n_failures=len(f1), first=f1[:3]), None,
           A.stage_status(f1, tm1) == "FAIL" and not tm1
           and any(f.startswith("windows: 0 rows") for f in f1) and any(f.startswith("changes: 0 rows") for f in f1)
           and sum("x_sha256_ok" in f for f in f1) == len(K1))
    # single mutations, each must fail
    muts = {
        "drop_window_row": (K_, W_[:-1], C_),
        "drop_change_row": (K_, W_, C_[1:]),
        "duplicate_key_row": (K_ + K_[:1], W_, C_),
        "missing_key_row": (K_[1:], W_, C_),
        "x_sha256_ok_0": ([dict(K_[1], x_sha256_ok="0")] + [r for i, r in enumerate(K_) if i != 1], W_, C_),
        "status_input_mismatch": ([dict(K_[2], status="input_mismatch")] + [r for i, r in enumerate(K_) if i != 2],
                                  W_, C_),
        "status_ok_with_token_mismatch": ([dict(K_[1], token_accepted="0")] + [r for i, r in enumerate(K_) if i != 1],
                                          W_, C_),
        "x_diff_outside_support": ([dict(K_[1], n_x_diff_outside_support="1")]
                                   + [r for i, r in enumerate(K_) if i != 1], W_, C_),
        "n_injections_wrong": ([dict(K_[1], n_injections="0")] + [r for i, r in enumerate(K_) if i != 1], W_, C_),
        "dn_equals_d0": ([dict(K_[1], n_x_diff="0")] + [r for i, r in enumerate(K_) if i != 1], W_, C_),
        "has_change_cleared": (K_, [dict(r, has_change="0") for r in W_], C_),
        "observable_without_token": (K_, [dict(W_[0], observable="1", token_accepted="0")] + W_[1:], C_),
        "window_index_shifted": (K_, [dict(W_[0], window="93")] + W_[1:], C_),
        "all_empty": ([], [], []),
    }
    missed = []
    for name, (kk, ww, cc) in muts.items():
        _, f = A.verify([job], kk, ww, cc)
        if not f or A.stage_status(f, []) != "FAIL":
            missed.append(name)
    record("verify_mutations_fail_closed", sorted(muts), "every mutation -> FAIL", dict(not_detected=missed),
           None, not missed)
    _, f0 = A.verify([], [], [], [])
    record("verify_no_bases_fails", {}, "FAIL", A.stage_status(f0, []), None, A.stage_status(f0, []) == "FAIL")


# ------------------------------------------------------------------ production, read-only
def sha_files(paths):
    return {str(p): A.P.sha_file(p) for p in paths}


def t_production(old):
    """plan() of dev and confirm: every D0..D7 array vs manifest x_sha256 and digests.txt (generator digest);
    then one real DEV base through audit_base() with the fake encoder. Nothing is written; every file read is
    hashed before and after."""
    W = A.WORK
    watch = []
    for st in ("dev", "confirm"):
        syn = W / "private" / "synth" / st
        watch += [syn / n for n in ("manifest.csv", "digests.txt", "injections_D.csv", "events_D.csv")]
        watch += [W / "private" / "pred" / st / "SEAL.json"]
        watch += sorted((W / "inputs" / "synth" / st / "D").glob("*.npy"))
    before = sha_files(watch)
    audit_out = sorted(str(p) for p in (W / "private").glob("audit_synth*"))
    plans, summary = {}, {}
    for st in ("dev", "confirm"):
        t = monotonic()
        pl = A.plan(st)
        plans[st] = pl
        man = [r for r in csv.DictReader(open(W / "private" / "synth" / st / "manifest.csv"))
               if r["module"] == "D" and r["variant"] in ("D0",) + A.VARIANTS]
        raw = sum(P.sha(np.load(W / "inputs" / "synth" / st / "D" / (r["key"] + ".npy")).tobytes()) == r["x_sha256"]
                  for r in man)
        E = A.verify(pl["jobs"], [], [], [])[0]
        summary[st] = dict(bases=len(pl["jobs"]), inputs_checked=pl["inputs_checked"], manifest_rows=len(man),
                           problems=len(pl["problems"]), first=pl["problems"][:3], raw_tobytes_matches=raw,
                           manifest_sha256=pl["manifest_sha256"], digests_sha256=pl["digests_sha256"],
                           injections_sha256=pl["injections_sha256"], events_sha256=pl["events_sha256"],
                           seal_sha256=pl["seal_sha256"], expected=E, seconds=round(monotonic() - t, 1))
    ok = all(s["problems"] == 0 and s["inputs_checked"] == s["manifest_rows"] == 8 * s["bases"] > 0
             and s["raw_tobytes_matches"] == 0 for s in summary.values())
    record("production_inputs_generator_digest_all_D0_D7", {}, dict(dev=256, confirm=1024, problems=0,
                                                                     raw_tobytes_matches=0), summary, None, ok)
    # one real DEV base, fake encoder: tables complete, all inputs accepted; tokens of course not accepted
    job = plans["dev"]["jobs"][0]
    t = monotonic()
    w, c, k = A.audit_base(job, old, fake_encoder)
    Wr, Cr, Kr = as_csv_rows(A.WIN_COLS, w), as_csv_rows(A.CHG_COLS, c), as_csv_rows(A.KEY_COLS, k)
    E, fail = A.verify([job], Kr, Wr, Cr)
    tm = [r["key"] for r in Kr if r["token_accepted"] != "1"]
    obs = dict(base_id=job["base_id"], d0_key=job["d0"]["key"], T=job["d0"]["T"], expected=E,
               rows=dict(keys=len(Kr), windows=len(Wr), changes=len(Cr)), failures=fail[:5],
               x_sha256_ok=sorted({r["x_sha256_ok"] for r in Kr}), statuses=sorted({r["status"] for r in Kr}),
               token_mismatch=len(tm), status=A.stage_status(fail, tm),
               windows_img_diff=sum(r["img_equal"] == "0" for r in Wr),
               x_diff_outside_support=sum(int(r["n_x_diff_outside_support"] or 0) for r in Kr),
               seconds=round(monotonic() - t, 1))
    ok = (not fail and len(Wr) == E["windows"] == 7 * A.P.windows(int(job["d0"]["T"])) > 0
          and len(Cr) == E["changes"] > 0 and len(Kr) == 8 and obs["x_sha256_ok"] == ["1"]
          and obs["status"] == "TOKEN_HASH_MISMATCH" and obs["windows_img_diff"] > 0
          and obs["x_diff_outside_support"] == 0)
    record("production_dev_base_mock_encoder_tables_complete", dict(base=job["base_id"]),
           "no integrity failures, 7W window rows, expected change rows, status TOKEN_HASH_MISMATCH (mock tokens)",
           obs, None, ok)
    # same base with the sealed token hashes replaced by the mock ones: the full OK path, observable rows
    ja = copy.deepcopy(job)
    hashes = {r["key"]: r["token_sha256_replay"] for r in k}
    ja["d0"]["token_sha256"] = hashes[ja["d0"]["key"]]
    for d in ja["dns"]:
        d["token_sha256"] = hashes[d["key"]]
    w2, c2, k2 = A.audit_base(ja, old, fake_encoder)
    W2, C2, K2 = as_csv_rows(A.WIN_COLS, w2), as_csv_rows(A.CHG_COLS, c2), as_csv_rows(A.KEY_COLS, k2)
    E2, f2 = A.verify([ja], K2, W2, C2)
    tm2 = [r["key"] for r in K2 if r["token_accepted"] != "1"]
    obs2 = dict(status=A.stage_status(f2, tm2), failures=f2[:5], observable_windows=sum(r["observable"] == "1" for r in W2),
                observable_changes=sum(r["observable"] == "1" for r in C2),
                windows_tok_diff=sum(int(r["n_windows_tok_diff"] or 0) for r in K2),
                same_pixels=[r["n_px_diff"] for r in W2] == [r["n_px_diff"] for r in Wr])
    ok = (obs2["status"] == "OK" and obs2["observable_windows"] == len(W2) and obs2["observable_changes"] > 0
          and obs2["windows_tok_diff"] > 0 and obs2["same_pixels"])
    record("production_dev_base_mock_tokens_accepted_OK", dict(base=job["base_id"]), "status OK, rows observable",
           obs2, None, ok)
    after = sha_files(watch)
    changed = sorted(p for p in before if before[p] != after.get(p))
    audit_after = sorted(str(p) for p in (W / "private").glob("audit_synth*"))
    record("production_read_only", dict(files_hashed=len(before)), dict(changed=[], audit_dirs_unchanged=True),
           dict(changed=changed, audit_dirs=audit_after), None, not changed and audit_out == audit_after)


def main():
    import torch
    assert not torch.cuda.is_available(), "run CPU-only: CUDA_VISIBLE_DEVICES=''"
    old = P.load_old()
    tmp = Path(tempfile.mkdtemp(dir=A.WORK / "private", prefix="test_audit_inputs_"))
    try:
        t_digest_regression(tmp)
        t_load_x_rejects(tmp)
    finally:
        shutil.rmtree(tmp)
    t_geometry()
    t_renderer_mapping(old)
    t_audit(old)
    t_production(old)
    print("FAILED:" if FAILS else "ALL PASS", FAILS)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
