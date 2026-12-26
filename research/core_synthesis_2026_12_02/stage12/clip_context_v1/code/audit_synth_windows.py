"""Post-seal, measurement-only window audit for synthetic D (RETURN.md section 2B stages, SYNTH.md section 2).

    set -a; . $WORK/env.sh; set +a; cd $WORK/code
    $PY -B audit_synth_windows.py dev confirm            # CPU only: integrity check + plan, writes nothing
    $PY -B audit_synth_windows.py dev confirm --gpu      # replay (only when the GPU is authorised)

For each base (one D0 held at a time) the D0 and D1..D7 inputs are re-rendered with the pinned full()
renderer (encode.normalize, same figure) and re-encoded with the pinned tokens() (batch 16 from window 0,
FP32, TF32 off, memory fraction 0.25 per process): exactly the sealed path. Every re-encoded float32
token array must hash to the sealed diag `token_sha256`; otherwise its token fields stay empty and the
row is flagged `token_hash_mismatch_*` (pixels are still measured). Nothing is scored; pred, diag,
eval and decision files are only read. Images and tokens are never written.

Inputs fail closed. Every D0..D7 array must be a 1-D little-endian float64 .npy of the manifest length
T >= 240, finite, whose generator-native digest x_digest() = make_synth.sha() = SHA-256 of
dtype.str + str(shape) + C-order bytes equals both manifest x_sha256 and digests.txt. plan() checks all
of them on the CPU before any GPU work and refuses the stage on any problem; audit_base() raises
InputError instead of writing rows. After the replay verify() recomputes the expected row counts from
the plan (7 * W window rows per base, one change row per covering window or one for an uncovered
injection, keys D0..D7, windows with a change) and checks every key row (x_sha256_ok, status, injection
count, no raw change outside the injection support). run.json status: OK only with zero integrity
failures and every token hash accepted; TOKEN_HASH_MISMATCH (tables complete, some token fields empty);
FAIL (any integrity failure, listed in run.json integrity.failures). The process exits non-zero unless
every stage is OK. Part receipts carry the audit code digest; parts from other code are redone.

Outputs, $WORK/private/audit_synth/<stage>/ (joins: (stage,key,window) = stages.csv key/window):
  windows.csv.gz  one row per (key, window) for D1..D7 vs their D0
  changes.csv.gz  one row per (key, injection_id, covering window); uncovered injections get one row
                  with an empty window and observable=0 (e.g. D7 last point in a 1- or 59-point tail)
  keys.csv.gz     one row per key (D0 included): input/token digests, counts, timings
  run.json        UTC, command, code digests (checked against the stage SEAL), counts, resources,
                  output SHA-256s, definitions
Definitions: window w (start s = 60w) covers samples [s, s+240); sample t maps to pixel x = (t-s)*k with
k = 240/239. A change on samples [a,b) is seen by window w iff [a,b) meets [s,s+240); with lo = max(a,s),
hi = min(b,s+240) it alters the line segments from lo-1 to hi, so its predicted pixel range is
[floor((max(lo-1,s)-s)k) - 2, ceil((min(hi,s+239)-s)k) + 2] clipped to [0,239] (2 px for line width and
antialiasing). Patch column = px // 16, patch cell (i,j) = (y//16, x//16), token index i*15+j. "local" =
patch columns predicted for the change(s) in that window, all 15 rows; "nonlocal" = the other columns.
Token deltas: per cell L2 of (Dn - D0) and cosine(D0, Dn) in float64 from the float32 tokens.
Injection supports come from the private injections_D.csv; uncovered = no full window contains a
changed sample (D7 last point when the tail is 1 or 59 points). Flags: token_hash_mismatch_d0/_dn,
pixel_invisible (change inside the window but predicted local pixels identical), nonlocal_pixels_changed
(pixels outside the local columns changed: global detrend/min-max rescale, or Agg path simplification on
near-noiseless runs; with noise >= 0.002 no spill beyond the prediction was observed), tail_uncovered,
partly_in_tail.
"""

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import io
import json
import math
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import resource
import subprocess
import sys
from time import monotonic

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(HERE))
import predict as P          # frozen; used read-only for load_old(), env(), sha helpers

VARIANTS = ("D1", "D2", "D3", "D4", "D5", "D6", "D7")
SCALE = 240 / 239
MARGIN = 2
AUDIT_SHA = P.sha_file(Path(__file__).resolve())
HEX = frozenset("0123456789abcdef")
MAX_FAILURES = 50                     # failures listed in run.json / log (the count is always complete)


class InputError(RuntimeError):
    """An input array or its manifest row is not as generated: nothing is written for that base."""


def x_digest(a):
    """Generator-native digest (make_synth.sha): SHA-256 of dtype.str + str(shape) + C-order bytes.
    This is the format of manifest.csv x_sha256 and digests.txt; a raw tobytes() hash never matches."""
    a = np.ascontiguousarray(a)
    return hashlib.sha256(a.dtype.str.encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def is_digest(h):
    return isinstance(h, str) and len(h) == 64 and set(h) <= HEX
WIN_COLS = ("stage d0_key key variant base_id family_index base_index window window_start T W "
            "raw_equal norm_equal has_change local_cols fallback_d0 fallback_dn "
            "img_equal n_px_diff px_diff_xmin px_diff_xmax px_diff_by_col n_cells_px_diff "
            "local_img_equal nonlocal_img_equal token_accepted tok_equal n_cells_tok_diff "
            "n_cells_tok_diff_px_equal tok_maxabs tok_l2_max tok_l2_mean tok_cos_min tok_l2max_by_col "
            "local_tok_l2_max local_tok_cos_min nonlocal_tok_l2_max observable flags").split()
CHG_COLS = ("stage d0_key key variant injection_id event_ids kind shape start end width "
            "n_windows_covering uncovered_samples window window_start sample_lo sample_hi "
            "px_lo px_hi patch_col_lo patch_col_hi edge_col centre_only obs_px_xmin obs_px_xmax "
            "local_img_equal token_accepted local_tok_l2_max local_tok_cos_min observable flags").split()
KEY_COLS = ("stage key d0_key variant base_id family_index base_index T W x_sha256_ok "
            "token_sha256_sealed token_sha256_replay token_accepted d0_token_accepted "
            "n_x_diff n_x_diff_outside_support n_injections n_injections_uncovered "
            "n_windows_with_change n_windows_img_diff n_windows_tok_diff encode_s compare_s status").split()


def utc():
    return datetime.now(timezone.utc).isoformat()


def fmt(v):
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return str(v)


def csv_bytes(cols, rows, header=True):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    if header:
        w.writerow(cols)
    for r in rows:
        w.writerow([fmt(r.get(c)) for c in cols])
    return buf.getvalue().encode()


def gz(data):
    out = io.BytesIO()
    with gzip.GzipFile(fileobj=out, mode="wb", mtime=0, filename="") as g:
        g.write(data)
    return out.getvalue()


def atomic(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


# ------------------------------------------------------------------ geometry
def affected(a, b, s):
    """Change on samples [a,b) seen by the window starting at s: (lo, hi, px_lo, px_hi, col_lo, col_hi)
    or None if no changed sample is inside [s, s+240)."""
    lo, hi = max(a, s), min(b, s + 240)
    if lo >= hi:
        return None
    x0 = (max(lo - 1, s) - s) * SCALE
    x1 = (min(hi, s + 239) - s) * SCALE
    px_lo = max(0, math.floor(x0) - MARGIN)
    px_hi = min(239, math.ceil(x1) + MARGIN)
    return lo, hi, px_lo, px_hi, px_lo // 16, px_hi // 16


def windows_of(T):
    return P.windows(T)


# ------------------------------------------------------------------ rendering + encoding
def render_encode(old, x, encoder):
    """Pinned normalize + full(); `encoder(image_iter, W)` -> float32 [W,225,C]. The images given to the
    encoder are exactly those full() yields; uint8 copies are kept for pixel comparison."""
    W = windows_of(len(x))
    z = old.encode.normalize(x)
    store = []

    def tee():
        for im in old.predict.full(z):
            store.append(np.rint(im * 255).astype(np.uint8))
            yield im
    tok = encoder(tee(), W)
    imgs = np.stack(store)
    assert imgs.shape == (W, 3, 240, 240) and len(tok) == W
    return z, imgs, tok


def gpu_encoder(old, weights, renderer):
    def enc(images, W):
        return old.predict.tokens(images, W, 16, weights, renderer)
    return enc


# ------------------------------------------------------------------ comparison (pure, CPU)
def token_stats(t0, tn):
    """Per window/cell: changed bitwise, L2 of the difference, cosine between D0 and Dn tokens."""
    d = tn.astype(np.float64) - t0.astype(np.float64)
    l2 = np.sqrt((d * d).sum(-1))                                       # [W,225]
    n0 = np.sqrt((t0.astype(np.float64) ** 2).sum(-1))
    nn = np.sqrt((tn.astype(np.float64) ** 2).sum(-1))
    cos = (t0.astype(np.float64) * tn).sum(-1) / np.maximum(n0 * nn, 1e-300)
    changed = (t0 != tn).any(-1)
    return dict(changed=changed, l2=l2, cos=cos, maxabs=np.abs(d).max(-1))


def compare(meta, x0, xn, z0, zn, imgs0, imgsn, tok0, tokn, acc0, accn, injections, fb0, fbn):
    """D0 vs Dn for one key. Returns (window rows, change rows, key-row fields)."""
    T = len(x0)
    W = len(imgs0)
    tok_ok = bool(acc0 and accn and tok0 is not None and tokn is not None)
    st = token_stats(tok0, tokn) if tok_ok else None
    pxdiff = (imgs0 != imgsn).any(1)                                    # [W,240(y),240(x)]
    cells_px = pxdiff.reshape(W, 15, 16, 15, 16).any((2, 4)).reshape(W, 225)
    by_col = pxdiff.sum(1).reshape(W, 15, 16).sum(-1)                   # [W,15]
    mismatch = [f for f, ok in (("token_hash_mismatch_d0", acc0), ("token_hash_mismatch_dn", accn)) if not ok]
    # per window: which injections it sees
    seen = {w: [] for w in range(W)}
    for inj in injections:
        for w in range(W):
            hit = affected(inj["start"], inj["end"], 60 * w)
            if hit:
                seen[w].append((inj, hit))
    common = dict(stage=meta["stage"], d0_key=meta["d0_key"], key=meta["key"], variant=meta["variant"])
    wrows = []
    for w in range(W):
        s = 60 * w
        cols = sorted({c for _, h in seen[w] for c in range(h[4], h[5] + 1)})
        loc = np.zeros(15, bool)
        loc[cols] = True
        cellmask = np.tile(loc, 15)                                     # cell i*15+j -> column j
        xs = np.flatnonzero(pxdiff[w].any(0))
        r = dict(common, base_id=meta["base_id"], family_index=meta["family_index"],
                 base_index=meta["base_index"], window=w, window_start=s, T=T, W=W,
                 raw_equal=np.array_equal(x0[s:s + 240], xn[s:s + 240]),
                 norm_equal=np.array_equal(z0[s:s + 240], zn[s:s + 240]),
                 has_change=bool(seen[w]), local_cols=";".join(map(str, cols)),
                 fallback_d0=bool(fb0[w]), fallback_dn=bool(fbn[w]),
                 img_equal=not len(xs), n_px_diff=int(pxdiff[w].sum()),
                 px_diff_xmin=int(xs[0]) if len(xs) else None, px_diff_xmax=int(xs[-1]) if len(xs) else None,
                 px_diff_by_col=";".join(map(str, by_col[w].tolist())), n_cells_px_diff=int(cells_px[w].sum()),
                 local_img_equal=(not pxdiff[w][:, np.repeat(loc, 16)].any()) if cols else None,
                 nonlocal_img_equal=not pxdiff[w][:, ~np.repeat(loc, 16)].any(),
                 token_accepted=tok_ok)
        flags = list(mismatch)
        if seen[w] and r["local_img_equal"]:
            flags.append("pixel_invisible")
        if not r["nonlocal_img_equal"]:
            flags.append("nonlocal_pixels_changed")
        if tok_ok:
            ch, l2, cs = st["changed"][w], st["l2"][w], st["cos"][w]
            r.update(tok_equal=not ch.any(), n_cells_tok_diff=int(ch.sum()),
                     n_cells_tok_diff_px_equal=int((ch & ~cells_px[w]).sum()),
                     tok_maxabs=float(st["maxabs"][w].max()), tok_l2_max=float(l2.max()),
                     tok_l2_mean=float(l2.mean()), tok_cos_min=float(cs.min()),
                     tok_l2max_by_col=";".join(repr(float(v)) for v in l2.reshape(15, 15).max(0)),
                     local_tok_l2_max=float(l2[cellmask].max()) if cols else None,
                     local_tok_cos_min=float(cs[cellmask].min()) if cols else None,
                     nonlocal_tok_l2_max=float(l2[~cellmask].max()) if (~cellmask).any() else None)
        r["observable"] = tok_ok
        r["flags"] = ";".join(flags)
        wrows.append(r)
    # per injection x covering window
    crows, uncovered = [], 0
    last = 60 * (W - 1) + 240
    for inj in injections:
        cov = [(w, h) for w in range(W) for i, h in seen[w] if i is inj]
        base = dict(common, injection_id=inj["injection_id"], event_ids=inj.get("event_ids", ""),
                    kind=inj["kind"], shape=inj["shape"], start=inj["start"], end=inj["end"],
                    width=inj["end"] - inj["start"], n_windows_covering=len(cov),
                    uncovered_samples=max(0, inj["end"] - max(inj["start"], last)))
        if not cov:
            uncovered += 1
            reason = "tail_uncovered" if inj["start"] >= last else "not_covered"
            crows.append(dict(base, token_accepted=tok_ok, observable=False, flags=";".join([reason] + mismatch)))
            continue
        for w, (lo, hi, pl, ph, cl, chh) in cov:
            pm = np.zeros(240, bool)
            pm[cl * 16:(chh + 1) * 16] = True
            xs = np.flatnonzero(pxdiff[w].any(0))
            row = dict(base, window=w, window_start=60 * w, sample_lo=lo, sample_hi=hi, px_lo=pl, px_hi=ph,
                       patch_col_lo=cl, patch_col_hi=chh, edge_col=bool(cl < 2 or chh > 12),
                       centre_only=bool(cl >= 2 and chh <= 12),
                       obs_px_xmin=int(xs[0]) if len(xs) else None, obs_px_xmax=int(xs[-1]) if len(xs) else None,
                       local_img_equal=not pxdiff[w][:, pm].any(), token_accepted=tok_ok, observable=tok_ok)
            flags = list(mismatch)
            if row["local_img_equal"]:
                flags.append("pixel_invisible")
            if inj["end"] > last:
                flags.append("partly_in_tail")
            if tok_ok:
                cm = np.tile(np.arange(15) >= cl, 15) & np.tile(np.arange(15) <= chh, 15)
                row.update(local_tok_l2_max=float(st["l2"][w][cm].max()), local_tok_cos_min=float(st["cos"][w][cm].min()))
            row["flags"] = ";".join(flags)
            crows.append(row)
    # raw-level change check against the injection supports
    support = np.zeros(T, bool)
    for inj in injections:
        support[inj["start"]:inj["end"]] = True
    xd = x0 != xn
    key = dict(n_x_diff=int(xd.sum()), n_x_diff_outside_support=int((xd & ~support).sum()),
               n_injections=len(injections), n_injections_uncovered=uncovered,
               n_windows_with_change=sum(bool(seen[w]) for w in range(W)),
               n_windows_img_diff=int(pxdiff.any((1, 2)).sum()),
               n_windows_tok_diff=int(st["changed"].any(1).sum()) if tok_ok else None)
    return wrows, crows, key


# ------------------------------------------------------------------ one base
def load_x(row, inputs):
    """(x, None) when inputs/D/<key>.npy is exactly the generated array of the manifest row, else
    (None, reason). Never raises for bad data: missing, unreadable, pickled, wrong dtype/ndim/length,
    empty, non-finite, malformed manifest digest or digest mismatch are all reasons."""
    key = row.get("key")
    if not isinstance(key, str) or not key or "/" in key:
        return None, "manifest key malformed"
    if not is_digest(row.get("x_sha256")):
        return None, "manifest x_sha256 malformed"
    try:
        T = int(row["T"])
    except (KeyError, TypeError, ValueError):
        return None, "manifest T malformed"
    if T < 240:
        return None, f"manifest T={T} < 240"
    p = Path(inputs) / "D" / (key + ".npy")
    if not p.is_file():
        return None, "missing file"
    try:
        x = np.load(p, allow_pickle=False)
    except Exception as exc:                                    # truncated, zero bytes, pickled, not .npy
        return None, f"unreadable ({type(exc).__name__})"
    if not isinstance(x, np.ndarray):
        getattr(x, "close", lambda: None)()
        return None, f"not an array ({type(x).__name__})"
    if x.dtype.str != "<f8":
        return None, f"dtype {x.dtype.str} != <f8"
    if x.ndim != 1:
        return None, f"shape {x.shape} not 1-D"
    if x.size == 0:
        return None, "empty array"
    if len(x) != T:
        return None, f"length {len(x)} != manifest T {T}"
    if not np.isfinite(x).all():
        return None, "non-finite values"
    h = x_digest(x)
    if h != row["x_sha256"]:
        return None, f"x_digest {h} != manifest {row['x_sha256']}"
    return x, None


def audit_base(job, old, encoder, cpu=None):
    """job: dict(stage, inputs, base meta, d0 {key,..., token_sha256, fallback}, dns [...], injections).
    Returns (window rows, change rows, key rows). Raises InputError (no rows) if any input of the base is
    not as generated or a Dn length differs from D0."""
    inputs = Path(job["inputs"])
    d0 = job["d0"]
    x0, why = load_x(d0, inputs)
    if why:
        raise InputError(f"{job['base_id']} {d0['key']} D0: {why}")
    t = monotonic()
    z0, im0, tok0 = render_encode(old, x0, encoder)
    enc0 = monotonic() - t
    h0 = P.sha(np.ascontiguousarray(tok0, dtype=np.float32).tobytes())
    acc0 = h0 == d0["token_sha256"]
    keyrows = [dict(stage=job["stage"], key=d0["key"], d0_key=d0["key"], variant="D0", base_id=job["base_id"],
                    family_index=job["family_index"], base_index=job["base_index"], T=len(x0), W=len(im0),
                    x_sha256_ok=True, token_sha256_sealed=d0["token_sha256"], token_sha256_replay=h0,
                    token_accepted=acc0, d0_token_accepted=acc0, encode_s=enc0,
                    status="ok" if acc0 else "token_hash_mismatch")]
    wrows, crows = [], []
    pending = None

    def finish(p):
        dn, xn, zn, imn, tokn, hn, encn = p
        t1 = monotonic()
        accn = hn == dn["token_sha256"]
        meta = dict(stage=job["stage"], d0_key=d0["key"], key=dn["key"], variant=dn["variant"],
                    base_id=job["base_id"], family_index=job["family_index"], base_index=job["base_index"])
        kr = dict(meta, T=len(xn), W=len(imn), x_sha256_ok=True, token_sha256_sealed=dn["token_sha256"],
                  token_sha256_replay=hn, token_accepted=accn, d0_token_accepted=acc0, encode_s=encn)
        inj = job["injections"].get(dn["key"], [])
        w_, c_, k_ = compare(meta, x0, xn, z0, zn, im0, imn, tok0, tokn, acc0, accn, inj, d0["fallback"],
                             dn["fallback"])
        if len(w_) != len(im0) or len(c_) < len(inj):
            raise RuntimeError(f"{dn['key']}: {len(w_)} window rows for W={len(im0)}, {len(c_)} change rows "
                               f"for {len(inj)} injections")
        kr.update(k_, compare_s=monotonic() - t1,
                  status="ok" if (acc0 and accn) else "token_hash_mismatch")
        return w_, c_, kr

    for dn in job["dns"]:
        xn, why = load_x(dn, inputs)
        if why:
            raise InputError(f"{job['base_id']} {dn['key']} {dn['variant']}: {why}")
        if len(xn) != len(x0):
            raise InputError(f"{job['base_id']} {dn['key']} {dn['variant']}: length {len(xn)} != D0 {len(x0)}")
        t = monotonic()
        zn, imn, tokn = render_encode(old, xn, encoder)
        encn = monotonic() - t
        hn = P.sha(np.ascontiguousarray(tokn, dtype=np.float32).tobytes())
        item = (dn, xn, zn, imn, tokn, hn, encn)
        if pending is not None:
            w_, c_, k_ = pending.result() if cpu else pending
            wrows += w_; crows += c_; keyrows.append(k_)
        pending = cpu.submit(finish, item) if cpu else finish(item)
    if pending is not None:
        w_, c_, k_ = pending.result() if cpu else pending
        wrows += w_; crows += c_; keyrows.append(k_)
    return wrows, crows, keyrows


# ------------------------------------------------------------------ plan (CPU, read-only)
def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def plan(stage):
    priv = WORK / "private"
    seal_path = priv / "pred" / stage / "SEAL.json"
    seal = json.loads(seal_path.read_text())
    inputs = WORK / "inputs" / "synth" / stage
    syn = priv / "synth" / stage
    man = [r for r in read_csv(syn / "manifest.csv") if r["module"] == "D" and r["variant"] in ("D0",) + VARIANTS]
    ev = {}
    for r in read_csv(syn / "events_D.csv"):
        for iid in r["injection_ids"].split("|"):
            ev.setdefault((r["key"], iid), []).append(r["event_id"])
    inj = {}
    for r in read_csv(syn / "injections_D.csv"):
        inj.setdefault(r["key"], []).append(dict(injection_id=r["injection_id"], kind=r["kind"], shape=r["shape"],
                                                 start=int(r["start"]), end=int(r["end"]),
                                                 event_ids="|".join(ev.get((r["key"], r["injection_id"]), []))))
    dig, problems = {}, []
    dig_path = syn / "digests.txt"
    if dig_path.is_file():
        for line in dig_path.read_text().splitlines():
            parts = line.split("\t")
            if len(parts) == 3 and parts[0] == "D":
                dig[parts[1]] = parts[2]
    else:
        problems.append("digests.txt missing")
    bases = {}
    for r in man:
        bases.setdefault(r["base_id"], {})
        if r["variant"] in bases[r["base_id"]]:
            problems.append(f"{r['base_id']}: duplicate {r['variant']}")
        bases[r["base_id"]][r["variant"]] = r
    if not bases:
        problems.append("manifest has no D0..D7 rows")
    jobs, checked = [], 0
    for bid in sorted(bases, key=lambda b: (int(bases[b]["D0"]["family_index"]), int(bases[b]["D0"]["base_index"]))
                      if "D0" in bases[b] else (1 << 30, 0)):
        vs = bases[bid]
        if set(vs) != {"D0", *VARIANTS}:
            problems.append(f"{bid}: variants {sorted(vs)}")
            continue
        # inputs: every array exactly as generated (manifest and digests.txt), Dn length = D0, injections sane
        for v in ("D0",) + VARIANTS:
            r = vs[v]
            x, why = load_x(r, inputs)
            checked += 1
            if why:
                problems.append(f"{r['key']} {v}: {why}")
            elif dig.get(r["key"]) != r["x_sha256"]:
                problems.append(f"{r['key']} {v}: digests.txt {dig.get(r['key'])} != manifest x_sha256")
            if v != "D0":
                if r["T"] != vs["D0"]["T"]:
                    problems.append(f"{r['key']} {v}: T {r['T']} != D0 T {vs['D0']['T']}")
                ij = inj.get(r["key"], [])
                if not ij:
                    problems.append(f"{r['key']} {v}: no injections")
                if any(not 0 <= q["start"] < q["end"] <= int(r["T"]) for q in ij):
                    problems.append(f"{r['key']} {v}: injection outside [0,T)")
        ent = {}
        for v, r in vs.items():
            rel = f"diag/{stage}/{r['key']}.npz"
            if seal["files"].get(rel) != P.sha_file(priv / rel):
                problems.append(f"{r['key']}: diag not as sealed")
            with np.load(priv / rel, allow_pickle=False) as f:
                tsha, fb = str(f["token_sha256"]), f["fallback"].copy()
            ent[v] = dict(key=r["key"], variant=v, T=int(r["T"]), x_sha256=r["x_sha256"], token_sha256=tsha,
                          fallback=fb)
        jobs.append(dict(stage=stage, inputs=str(inputs), base_id=bid, family_index=int(vs["D0"]["family_index"]),
                         base_index=int(vs["D0"]["base_index"]), d0=ent["D0"], dns=[ent[v] for v in VARIANTS],
                         injections={ent[v]["key"]: inj.get(ent[v]["key"], []) for v in VARIANTS}))
    return dict(seal=seal, seal_sha256=P.sha_file(seal_path), jobs=jobs, problems=problems, inputs_checked=checked,
                manifest_sha256=P.sha_file(syn / "manifest.csv"),
                digests_sha256=P.sha_file(dig_path) if dig_path.is_file() else None,
                injections_sha256=P.sha_file(syn / "injections_D.csv"), events_sha256=P.sha_file(syn / "events_D.csv"))


# ------------------------------------------------------------------ fail-closed verification of the tables
def covering(a, b, W):
    """Windows w (start 60w, length 240) that contain at least one sample of [a, b): interval arithmetic,
    independent of affected()."""
    return [w for w in range(W) if 60 * w < b and a < 60 * w + 240]


def expected(job):
    """Per Dn key of one base: W, window rows, change rows, windows with a change, injections."""
    W = P.windows(int(job["d0"]["T"]))
    out = {}
    for dn in job["dns"]:
        inj = job["injections"].get(dn["key"], [])
        cov = [covering(q["start"], q["end"], W) for q in inj]
        out[dn["key"]] = dict(W=W, windows=W, changes=sum(max(1, len(c)) for c in cov),
                              with_change=len(set().union(*cov)) if cov else 0, injections=len(inj))
    return out


def verify(jobs, keys, wins, chg):
    """Final tables (CSV string rows) against the plan. Returns (expected totals, failures). A token hash
    mismatch alone is not a failure here (it is the TOKEN_HASH_MISMATCH status); everything else is."""
    fail = []
    exp, d0s = {}, {}
    for j in jobs:
        d0s[j["d0"]["key"]] = P.windows(int(j["d0"]["T"]))
        exp.update(expected(j))
    E = dict(bases=len(jobs), keys=len(d0s) + len(exp), windows=sum(e["windows"] for e in exp.values()),
             changes=sum(e["changes"] for e in exp.values()),
             windows_with_change=sum(e["with_change"] for e in exp.values()),
             injections=sum(e["injections"] for e in exp.values()))
    if not jobs:
        fail.append("no bases")
    for name, n in (("windows", E["windows"]), ("changes", E["changes"]), ("windows_with_change",
                                                                            E["windows_with_change"])):
        if jobs and n == 0:
            fail.append(f"expected {name} is zero")
    obs = dict(keys=len(keys), windows=len(wins), changes=len(chg),
               windows_with_change=sum(r["has_change"] == "1" for r in wins))
    for k, v in obs.items():
        if v != E[k]:
            fail.append(f"{k}: {v} rows, expected {E[k]}")
    kc = Counter(r["key"] for r in keys)
    want = set(d0s) | set(exp)
    if set(kc) != want:
        fail.append(f"key set: {len(want - set(kc))} missing, {len(set(kc) - want)} unexpected")
    fail += [f"{k}: {n} key rows" for k, n in sorted(kc.items()) if n > 1]
    wk, wc, wi = Counter(), Counter(), {}
    for r in wins:
        wk[r["key"]] += 1
        wc[r["key"]] += r["has_change"] == "1"
        wi.setdefault(r["key"], set()).add(r["window"])
        if r["observable"] != r["token_accepted"]:
            fail.append(f"{r['key']} w{r['window']}: observable {r['observable']} != token_accepted")
    cc = Counter(r["key"] for r in chg)
    for r in keys:
        k = r["key"]
        if r["x_sha256_ok"] != "1":
            fail.append(f"{k}: x_sha256_ok {r['x_sha256_ok']!r}")
        accepted = r["token_accepted"] == "1" and r["d0_token_accepted"] == "1"
        if r["status"] not in ("ok", "token_hash_mismatch") or (r["status"] == "ok") != accepted:
            fail.append(f"{k}: status {r['status']!r} with token_accepted {r['token_accepted']}/"
                        f"{r['d0_token_accepted']}")
        if k in d0s:
            if r["variant"] != "D0" or r["W"] != str(d0s[k]):
                fail.append(f"{k}: D0 row variant {r['variant']} W {r['W']}")
            continue
        e = exp.get(k)
        if e is None:
            continue
        got = dict(W=r["W"], window_rows=wk[k], window_ids=wi.get(k, set()), change_rows=cc[k],
                   with_change=wc[k], n_windows_with_change=r["n_windows_with_change"],
                   n_injections=r["n_injections"], n_x_diff_outside_support=r["n_x_diff_outside_support"])
        want_k = dict(W=str(e["W"]), window_rows=e["windows"], window_ids={str(w) for w in range(e["W"])},
                      change_rows=e["changes"], with_change=e["with_change"],
                      n_windows_with_change=str(e["with_change"]), n_injections=str(e["injections"]),
                      n_x_diff_outside_support="0")
        bad = sorted(f for f in got if got[f] != want_k[f])
        if bad:
            fail.append(f"{k}: " + ", ".join(f"{f} {got[f] if f != 'window_ids' else len(got[f])}"
                                              f"!={want_k[f] if f != 'window_ids' else len(want_k[f])}"
                                              for f in bad))
        if r["n_x_diff"] in ("", "0"):
            fail.append(f"{k}: Dn identical to D0 (n_x_diff {r['n_x_diff']!r})")
    return E, fail


def stage_status(fail, token_mismatch):
    return "FAIL" if fail else "TOKEN_HASH_MISMATCH" if token_mismatch else "OK"


def check_code(seal):
    """Pinned modules loaded now must equal the digests the stage SEAL recorded."""
    roots = {"TRI": P.env("TRI").parents[11].resolve(), "NF": P.env("NF_DRIVER").parents[11].resolve()}
    bad = []
    for name, h in seal["config"]["code"].items():
        root, rel = name.split("/", 1)
        if root in roots and P.sha_file(roots[root] / rel) != h:
            bad.append(name)
    return bad


# ------------------------------------------------------------------ GPU workers
def worker(jobs, out_dir, conn):
    import torch
    with torch.inference_mode():
        current = jobs[0]["base_id"]
        try:
            old = P.load_old()
            old.predict.cuda_setup()
            assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.allow_tf32 is False
            weights = old.encode.load(P.env("VIT_MODEL"), "cuda")
            with ThreadPoolExecutor(1) as renderer, ThreadPoolExecutor(1) as cpu:
                enc = gpu_encoder(old, weights, renderer)
                for job in jobs:
                    current = job["base_id"]
                    t = monotonic()
                    torch.cuda.reset_peak_memory_stats(0)
                    w, c, k = audit_base(job, old, enc, cpu)
                    write_part(Path(out_dir), job["base_id"], w, c, k)
                    conn.send((job["base_id"], "ok", dict(
                        seconds=monotonic() - t, gpu_peak=torch.cuda.max_memory_allocated(0),
                        gpu_reserved=torch.cuda.max_memory_reserved(0),
                        rss_peak_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        mismatches=sum(not r["token_accepted"] for r in k),
                        not_ok=sum(r["status"] != "ok" for r in k), rows=[len(w), len(c), len(k)],
                        encode_s=sum(r.get("encode_s") or 0 for r in k),
                        compare_s=sum(r.get("compare_s") or 0 for r in k))))
        except BaseException as exc:
            conn.send((current, "failed:" + type(exc).__name__ + ":" + str(exc)[:300], {}))
            raise
        finally:
            conn.close()


def write_part(out, bid, w, c, k):
    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    rec = {"audit_sha256": AUDIT_SHA}
    for name, cols, rows in (("windows", WIN_COLS, w), ("changes", CHG_COLS, c), ("keys", KEY_COLS, k)):
        p = parts / f"{bid}.{name}.csv"
        atomic(p, csv_bytes(cols, rows, header=False))
        rec[name] = P.sha_file(p)
    atomic(parts / f"{bid}.json", json.dumps(rec, sort_keys=True).encode())


PART_NAMES = ("windows", "changes", "keys")


def part_done(out, bid):
    """Receipt present, written by this audit code, and all three part files as recorded."""
    j = out / "parts" / f"{bid}.json"
    if not j.exists():
        return False
    try:
        rec = json.loads(j.read_text())
    except ValueError:
        return False
    if not isinstance(rec, dict) or rec.get("audit_sha256") != AUDIT_SHA:
        return False
    return all(is_digest(rec.get(n)) and (out / "parts" / f"{bid}.{n}.csv").is_file()
               and P.sha_file(out / "parts" / f"{bid}.{n}.csv") == rec[n] for n in PART_NAMES)


def read_parts(out, jobs, name, cols):
    """Concatenated part bodies (no header) and their rows as CSV string dicts."""
    body = b"".join((out / "parts" / f"{j['base_id']}.{name}.csv").read_bytes() for j in jobs)
    return body, list(csv.DictReader(io.StringIO(body.decode()), fieldnames=cols))


def run_stage(stage, a, log):
    t0 = monotonic()
    start = utc()
    pl = plan(stage)
    bad_code = check_code(pl["seal"])
    if pl["problems"] or bad_code or not pl["jobs"]:
        raise RuntimeError(f"{stage}: {len(pl['problems'])} integrity problems {pl['problems'][:5]} code {bad_code} "
                           f"bases {len(pl['jobs'])}")
    import torch
    cfg = pl["seal"]["config"]
    smi = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader",
                                   "-i", "0"], text=True).strip()
    if smi != cfg["device"] or torch.__version__ != cfg["torch"] or np.__version__ != cfg["numpy"]:
        raise RuntimeError(f"environment differs from seal: {smi} {torch.__version__} {np.__version__}")
    out = WORK / "private" / "audit_synth" / stage
    out.mkdir(parents=True, exist_ok=True)
    if (out / "run.json").exists():
        raise FileExistsError(f"{stage} already finished")
    jobs = pl["jobs"][:a.limit] if a.limit else pl["jobs"]
    todo = [j for j in jobs if not part_done(out, j["base_id"])]
    log(event="start", stage=stage, bases=len(jobs), todo=len(todo), slots=a.slots)
    groups = [todo[i::a.slots] for i in range(a.slots)]
    ctx = mp.get_context("spawn")
    active, res = {}, {}
    for g in groups:
        if not g:
            continue
        rx, tx = ctx.Pipe(duplex=False)
        p = ctx.Process(target=worker, args=(g, str(out), tx))
        p.start()
        tx.close()
        active[rx] = (p, {j["base_id"] for j in g})
    try:
        while active:
            for rx in wait(list(active)):
                p, left = active[rx]
                try:
                    bid, status, info = rx.recv()
                except EOFError:
                    p.join()
                    del active[rx]
                    if p.exitcode or left:
                        raise RuntimeError(f"worker {p.pid} exit {p.exitcode} left {sorted(left)}")
                    continue
                left.discard(bid)
                log(event="base", stage=stage, base_id=bid, status=status, **info)
                if status != "ok":
                    raise RuntimeError(f"{bid} {status}")
                res[bid] = info
    except BaseException:
        for p, _ in active.values():
            if p.is_alive():
                p.terminate()
        raise
    if a.limit:
        rows = {n: read_parts(out, jobs, n, cols)[1] for n, cols in (("windows", WIN_COLS), ("changes", CHG_COLS),
                                                                       ("keys", KEY_COLS))}
        E, fail = verify(jobs, rows["keys"], rows["windows"], rows["changes"])
        tm = [r["key"] for r in rows["keys"] if r["token_accepted"] != "1"]
        status = stage_status(fail, tm)
        log(event="partial", stage=stage, bases=len(jobs), status=status, expected=E, n_failures=len(fail),
            failures=fail[:MAX_FAILURES], token_mismatch=len(tm),
            observed=dict(keys=len(rows["keys"]), windows=len(rows["windows"]), changes=len(rows["changes"])))
        return status
    files, counts = {}, {}
    for name, cols in (("windows", WIN_COLS), ("changes", CHG_COLS), ("keys", KEY_COLS)):
        body, _ = read_parts(out, jobs, name, cols)
        data = csv_bytes(cols, [], header=True) + body
        path = out / f"{name}.csv.gz"
        atomic(path, gz(data))
        files[path.name] = P.sha_file(path)
        counts[name] = body.count(b"\n")
    keys = list(csv.DictReader(io.StringIO(gzip.decompress((out / "keys.csv.gz").read_bytes()).decode())))
    counts.update(bases=len(jobs), keys=len(keys),
                  token_accepted=sum(r["token_accepted"] == "1" for r in keys),
                  token_mismatch=[r["key"] for r in keys if r["token_accepted"] != "1"],
                  x_diff_outside_support=sum(int(r["n_x_diff_outside_support"] or 0) for r in keys))
    wins = list(csv.DictReader(io.StringIO(gzip.decompress((out / "windows.csv.gz").read_bytes()).decode())))
    chg = list(csv.DictReader(io.StringIO(gzip.decompress((out / "changes.csv.gz").read_bytes()).decode())))
    counts.update(windows_with_change=sum(r["has_change"] == "1" for r in wins),
                  windows_img_diff=sum(r["img_equal"] == "0" for r in wins),
                  windows_nonlocal_pixels_changed=sum(r["nonlocal_img_equal"] == "0" for r in wins),
                  change_rows_unobservable=sum(r["observable"] == "0" for r in chg),
                  injections_tail_uncovered=sum("tail_uncovered" in r["flags"] for r in chg),
                  change_rows_pixel_invisible=sum("pixel_invisible" in r["flags"] for r in chg))
    E, fail = verify(jobs, keys, wins, chg)
    if len({(r["key"], r["window"]) for r in wins}) != len(wins):
        fail.append("duplicate (key, window) rows")
    if len({(r["key"], r["injection_id"], r["window"]) for r in chg}) != len(chg):
        fail.append("duplicate (key, injection_id, window) rows")
    status = stage_status(fail, counts["token_mismatch"])
    run = dict(stage=stage, utc_start=start, utc_end=utc(), command=sys.argv, status=status,
               integrity=dict(expected=E, n_failures=len(fail), failures=fail[:MAX_FAILURES],
                              inputs_checked=pl["inputs_checked"], digests_sha256=pl["digests_sha256"],
                              x_digest="sha256(dtype.str + str(shape) + C-order bytes) = make_synth.sha"),
        seal_sha256=pl["seal_sha256"], manifest_sha256=pl["manifest_sha256"],
        injections_sha256=pl["injections_sha256"], events_sha256=pl["events_sha256"],
        code=dict(audit=P.sha_file(Path(__file__)), predict_frozen=P.sha_file(HERE / "predict.py"),
                  pinned_checked_against_seal=sorted(k for k in cfg["code"] if k.split("/")[0] in ("TRI", "NF"))),
        environment=dict(device=smi, torch=torch.__version__, numpy=np.__version__, slots=a.slots,
                         memory_fraction_per_process=0.25, batch=16, dtype="float32", tf32=False),
        counts=counts,
        resources=dict(wall_s=monotonic() - t0, encode_s=sum(v["encode_s"] for v in res.values()),
                       compare_s=sum(v["compare_s"] for v in res.values()),
                       gpu_peak_bytes=max((v["gpu_peak"] for v in res.values()), default=None),
                       gpu_reserved_bytes=max((v["gpu_reserved"] for v in res.values()), default=None),
                       rss_peak_kb=max((v["rss_peak_kb"] for v in res.values()), default=None),
                       resumed_bases=len(jobs) - len(todo)),
        files=files, definitions=__doc__.split("Definitions:")[1].strip())
    atomic(out / "run.json", (json.dumps(run, indent=1, sort_keys=True) + "\n").encode())
    for f in list(files) + ["run.json"]:
        os.chmod(out / f, 0o400)
    log(event="done", stage=stage, status=status, expected=E, n_failures=len(fail), failures=fail[:MAX_FAILURES],
        **{k: v for k, v in counts.items() if k != "token_mismatch"})
    return status


def main():
    if not __debug__:
        raise RuntimeError("run without -O")
    ap = argparse.ArgumentParser()
    ap.add_argument("stages", nargs="+", choices=("dev", "confirm"))
    ap.add_argument("--gpu", action="store_true", help="replay on the GPU; without it: CPU integrity check + plan only")
    ap.add_argument("--slots", type=int, default=2, help="GPU processes, memory fraction 0.25 each")
    ap.add_argument("--limit", type=int, help="smoke: first N bases only, parts written, no final tables")
    a = ap.parse_args()
    if not 1 <= a.slots <= 3:
        raise ValueError("slots must be 1..3")
    logf = WORK / "logs" / "audit_synth.jsonl"

    def log(**kw):
        kw = dict(utc=utc(), **kw)
        if a.gpu:
            with logf.open("a") as f:
                f.write(json.dumps(kw, sort_keys=True, default=str) + "\n")
        print(json.dumps(kw, sort_keys=True, default=str), flush=True)

    statuses = {}
    for stage in a.stages:
        if not a.gpu:
            t = monotonic()
            pl = plan(stage)
            n = sum(1 + len(j["dns"]) for j in pl["jobs"])
            w = sum(P.windows(j["d0"]["T"]) * (1 + len(j["dns"])) for j in pl["jobs"])
            E = verify(pl["jobs"], [], [], [])[0]
            bad = check_code(pl["seal"])
            statuses[stage] = "PLAN_OK" if not (pl["problems"] or bad or not pl["jobs"]) else "PLAN_FAIL"
            log(event="plan", stage=stage, status=statuses[stage], bases=len(pl["jobs"]), series=n, windows=w,
                inputs_checked=pl["inputs_checked"], expected_rows=E, n_problems=len(pl["problems"]),
                problems=pl["problems"][:MAX_FAILURES], code_mismatch=bad, seconds=round(monotonic() - t, 1),
                writes="nothing (add --gpu when authorised)")
            continue
        statuses[stage] = run_stage(stage, a, log)
        if statuses[stage] == "FAIL":
            break                                                 # fail closed: no further stage
    good = {"PLAN_OK"} if not a.gpu else {"OK"}
    if set(statuses) != set(a.stages) or not set(statuses.values()) <= good:
        print(json.dumps(dict(exit=1, statuses=statuses)), file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
