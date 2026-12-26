#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""clip_context_v1 synthetic generator (SYNTH.md section 0-2, protocol.json "synth").

Formula-only generation: no real series is read, cut or transformed.

Usage
    make_synth.py --split dev --out "$WORK"
    make_synth.py --split confirm --out "$WORK" --i-am-authorized-to-generate-confirm

Outputs (relative to --out):
    inputs/synth/<split>/D/<key>.npy        float64 [T] raw series (before ViT4TS normalisation)
    inputs/synth/<split>/M/<mkey>.npz       query [4,240], bank0 [16,240], bank1 [16,240] (fixed [0,1] axis)
    inputs/synth/<split>/keys_D.txt, keys_M.txt
    private/synth/<split>/manifest.csv      one row per key (D and M)
    private/synth/<split>/answers_M.csv     query rows + bank-position rows
    private/synth/<split>/truth_D/<key>.npy int8 [T]
    private/synth/<split>/events_D.csv      maximal positive runs (half-open), injection ids
    private/synth/<split>/d0_pulses.csv     normal pulse supports of every D0 key
    private/synth/<split>/injections_D.csv  exact coordinates / amplitudes of every injection
    private/synth/<split>/tiles_D.csv       exact tile layout of every base (mother sequence)
    private/synth/<split>/digests.txt       SHA-256 of every generated array (split dedup)
    private/synth/<split>/generator.json    parameters, SeedSequence component map, SHA-256, UTC

Random streams: numpy PCG64 with SeedSequence([root, family_index, base_index, module, component]),
module M=0, D=1, (keys=2, family=base=component=0); component background=0, noise=1, order=2, injection=3.
"""
import argparse
import csv
import datetime
import hashlib
import io
import json
import os
import platform
import sys
import zipfile

import numpy as np

# ----------------------------------------------------------------------------- constants
L = 240                      # tile / window length
SCALE = 48.0                 # v = (index - t) / 48
BASELINE = 0.5
BG_RANGE = (0.12, 0.19)      # background coefficient
H_RANGE = (0.14, 0.22)       # normal pulse height
SD_RANGE = (0.002, 0.012)    # gaussian noise sd
M_CENTER = 120
M_COLUMN = 7
PATCH = 16
M_CENTRE_RANGE = (M_COLUMN * PATCH, (M_COLUMN + 1) * PATCH)   # [112,128): time span of grid column 7
M_WIDTHS = (1, 7)
N_PAIRS = 8
TILES = 24
ZONE = 4
TAILS = (0, 1, 59)
SHORT_W = (2, 3, 7, 15, 16, 17, 32, 60)
LONG_W = (61, 120, 240)
JITTER = 12
VARIANTS = ("D0", "D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8")
EXPECTED_EVENTS = {"D0": 0, "D1": 2, "D2": 2, "D3": 2, "D4": 6, "D5": 3, "D6": 3, "D7": 4, "D8": 1}
D3_SHIFT = 24
D5_STRONG_START = 2160
D5_DOUBLE_AT = 3840
D6_OFFSET_START = 1680
D6_GAP = 4
D6_PULSE_AT = 4080
D7_CENTRES = (2400, 3848)
D8_LEN = 720
D8_AT = 360
WEAK_MULT = 0.35
DOUBLE_MULT = 2.0
OFFSET = 0.12
COMPONENTS = {"background": 0, "noise": 1, "order": 2, "injection": 3}
MODULES = {"M": 0, "D": 1, "keys": 2}
SPLITS = {
    "dev": {"root": 6122101, "bases_per_family": 8,
            "families": ["linear_flat", "slanted", "quadratic", "symmetric_shoulder"]},
    "confirm": {"root": 6122102, "bases_per_family": 32,
                "families": ["smooth_step", "one_sided_shoulder", "double_peak_shoulder", "asymmetric_bend"]},
}
TEMPLATE_TEXT = {
    "linear_flat": ("r", "0"),
    "slanted": ("sign(v) r", "-sign(v) r"),
    "quadratic": ("r^2", "-r^2"),
    "symmetric_shoulder": ("sin(pi r)", "-sin(pi r)"),
    "smooth_step": ("r^2(3-2r)", "-r^2(3-2r)"),
    "one_sided_shoulder": ("left sin(pi r), right 0", "left 0, right sin(pi r)"),
    "double_peak_shoulder": ("sin(2 pi r)", "-sin(2 pi r)"),
    "asymmetric_bend": ("left r^3, right -sqrt(r)", "left -sqrt(r), right r^3"),
}
# expected anomalous bank of each canonical query (SYNTH.md section 1 "answers flip")
M_ANSWER = {("X", True): "乙", ("X", False): "甲", ("Y", True): "甲", ("Y", False): "乙"}
M_QUERIES = (("X", True), ("X", False), ("Y", True), ("Y", False))
NPZ_DATE = (1980, 1, 1, 0, 0, 0)


class GenError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- formulas
def gen(root, fam, base, module, comp):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([root, fam, base, module, comp])))


def template(fam, cls, v, r):
    """Non-flat part f(r, v) of the background (left side = v < 0, right side = v >= 0)."""
    left = v < 0
    s = 1.0 if cls == "X" else -1.0
    if fam == "linear_flat":
        return r.copy() if cls == "X" else np.zeros_like(r)
    if fam == "slanted":
        return s * (np.sign(v) * r)
    if fam == "quadratic":
        return s * (r ** 2)
    if fam == "symmetric_shoulder":
        return s * np.sin(np.pi * r)
    if fam == "smooth_step":
        return s * (r ** 2 * (3.0 - 2.0 * r))
    if fam == "double_peak_shoulder":
        return s * np.sin(2.0 * np.pi * r)
    if fam == "one_sided_shoulder":
        a, z = np.sin(np.pi * r), np.zeros_like(r)
        return np.where(left, a, z) if cls == "X" else np.where(left, z, a)
    if fam == "asymmetric_bend":
        c, q = r ** 3, -np.sqrt(r)
        return np.where(left, c, q) if cls == "X" else np.where(left, q, c)
    raise GenError("unknown family " + fam)


def tile_background(n, t, fam, cls, coef):
    """0.5 + coef * e * f(r, v) with v=(index-t)/48, r=clip((|v|-0.30)/0.50,0,1), e=clip((1.45-|v|)/0.45,0,1)."""
    idx = np.arange(n, dtype=np.float64)
    v = (idx - float(t)) / SCALE
    a = np.abs(v)
    r = np.clip((a - 0.30) / 0.50, 0.0, 1.0)
    e = np.clip((1.45 - a) / 0.45, 0.0, 1.0)
    return BASELINE + coef * (e * template(fam, cls, v, r))


def pulse_values(w, amp):
    """l-th point of a width-w pulse is amp*sin(pi(l+0.5)/w); a single point is full height."""
    return amp * np.sin(np.pi * (np.arange(w, dtype=np.float64) + 0.5) / w)


def centred_start(t, w):
    return int(t) - w // 2


def sha(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(a.dtype.str.encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def row_multiset_sha(rows):
    rows = np.ascontiguousarray(rows)
    order = np.lexsort(rows.T[::-1])
    return sha(rows[order])


def runs(lab):
    """Maximal runs of lab>0 as half-open [start,end)."""
    d = np.diff(np.concatenate([[0], (lab > 0).astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def width_bin(n):
    return "one" if n == 1 else ("two60" if n <= 60 else "long")


def n_windows(T):
    return 1 + (T - L) // 60 if T >= L else 0


# ----------------------------------------------------------------------------- base
def base_params(root, f, b):
    """Per-base fixed parameters: first draws of the module-M background/noise/injection substreams.
    The same values are reused by module D of the same base (one base image per base)."""
    g = {c: gen(root, f, b, MODULES["M"], i) for c, i in COMPONENTS.items()}
    p = {
        "bg_coef": float(g["background"].uniform(*BG_RANGE)),
        "noise_sd": float(g["noise"].uniform(*SD_RANGE)),
        "pulse_height": float(g["injection"].uniform(*H_RANGE)),
        "polarity": 1 if b % 2 == 0 else -1,
    }
    return p, g


# ----------------------------------------------------------------------------- M module
def build_M(fam, f, b, p, g):
    """Two width sets (w=1, 7). Returns list of dicts with arrays and private answers."""
    amp = p["polarity"] * p["pulse_height"]
    bg = {c: tile_background(L, M_CENTER, fam, c, p["bg_coef"]) for c in ("X", "Y")}
    out = []
    for w in M_WIDTHS:
        pair_noise = g["noise"].normal(0.0, p["noise_sd"], size=(N_PAIRS, L))   # shared by X_k and Y_k
        q_noise = g["noise"].normal(0.0, p["noise_sd"], size=L)                 # extra noise of the 4 queries
        perm = g["order"].permutation(2 * N_PAIRS)                              # same permutation in both banks
        qperm = g["order"].permutation(4)                                       # public query order
        jia_is_bank0 = bool(g["order"].integers(0, 2) == 0)
        s0 = centred_start(M_CENTER, w)
        pul = np.zeros(L)
        pul[s0:s0 + w] = pulse_values(w, amp)
        zero = np.zeros(L)

        def img(cls, has, noise):
            return (bg[cls] + (pul if has else zero)) + noise

        banks, info = {}, {}
        for name in ("甲", "乙"):
            rows, meta = [], []
            for pos in range(2 * N_PAIRS):
                it = int(perm[pos])
                cls = "X" if it < N_PAIRS else "Y"
                k = it % N_PAIRS
                has = (cls == "X") if name == "甲" else (cls == "Y")
                rows.append(img(cls, has, pair_noise[k]))
                meta.append({"position": pos, "background": cls, "has_pulse": int(has), "pair_index": k})
            banks[name] = np.stack(rows)
            info[name] = meta
        canon = [img(c, h, q_noise) for c, h in M_QUERIES]
        query = np.stack([canon[int(i)] for i in qperm])
        b0, b1 = ("甲", "乙") if jia_is_bank0 else ("乙", "甲")
        out.append({
            "width": w, "support": (s0, s0 + w), "qperm": [int(i) for i in qperm],
            "perm": [int(i) for i in perm], "bank_names": (b0, b1),
            "query": query, "bank0": banks[b0], "bank1": banks[b1],
            "bank_meta": {"bank0": info[b0], "bank1": info[b1]},
        })
    return out


def m_checks(ms):
    """Generator self-checks for one M set; returns record dict. Never redraws."""
    q, B0, B1 = ms["query"], ms["bank0"], ms["bank1"]
    if q.shape != (4, L) or B0.shape != (16, L) or B1.shape != (16, L):
        raise GenError("M shape")
    for bk in ("bank0", "bank1"):
        meta = ms["bank_meta"][bk]
        if sum(m["background"] == "X" for m in meta) != 8 or sum(m["has_pulse"] for m in meta) != 8:
            raise GenError("M bank composition")
    for a, c in zip(ms["bank_meta"]["bank0"], ms["bank_meta"]["bank1"]):
        if (a["background"], a["pair_index"]) != (c["background"], c["pair_index"]) or a["has_pulse"] == c["has_pulse"]:
            raise GenError("M banks not position-aligned")
    lo, hi = M_CENTRE_RANGE
    c0, c1 = row_multiset_sha(B0[:, lo:hi]), row_multiset_sha(B1[:, lo:hi])
    if c0 != c1:
        raise GenError("M centre signal multiset differs between banks (build error)")
    allrows = {sha(r) for r in np.concatenate([B0, B1])}
    if len(allrows) != 32 or any(sha(r) in allrows for r in q):
        raise GenError("M duplicated rows or query copies a bank image")
    oor = {k: int(np.sum((v < 0.0) | (v > 1.0))) for k, v in (("query", q), ("bank0", B0), ("bank1", B1))}
    return {"centre_sha_bank0": c0, "centre_sha_bank1": c1, "centre_equal": int(c0 == c1), "oor": oor}


# ----------------------------------------------------------------------------- D module
def build_D(root, fam, f, b, p):
    gb, gn, go = (gen(root, f, b, MODULES["D"], COMPONENTS[c]) for c in ("background", "noise", "order"))
    # component "injection" of module D is reserved: every D injection is deterministic.
    tail = TAILS[b % 3]
    T = TILES * L + tail
    jitter = gb.integers(-JITTER, JITTER + 1, size=TILES)
    noise = gn.normal(0.0, p["noise_sd"], size=T)
    order = go.integers(0, 2, size=TILES // 2)        # 0: (X,Y), 1: (Y,X) inside each tile pair
    rule = "X" if (b // 2) % 2 == 0 else "Y"           # class that should carry pulses
    h = (b + b // 8 + f) % 8
    w = SHORT_W[h]
    long_w = LONG_W[b % 3]
    gap = 1 if (h + f) % 2 == 0 else 4
    unit = p["polarity"] * p["pulse_height"]

    bg = np.full(T, BASELINE)
    tiles = []
    for i in range(TILES):
        first = "X" if order[i // 2] == 0 else "Y"
        cls = first if i % 2 == 0 else ("Y" if first == "X" else "X")
        tl = 120 + int(jitter[i])
        bg[i * L:(i + 1) * L] = tile_background(L, tl, fam, cls, p["bg_coef"])
        tiles.append({"tile": i, "zone": i // ZONE + 1, "cls": cls, "should_have_pulse": int(cls == rule),
                      "jitter": int(jitter[i]), "t_abs": i * L + tl})
    for z in range(TILES // ZONE):
        blk = tiles[z * ZONE:(z + 1) * ZONE]
        for flag in (1, 0):
            sel = [t for t in blk if t["should_have_pulse"] == flag]
            if len(sel) != 2:
                raise GenError("zone composition")
            sel[0]["default_width"], sel[1]["default_width"] = 1, w
    for t in tiles:
        t["start"] = centred_start(t["t_abs"], t["default_width"])
        t["end"] = t["start"] + t["default_width"]

    normal = [{"pulse_id": "N%02d" % t["tile"], "start": t["start"], "end": t["end"],
               "vals": pulse_values(t["default_width"], unit), "tile": t["tile"]}
              for t in tiles if t["should_have_pulse"]]
    by_tile = {n["tile"]: n for n in normal}

    def zone_tiles(z, flag):
        return [t for t in tiles[(z - 1) * ZONE:z * ZONE] if t["should_have_pulse"] == flag]

    def inj_pulse(kind, start, width, mult, tile=None, mode="centred", anchor=None):
        return {"kind": kind, "start": int(start), "end": int(start) + width, "width": width, "mult": mult,
                "shape": "pulse", "mode": mode, "anchor": anchor, "tile": tile,
                "vals": pulse_values(width, mult * unit)}

    specs = {v: {"remove": [], "add": []} for v in VARIANTS}
    for t in zone_tiles(2, 0):
        specs["D1"]["add"].append(inj_pulse("extra", t["start"], t["default_width"], 1.0, t["tile"], anchor=t["t_abs"]))
    for t in zone_tiles(3, 1):
        specs["D2"]["remove"].append(("missing", t["tile"]))
    t3 = [t for t in zone_tiles(4, 1) if t["default_width"] == 1][0]
    specs["D3"]["remove"].append(("shift_from", t3["tile"]))
    specs["D3"]["add"].append(inj_pulse("shift_to", t3["t_abs"] + D3_SHIFT, 1, 1.0, t3["tile"], anchor=t3["t_abs"] + D3_SHIFT))
    for z in (1, 3, 5):
        for t in zone_tiles(z, 0):
            specs["D4"]["add"].append(inj_pulse("repeat_extra", t["start"], t["default_width"], 1.0, t["tile"], anchor=t["t_abs"]))
    specs["D5"]["add"] += [
        inj_pulse("strong", D5_STRONG_START, w, 1.0, mode="start", anchor=D5_STRONG_START),
        inj_pulse("weak", D5_STRONG_START + w + gap, 1, WEAK_MULT, mode="start", anchor=D5_STRONG_START + w + gap),
        inj_pulse("double", D5_DOUBLE_AT, 1, DOUBLE_MULT, anchor=D5_DOUBLE_AT)]
    specs["D6"]["add"] += [
        {"kind": "offset", "start": D6_OFFSET_START, "end": D6_OFFSET_START + long_w, "width": long_w,
         "mult": None, "shape": "offset", "mode": "start", "anchor": D6_OFFSET_START, "tile": None,
         "vals": np.full(long_w, OFFSET)},
        inj_pulse("weak", D6_OFFSET_START + long_w + D6_GAP, 1, WEAK_MULT, mode="start",
                  anchor=D6_OFFSET_START + long_w + D6_GAP),
        inj_pulse("pulse", centred_start(D6_PULSE_AT, w), w, 1.0, anchor=D6_PULSE_AT)]
    specs["D7"]["add"] += [
        inj_pulse("edge_first", 0, 1, 1.0, anchor=0),
        inj_pulse("edge_last", T - 1, 1, 1.0, anchor=T - 1)] + [
        inj_pulse("edge_pulse", centred_start(c, w), w, 1.0, anchor=c) for c in D7_CENTRES]
    specs["D8"]["add"].append(inj_pulse("cold_point", D8_AT, 1, 1.0, anchor=D8_AT))

    variants = {}
    for v in VARIANTS:
        n = D8_LEN if v == "D8" else T
        removed = {tile for _, tile in specs[v]["remove"]}
        injs = []
        for kind, tile in specs[v]["remove"]:
            q = by_tile[tile]
            injs.append({"kind": kind, "start": q["start"], "end": q["end"], "width": q["end"] - q["start"],
                         "mult": -1.0, "shape": "remove", "mode": "centred", "anchor": tiles[tile]["t_abs"],
                         "tile": tile, "vals": -q["vals"]})
        injs += specs[v]["add"]
        sig = np.zeros(n)
        present = []
        for q in normal:
            if q["tile"] in removed or q["end"] > n:
                continue
            sig[q["start"]:q["end"]] += q["vals"]
            present.append(q)
        lab = np.zeros(n, dtype=np.int8)
        for j, q in enumerate(injs):
            q["injection_id"] = "%s-i%d" % (v, j)
            if not (0 <= q["start"] < q["end"] <= n):
                raise GenError("injection outside series")
            if q["shape"] != "remove":
                sig[q["start"]:q["end"]] += q["vals"]
            if lab[q["start"]:q["end"]].any():
                raise GenError("overlapping injections")
            lab[q["start"]:q["end"]] = 1
            q["overlaps_normal_pulse"] = int(any(r["start"] < q["end"] and q["start"] < r["end"] for r in present))
        x = (bg[:n] + sig) + noise[:n]
        ev = []
        for k, (s, e) in enumerate(runs(lab)):
            hit = [q for q in injs if q["start"] < e and s < q["end"]]
            ev.append({"event_id": "E%d" % k, "start": s, "end": e, "length": e - s, "width_bin": width_bin(e - s),
                       "injection_ids": "|".join(q["injection_id"] for q in hit),
                       "kind": "|".join(q["kind"] for q in hit),
                       "overlaps_normal_pulse": int(any(q["overlaps_normal_pulse"] for q in hit))})
        # self-checks (SYNTH.md section 2, last paragraph)
        if x.shape != (n,) or not np.all(np.isfinite(x)):
            raise GenError("length / finiteness")
        if len(ev) != EXPECTED_EVENTS[v]:
            raise GenError("expected event count %s" % v)
        if int(lab.sum()) != sum(q["end"] - q["start"] for q in injs):
            raise GenError("label support size")
        if v == "D0" and lab.any():
            raise GenError("D0 must be all-normal")
        variants[v] = {"x": x, "labels": lab, "events": ev, "injections": injs,
                       "normal": present, "T": n}
    if len(normal) != TILES // 2:
        raise GenError("normal pulse count")
    d = {"T": T, "tail": tail, "rule": rule, "h": h, "w": w, "long_w": long_w, "gap": gap, "tiles": tiles,
         "variants": variants}
    return d


# ----------------------------------------------------------------------------- writers
def save_npz(path, arrays):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as z:
        for name, a in arrays:
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.ascontiguousarray(a, dtype="<f8"), allow_pickle=False)
            zi = zipfile.ZipInfo(name + ".npy", date_time=NPZ_DATE)
            zi.external_attr = 0o600 << 16
            z.writestr(zi, buf.getvalue())


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n", extrasaction="raise")
        wr.writeheader()
        for r in rows:
            wr.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})


MANIFEST_FIELDS = [
    "key", "split", "module", "family_index", "family_name", "base_index", "base_id", "variant",
    "seedseq_module", "seedseq_base_params", "T", "n_windows", "width", "long_width", "h", "gap", "tail",
    "polarity", "pulse_rule", "bg_coef", "pulse_height", "noise_sd", "template_X", "template_Y",
    "n_events", "n_label_points", "events_one", "events_two60", "events_long", "injection_kinds",
    "overlaps_normal_pulse", "x_sha256", "base_digest", "bank0_name", "bank1_name", "query_order",
    "bank_permutation", "bank0_sha256", "bank1_sha256", "query_sha256", "centre_range",
    "centre_sha_bank0", "centre_sha_bank1", "centre_equal", "oor_query", "oor_bank0", "oor_bank1",
    "dup_check"]
ANSWER_FIELDS = [
    "mkey", "row_type", "query_idx", "canonical_query", "bank", "bank_name", "bank0_name", "bank1_name",
    "position", "background", "has_pulse", "pair_index", "width", "pulse_start", "pulse_end",
    "expected_anomalous_bank", "expected_anomalous_bank_name", "expected_normal_bank", "direction",
    "row_sha256"]
EVENT_FIELDS = ["key", "variant", "event_id", "start", "end", "length", "width_bin", "injection_ids", "kind",
                "overlaps_normal_pulse"]
INJ_FIELDS = ["key", "variant", "injection_id", "kind", "shape", "mode", "anchor", "start", "end", "width",
              "mult_of_normal_pulse", "amplitude", "tile", "overlaps_normal_pulse"]
D0P_FIELDS = ["key", "pulse_id", "start", "end", "width", "tile", "zone", "background", "amplitude"]
TILE_FIELDS = ["split", "family_index", "base_index", "d0_key", "tile", "zone", "background",
               "should_have_pulse", "jitter", "t_abs", "default_width", "start", "end"]


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------- main generation
def generate(split, out, summary=None):
    cfg = SPLITS[split]
    root, nb, fams = cfg["root"], cfg["bases_per_family"], cfg["families"]
    pub = os.path.join(out, "inputs", "synth", split)
    prv = os.path.join(out, "private", "synth", split)
    for d in (pub, prv):
        if os.path.exists(d):
            raise GenError("refusing to overwrite existing split directory: %s" % os.path.relpath(d, out))
    first_read = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    gk = gen(root, 0, 0, MODULES["keys"], 0)
    used = set()

    def new_key(prefix):
        while True:
            hx = "%08x" % int(gk.integers(0, 2 ** 32))
            if hx not in used:
                used.add(hx)
                return "%s-%s-%s" % (prefix, split, hx)

    man, ans, evs, injr, d0p, tilr, digests = [], [], [], [], [], [], []
    d_arrays, m_arrays = {}, {}
    oor_total = {"query": 0, "bank0": 0, "bank1": 0}
    for f, fam in enumerate(fams):
        for b in range(nb):
            base_id = "%s-f%d-b%02d" % (split, f, b)
            p, g = base_params(root, f, b)
            d = build_D(root, fam, f, b, p)
            dkeys = {v: new_key("D") for v in VARIANTS}
            mlist = build_M(fam, f, b, p, g)
            mkeys = [new_key("M") for _ in mlist]
            common = {"split": split, "family_index": f, "family_name": fam, "base_index": b, "base_id": base_id,
                      "seedseq_base_params": "[%d,%d,%d,0,{0,1,3}] first draw" % (root, f, b),
                      "polarity": p["polarity"], "bg_coef": repr(p["bg_coef"]),
                      "pulse_height": repr(p["pulse_height"]), "noise_sd": repr(p["noise_sd"]),
                      "template_X": TEMPLATE_TEXT[fam][0], "template_Y": TEMPLATE_TEXT[fam][1]}
            base_digest = sha(d["variants"]["D0"]["x"])
            for t in d["tiles"]:
                tilr.append({"split": split, "family_index": f, "base_index": b, "d0_key": dkeys["D0"],
                             "tile": t["tile"], "zone": t["zone"], "background": t["cls"],
                             "should_have_pulse": t["should_have_pulse"], "jitter": t["jitter"], "t_abs": t["t_abs"],
                             "default_width": t["default_width"], "start": t["start"], "end": t["end"]})
            for v in VARIANTS:
                vv, key = d["variants"][v], dkeys[v]
                d_arrays[key] = (vv["x"], vv["labels"])
                xs = sha(vv["x"])
                digests.append(("D", key, xs))
                bins = [e["width_bin"] for e in vv["events"]]
                man.append(dict(common, key=key, module="D", variant=v,
                                seedseq_module="[%d,%d,%d,1,{background=0,noise=1,order=2,injection=3}]" % (root, f, b),
                                T=vv["T"], n_windows=n_windows(vv["T"]), width=d["w"], long_width=d["long_w"],
                                h=d["h"], gap=d["gap"], tail=d["tail"], pulse_rule=d["rule"],
                                n_events=len(vv["events"]), n_label_points=int(vv["labels"].sum()),
                                events_one=bins.count("one"), events_two60=bins.count("two60"),
                                events_long=bins.count("long"),
                                injection_kinds="|".join(q["kind"] for q in vv["injections"]),
                                overlaps_normal_pulse=sum(q["overlaps_normal_pulse"] for q in vv["injections"]),
                                x_sha256=xs, base_digest=base_digest))
                for e in vv["events"]:
                    evs.append(dict(e, key=key, variant=v))
                for q in vv["injections"]:
                    amp = OFFSET if q["shape"] == "offset" else q["mult"] * p["polarity"] * p["pulse_height"]
                    injr.append({"key": key, "variant": v, "injection_id": q["injection_id"], "kind": q["kind"],
                                 "shape": q["shape"], "mode": q["mode"], "anchor": q["anchor"], "start": q["start"],
                                 "end": q["end"], "width": q["width"], "mult_of_normal_pulse": q["mult"],
                                 "amplitude": repr(float(amp)), "tile": q["tile"],
                                 "overlaps_normal_pulse": q["overlaps_normal_pulse"]})
                if v == "D0":
                    for q in vv["normal"]:
                        t = d["tiles"][q["tile"]]
                        d0p.append({"key": key, "pulse_id": q["pulse_id"], "start": q["start"], "end": q["end"],
                                    "width": q["end"] - q["start"], "tile": q["tile"], "zone": t["zone"],
                                    "background": t["cls"], "amplitude": repr(p["polarity"] * p["pulse_height"])})
            for ms, mk in zip(mlist, mkeys):
                chk = m_checks(ms)
                m_arrays[mk] = ms
                for k in oor_total:
                    oor_total[k] += chk["oor"][k]
                b0s, b1s, qs = sha(ms["bank0"]), sha(ms["bank1"]), sha(ms["query"])
                digests += [("M_bank", mk, b0s), ("M_bank", mk, b1s), ("M_query", mk, qs)]
                digests += [("M_row", mk, sha(r)) for r in np.concatenate([ms["bank0"], ms["bank1"], ms["query"]])]
                man.append(dict(common, key=mk, module="M", variant="M-w%d" % ms["width"],
                                seedseq_module="[%d,%d,%d,0,{background=0,noise=1,order=2,injection=3}]" % (root, f, b),
                                T=L, width=ms["width"], bank0_name=ms["bank_names"][0], bank1_name=ms["bank_names"][1],
                                query_order="|".join("%s%d" % (M_QUERIES[i][0], int(M_QUERIES[i][1])) for i in ms["qperm"]),
                                bank_permutation="|".join(str(i) for i in ms["perm"]),
                                bank0_sha256=b0s, bank1_sha256=b1s, query_sha256=qs,
                                centre_range="[%d,%d)" % M_CENTRE_RANGE, centre_sha_bank0=chk["centre_sha_bank0"],
                                centre_sha_bank1=chk["centre_sha_bank1"], centre_equal=chk["centre_equal"],
                                oor_query=chk["oor"]["query"], oor_bank0=chk["oor"]["bank0"],
                                oor_bank1=chk["oor"]["bank1"], base_digest=base_digest))
                names = {"bank0": ms["bank_names"][0], "bank1": ms["bank_names"][1]}
                inv = {v: k for k, v in names.items()}
                for qi, ci in enumerate(ms["qperm"]):
                    cls, has = M_QUERIES[ci]
                    an = M_ANSWER[(cls, has)]
                    nn = "乙" if an == "甲" else "甲"
                    ans.append({"mkey": mk, "row_type": "query", "query_idx": qi,
                                "canonical_query": "%s%d" % (cls, int(has)),
                                "bank0_name": names["bank0"], "bank1_name": names["bank1"],
                                "background": cls, "has_pulse": int(has), "width": ms["width"],
                                "pulse_start": ms["support"][0], "pulse_end": ms["support"][1],
                                "expected_anomalous_bank": inv[an], "expected_anomalous_bank_name": an,
                                "expected_normal_bank": inv[nn], "direction": "extra" if has else "missing",
                                "row_sha256": sha(ms["query"][qi])})
                for bk in ("bank0", "bank1"):
                    for m in ms["bank_meta"][bk]:
                        ans.append({"mkey": mk, "row_type": "bank", "bank": bk, "bank_name": names[bk],
                                    "bank0_name": names["bank0"], "bank1_name": names["bank1"],
                                    "position": m["position"], "background": m["background"],
                                    "has_pulse": m["has_pulse"], "pair_index": m["pair_index"],
                                    "width": ms["width"], "pulse_start": ms["support"][0],
                                    "pulse_end": ms["support"][1], "row_sha256": sha(ms[bk][m["position"]])})

    # ---- split hygiene: digest dedup inside this split and against the other split (if present)
    seen = {}
    for kind, key, h in digests:
        if h in seen:
            raise GenError("duplicate array digest inside split")
        seen[h] = key
    other = "confirm" if split == "dev" else "dev"
    other_dig = os.path.join(out, "private", "synth", other, "digests.txt")
    if os.path.exists(other_dig):
        with open(other_dig, encoding="utf-8") as fh:
            od = {ln.split("\t")[2].strip() for ln in fh if ln.strip()}
        if od & set(seen):
            raise GenError("digest collision with split " + other)
        cross = {"other_split": other, "status": "no_collision", "other_digests": len(od)}
    else:
        cross = {"other_split": other, "status": "other_split_not_present"}
    for r in man:
        r["dup_check"] = "unique_in_split;" + cross["status"]

    # ---- write (everything was built and checked in memory first)
    os.makedirs(os.path.join(pub, "D"))
    os.makedirs(os.path.join(pub, "M"))
    os.makedirs(os.path.join(prv, "truth_D"))
    for key, (x, lab) in d_arrays.items():
        np.save(os.path.join(pub, "D", key + ".npy"), np.ascontiguousarray(x, dtype="<f8"), allow_pickle=False)
        np.save(os.path.join(prv, "truth_D", key + ".npy"), lab.astype(np.int8), allow_pickle=False)
    for mk, ms in m_arrays.items():
        save_npz(os.path.join(pub, "M", mk + ".npz"), [("query", ms["query"]), ("bank0", ms["bank0"]),
                                                      ("bank1", ms["bank1"])])
    with open(os.path.join(pub, "keys_D.txt"), "w", encoding="utf-8") as fh:
        fh.write("".join(k + "\n" for k in sorted(d_arrays)))
    with open(os.path.join(pub, "keys_M.txt"), "w", encoding="utf-8") as fh:
        fh.write("".join(k + "\n" for k in sorted(m_arrays)))
    man.sort(key=lambda r: (r["module"], r["family_index"], r["base_index"], r["variant"]))
    write_csv(os.path.join(prv, "manifest.csv"), man, MANIFEST_FIELDS)
    write_csv(os.path.join(prv, "answers_M.csv"), ans, ANSWER_FIELDS)
    write_csv(os.path.join(prv, "events_D.csv"), evs, EVENT_FIELDS)
    write_csv(os.path.join(prv, "injections_D.csv"), injr, INJ_FIELDS)
    write_csv(os.path.join(prv, "d0_pulses.csv"), d0p, D0P_FIELDS)
    write_csv(os.path.join(prv, "tiles_D.csv"), tilr, TILE_FIELDS)
    with open(os.path.join(prv, "digests.txt"), "w", encoding="utf-8") as fh:
        fh.write("".join("%s\t%s\t%s\n" % t for t in digests))

    ev_bins = {"one": 0, "two60": 0, "long": 0}
    for e in evs:
        ev_bins[e["width_bin"]] += 1
    counts = {"D_files": len(d_arrays), "M_files": len(m_arrays), "events": len(evs), "events_by_bin": ev_bins,
              "d0_normal_pulses": len(d0p), "M_out_of_range_values": oor_total,
              "injections_overlapping_normal_pulse": sum(r["overlaps_normal_pulse"] for r in injr)}
    meta = {
        "experiment": "clip_context_v1", "spec": "SYNTH.md section 0-2 / protocol.json synth",
        "split": split, "root": root, "families": fams, "bases_per_family": nb,
        "templates": {k: TEMPLATE_TEXT[k] for k in fams},
        "generator_file": "make_synth.py", "generator_sha256": file_sha(os.path.abspath(__file__)),
        "python": platform.python_version(), "numpy": np.__version__, "rng": "PCG64",
        "seed_sequence": "SeedSequence([root, family_index, base_index, module, component])",
        "modules": MODULES, "components": COMPONENTS,
        "component_use": {
            "M.background": "first draw: background coefficient U[0.12,0.19] (per base, shared with D)",
            "M.noise": "first draw: noise sd U[0.002,0.012] (per base, shared with D); then per width set (1 then 7): pair noise [8,240], query noise [240]",
            "M.order": "per width set: permutation of 16 bank positions (same in both banks), permutation of 4 queries, integers(0,2)==0 -> bank0 is 甲",
            "M.injection": "first draw: normal pulse height U[0.14,0.22] (per base, shared with D)",
            "D.background": "integers(-12,13,size=24): tile centre jitter",
            "D.noise": "normal(0,sd,size=T): one noise vector reused by every variant (D8 uses its first 720 points)",
            "D.order": "integers(0,2,size=12): 0 -> (X,Y), 1 -> (Y,X) inside each tile pair",
            "D.injection": "reserved, no draws (all D injections are deterministic)",
            "keys": "SeedSequence([root,0,0,2,0]): integers(0,2**32) per key in generation order (family, base, D0..D8, M-w1, M-w7); redraw on collision",
        },
        "parameters": {
            "L": L, "scale_v": SCALE, "baseline": BASELINE, "bg_coef_range": BG_RANGE, "pulse_height_range": H_RANGE,
            "noise_sd_range": SD_RANGE, "r": "clip((|v|-0.30)/0.50,0,1)", "e": "clip((1.45-|v|)/0.45,0,1)",
            "background": "0.5 + bg_coef * e * f(r,v); left side v<0, right side v>=0; tail points = 0.5",
            "pulse": "support [t-floor(w/2), t-floor(w/2)+w), value polarity*height*mult*sin(pi(l+0.5)/w)",
            "pulse_start_mode": "'start' anchors (D5 2160 strong, weak points after a gap) use support [anchor, anchor+w)",
            "polarity": "+1 if base_index even else -1",
            "M": {"center": M_CENTER, "column": M_COLUMN, "widths": M_WIDTHS, "pairs": N_PAIRS,
                  "centre_range": M_CENTRE_RANGE, "answer_table": {"%s%d" % k: v for k, v in M_ANSWER.items()},
                  "query_noise": "one extra noise vector per width set, shared by its 4 queries",
                  "centre_pixel_requirement": "renderer centre column (7) pixel multiset digest must be equal for bank0 and bank1; else build error (renderer owned by predictor; generator checks the signal multiset on [112,128))",
                  "out_of_range": "values outside [0,1] counted per array, never redrawn"},
            "D": {"tiles": TILES, "zone": ZONE, "tail_by_base_mod3": TAILS, "jitter": [-JITTER, JITTER],
                  "pulse_rule": "X if floor(base_index/2) even else Y",
                  "h": "(base_index + floor(base_index/8) + family_index) mod 8", "short_widths": SHORT_W,
                  "long_width": "LONG_W[base_index mod 3]", "long_widths": LONG_W,
                  "default_width": "in each 4-tile zone, per class (should/should-not), first in time 1, second w",
                  "D3_shift": D3_SHIFT, "D5": {"strong_start": D5_STRONG_START, "strong_mult": 1.0,
                                               "gap": "1 if (h+family_index) even else 4", "weak_mult": WEAK_MULT,
                                               "double_at": D5_DOUBLE_AT, "double_mult": DOUBLE_MULT},
                  "D6": {"offset_start": D6_OFFSET_START, "offset": OFFSET, "offset_sign": "+ (absolute, not polarity)",
                         "gap": D6_GAP, "weak_mult": WEAK_MULT, "pulse_centre": D6_PULSE_AT},
                  "D7": {"first": 0, "last": "T-1", "pulse_centres": D7_CENTRES},
                  "D8": {"length": D8_LEN, "point": D8_AT},
                  "expected_events": EXPECTED_EVENTS,
                  "width_bins": {"one": [1, 1], "two60": [2, 60], "long": [61, None]},
                  "windows": "1+floor((T-240)/60)"},
        },
        "self_checks": "lengths, finiteness, injections inside series and non-overlapping, label support size, expected event counts, D0 all-normal, M bank composition/alignment, M centre signal multiset equality, M no duplicated rows / query copies, digest uniqueness",
        "cross_split_check": cross,
        "counts": counts,
        "first_read_utc": first_read,
        "written_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
    }
    with open(os.path.join(prv, "generator.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1, sort_keys=True)
        fh.write("\n")
    if summary:
        Ts = [v[0].shape[0] for v in d_arrays.values()]
        wins = {}
        for t in Ts:
            wins.setdefault(str(t), {"series": 0, "windows_per_series": n_windows(t)})["series"] += 1
        msz = sum(ms["query"].size + ms["bank0"].size + ms["bank1"].size for ms in m_arrays.values())
        summ = {"split": split, "D_files": len(d_arrays), "M_files": len(m_arrays),
                "D_total_points": int(sum(Ts)), "M_total_points": int(msz),
                "D_windows_total": int(sum(n_windows(t) for t in Ts)), "D_by_T": wins,
                "events_total": len(evs), "events_by_bin": ev_bins,
                "events_by_variant": {v: sum(1 for e in evs if e["variant"] == v) for v in VARIANTS},
                "events_by_variant_bin": {v: {bn: sum(1 for e in evs if e["variant"] == v and e["width_bin"] == bn)
                                              for bn in ev_bins} for v in VARIANTS},
                "d0_normal_pulses": len(d0p), "M_out_of_range_values": oor_total,
                "injections_overlapping_normal_pulse": counts["injections_overlapping_normal_pulse"],
                "cross_split_check": cross, "generator_sha256": meta["generator_sha256"],
                "first_read_utc": first_read}
        os.makedirs(os.path.dirname(os.path.abspath(summary)), exist_ok=True)
        with open(summary, "w", encoding="utf-8") as fh:
            json.dump(summ, fh, ensure_ascii=False, indent=1)
            fh.write("\n")
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", required=True, choices=sorted(SPLITS))
    ap.add_argument("--out", required=True, help="experiment work dir ($WORK)")
    ap.add_argument("--summary", default=None, help="optional summary JSON path (counts only)")
    ap.add_argument("--i-am-authorized-to-generate-confirm", dest="auth", action="store_true")
    a = ap.parse_args(argv)
    if a.split == "confirm" and not a.auth:
        print("refusing: --split confirm requires --i-am-authorized-to-generate-confirm", file=sys.stderr)
        return 2
    try:
        c = generate(a.split, a.out, a.summary)
    except GenError as e:
        print("make_synth: ERROR: %s" % e, file=sys.stderr)
        return 3
    if a.split == "dev":
        print(json.dumps(c, ensure_ascii=False))
    else:
        print("make_synth: confirm split written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
