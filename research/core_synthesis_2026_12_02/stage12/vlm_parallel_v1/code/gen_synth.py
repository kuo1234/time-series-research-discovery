#!/usr/bin/env python3
"""vlm_parallel_v1 synthetic generator (agent VG).

Spec: SYNTH.md sections 1-3 and protocol.json "synthetic" (plan b88c0550).
Builds, per split, the fixed counterfactual questions (module 0: FR, FP) and
the full sequences T0-T7 (module 1), with private truth.

Usage:
  gen_synth.py --split dev --out $VWORK [--summary FILE]
  gen_synth.py --split confirm --out $VWORK --i-am-authorized-to-generate-confirm

Randomness: every random draw comes from
  numpy PCG64(SeedSequence([root, family, base, module, component]))
with the component map in COMPONENTS below; split-level streams (keys and
question order) use family = base = SPLIT_LEVEL (255).
"""
import argparse
import csv
import datetime
import hashlib
import json
import os
import sys

import numpy as np

GEN_VERSION = "vg-1"
ROOTS = {"dev": 6211101, "confirm": 6211102}
N_FAMILIES = 4
BASES = {"dev": 4, "confirm": 16}
PERIOD = 180
PERIODS = 20
TAIL_CYCLE = (0, 17, 59)          # by base % 3
GAPS = (1, 4, 12, 32)             # FP: by (base + family) % 4
REG_WIDTHS = (1, 5, 11, 19)       # regular pulse: by (base + family) % 4
T3_W960 = (2, 4, 8, 15)           # by base % 4
T3_W2399 = (16, 17, 31, 60)       # by base % 4
T4_GAPS = {0: (1, 4), 1: (12, 32)}  # by base parity -> (period 9, period 15)
T6_LEN = (61, 120, 240)           # by base % 3
H_NORMAL = 0.20
H_WEAK = 0.09
BASELINE = 0.5
AMP_RANGE = (0.10, 0.18)
NOISE_SD_RANGE = (0.003, 0.012)
WOBBLE_AMP = 0.025
WOBBLE_PERIOD = 1260
JITTER = (-4, 4)                  # inclusive, regular pulses of full sequences only
YRANGE = (-0.1, 1.1)
DP_OFF = 0.12                     # double-peak offset 0.12 + 0.14 p(5,l)
DP_AMP = 0.14
SHIFT_T6 = 0.14
VARIANTS = ("T0", "T1", "T2", "T3", "T4", "T5", "T6", "T7")
MOD_FIXED, MOD_FULL = 0, 1
C_TEMPLATE, C_NOISE, C_PERM, C_INJ = 0, 1, 2, 3
SPLIT_LEVEL = 255
SL_KEYS, SL_ORDER_FR, SL_ORDER_FP, SL_ORDER_T = 0, 1, 2, 3
CONTROL_CAP_PER_TASK = 32         # protocol smoke_and_pollution_cap_per_task_dev
FIXED_N_PERIODS = 3               # conceptual fixed-question series: periods 0,1,2
FP_VIEW = (120, 420)              # FP view x = fixed series [120, 420) => offset 60 from period 1
FP_OFF = 60
FP_LEFT_MISSING = 95              # missing_edge control: x[:95] = NaN

COMPONENTS = {
    "seed": "SeedSequence([root, family, base, module, component]); family, base from 0; base is the index within the family",
    "module": {"0": "fixed questions (FR, FP)", "1": "full sequences T0-T7"},
    "component": {
        "0": "template: module 0 draws amplitude, noise_sd, phi (in this order); module 1 draws amplitude, noise_sd, phi, then 20 regular-pulse jitters integers(-4, 5)",
        "1": "noise: module 0 one normal(0, sd, 540) vector for the conceptual 3-period fixed series; module 1 one normal(0, sd, T) vector",
        "2": "permutation: module 0 one permutation per FP question (candidate order, in FP question build order); module 1 unused",
        "3": "injection: reserved, unused (all injections are deterministic per SYNTH.md)",
    },
    "split_level": "SeedSequence([root, 255, 255, 255, c]); c=0 random 8-hex keys (4 bytes, redraw on collision, assigned in build order), c=1 keys_FR order, c=2 keys_FP order, c=3 keys_T order",
}

PROFILE_TEXT = {
    "dev": ["sin(pi*u)", "cos(pi*u)", "abs(u)", "1-abs(u)"],
    "confirm": ["sin(pi*u)+0.25*sin(3*pi*u)", "cos(pi*u+0.45*sin(pi*u))",
                "exp(-12*(u+0.3)**2)-0.6*exp(-15*(u-0.35)**2)", "tanh(4*sin(2*pi*u))/2"],
}


def _profile(split, family, u):
    if split == "dev":
        return [np.sin(np.pi * u), np.cos(np.pi * u), np.abs(u), 1.0 - np.abs(u)][family]
    if family == 0:
        return np.sin(np.pi * u) + 0.25 * np.sin(3 * np.pi * u)
    if family == 1:
        return np.cos(np.pi * u + 0.45 * np.sin(np.pi * u))
    if family == 2:
        return np.exp(-12 * (u + 0.3) ** 2) - 0.6 * np.exp(-15 * (u - 0.35) ** 2)
    return np.tanh(4 * np.sin(2 * np.pi * u)) / 2


def rng(root, family, base, module, component):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([root, family, base, module, component])))


def pulse(w):
    """p(w,l) = sin(pi (l+0.5)/w), l=0..w-1."""
    return np.sin(np.pi * (np.arange(w) + 0.5) / w)


def support_start(center, w):
    return center - w // 2


def polarity(base):
    return 1.0 if base % 2 == 0 else -1.0


def clean_background(split, family, amp, phi, gt):
    t = gt % PERIOD
    u = (t - 90.0) / 90.0
    return BASELINE + amp * _profile(split, family, u) + WOBBLE_AMP * np.sin(2 * np.pi * gt / WOBBLE_PERIOD + phi)


def width_bin(w):
    return "one" if w == 1 else ("two60" if w <= 60 else "long")


def digest(a):
    a = np.ascontiguousarray(np.asarray(a, dtype=np.float64))
    return hashlib.sha256(a.tobytes()).hexdigest()


def digest_rounded(a):
    a = np.round(np.nan_to_num(np.asarray(a, dtype=np.float64), nan=-9.0), 6) + 0.0
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


class CheckError(RuntimeError):
    pass


def check(cond, msg):
    if not cond:
        raise CheckError(msg)


def runs(lab):
    """Maximal runs of lab>0 as half-open (start, end)."""
    lab = np.asarray(lab) > 0
    d = np.diff(np.concatenate([[0], lab.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


# ----------------------------------------------------------------------------- full sequences

EXPECTED_EVENTS = {"T0": 0, "T1": 2, "T2": 3, "T3": 2, "T4": 4, "T5": 2, "T6": 3, "T7": 5}


def build_full_base(split, family, base):
    root = ROOTS[split]
    r = rng(root, family, base, MOD_FULL, C_TEMPLATE)
    amp = float(r.uniform(*AMP_RANGE))
    sd = float(r.uniform(*NOISE_SD_RANGE))
    phi = float(r.uniform(0.0, 2 * np.pi))
    jit = r.integers(JITTER[0], JITTER[1] + 1, size=PERIODS)
    tail = TAIL_CYCLE[base % 3]
    T = PERIODS * PERIOD + tail
    gt = np.arange(T)
    noise = rng(root, family, base, MOD_FULL, C_NOISE).normal(0.0, sd, T)
    bg = clean_background(split, family, amp, phi, gt) + noise   # everything except pulses
    pol = polarity(base)
    wreg = REG_WIDTHS[(base + family) % 4]
    preg = pol * H_NORMAL * pulse(wreg)
    centers = [k * PERIOD + 90 + int(jit[k]) for k in range(PERIODS)]
    mother = bg.copy()
    for c in centers:
        s = support_start(c, wreg)
        mother[s:s + wreg] += preg
    params = dict(amplitude=amp, noise_sd=sd, phi=phi, jitter=[int(j) for j in jit], tail=tail, T=T,
                  polarity=int(pol), reg_width=wreg, reg_centers=centers)

    def comp(inj, kind, s, e):
        return dict(inj=inj, kind=kind, start=int(s), end=int(e))

    variants = {}
    # T0: unchanged mother
    variants["T0"] = (mother.copy(), [])
    # T1: weak / normal-height single points at t=32 of periods 5, 13
    x = mother.copy()
    comps = []
    for inj, (k, h, kind) in enumerate([(5, H_WEAK, "weak_point"), (13, H_NORMAL, "normal_point")]):
        p = k * PERIOD + 32
        x[p] += pol * h * pulse(1)[0]
        comps.append(comp(inj, kind, p, p + 1))
    variants["T1"] = (x, comps)
    # T2: remove period-6 regular pulse, delay period-14 regular pulse by 32
    x = mother.copy()
    s6 = support_start(centers[6], wreg)
    x[s6:s6 + wreg] = bg[s6:s6 + wreg]
    s14 = support_start(centers[14], wreg)
    x[s14:s14 + wreg] = bg[s14:s14 + wreg]
    sn = support_start(centers[14] + 32, wreg)
    x[sn:sn + wreg] += preg
    variants["T2"] = (x, [comp(0, "missing_pulse", s6, s6 + wreg), comp(1, "move_old", s14, s14 + wreg),
                          comp(1, "move_new", sn, sn + wreg)])
    # T3: pulses centred at absolute 960 and 2399
    x = mother.copy()
    comps = []
    for inj, (c, w) in enumerate([(960, T3_W960[base % 4]), (2399, T3_W2399[base % 4])]):
        s = support_start(c, w)
        x[s:s + w] += pol * H_NORMAL * pulse(w)
        comps.append(comp(inj, "short_pulse", s, s + w))
    variants["T3"] = (x, comps)
    # T4 / T5: double peaks in periods 9, 15; first start t=20, second start t=25+g
    g9, g15 = T4_GAPS[base % 2]
    dp = pol * (DP_OFF + DP_AMP * pulse(5))
    x4 = mother.copy()
    c4, c5, mids = [], [], []
    for inj, (k, g) in enumerate([(9, g9), (15, g15)]):
        a = k * PERIOD + 20
        b2 = k * PERIOD + 25 + g
        x4[a:a + 5] += dp
        x4[b2:b2 + 5] += dp
        c4 += [comp(inj, "recovery_peak", a, a + 5), comp(inj, "recovery_peak", b2, b2 + 5)]
        c5 += [comp(inj, "persistent_double", a, b2 + 5)]
        mids.append((a + 5, b2))
    x5 = x4.copy()
    for (ms, me) in mids:
        x5[ms:me] += pol * DP_OFF
    variants["T4"] = (x4, c4)
    variants["T5"] = (x5, c5)
    params["t4_gaps"] = [g9, g15]
    # T6: persistent 0.14 shift from 1080, length 61/120/240; weak point after 4 normal points; normal point at 2880
    x = mother.copy()
    L = T6_LEN[base % 3]
    x[1080:1080 + L] += pol * SHIFT_T6
    pw = 1080 + L + 4
    x[pw] += pol * H_WEAK * pulse(1)[0]
    x[2880] += pol * H_NORMAL * pulse(1)[0]
    variants["T6"] = (x, [comp(0, "shift", 1080, 1080 + L), comp(1, "weak_point", pw, pw + 1),
                          comp(2, "normal_point", 2880, 2881)])
    params["t6_len"] = L
    # T7: identical normal-height 7-point peaks centred t=36 in periods 4,5,6; first and last sample
    x = mother.copy()
    comps = []
    p7 = pol * H_NORMAL * pulse(7)
    for inj, k in enumerate([4, 5, 6]):
        s = support_start(k * PERIOD + 36, 7)
        x[s:s + 7] += p7
        comps.append(comp(inj, "repeated_peak", s, s + 7))
    x[0] += pol * H_NORMAL * pulse(1)[0]
    x[T - 1] += pol * H_NORMAL * pulse(1)[0]
    comps += [comp(3, "edge_point", 0, 1), comp(4, "edge_point", T - 1, T)]
    variants["T7"] = (x, comps)

    out = {}
    for v in VARIANTS:
        x, comps = variants[v]
        lab = np.zeros(T, dtype=np.int8)
        for c in comps:
            lab[c["start"]:c["end"]] = 1
        events = []
        for (s, e) in runs(lab):
            inside = [c for c in comps if c["start"] < e and c["end"] > s]
            events.append(dict(start=s, end=e, width=e - s, width_bin=width_bin(e - s),
                               kind=";".join(sorted({c["kind"] for c in inside})),
                               injection_ids=";".join(str(i) for i in sorted({c["inj"] for c in inside}))))
        out[v] = dict(x=x, label=lab, events=events, comps=comps)
    _check_full(out, mother, params, mids)
    return dict(params=params, mother=mother, variants=out)


def _check_full(out, mother, params, mids):
    T = params["T"]
    for v, d in out.items():
        x, lab = d["x"], d["label"]
        check(x.shape == (T,) and x.dtype == np.float64 and np.all(np.isfinite(x)), f"{v} shape/finite")
        changed = x != mother
        check(np.array_equal(changed, lab > 0), f"{v} changed samples != labelled support")
        check(len(d["events"]) == EXPECTED_EVENTS[v], f"{v} event count")
    check(not out["T0"]["label"].any(), "T0 not all normal")
    d45 = np.flatnonzero(out["T4"]["x"] != out["T5"]["x"])
    mid_idx = np.concatenate([np.arange(a, b) for a, b in mids])
    check(np.array_equal(d45, mid_idx), "T4/T5 differ outside the middles")


# ----------------------------------------------------------------------------- fixed questions

def build_fixed_base(split, family, base, controls):
    root = ROOTS[split]
    r = rng(root, family, base, MOD_FIXED, C_TEMPLATE)
    amp = float(r.uniform(*AMP_RANGE))
    sd = float(r.uniform(*NOISE_SD_RANGE))
    phi = float(r.uniform(0.0, 2 * np.pi))
    n = FIXED_N_PERIODS * PERIOD
    gt = np.arange(n)
    noise = rng(root, family, base, MOD_FIXED, C_NOISE).normal(0.0, sd, n)
    bg = clean_background(split, family, amp, phi, gt) + noise
    pol = polarity(base)
    wreg = REG_WIDTHS[(base + family) % 4]
    g = GAPS[(base + family) % 4]
    preg = pol * H_NORMAL * pulse(wreg)
    s_reg = support_start(90, wreg)
    perm_rng = rng(root, family, base, MOD_FIXED, C_PERM)

    def period(k, with_pulse):
        seg = bg[k * PERIOD:(k + 1) * PERIOD].copy()
        if with_pulse:
            seg[s_reg:s_reg + wreg] += preg
        return seg

    q_peak, q_none = period(1, True), period(1, False)
    b1_jia, b2_jia = period(0, True), period(2, True)
    b1_yi, b2_yi = period(0, False), period(2, False)
    fr = []
    for has_peak, q in [(True, q_peak), (False, q_none)]:
        pair = f"f{family}b{base}-{'peak' if has_peak else 'nopeak'}"
        for version, b1, b2 in [("甲", b1_jia, b2_jia), ("乙", b1_yi, b2_yi)]:
            anomalous = (version == "乙") if has_peak else (version == "甲")
            fr.append(dict(kind="main", has_peak=has_peak, version=version, pair_id=pair,
                           expected_anomalous=int(anomalous), direction="extra" if has_peak else "missing",
                           q=q, b1=b1, b2=b2))
    if controls:
        for has_peak, q in [(True, q_peak), (False, q_none)]:
            fr.append(dict(kind="pollution", has_peak=has_peak, version="mixed", pair_id="",
                           expected_anomalous="", direction="extra" if has_peak else "missing",
                           q=q, b1=b1_jia, b2=b2_yi))

    # FP: view x = fixed series [120, 420); period-1 regular pulse removed (not added); t -> FP_OFF + t
    o = FP_OFF
    xv = bg[FP_VIEW[0]:FP_VIEW[1]].copy()
    dp = pol * (DP_OFF + DP_AMP * pulse(5))
    rec = xv.copy()
    rec[o + 70:o + 75] += dp
    rec[o + 75 + g:o + 80 + g] += dp
    per = rec.copy()
    per[o + 75:o + 75 + g] += pol * DP_OFF
    seg = np.array([o + 55, o + 136], dtype=np.int64)
    anchor = o + 72
    correct = o + 77 + g
    distract = o + 126
    wrong = o + 60
    pair = f"f{family}b{base}-fp"
    fp = []

    def add_fp(kind, version, x, anc, cands, exp_choice, exp_rec, correct_pos, distractor, pid):
        c = np.array(cands, dtype=np.int64)[perm_rng.permutation(len(cands))]
        fp.append(dict(kind=kind, version=version, x=x, seg=seg.copy(), anchor=np.int64(anc), cands=c,
                       gap=g, correct_pos=correct_pos, distractor_pos=distractor,
                       expected_choice=exp_choice, expected_recovery=exp_rec, pair_id=pid))

    add_fp("main", "recovery", rec, anchor, [correct, distract], str(correct), "yes", str(correct), str(distract), pair)
    add_fp("main", "persistent", per, anchor, [correct, distract], "none", "no", str(correct), str(distract), pair)
    if controls:
        nrm = xv.copy()
        nrm[o + s_reg:o + s_reg + wreg] += preg
        add_fp("normal_peak", "normal", nrm, o + 90, [wrong, distract], "none", "no", "", f"{wrong};{distract}", "")
        add_fp("all_wrong", "recovery", rec.copy(), anchor, [wrong, distract], "none", "no", "",
               f"{wrong};{distract}", "")
        me = rec.copy()
        me[:FP_LEFT_MISSING] = np.nan
        add_fp("missing_edge", "recovery", me, anchor, [correct, distract], str(correct), "yes", str(correct),
               str(distract), "")
    params = dict(amplitude=amp, noise_sd=sd, phi=phi, polarity=int(pol), reg_width=wreg, gap=g)
    _check_fixed(fr, fp, params, s_reg, o)
    return dict(params=params, fr=fr, fp=fp, series=bg)


def _check_fixed(fr, fp, params, s_reg, o):
    w, g = params["reg_width"], params["gap"]
    lo, hi = YRANGE
    for q in fr:
        for k in ("q", "b1", "b2"):
            a = q[k]
            check(a.shape == (PERIOD,) and np.all(np.isfinite(a)) and a.min() > lo and a.max() < hi, f"FR {k} range")
    mains = [q for q in fr if q["kind"] == "main"]
    for hp in (True, False):
        jia = [q for q in mains if q["has_peak"] == hp and q["version"] == "甲"][0]
        yi = [q for q in mains if q["has_peak"] == hp and q["version"] == "乙"][0]
        check(np.array_equal(jia["q"], yi["q"]), "FR Q not identical across 甲/乙")
        for k in ("b1", "b2"):
            dif = np.flatnonzero(jia[k] != yi[k])
            check(np.array_equal(dif, np.arange(s_reg, s_reg + w)), f"FR {k} differs outside the pulse")
        check(jia["expected_anomalous"] == (0 if hp else 1) and yi["expected_anomalous"] == (1 if hp else 0),
              "FR expected direction")
    qp = [q for q in mains if q["has_peak"]][0]["q"]
    qn = [q for q in mains if not q["has_peak"]][0]["q"]
    check(np.array_equal(np.flatnonzero(qp != qn), np.arange(s_reg, s_reg + w)), "FR Q peak/no-peak differ outside pulse")
    rec = [p for p in fp if p["kind"] == "main" and p["version"] == "recovery"][0]
    per = [p for p in fp if p["kind"] == "main" and p["version"] == "persistent"][0]
    check(np.array_equal(np.flatnonzero(rec["x"] != per["x"]), np.arange(o + 75, o + 75 + g)), "FP versions differ outside gap")
    for p in fp:
        x = p["x"]
        fin = np.isfinite(x)
        check(x[fin].min() > lo and x[fin].max() < hi, "FP range")
        a, b = int(p["seg"][0]), int(p["seg"][1])
        check(0 <= a < b <= len(x) and a <= int(p["anchor"]) < b, "FP anchor outside bracket")
        for c in p["cands"]:
            check(a <= int(c) < b and 2 <= abs(int(c) - int(p["anchor"])) <= 96, "FP candidate rule")
        check(len(set(p["cands"].tolist())) == len(p["cands"]) <= 3, "FP candidates")


# ----------------------------------------------------------------------------- split

def build_split(split):
    if split not in ROOTS:
        raise ValueError(split)
    root = ROOTS[split]
    nb = BASES[split]
    bases = []
    for f in range(N_FAMILIES):
        for b in range(nb):
            controls = split == "dev" and b == 0
            bases.append(dict(family=f, base=b, full=build_full_base(split, f, b),
                              fixed=build_fixed_base(split, f, b, controls)))
    # keys
    kr = rng(root, SPLIT_LEVEL, SPLIT_LEVEL, SPLIT_LEVEL, SL_KEYS)
    used = set()

    def newkey(prefix):
        while True:
            h = kr.bytes(4).hex()
            if h not in used:
                used.add(h)
                return f"{prefix}-{split}-{h}"

    T, FR, FP = [], [], []
    for bd in bases:
        for v in VARIANTS:
            T.append(dict(key=newkey("T"), family=bd["family"], base=bd["base"], variant=v, **bd["full"]["variants"][v]))
        for q in bd["fixed"]["fr"]:
            FR.append(dict(key=newkey("FR"), family=bd["family"], base=bd["base"], **q))
        for p in bd["fixed"]["fp"]:
            FP.append(dict(key=newkey("FP"), family=bd["family"], base=bd["base"], **p))
    orders = {}
    for name, lst, c in [("T", T, SL_ORDER_T), ("FR", FR, SL_ORDER_FR), ("FP", FP, SL_ORDER_FP)]:
        perm = rng(root, SPLIT_LEVEL, SPLIT_LEVEL, SPLIT_LEVEL, c).permutation(len(lst))
        orders[name] = [lst[i]["key"] for i in perm]
    n_ctrl_fr = sum(q["kind"] != "main" for q in FR)
    n_ctrl_fp = sum(p["kind"] != "main" for p in FP)
    check(n_ctrl_fr <= CONTROL_CAP_PER_TASK and n_ctrl_fp <= CONTROL_CAP_PER_TASK, "control cap")
    check(len(FR) - n_ctrl_fr == 4 * N_FAMILIES * nb and len(FP) - n_ctrl_fp == 2 * N_FAMILIES * nb, "fixed counts")
    check(len(T) == 8 * N_FAMILIES * nb, "T count")
    return dict(split=split, root=root, bases=bases, T=T, FR=FR, FP=FP, orders=orders)


def split_digests(sd):
    """Exact and 6-decimal rounded digests of every base series, sample and query array."""
    arrs = []
    for bd in sd["bases"]:
        arrs.append(bd["full"]["mother"])
        arrs.append(bd["fixed"]["series"])
    arrs += [t["x"] for t in sd["T"]]
    for q in sd["FR"]:
        arrs += [q["q"], q["b1"], q["b2"]]
    arrs += [p["x"] for p in sd["FP"]]
    out = set()
    for a in arrs:
        out.add("e:" + digest(a))
        out.add("r:" + digest_rounded(a))
    return out


def cross_split_dedup(sd):
    other = "confirm" if sd["split"] == "dev" else "dev"
    mine = split_digests(sd)
    theirs = split_digests(build_split(other))
    shared = len(mine & theirs)
    return dict(other_split=other, other_built_in_memory_only=True, n_digests_self=len(mine),
                n_digests_other=len(theirs), n_shared=shared, ok=shared == 0)


def windows(T):
    return 1 + (T - 240) // 60


def summary(sd):
    T = sd["T"]
    ev = {v: {"one": 0, "two60": 0, "long": 0} for v in VARIANTS}
    for t in T:
        for e in t["events"]:
            ev[t["variant"]][e["width_bin"]] += 1
    lengths = sorted({len(t["x"]) for t in T})
    return dict(
        split=sd["split"], root=sd["root"], generator_version=GEN_VERSION,
        n_bases=len(sd["bases"]), n_series=len(T),
        series_per_variant={v: sum(t["variant"] == v for t in T) for v in VARIANTS},
        lengths={str(L): sum(len(t["x"]) == L for t in T) for L in lengths},
        windows_per_series={str(L): windows(L) for L in lengths},
        windows_total=int(sum(windows(len(t["x"])) for t in T)),
        events_per_bin=ev,
        events_total={b: sum(ev[v][b] for v in VARIANTS) for b in ("one", "two60", "long")},
        positive_samples_total=int(sum(int(t["label"].sum()) for t in T)),
        fixed_R={"main": sum(q["kind"] == "main" for q in sd["FR"]),
                 "pollution": sum(q["kind"] == "pollution" for q in sd["FR"]), "total": len(sd["FR"])},
        fixed_P={k: sum(p["kind"] == k for p in sd["FP"]) for k in ("main", "normal_peak", "all_wrong", "missing_edge")}
        | {"total": len(sd["FP"])},
    )


# ----------------------------------------------------------------------------- writing

def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_split(sd, out, dedup=None):
    split = sd["split"]
    inp = os.path.join(out, "inputs", "synth", split)
    prv = os.path.join(out, "private", "synth", split)
    for d in (inp, prv):
        if os.path.exists(d):
            raise FileExistsError(f"refusing to overwrite existing {d}")
    utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for sub in ("T", "FR", "FP"):
        os.makedirs(os.path.join(inp, sub))
    os.makedirs(os.path.join(prv, "truth_T"))

    for t in sd["T"]:
        np.save(os.path.join(inp, "T", t["key"] + ".npy"), t["x"].astype(np.float64), allow_pickle=False)
        np.save(os.path.join(prv, "truth_T", t["key"] + ".npy"), t["label"].astype(np.int8), allow_pickle=False)
    for q in sd["FR"]:
        np.savez(os.path.join(inp, "FR", q["key"] + ".npz"), q=q["q"], b1=q["b1"], b2=q["b2"])
    for p in sd["FP"]:
        np.savez(os.path.join(inp, "FP", p["key"] + ".npz"), x=p["x"], seg=p["seg"].astype(np.int64),
                 anchor=np.int64(p["anchor"]), cands=p["cands"].astype(np.int64))
    for name in ("T", "FR", "FP"):
        with open(os.path.join(inp, f"keys_{name}.txt"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write("".join(k + "\n" for k in sd["orders"][name]))

    bp = {(bd["family"], bd["base"]): bd for bd in sd["bases"]}
    with open(os.path.join(prv, "manifest.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["key", "type", "split", "family", "base", "module", "variant", "kind", "control", "length",
                    "tail", "polarity", "reg_width", "gap", "amplitude", "noise_sd", "phi", "array_sha256"])
        for t in sd["T"]:
            pr = bp[(t["family"], t["base"])]["full"]["params"]
            w.writerow([t["key"], "T", split, t["family"], t["base"], MOD_FULL, t["variant"], "full", 0, len(t["x"]),
                        pr["tail"], pr["polarity"], pr["reg_width"], "", repr(pr["amplitude"]), repr(pr["noise_sd"]),
                        repr(pr["phi"]), digest(t["x"])])
        for q in sd["FR"]:
            pr = bp[(q["family"], q["base"])]["fixed"]["params"]
            w.writerow([q["key"], "FR", split, q["family"], q["base"], MOD_FIXED, q["version"], q["kind"],
                        int(q["kind"] != "main"), PERIOD, "", pr["polarity"], pr["reg_width"], "",
                        repr(pr["amplitude"]), repr(pr["noise_sd"]), repr(pr["phi"]),
                        digest(np.concatenate([q["q"], q["b1"], q["b2"]]))])
        for p in sd["FP"]:
            pr = bp[(p["family"], p["base"])]["fixed"]["params"]
            w.writerow([p["key"], "FP", split, p["family"], p["base"], MOD_FIXED, p["version"], p["kind"],
                        int(p["kind"] != "main"), len(p["x"]), "", pr["polarity"], pr["reg_width"], pr["gap"],
                        repr(pr["amplitude"]), repr(pr["noise_sd"]), repr(pr["phi"]), digest(p["x"])])
    with open(os.path.join(prv, "events_T.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["key", "event_id", "start", "end", "width_bin", "kind", "injection_ids", "width", "variant",
                    "family", "base"])
        for t in sd["T"]:
            for i, e in enumerate(t["events"]):
                w.writerow([t["key"], i, e["start"], e["end"], e["width_bin"], e["kind"], e["injection_ids"],
                            e["width"], t["variant"], t["family"], t["base"]])
    with open(os.path.join(prv, "answers_FR.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["qid", "base", "family", "has_peak", "version", "pair_id", "expected_anomalous", "direction",
                    "kind"])
        for q in sd["FR"]:
            w.writerow([q["key"], q["base"], q["family"], int(q["has_peak"]), q["version"], q["pair_id"],
                        q["expected_anomalous"], q["direction"], q["kind"]])
    with open(os.path.join(prv, "answers_FP.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["qid", "version", "gap", "correct_pos", "distractor_pos", "expected_choice_pos",
                    "expected_recovery", "base", "family", "kind", "pair_id", "anchor", "seg_start", "seg_end"])
        for p in sd["FP"]:
            w.writerow([p["key"], p["version"], p["gap"], p["correct_pos"], p["distractor_pos"],
                        p["expected_choice"], p["expected_recovery"], p["base"], p["family"], p["kind"],
                        p["pair_id"], int(p["anchor"]), int(p["seg"][0]), int(p["seg"][1])])
    gen = dict(
        generator="gen_synth.py", version=GEN_VERSION, generator_sha256=file_sha256(os.path.abspath(__file__)),
        numpy=np.__version__, split=split, root=sd["root"], families=N_FAMILIES, bases_per_family=BASES[split],
        first_read_utc=utc, first_read_note="UTC at which this split was first generated (first exposure)",
        components=COMPONENTS, profiles=PROFILE_TEXT[split],
        params=dict(period=PERIOD, periods=PERIODS, tail_cycle=TAIL_CYCLE, gaps=GAPS, reg_widths=REG_WIDTHS,
                    t3_w960=T3_W960, t3_w2399=T3_W2399, t4_gaps_by_parity={str(k): v for k, v in T4_GAPS.items()},
                    t6_len=T6_LEN, h_normal=H_NORMAL, h_weak=H_WEAK, baseline=BASELINE, amp_range=AMP_RANGE,
                    noise_sd_range=NOISE_SD_RANGE, wobble="0.025*sin(2*pi*global_t/1260+phi)", jitter=JITTER,
                    yrange=YRANGE, double_peak="polarity*(0.12+0.14*p(5,l))", t6_shift=SHIFT_T6,
                    polarity="+1 even base, -1 odd base", fixed_series_periods=FIXED_N_PERIODS,
                    fr_views="Q=period 1, B1=period 0, B2=period 2 of the fixed series",
                    fp_view=FP_VIEW, fp_offset=FP_OFF, fp_left_missing=FP_LEFT_MISSING,
                    controls="dev only, base 0 of each family: FR pollution x2, FP normal_peak/all_wrong/missing_edge"),
        base_params=[dict(family=bd["family"], base=bd["base"], full=bd["full"]["params"],
                          fixed=bd["fixed"]["params"]) for bd in sd["bases"]],
        cross_split_dedup=dedup, self_checks="passed", counts=summary(sd),
    )
    with open(os.path.join(prv, "generator.json"), "w", encoding="utf-8") as fh:
        json.dump(gen, fh, ensure_ascii=False, indent=1)
    return gen


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", required=True, choices=["dev", "confirm"])
    ap.add_argument("--out", required=True, help="work dir ($VWORK)")
    ap.add_argument("--summary", default=None, help="write summary JSON here")
    ap.add_argument("--i-am-authorized-to-generate-confirm", dest="auth", action="store_true")
    a = ap.parse_args(argv)
    if a.split == "confirm" and not a.auth:
        ap.error("confirm requires --i-am-authorized-to-generate-confirm")
    for sub in ("inputs", "private"):
        d = os.path.join(a.out, sub, "synth", a.split)
        if os.path.exists(d):
            ap.error(f"refusing to overwrite existing {sub}/synth/{a.split}")
    sd = build_split(a.split)
    dedup = cross_split_dedup(sd)
    check(dedup["ok"], "cross-split digest collision")
    gen = write_split(sd, a.out, dedup)
    s = gen["counts"] | {"cross_split_dedup": dedup, "generator_sha256": gen["generator_sha256"],
                         "first_read_utc": gen["first_read_utc"]}
    if a.summary:
        os.makedirs(os.path.dirname(os.path.abspath(a.summary)), exist_ok=True)
        with open(a.summary, "w", encoding="utf-8") as fh:
            json.dump(s, fh, ensure_ascii=False, indent=1)
    if a.split == "dev":
        print(json.dumps(s, ensure_ascii=False))
    else:
        print(json.dumps({"split": "confirm", "n_series": s["n_series"], "fixed_R": s["fixed_R"],
                          "fixed_P": s["fixed_P"], "dedup_ok": dedup["ok"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
