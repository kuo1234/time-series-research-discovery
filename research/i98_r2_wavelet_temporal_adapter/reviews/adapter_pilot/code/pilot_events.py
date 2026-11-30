"""Synthetic-supervised event series for the #98 R2 adapter pilot (see PILOT_PROTOCOL.md §2.3).
Depends on main's `research/i96_r1_temporal_refinement_2026_11_27/code` (kuo: ~/i96_r1/code_v5): set env I98_CORE_DIR to that directory.
Base series = regenerated #96 teacher series of the four generators that are NOT in the DEV fixture."""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np

CORE_DIR = os.environ.get("I98_CORE_DIR", str(Path.home() / "i96_r1" / "code_v5"))
sys.path.insert(0, CORE_DIR)
sys.path.insert(0, str(Path(CORE_DIR) / "vendor_i94"))
import i94_fixture as fx  # noqa: E402
import i96_train_data as td  # noqa: E402
from i94_eval import make_labels  # noqa: E402

T = fx.T
NS = "i98:r2:adapter-pilot:v1"
TRAIN_GENS = ("MULTISIN", "SAW", "PWLIN", "AR1N")          # disjoint from DEV generators AR2/SEAS/RWS
EVENT_SEED0 = 202612990101
N_TRAIN_EVENTS, N_VAL_EVENTS = 150, 40
WEAK_SPECS = ("SPIKE4_a0.4", "BUMP16_a0.5", "SHIFT32_a0.4", "VAR64_a0.06")
STRONG_SPECS = ("SPIKE4_a5", "BUMP64_a3", "SHIFT128_a3")
FQT_KINDS = ("FUP", "FDOWN", "PHASE", "BURSTAMP")
FAMILIES = (("WEAK", 0.25), ("STRONG", 0.15), ("WS", 0.25), ("FQT", 0.35))
HALO = 16


def rng(seed: int, stream: str) -> np.random.Generator:
    d = hashlib.sha256(f"{NS}:{stream}".encode()).digest()
    return np.random.default_rng(np.random.SeedSequence([int(seed), int.from_bytes(d[:4], "little"), int.from_bytes(d[4:8], "little")]))


def teacher_plan(split: str):
    """[(gen, seed, base_index)] of the pilot-eligible teacher series (generators disjoint from DEV)."""
    return [(g, s, i) for i, (g, s) in enumerate(td.plan(split)) if g in TRAIN_GENS]


def choose_event_bases(seed_master: int = 202612990100):
    """fixed-seed choice of the base series that receive an event series: 150 distinct train bases; 40 val event series over the 22 val bases
    (each val base once, then 18 distinct bases a second time).  Returns list of dicts {split, gen, seed, base_index, event_id}."""
    r = rng(seed_master, "choose")
    tr = teacher_plan("train")
    va = teacher_plan("val")
    tr_pick = [tr[i] for i in r.permutation(len(tr))[:N_TRAIN_EVENTS]]
    extra = [va[i] for i in r.permutation(len(va))[:N_VAL_EVENTS - len(va)]]
    va_pick = list(va) + extra
    out, k = [], 0
    for split, picks in (("train", tr_pick), ("val", va_pick)):
        for g, s, i in picks:
            out.append(dict(split=split, gen=g, seed=s, base_index=i, event_id=EVENT_SEED0 + k))
            k += 1
    assert len(out) == N_TRAIN_EVENTS + N_VAL_EVENTS
    return out




def build_event_series(x0: np.ndarray, event_id: int) -> dict:
    """returns dict(x, events=[(cls,start,end,id)], family, spec, labels (i94 schema), mask (T,) bool)"""
    r = rng(event_id, "event")
    rb = fx.range_b(x0)
    fam = str(r.choice([f for f, _ in FAMILIES], p=[p for _, p in FAMILIES]))
    x = x0.copy()
    events, spec = [], {}
    lo, hi = 150, T - 150
    if fam in ("WEAK", "STRONG", "WS"):
        cw = None
        if fam in ("WEAK", "WS"):
            wn = str(r.choice(WEAK_SPECS))
            sw = fx.parse(wn)
            sw = fx.EvSpec(sw.kind, sw.L, sw.amp * float(np.exp(r.uniform(np.log(0.7), np.log(1.4)))))
            cw = int(r.integers(lo, hi))
            x = fx.inject(x, sw, cw, float(r.choice([-1.0, 1.0])), rb, event_id, "w")
            events.append(("weak", *fx.span_of(sw, cw), "w0"))
            spec["weak"] = dict(name=wn, amp=sw.amp, centre=cw)
        if fam in ("STRONG", "WS"):
            sn = str(r.choice(STRONG_SPECS))
            ss = fx.parse(sn)
            if fam == "WS":
                pos = str(r.choice(list(fx.GAPS)))
                side = int(r.choice([-1, 1]))
                off = fx.HW_MAX + fx.GAPS[pos] + (ss.L + 1) // 2
                cs = cw + side * off
                if not (100 <= cs <= T - 100):
                    cs = cw - side * off
                if not (100 <= cs <= T - 100):                       # still outside: use the far-away safe side
                    cs = int(np.clip(cs, 100, T - 100))
                spec["pos"] = pos
            else:
                cs = int(r.integers(lo, hi))
            x = fx.inject(x, ss, cs, float(r.choice([-1.0, 1.0])), rb, event_id, "s")
            events.append(("strong", *fx.span_of(ss, cs), "s0"))
            spec["strong"] = dict(name=sn, centre=cs)
    else:
        kind = str(r.choice(FQT_KINDS))
        L = int(r.choice([48, 64, 96]))
        a = int(r.integers(lo, hi - L))
        b = a + L
        p0 = float(r.uniform(6, 40))
        ratio = float(r.uniform(1.8, 3.0))
        A = 0.15 * rb
        per = np.full(T, p0)
        amp = np.full(T, A)
        flips = 0.0
        if kind == "FUP":
            per[a:b] = p0 / ratio
        elif kind == "FDOWN":
            per[a:b] = p0 * ratio
        elif kind == "BURSTAMP":
            amp[a:b] = A * float(r.uniform(2.5, 4.0))
        ph = np.cumsum(2 * np.pi / per) + float(r.uniform(0, 2 * np.pi))
        if kind == "PHASE":
            ph[a:b] += np.pi
        x = x + amp * np.sin(ph)
        events.append(("weak", a, b, "w0"))
        spec["fqt"] = dict(kind=kind, L=L, p0=p0, ratio=ratio, span=[a, b])
    lab = make_labels(T, events)
    mask = np.zeros(T, bool)
    for e in lab["events"]:
        mask[e["start"]:e["end"]] = True
    return dict(x=x, family=fam, spec=spec, labels=lab, mask=mask, events=events)


def halo_mask(mask: np.ndarray, h: int = HALO) -> np.ndarray:
    out = mask.copy()
    for i in np.flatnonzero(mask):
        out[max(0, i - h):i + h + 1] = True
    return out
