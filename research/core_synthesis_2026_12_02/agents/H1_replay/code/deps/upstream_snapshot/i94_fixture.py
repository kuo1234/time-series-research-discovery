"""i94_fixture.py -- Issue #94 non-saturating synthetic fixture (seeds, event library, condition builder, design table).

Reuses the three R3 base families (AR2 / SEAS / RWS, T=1440, window 240, stride 60 => 21 views) but with a NEW seed
namespace ("i94:" prefix -> SeedSequence([seed, sha256("i94:<gen>:<ns>")])) and NEW integer seeds, disjoint from R3
(R3: 202611260001-10, smoke 202611269001; namespace "r3:").  Labels are produced by construction; scorers never read them.

Event library (amplitudes in units of R_b = range of the linearly detrended event-free base, R3 definition):
    SPIKE{L}_a{amp}   rectangular additive pulse of L points
    BUMP{L}_a{amp}    Hann-shaped additive bump of L points (peak ~ amp)
    SHIFT{L}_a{amp}   temporary level shift (plateau of L points, 2-point linear ramps)  -- NOT a permanent regime change
    VAR{L}_a{amp}     variance change: extra white noise N(0,(amp*R_b)^2) on L points (zero mean)
Position classes (gap = number of points between the two event spans; strong placed relative to weak):
    SAME gap 24 (shares most views) | NEAR gap 120 (shares some views) | FAR gap 300 (shares NO view: needs gap >= 240)
Side of the strong event (left/right of weak), signs, weak centre and `ph` (weak centre mod 4 = patch-phase class; the
stride 60 = 12 mod 16 makes the phase seen by successive views cycle through {ph, ph+4, ph+8, ph+12} mod 16) are
fixed by namespaced RNG / by base index so they are controlled and stratifiable.

Splits: DEV (exploration), CONFIRM (reserved; never generated here; access needs the freeze token), SMOKE (6 bases, smoke only).
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

import numpy as np
from scipy.signal import detrend

VERSION = "i94_fixture/1.0"
T, WIN, STEP = 1440, 240, 60
STARTS = list(range(0, T - WIN + 1, STEP))
N_VIEWS = len(STARTS)
GENERATORS = ("AR2", "SEAS", "RWS")
NS = "i94"

# ---- seeds (disjoint from R3 by value AND by namespace prefix)
DEV_SEEDS = tuple(range(202612010001, 202612010011))        # 10 per generator -> 30 bases
CONFIRM_SEEDS = tuple(range(202612020001, 202612020011))    # reserved (frozen-protocol confirmation only)
SMOKE_SEEDS = (202612019001, 202612019002)                  # 2 per generator -> 6 bases, smoke only
R3_SEEDS = tuple(range(202611260001, 202611260011)) + (202611269001,)
CONFIRM_TOKEN = "I94-CONFIRM-AFTER-PROTOCOL-FREEZE"
BOOT_SEED = 202612990001                                    # evaluator bootstrap seed (new namespace)

GAPS = {"SAME": 24, "NEAR": 120, "FAR": 300}
HW_MAX = 32            # half-length of the longest weak event (64 pts): strong placement is independent of the weak design


def assert_disjoint_from_r3():
    allseeds = set(DEV_SEEDS) | set(CONFIRM_SEEDS) | set(SMOKE_SEEDS)
    assert not (allseeds & set(R3_SEEDS)), "seed overlap with R3"
    assert len(allseeds) == len(DEV_SEEDS) + len(CONFIRM_SEEDS) + len(SMOKE_SEEDS), "seed overlap between splits"
    return True


def rng(seed: int, namespace: str) -> np.random.Generator:
    d = hashlib.sha256(f"{NS}:{namespace}".encode()).digest()
    return np.random.default_rng(np.random.SeedSequence([int(seed), int.from_bytes(d[:4], "little"), int.from_bytes(d[4:8], "little")]))


# ------------------------------------------------------------------------------------------ bases
def base_series(gen: str, seed: int, ns: str = "base") -> np.ndarray:
    g = rng(seed, f"{gen}:{ns}")
    t = np.arange(T, dtype=np.float64)
    if gen == "AR2":
        n = 500 + T
        eps = 0.025 * g.standard_t(5, n) / np.sqrt(5.0 / 3.0)
        x = np.zeros(n)
        for i in range(2, n):
            x[i] = 1.90 * x[i - 1] - 0.91 * x[i - 2] + eps[i]
        return x[500:].copy()
    if gen == "SEAS":
        p1 = g.uniform(48, 144)
        p2 = p1 / g.uniform(2.5, 4.0)
        f1, f2 = g.uniform(0, 2 * np.pi, 2)
        slope = g.uniform(-1, 1) / T
        e = g.normal(0, 0.05, T)
        ar = np.zeros(T)
        for i in range(1, T):
            ar[i] = 0.7 * ar[i - 1] + e[i]
        return np.sin(2 * np.pi * t / p1 + f1) + 0.35 * np.sin(2 * np.pi * t / p2 + f2) + slope * t + ar
    if gen == "RWS":
        w = np.cumsum(g.normal(0, 1, T + 8))
        sm = np.convolve(w, np.ones(9) / 9, mode="valid")
        return sm + 0.02 * np.std(sm) * g.normal(0, 1, T)
    raise ValueError(gen)


def range_b(x: np.ndarray) -> float:
    y = detrend(x)
    return float(y.max() - y.min())


@dataclass
class Base:
    gen: str
    seed: int
    idx: int            # index within the split (generator-interleaved)
    split: str
    ph: int             # patch-phase class: weak centre mod 4
    x0: np.ndarray
    rb: float
    c_w: int            # weak-event centre
    side: int           # +1 strong to the right of weak, -1 to the left
    sign_w: float
    sign_s: float
    p_ben: int          # change point of the benign regime/amplitude shift
    bank: np.ndarray    # independent normal series (REF memory bank / reference)

    @property
    def name(self):
        return f"{self.gen}_{self.seed}"


def split_seeds(split: str, unlock: str | None = None):
    if split == "DEV":
        return DEV_SEEDS
    if split == "SMOKE":
        return SMOKE_SEEDS
    if split == "CONFIRM":
        if unlock != CONFIRM_TOKEN:
            raise PermissionError("CONFIRM split is reserved: pass unlock=CONFIRM_TOKEN only after the protocol is frozen")
        return CONFIRM_SEEDS
    raise ValueError(split)


def make_base(gen: str, seed: int, idx: int, split: str) -> Base:
    x0 = base_series(gen, seed)
    g = rng(seed, f"{gen}:pos")
    ph = idx % 4
    c_w = 4 * int(g.integers(150, 211)) + ph          # 600..843, centre mod 4 == ph (controlled)
    side = int(g.choice([-1, 1]))
    sw, ss = float(g.choice([-1.0, 1.0])), float(g.choice([-1.0, 1.0]))
    p_ben = int(g.integers(480, 961))
    return Base(gen, seed, idx, split, ph, x0, range_b(x0), c_w, side, sw, ss, p_ben, base_series(gen, seed, ns="ref"))


def bases(split: str = "DEV", unlock: str | None = None, n_per_gen: int | None = None) -> list[Base]:
    seeds = split_seeds(split, unlock)
    if n_per_gen:
        seeds = seeds[:n_per_gen]
    out = []
    for k, s in enumerate(seeds):
        for j, gname in enumerate(GENERATORS):
            out.append(make_base(gname, s, 3 * k + j, split))
    return out


# ------------------------------------------------------------------------------------------ event library
_SPEC = re.compile(r"^(SPIKE|BUMP|SHIFT|VAR)(\d+)_a([0-9.]+)$")


@dataclass(frozen=True)
class EvSpec:
    kind: str
    L: int
    amp: float

    @property
    def name(self):
        return f"{self.kind}{self.L}_a{self.amp:g}"


def parse(name: str) -> EvSpec:
    m = _SPEC.match(name)
    if not m:
        raise ValueError(name)
    return EvSpec(m.group(1), int(m.group(2)), float(m.group(3)))


def shape(sp: EvSpec) -> np.ndarray:
    L = sp.L
    if sp.kind == "SPIKE":
        return np.ones(L)
    if sp.kind == "BUMP":
        k = np.arange(L)
        return 0.5 * (1 - np.cos(2 * np.pi * (k + 0.5) / L))
    if sp.kind == "SHIFT":
        w = np.ones(L)
        r = min(2, L // 4)
        for i in range(r):
            w[i] = w[L - 1 - i] = (i + 1) / (r + 1)
        return w
    raise ValueError(sp.kind)


def span_of(sp: EvSpec, centre: int) -> tuple[int, int]:
    s = centre - sp.L // 2
    return s, s + sp.L


def inject(x, sp: EvSpec, centre: int, sign: float, rb: float, seed: int, role: str):
    y = x.copy()
    a, b = span_of(sp, centre)
    assert 0 < a and b < len(x)
    if sp.kind == "VAR":
        g = rng(seed, f"var:{role}:{sp.name}")
        y[a:b] += sp.amp * rb * g.standard_normal(sp.L)
    else:
        y[a:b] += sign * sp.amp * rb * shape(sp)
    return y


def strong_centre(base: Base, sp_s: EvSpec, pos: str) -> int:
    off = HW_MAX + GAPS[pos] + (sp_s.L + 1) // 2
    return base.c_w + base.side * off


def views_any(span):
    return [k for k, s in enumerate(STARTS) if span[0] < s + WIN and span[1] > s]


def views_full(span):
    return [k for k, s in enumerate(STARTS) if s <= span[0] and span[1] <= s + WIN]


def exposure(wspan, sspan, ovl: int = 3):
    """Label-side memory-exposure descriptors (never used by scorers): coverage of each event and how many OEWK
    reference views (|i-j|>ovl) / M0 median members contain the strong event, for the views that contain the weak event."""
    vw, vs = views_any(wspan), set(views_any(sspan))
    out = {"n_views_weak_any": len(vw), "n_views_weak_full": len(views_full(wspan)), "n_views_strong_any": len(vs),
           "n_views_both_any": len([k for k in vw if k in vs]), "n_views_both_full": len(set(views_full(wspan)) & set(views_full(sspan)))}
    shares = []
    for k in vw:
        V = [j for j in range(N_VIEWS) if abs(j - k) > ovl]
        shares.append(len([j for j in V if j in vs]) / len(V))
    out["oewk_ref_strong_share"] = float(np.mean(shares)) if shares else float("nan")
    out["m0_strong_share"] = len(vs) / N_VIEWS
    return out


# ------------------------------------------------------------------------------------------ design table
# Filled/finalised from the geometry analysis (fixture_design.md).  `tier` 'core' = smoke / phase-2 default.
# Selected from (i) encode-free geometry on DEV (geometry_dev.csv) and (ii) a W-only amplitude ladder / S-only ladder on the 6 SMOKE bases
# (fixture_design.md).  W-only weak AP of OWN M0/OEWK on SMOKE: SPIKE4_a0.4 0.97/0.84, BUMP16_a0.5 0.60/0.71, SHIFT32_a0.4 0.71/0.90,
# VAR64_a0.06 0.90/0.97 (all with headroom below 1); the previous BUMP16_a0.3 (0.36/0.18) and SHIFT32_a0.25 (0.25/0.47) sat on the floor.
WEAK_CORE = ("SPIKE4_a0.4", "BUMP16_a0.5", "SHIFT32_a0.4", "VAR64_a0.06")          # SPIKE4_a0.4 == R3 weak spike
WEAK_FULL = WEAK_CORE + ("BUMP32_a0.5",)
# strong guard, S-only AP >= 0.99 fraction over base x position (OWN M0+OEWK, SMOKE): SPIKE4_a5 1.00 | BUMP64_a3 1.00 (both = ceiling controls, also the
# masking inducers) | SHIFT128_a3 0.36 | BUMP64_a0.8 0.25 (unsaturated; the latter is a moderate-intensity coexisting event, kappa ~1.4)
STRONG_CORE = ("SPIKE4_a5", "BUMP64_a3", "SHIFT128_a3", "BUMP64_a0.8")
STRONG_FULL = STRONG_CORE + ("SPIKE4_a0.8", "SPIKE4_a0.5", "SHIFT64_a1", "SHIFT128_a1", "SHIFT128_a8")   # SPIKE4_a0.8 saturates under OWN (0.97)
POS_CORE = ("SAME", "NEAR", "FAR")
POS_LITE = ("SAME", "FAR")
BENIGN = ("BEN_LVL", "BEN_AMP")
NORMALS = ("N0", "N1")   # N0 = the base itself (normal version of every event series); N1 = independent normal realisation (REF bank / calibration)
BEN_LVL_AMP = 0.8       # permanent level step (x R_b)
BEN_AMP_FACTOR = 2.0    # permanent amplitude (volatility) factor after the change point


def design_table():
    rows = []
    for tier, W_, S_ in (("core", WEAK_CORE, STRONG_CORE), ("full", WEAK_FULL, STRONG_FULL)):
        for w in W_:
            if tier == "core" or w not in WEAK_CORE:
                rows.append({"role": "weak", "tier": tier, "name": w, **vars(parse(w))})
        for s in S_:
            if tier == "core" or s not in STRONG_CORE:
                rows.append({"role": "strong", "tier": tier, "name": s, **vars(parse(s))})
    for p, g in GAPS.items():
        rows.append({"role": "position", "name": p, "gap": g})
    return rows


def labels_of(events):
    from i94_eval import make_labels
    return make_labels(T, events)


def benign_series(base: Base, kind: str) -> np.ndarray:
    x, p, rb = base.x0.copy(), base.p_ben, base.rb
    if kind == "BEN_LVL":
        x[p:] += base.sign_s * BEN_LVL_AMP * rb
    elif kind == "BEN_AMP":
        x[p:] = x[p] + BEN_AMP_FACTOR * (x[p:] - x[p])
    else:
        raise ValueError(kind)
    return x


def build(base: Base, kind: str, weak: str | None = None, strong: str | None = None, pos: str | None = None) -> dict:
    """kind in {'N0','N1','N2'..,'BEN_LVL','BEN_AMP','W','S','WS'} -> {name, x, labels, meta}.  `labels` is the i94_eval schema."""
    from i94_eval import make_labels
    rb, x = base.rb, base.x0
    meta = {"base": base.name, "gen": base.gen, "seed": base.seed, "split": base.split, "idx": base.idx, "ph": base.ph,
            "R_b": rb, "c_w": base.c_w, "side": base.side, "weak": weak, "strong": strong, "pos": pos}
    events = []
    if kind == "N0":
        name = "N0"
    elif kind == "N1":
        name, x = "N1", base.bank
    elif re.fullmatch(r"N[2-9]\d*", kind):          # extra independent normal realisations (more calibration data), namespace ref<k>
        name, x = kind, base_series(base.gen, base.seed, ns=f"ref{kind[1:]}")
    elif kind in BENIGN:
        name, x = kind, benign_series(base, kind)
        meta["p_ben"] = base.p_ben
    else:
        name = kind
        if weak:
            sw = parse(weak)
            x = inject(x, sw, base.c_w, base.sign_w, rb, base.seed, "w")
            events.append(("weak", *span_of(sw, base.c_w), "w0"))
            name += f"|{weak}"
        if strong:
            ss = parse(strong)
            cs = strong_centre(base, ss, pos)
            x = inject(x, ss, cs, base.sign_s, rb, base.seed, "s")
            events.append(("strong", *span_of(ss, cs), "s0"))
            name += f"|{strong}|{pos}"
    lab = make_labels(T, events, kind=("benign" if kind in BENIGN else None))
    meta["kappa"] = range_b(x) / rb
    sp_w = [(e["start"], e["end"]) for e in lab["events"] if e["cls"] == "weak"]
    sp_s = [(e["start"], e["end"]) for e in lab["events"] if e["cls"] == "strong"]
    if sp_w and sp_s:
        meta.update(exposure(sp_w[0], sp_s[0]))
    elif sp_w:
        meta.update({"n_views_weak_any": len(views_any(sp_w[0])), "n_views_weak_full": len(views_full(sp_w[0]))})
    elif sp_s:
        meta.update({"n_views_strong_any": len(views_any(sp_s[0])), "n_views_strong_full": len(views_full(sp_s[0]))})
    return {"name": name, "x": x, "labels": lab, "meta": meta}


def conditions(base: Base, weak=WEAK_CORE, strong=STRONG_CORE, pos=POS_CORE, n_normals: int = 2) -> dict:
    """All conditions of one base (core tier).  Returns {cond_name: build(...)}.  The oracle reference of 'WS|w|s|p' is
    'W|w' (strong removed): see `oracle_ref`."""
    C = {}
    for k in tuple(f"N{i}" for i in range(n_normals)) + BENIGN:
        C[k] = build(base, k)
    for w in weak:
        C[f"W|{w}"] = build(base, "W", weak=w)
    for s in strong:
        for p in pos:
            C[f"S|{s}|{p}"] = build(base, "S", strong=s, pos=p)
    for w in weak:
        for s in strong:
            for p in pos:
                C[f"WS|{w}|{s}|{p}"] = build(base, "WS", weak=w, strong=s, pos=p)
    return C


def oracle_ref(cond_name: str) -> str | None:
    """Name of the oracle (FULLFIX) reference series of a condition: WS|w|s|p -> W|w; others -> None."""
    parts = cond_name.split("|")
    return f"W|{parts[1]}" if parts[0] == "WS" else None
