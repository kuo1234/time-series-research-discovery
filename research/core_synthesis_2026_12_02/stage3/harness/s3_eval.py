#!/usr/bin/env python3
"""Stage 3 common evaluation harness (CPU, no torch).

* Datasets are dicts  items[(base, cond)] = item, labels[(base, cond)] = labels
  item keys (all label-free):  raw (T,), lmp_views (21,240), p_views (21,240), lmp (T,), basep (T,), num (T,),
                               optional grid_P/grid_L/grid_M (21,15,15), tile_views, tile.
* A Method has  fit(normal_items) -> state   (normal-only, other bases)   and   score(item, state) -> (T,).
* outer_lobo(): for every held base, fit on the other bases' N0/N1, calibrate tau on the other bases' N0/N1 scored by the
  full pipeline (1% point FAR), then evaluate every condition of the held base with the frozen Stage 2 metric code
  (H3 analyze_headroom.metric_values; i94_eval local AP / VUS-PR / episodes).
* Matched-FP diagnostics (label-aware) are computed separately by matched_fp().
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

ROOT = Path("/Users/kuo/Desktop/code/tsrd-core")
CS = ROOT / "research/core_synthesis_2026_12_02"
H3 = CS / "agents/H3_headroom"
S2B = CS / "stage2/agents/S2B_routing"
I96 = ROOT / "research/i96_r1_temporal_refinement_2026_11_27/code"
I102 = Path("/Users/kuo/Desktop/code/tsrd-i102/research/i102_temporal_evidence_attribution_2026_12_01")
CACHE = CS / "stage3/cache"
for p in (H3, S2B, S2B / "followup1", S2B / "followup2", S2B / "pilot_d", I96 / "vendor_i94", I96):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import analyze_headroom as h  # noqa: E402
import p2x_numeric as pn  # noqa: E402

T, WIN = 1440, 240
STARTS = np.arange(0, 1201, 60)
EVAL_FAR = 0.01
DET_FAR = 0.001
BOOT_N = 10_000
BOOT_SEED = 202712050000
SCOPE = ("BUMP16_a0.5", "VAR64_a0.06", "FREQ96_a0.1", "CTXPHASE96", "CTXFLAT64")
ANY_EVENT_METRICS = False   # set True to add class-agnostic metrics (vus_pr_any, event_recall_any, local_ap_any)
NORMAL_CONDS = ("N0", "N1")


# ----------------------------------------------------------------------------------------------- basics
def stitch(v):
    v = np.asarray(v, float)
    out, n = np.zeros(T), np.zeros(T)
    for i, s in enumerate(STARTS):
        out[s:s + WIN] += v[i]
        n[s:s + WIN] += 1
    return out / n


def view_matrix(v):
    """(21,240) -> (21,T) with NaN outside each view."""
    M = np.full((len(STARTS), T), np.nan)
    for i, s in enumerate(STARTS):
        M[i, s:s + WIN] = v[i]
    return M


robust_z = h.robust_z


def num_knn1_m4(raw):
    return np.asarray(pn.knn_profile(pn.prep(raw), 4, 1), dtype=np.float64)


def sha_array(x) -> str:
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def group_for(cond: str) -> str:
    if cond.startswith("WS|"):
        return "WS"
    if cond.startswith("S|"):
        return "S"
    if cond.startswith("W|"):
        return "SCOPE|" + cond.split("|")[1] if cond.split("|")[1] in SCOPE else "W"
    return cond


def position_for(cond: str) -> str:
    return cond.rsplit("|", 1)[-1] if cond.startswith(("S|", "WS|")) else ""


# ----------------------------------------------------------------------------------------------- datasets
def load_dev6():
    import analyze_local_boundary as local
    meta = {p.stem: json.loads(p.read_text()) for p in sorted((H3 / "input_meta").glob("*.json"))}
    items, labels = {}, {}
    for base in sorted(meta):
        arch = np.load(I102 / "results/factorial" / f"{base}.npz", allow_pickle=False)
        for cond in meta[base]:
            if not (cond in ("N0", "N1", "BEN_LVL", "BEN_AMP") or cond.startswith(("W|", "S|", "WS|"))):
                continue
            lv = arch[f"self|OEWK|LMP_OEWK|{cond}"].astype(float)
            pv = arch[f"self|OEWK|BASE_P|{cond}"].astype(float)
            tv = arch[f"self|OEWK|TILE_P|{cond}"].astype(float)
            raw = np.asarray(local.raw_series(base, cond, meta), float)
            items[(base, cond)] = finalize_item({"raw": raw, "lmp_views": lv, "p_views": pv, "tile_views": tv})
            labels[(base, cond)] = meta[base][cond]["labels"]
    return items, labels


def finalize_item(it: dict) -> dict:
    it["lmp"] = stitch(it["lmp_views"])
    it["basep"] = stitch(it["p_views"])
    if "tile_views" in it:
        it["tile"] = stitch(it["tile_views"])
    it.setdefault("num", num_knn1_m4(it["raw"]))
    return it


def load_cache(name: str):
    """Local light cache produced by pack_cache.py on the remote (one npz per dataset)."""
    z = np.load(CACHE / f"{name}.npz", allow_pickle=False)
    keys = json.loads(str(z["keys_json"]))
    items, labels = {}, {}
    for i, (base, cond) in enumerate(keys):
        it = {"raw": z["x"][i], "lmp_views": z["lmp_views"][i], "p_views": z["p_views"][i]}
        for g in ("grid_P", "grid_L", "grid_M"):
            if g in z:
                it[g] = z[g][i]
        if "num" in z:
            it["num"] = z["num"][i]
        items[(base, cond)] = finalize_item(it)
        labels[(base, cond)] = json.loads(str(z["labels_json"][i]))
    return items, labels


def bases_of(items):
    return sorted({b for b, _ in items})


# ----------------------------------------------------------------------------------------------- methods
class Method:
    name = "?"

    def fit(self, normal_items: list[dict]) -> dict:
        return {}

    def score(self, item: dict, state: dict) -> np.ndarray:
        raise NotImplementedError


class Fn(Method):
    def __init__(self, name: str, fn: Callable[[dict], np.ndarray]):
        self.name, self.fn = name, fn

    def score(self, item, state):
        return self.fn(item)


def stage2_gate(normal_items):
    """Identical to S2H run_confirm._fold_gate (BASE_P stands in for tile, as in CONF2)."""
    thr = h.threshold_from
    return {
        "lmp_hi": thr([x["lmp"] for x in normal_items], DET_FAR),
        "num_hi": thr([x["num"] for x in normal_items], DET_FAR),
        "tile_hi": thr([x["basep"] for x in normal_items], DET_FAR),
        "cp_hi": thr([np.abs(np.diff(x["raw"], prepend=x["raw"][0])) for x in normal_items], DET_FAR),
        "tile_low": float(np.quantile(np.concatenate([x["basep"] for x in normal_items]), 0.975)),
        "num_low": float(np.quantile(np.concatenate([x["num"] for x in normal_items]), 0.975)),
    }


class Stage2Candidate(Method):
    """STITCHED_PRESERVE_DET_TRIM_NUM / PRESERVE_VIEWEX_DET_TRIM_NUM exactly as in the CONF2 runner."""

    def __init__(self, which: str):
        self.name = which
        import s2_harness
        import run_part_a
        import score_block_d
        self.harness, self.part_a, self.d = s2_harness, run_part_a, score_block_d

    def fit(self, normal_items):
        return {"gate": stage2_gate(normal_items)}

    def _item(self, item):
        # CONF2 contract: 'tile' placeholder = BASE_P
        return {**item, "tile": item["basep"]}

    def score(self, item, state):
        it = self._item(item)
        gate = state["gate"]
        if self.name == "STITCHED_PRESERVE_DET_TRIM_NUM":
            s, _ = self.part_a.factor_score(it, gate, viewex=False, scale_safe=False, preserve=True)
            return s
        ci = self.harness.make_cond_inputs(it, gate)
        mask, _ = self.harness.make_mask("DET_TRIM", ci, "num")
        if self.name == "PRESERVE_VIEWEX_DET_TRIM_NUM":
            return self.d.candidate_score(it, mask, "D_VIEWEX")
        raise ValueError(self.name)

    def mask(self, item, state):
        ci = self.harness.make_cond_inputs(self._item(item), state["gate"])
        return self.harness.make_mask("DET_TRIM", ci, "num")[0]


def zfuse(a, b):
    return 0.5 * (robust_z(a) + robust_z(b))


BASELINES = {
    "BASE_LMP": Fn("BASE_LMP", lambda it: it["lmp"]),
    "BASE_P": Fn("BASE_P", lambda it: it["basep"]),
    "NUM_knn1_m4": Fn("NUM_knn1_m4", lambda it: it["num"]),
    "ZFUSE_NUM": Fn("ZFUSE_NUM", lambda it: zfuse(it["lmp"], it["num"])),
}


def stage2_methods():
    return {n: Stage2Candidate(n) for n in ("STITCHED_PRESERVE_DET_TRIM_NUM", "PRESERVE_VIEWEX_DET_TRIM_NUM")}


# ----------------------------------------------------------------------------------------------- evaluation
def any_event_metrics(scores, labels, tau):
    """Class-agnostic metrics for any condition with >=1 labelled event (added in Stage 3; does not alter the
    frozen Stage 2 metrics).  vus_pr_any: VUS-PR (window 16) over all labelled event points; event_recall_any:
    fraction of events with an alarm within +-8; local_ap_any: AP of event points vs points within 240 of an
    event but outside +-16 of every event; coverage_any: fraction of event points above tau."""
    import i94_eval as ev
    events = labels.get("events", [])
    if not events:
        return {}
    y = np.zeros(T, int)
    for e in events:
        y[int(e["start"]):int(e["end"])] = 1
    pos = y.astype(bool)
    near = np.zeros(T, bool)
    buf = np.zeros(T, bool)
    rec = []
    for e in events:
        a, b = int(e["start"]), int(e["end"])
        near[max(0, a - 240):min(T, b + 240)] = True
        buf[max(0, a - 16):min(T, b + 16)] = True
        rec.append(float(scores[max(0, a - 8):min(T, b + 8)].max() > tau))
    neg = near & ~buf
    sel = pos | neg
    return {"vus_pr_any": float(ev.vus_pr(y, scores, window=16)),
            "event_recall_any": float(np.mean(rec)),
            "local_ap_any": float(ev.ap_tieaware(pos[sel].astype(int), scores[sel])) if neg.any() else float("nan"),
            "coverage_any": float((scores[pos] > tau).mean())}


def outer_lobo(items, labels, methods: dict, keep_scores=False, far=EVAL_FAR):
    bases = bases_of(items)
    rows, taus, kept = [], [], {}
    for held in bases:
        normal = [items[(b, c)] for b in bases if b != held for c in NORMAL_CONDS if (b, c) in items]
        for name, m in methods.items():
            state = m.fit(normal)
            ns = [m.score(x, state) for x in normal]
            tau = h.threshold_from(ns, far)
            taus.append({"held": held, "method": name, "tau": tau})
            for (b, cond), it in items.items():
                if b != held:
                    continue
                s = np.asarray(m.score(it, state), float)
                assert s.shape == (T,) and np.isfinite(s).all(), (name, b, cond)
                met = h.metric_values(s, labels[(b, cond)], tau, 1.0)
                if ANY_EVENT_METRICS:
                    met.update(any_event_metrics(s, labels[(b, cond)], tau))
                rows.append({"base": b, "condition": cond, "group": group_for(cond), "position": position_for(cond),
                             "method": name, "tau": tau, **met})
                if keep_scores:
                    kept[(b, cond, name)] = s
    df = pd.DataFrame(rows)
    return (df, pd.DataFrame(taus), kept) if keep_scores else (df, pd.DataFrame(taus))


METRICS = ("weak_local_ap", "weak_recall_1pct", "weak_coverage_1pct", "strong_local_ap", "strong_coverage_1pct",
           "shift128_inner64_coverage_1pct", "far_point_1pct", "fa_ep_per_1k_1pct", "vus_pr", "joint_recall_1pct")


def per_base(df, groups=("WS", "S", "W", "N0", "N1", "BEN_LVL", "BEN_AMP") + tuple(f"SCOPE|{s}" for s in SCOPE)):
    out = []
    for g in groups:
        sub = df[df.group == g]
        if sub.empty:
            continue
        agg = sub.groupby(["base", "method"])[[m for m in METRICS if m in sub]].mean().reset_index()
        agg["group"] = g
        out.append(agg)
    return pd.concat(out, ignore_index=True)


def summary(df, groups=None, methods=None):
    pb = per_base(df) if groups is None else per_base(df, groups)
    s = pb.groupby(["group", "method"]).mean(numeric_only=True).reset_index()
    if methods:
        s["_o"] = s.method.map({m: i for i, m in enumerate(methods)})
        s = s.sort_values(["group", "_o"]).drop(columns="_o")
    return s


def boot_ci(v, seed=BOOT_SEED, n=BOOT_N):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return (np.nan, np.nan)
    g = np.random.default_rng(seed)
    idx = g.integers(0, len(v), size=(n, len(v)))
    m = v[idx].mean(1)
    return float(np.quantile(m, .025)), float(np.quantile(m, .975))


def paired(df, a, b, group="WS", metrics=METRICS):
    pb = per_base(df, (group,))
    A = pb[pb.method == a].set_index("base")
    B = pb[pb.method == b].set_index("base")
    rows = []
    for m in metrics:
        if m not in A or m not in B:
            continue
        d = (A[m] - B[m]).dropna()
        if d.empty:
            continue
        lo, hi = boot_ci(d.values)
        rows.append({"group": group, "a": a, "b": b, "metric": m, "delta": d.mean(), "lo": lo, "hi": hi,
                     "pos": int((d > 1e-12).sum()), "neg": int((d < -1e-12).sum()), "n": len(d)})
    return pd.DataFrame(rows)


def fmt(s: pd.DataFrame, group="WS", cols=("weak_local_ap", "weak_recall_1pct", "strong_coverage_1pct",
                                          "shift128_inner64_coverage_1pct", "far_point_1pct", "fa_ep_per_1k_1pct",
                                          "vus_pr")):
    t = s[s.group == group][["method", *[c for c in cols if c in s]]]
    return t.to_string(index=False, float_format=lambda v: f"{v:.3f}")


# ----------------------------------------------------------------------------------------------- matched-FP diagnostics
def far_curve(scores, labels, taus):
    """point FAR outside +-8 of events and episode count, for a vector of thresholds."""
    tol = np.zeros(T, bool)
    for e in labels.get("events", []):
        tol[max(0, int(e["start"]) - 8):min(T, int(e["end"]) + 8)] = True
    out = []
    import i94_eval as ev
    for tau in taus:
        alarm = scores > tau
        eps = ev.alarm_episodes(alarm, merge_gap=8)
        fe = [(a, b) for a, b in eps if not tol[a:b].any()]
        out.append((float(alarm[~tol].mean()), 1000 * len(fe) / T))
    return np.array(out)


def matched_fp(kept: dict, labels: dict, methods, group_conds: Callable[[str], bool], target_far: float,
               match="point"):
    """Label-aware diagnostic: per (method, base) choose the threshold so that the pooled point FAR (or episodes/1k)
    over the selected conditions equals target, then report coverage/recall metrics at that threshold."""
    rows = []
    bases = sorted({b for b, _, _ in kept})
    for m in methods:
        for b in bases:
            keys = [(bb, c) for (bb, c, mm) in kept if bb == b and mm == m and group_conds(c)]
            if not keys:
                continue
            S = [kept[(bb, c, m)] for bb, c in keys]
            # candidate thresholds: quantiles of pooled non-event scores
            neg = []
            for (bb, c), s in zip(keys, S):
                tol = np.zeros(T, bool)
                for e in labels[(bb, c)].get("events", []):
                    tol[max(0, int(e["start"]) - 8):min(T, int(e["end"]) + 8)] = True
                neg.append(s[~tol])
            neg = np.concatenate(neg)
            if match == "point":
                tau = float(np.quantile(neg, 1 - target_far))
            else:  # episodes: bisection on tau over pooled episode rate
                lo, hi = float(np.min(neg)), float(np.max(np.concatenate(S)))
                for _ in range(40):
                    mid = 0.5 * (lo + hi)
                    ep = np.mean([far_curve(s, labels[k], [mid])[0, 1] for k, s in zip(keys, S)])
                    lo, hi = (mid, hi) if ep > target_far else (lo, mid)
                tau = hi
            for (bb, c), s in zip(keys, S):
                met = h.metric_values(s, labels[(bb, c)], tau, 1.0)
                rows.append({"base": b, "condition": c, "group": group_for(c), "method": m, "tau": tau, **met})
    return pd.DataFrame(rows)
