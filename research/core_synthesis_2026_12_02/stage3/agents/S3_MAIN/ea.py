"""S3_MAIN: explaining-away evidence attribution (post-hoc exploration on exposed DEV6/CONF2).

Channels (all label-free):
  ctx   : ViT4TS window-context evidence from per-view LMP vectors, attributed by minimum cover (GT) or plain stitch
  num   : local shape evidence  NUM_knn1_m4, per-series robust-z (narrow support -> no halo-inflated MAD)
  lvl   : sustained-level evidence |rolling-median(prep(x)) - median|, raw prep scale (already per-series MAD-scaled)
Sharp evidence = calibrated max(num, lvl).  Explaining events E = runs of sharp surprise above the normal 0.1% level.
Context outside E is re-attributed using only views that do not intersect E (+-pad); points whose every covering view
intersects E get the normal-median context (their context is explained by E).  Inside E context is kept.
Fusion: null-calibrated omnibus of dense (Stouffer) and sparse (max) combinations of calibrated ctx and sharp."""
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import median_filter
from scipy.stats import norm
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "harness"))
import s3_eval as E
import p2x_numeric as pn
from explore1 import TailCal

STARTS, T, WIN = E.STARTS, E.T, E.WIN
rz = E.robust_z


def u2z(u):
    return norm.isf(np.clip(10.0 ** (-np.asarray(u, float)), 1e-300, 1.0))


def lvl_channel(it, w=17):
    if "_lvl" not in it:
        y = pn.prep(it["raw"])
        it["_lvl"] = np.abs(median_filter(y, size=w, mode="nearest") - np.median(y))
    return it["_lvl"]


def numz(it):
    if "_numz" not in it:
        it["_numz"] = rz(it["num"])
    return it["_numz"]


def view_parts(V, q=0.25):
    b = np.quantile(V, q, axis=1)
    return b, V - b[:, None]


def runs(mask):
    idx = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    return list(zip(idx[::2], idx[1::2]))


def dilate(mask, pad):
    out = mask.copy()
    for a, b in runs(mask):
        out[max(0, a - pad):min(T, b + pad)] = True
    return out


class EA(E.Method):
    def __init__(self, name, ctx="gt", sharp=("num", "lvl"), explain=True, fusion="omni", q=0.25, pad=8,
                 gate_q=0.999, keep_inside=True):
        self.name, self.ctx, self.sharp, self.explain, self.fusion = name, ctx, sharp, explain, fusion
        self.q, self.pad, self.gate_q, self.keep_inside = q, pad, gate_q, keep_inside

    # ---- raw channels
    def _sharp_raw(self, it):
        out = {}
        if "num" in self.sharp:
            out["num"] = numz(it)
        if "lvl" in self.sharp:
            out["lvl"] = lvl_channel(it)
        return out

    def _ctx(self, it, E_mask, b_norm_med):
        V = it["lmp_views"]
        if self.ctx == "stitch":
            base = it["lmp"].copy()
            if E_mask is None or not E_mask.any():
                return base
            # plain view exclusion on the stitched LMP (Stage-2-like, but no robust-z)
            blocked = [i for i, s in enumerate(STARTS) if E_mask[s:s + WIN].any()]
            sums, cnt = np.zeros(T), np.zeros(T)
            for i, s in enumerate(STARTS):
                if i not in blocked:
                    sums[s:s + WIN] += V[i]
                    cnt[s:s + WIN] += 1
            out = base.copy()
            outside = ~E_mask
            ok = outside & (cnt > 0)
            out[ok] = sums[ok] / cnt[ok]
            out[outside & (cnt == 0)] = b_norm_med["stitch"]
            return out
        b, e = view_parts(V, self.q)
        loc = E.stitch(e)
        Bm = E.view_matrix(np.repeat(b[:, None], WIN, 1))
        if E_mask is None or not E_mask.any():
            return np.nanmin(Bm, 0) + loc
        hit = np.array([E_mask[s:s + WIN].any() for s in STARTS])
        Bc = Bm.copy()
        Bc[hit] = np.nan
        with np.errstate(all="ignore"):
            cmin_clean = np.nanmin(Bc, 0)
        cmin_all = np.nanmin(Bm, 0)
        ctx = np.where(np.isfinite(cmin_clean), cmin_clean, b_norm_med["gt"])
        if self.keep_inside:
            ctx = np.where(E_mask, cmin_all, ctx)
        return ctx + loc

    # ---- fit / score
    def fit(self, normal):
        st = {}
        sh = [self._sharp_raw(x) for x in normal]
        st["sharp_cal"] = {k: TailCal([d[k] for d in sh]) for k in sh[0]}
        S = [np.max([st["sharp_cal"][k](d[k]) for k in d], 0) for d in sh]
        st["gate"] = float(np.quantile(np.concatenate(S), self.gate_q))
        st["b_med"] = {"gt": float(np.median([np.quantile(x["lmp_views"], self.q, axis=1) for x in normal])),
                       "stitch": float(np.median([x["lmp"] for x in normal]))}
        C = [self._ctx(x, self._mask(s, st) if self.explain else None, st["b_med"]) for x, s in zip(normal, S)]
        st["ctx_cal"] = TailCal(C)
        U = [(st["ctx_cal"](c), s) for c, s in zip(C, S)]
        st["dense"] = TailCal([(u2z(a) + u2z(b)) / np.sqrt(2) for a, b in U])
        st["sparse"] = TailCal([np.maximum(a, b) for a, b in U])
        return st

    def _mask(self, s, st):
        return dilate(s > st["gate"], self.pad)

    def score(self, it, st):
        sh = self._sharp_raw(it)
        s = np.max([st["sharp_cal"][k](sh[k]) for k in sh], 0)
        m = self._mask(s, st) if self.explain else None
        c = st["ctx_cal"](self._ctx(it, m, st["b_med"]))
        if self.fusion == "ctx":
            return c
        d = st["dense"]((u2z(c) + u2z(s)) / np.sqrt(2))
        sp = st["sparse"](np.maximum(c, s))
        return {"omni": np.maximum(d, sp), "dense": d, "max": sp}[self.fusion]


def grid():
    M = {k: E.BASELINES[k] for k in ("BASE_LMP", "ZFUSE_NUM")}
    M.update(E.stage2_methods())
    cfg = {
        "EA_GT_NL_omni": dict(ctx="gt", sharp=("num", "lvl")),
        "EA_GT_N_omni": dict(ctx="gt", sharp=("num",)),
        "EA_ST_NL_omni": dict(ctx="stitch", sharp=("num", "lvl")),
        "NOEA_GT_NL_omni": dict(ctx="gt", sharp=("num", "lvl"), explain=False),
        "NOEA_ST_NL_omni": dict(ctx="stitch", sharp=("num", "lvl"), explain=False),
        "EA_GT_NL_dense": dict(ctx="gt", sharp=("num", "lvl"), fusion="dense"),
        "EA_GT_NL_max": dict(ctx="gt", sharp=("num", "lvl"), fusion="max"),
        "EA_GT_NL_ctxonly": dict(ctx="gt", sharp=("num", "lvl"), fusion="ctx"),
    }
    for n, c in cfg.items():
        M[n] = EA(n, **c)
    return M


if __name__ == "__main__":
    ds = sys.argv[1]
    items, labels = E.load_dev6() if ds == "dev6" else E.load_cache(ds)
    M = grid()
    df, _ = E.outer_lobo(items, labels, M)
    df.to_csv(Path(__file__).resolve().parent / f"ea_{ds}.csv.gz", index=False)
    s = E.summary(df, methods=list(M))
    for g in ("WS", "S", "W", "BEN_LVL", "BEN_AMP", "N0", "N1"):
        print("==", g)
        print(E.fmt(s, g))
    for g in ("SCOPE|BUMP16_a0.5", "SCOPE|VAR64_a0.06", "SCOPE|FREQ96_a0.1"):
        if (s.group == g).any():
            print("==", g)
            print(E.fmt(s, g, cols=("weak_local_ap", "weak_recall_1pct", "far_point_1pct", "fa_ep_per_1k_1pct")))
    sub = df[(df.group == "WS")]
    print(sub.groupby(["method", "position"])[["weak_local_ap", "weak_recall_1pct"]].mean().unstack(1).round(3).to_string())
