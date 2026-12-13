"""E2 宿主綁定（第四類）可行性模擬：生成器 + 像素層級代理 token + 捷徑特徵。只用 CPU、只用 numpy/scipy/sklearn。

不訓練學習臂，不讀任何學習臂輸出。渲染用 stage4/agents/S4_MAIN/lab.py 的 `lab.render`（= vendored i94 `draw`，240x240 px）。
代理 token = 模糊後的墨跡 16x16 patch（15x15 格，256 維），不是 CLIP；差異見 E2_HOST_BINDING_FEASIBILITY.md §3。

設計（HB-1，「複合事件綁定 + 成對反事實 + 匹配副本」）
  - 每個樣本 = 22 個參考槽（起點 0,60,...,1260；每個槽是獨立渲染的 240 點視窗，同 P-REF 是 token 空間的介入）+ 1 個 query（起點 1500）。
  - 視窗 = 平坦基線 + 一個「複合事件」(u, h)：u = 高斯鼓包（寬度 w），h = 同位置的漣波「宿主紋理」（週期 p）。型態 A/B 只差 (w, p)。
  - query 型態 X。參考池的「證據視窗」全是同一型態；正常 = 證據型態 = X；異常 = 證據型態與 X 在 u 或 h 其中一個特徵上不同（隨機）。
  - m_c 個槽是 query 的精確副本（兩種標籤都有、數量分布相同）：正常重複 (P2) 與異常副本 (P1) 都用同一種幾何。
  - 同一個 query 在成對的兩個池（N 與 A）出現，證據視窗用相同的隨機抽樣（common random numbers），只差型態成分。
"""
from __future__ import annotations

import hashlib
import zlib
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CORE = HERE.parents[2]          # .../core_synthesis_2026_12_02
_SP = os.environ.get("E2_SCRATCH", "/tmp/e2_scratch")
os.environ.setdefault("S4LAB_SP", _SP)
os.environ.setdefault("S4LAB_CACHE", str(Path(_SP) / "labcache"))
os.environ.setdefault("S4LAB_LEDGER", str(Path(_SP) / "ledger.jsonl"))
for p in [CORE / "stage4/agents/S4_MAIN",
          CORE.parent / "i96_r1_temporal_refinement_2026_11_27/code/vendor_i94"]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import lab  # noqa: E402  (render / draw / starts_of / resample)

W = 240
STARTS = np.arange(0, 1260 + 1, 60)          # 22 reference slots (P-REF)
QSTART = 1500
GRID = 15
D = 256
EPS_COPY = 1e-5
TRIES_MAX = 10
K_SEL = 8
DEDUP = 240
BLUR = 2.0
RIPPLE_AMP = 0.20
BUMP_AMP = 1.0
ZSCALE = 0.22                # z = 0.5 + ZSCALE * x   (fixed normalisation)

# --------------------------------------------------------------------------------------------- families
FAMILIES = {
    # train-parameter family
    "train": dict(widths=[(6, 9), (7, 10)], periods=[(8, 11), (9, 12)], a0=(0.9, 1.1), mc=[0, 1, 2, 3],
                  cols=list(range(3, 9)), noise=0.02),
    # held-out parameters: new width pair, new period pair, amplitude x1.3, new copy counts, new event columns, more noise,
    # and (template generator) NEW random template axes for type and nuisance
    "heldout": dict(widths=[(8, 12)], periods=[(10, 14)], a0=(1.2, 1.4), mc=[4, 5],
                    cols=list(range(9, 12)), noise=0.025),
}
# two generators of the perturbation axes:
#  structured: nuisance = (amplitude, position, ripple phase), type = (bump width u, ripple period h)  -- low-dimensional, scalar-readable
#  template  : nuisance = 3 random smooth waveforms, type = 2 random smooth waveforms (same recipe, same L2 norm) -- scalar-opaque
GEN = {"structured": (("amp", "tau", "phase"), ("w", "p")), "template": (("g0", "g1", "g2"), ("g3", "g4")),
       "template10": (tuple(f"h{i}" for i in range(10)), ("h10", "h11"))}
ALL_VARS = ("amp", "tau", "phase", "w", "p", "g0", "g1", "g2", "g3", "g4") + tuple(f"h{i}" for i in range(12))
MU_GRID = {"amp": np.linspace(0, 0.9, 10), "tau": np.linspace(0, 10, 11), "phase": np.linspace(0, 3.2, 11),
           "w": np.linspace(0, 0.9, 10), "p": np.linspace(0, 0.6, 10)}
for _g in ("g0", "g1", "g2", "g3", "g4") + tuple(f"h{i}" for i in range(12)):
    MU_GRID[_g] = np.linspace(0, 1.2, 13)
CAL = {}                                 # CAL[fam][(var, sign)] = (mu_grid, mean_distance)  (label-free geometry)
_TPLS = {}


def template(fam, var):
    """random smooth waveform on offsets -60..60 (max |.| = 1); seeded by (family, axis) so held-out axes are new."""
    key = (fam, var)
    if key not in _TPLS:
        from scipy.ndimage import gaussian_filter1d
        o = np.arange(-60, 61, dtype=float)
        g = np.random.default_rng([zlib.crc32((fam + var).encode()), 31337]).normal(size=len(o))
        g = gaussian_filter1d(g, 2.5) * np.exp(-0.5 * (o / 16.0) ** 2)
        g = g - g.mean()
        _TPLS[key] = (o, g / np.abs(g).max())
    return _TPLS[key]


def apply_variant(spec, var, sign, mu):
    s = dict(spec)
    if var == "amp":
        s["scale"] = s["scale"] * (1 + sign * mu)
    elif var == "tau":
        s["tau"] = s["tau"] + sign * mu
    elif var == "phase":
        s["phase"] = s["phase"] + sign * mu
    elif var == "w":
        s["w"] = s["w"] * (1 + sign * mu)
    elif var == "p":
        s["p"] = s["p"] * (1 + sign * mu)
    else:                                  # template axes
        g = dict(s.get("g", {}))
        g[var] = g.get(var, 0.0) + sign * mu
        s["g"] = g
    return s


def inv_cal(fam, var, sign, dtarget):
    mu, d = CAL[fam][(var, sign)]
    d = np.maximum.accumulate(d)
    return float(np.interp(dtarget, d, mu))


def proto_spec(fam, rng):
    f = FAMILIES[fam]
    w = f["widths"][rng.integers(len(f["widths"]))][int(rng.integers(2))]
    p = f["periods"][rng.integers(len(f["periods"]))][int(rng.integers(2))]
    return dict(fam=fam, col=int(rng.choice(f["cols"])), tau=0.0, scale=1.0, phase=0.0, a0=float(rng.uniform(*f["a0"])),
                noise=f["noise"], w=float(w), p=float(p))


def make_x(spec, noise_seed):
    """raw window values x (pre-normalisation). spec: col,tau,scale,w,p,phase,a0,noise,(g)."""
    t = np.arange(W, dtype=float)
    c = 16 * spec["col"] + 8 + spec["tau"]
    rng = np.random.default_rng(noise_seed)
    x = rng.normal(0, spec["noise"], W)
    x += spec["a0"] * spec["scale"] * BUMP_AMP * np.exp(-0.5 * ((t - c) / spec["w"]) ** 2)
    env = np.exp(-0.5 * ((t - c) / 14.0) ** 2)
    x += RIPPLE_AMP * spec["a0"] * spec["scale"] * np.sin(2 * np.pi * (t - c) / spec["p"] + spec["phase"]) * env
    for var, coef in spec.get("g", {}).items():
        o, g = template(spec["fam"], var)
        x += coef * spec["a0"] * BUMP_AMP * np.interp(t - c, o, g, left=0.0, right=0.0)
    return x


def render_x(x, lo=None, hi=None):
    """fixed normalisation by default; (lo,hi) -> min-max variant as in lab.own()."""
    if lo is None:
        z = 0.5 + ZSCALE * x
    else:
        z = (x - lo) / (hi - lo + 1e-12)
    z = np.clip(z, 0.0, 1.0)
    im, _ = lab.render(z, W=W, S=60, px=W)
    return im[0], z


# --------------------------------------------------------------------------------------------- sample draw
def nuis_theta(signs, jit, nu, fam, gen):
    """signed nuisance parameters whose individual patch-distance is nu/sqrt(3) each (calibrated)."""
    axes = GEN[gen][0]
    e = nu / np.sqrt(len(axes))
    return {v: int(signs[k]) * inv_cal(fam, v, int(signs[k]), e * jit[k]) for k, v in enumerate(axes)}


def apply_theta(spec, theta):
    s = dict(spec)
    for v, mu in theta.items():
        s = apply_variant(s, v, 1 if mu >= 0 else -1, abs(mu))
    return s


def draw_pair(idx, fam, f_type, base_seed, mc_shift_anom=0, d0=0.04, alpha_adj=1.0, gen="structured"):
    """One matched pair of pools sharing the query, copies, slot assignment and all random draws (common random numbers).
    Isometry contract (patch-distance units, all pairwise distances matched between labels):
      N pool: references = P + eps_j                                (eps_j: random nuisance, energy nu^2)
      A pool: references = P + alpha*theta_q + type shift + eps_j   (centre moved toward the query along NUISANCE axes)
    so |q-r_j|^2 = (1-alpha)^2 |theta_q|^2 + nu^2 + tau^2 = |theta_q|^2 + nu^2 when alpha = 1 - sqrt(1 - tau^2/|theta_q|^2);
    r_j - r_k distances are identical.  Only the orientation of q - centre differs (type axis vs nuisance axes).
    alpha_adj = 0 gives the NAIVE design (type difference simply adds distance)."""
    f = FAMILIES[fam]
    align = gen.endswith("_al")                       # evidence events sit in the SAME column as the query (aligned memory)
    gen = gen[:-3] if align else gen
    NA = len(GEN[gen][0])
    rng = np.random.default_rng([base_seed, idx])
    P = proto_spec(fam, rng)
    mc = int(rng.choice(f["mc"]))
    swap = int(rng.integers(2))                       # which type axis carries the difference
    tsign = int(rng.choice([-1, 1]))
    nq = d0 / np.sqrt(2)
    theta_q = nuis_theta(rng.choice([-1, 1], NA), np.exp(rng.normal(0, 0.15, NA)), nq, fam, gen)
    q = apply_theta(P, theta_q)
    ev = []
    for _ in range(len(STARTS)):
        ev.append(dict(col=int(rng.integers(3, 12)),
                       theta=nuis_theta(rng.choice([-1, 1], NA), np.exp(rng.normal(0, 0.15, NA)), d0 / np.sqrt(2), fam, gen),
                       tjit=float(np.exp(rng.normal(0, 0.15))), seed=int(rng.integers(1 << 31))))
        if align:
            ev[-1]["col"] = P["col"]
    alpha = alpha_adj * (1.0 - np.sqrt(max(1.0 - f_type, 0.0)))
    ev_alt = []
    for _k in range(TRIES_MAX):                       # alternative nuisance draws for the anomalous pool (profile-matched selection)
        ev_alt.append([dict(col=(P["col"] if align else int(rng.integers(3, 12))),
                            theta=nuis_theta(rng.choice([-1, 1], NA), np.exp(rng.normal(0, 0.15, NA)), d0 / np.sqrt(2), fam, gen),
                            tjit=float(np.exp(rng.normal(0, 0.15))), seed=int(rng.integers(1 << 31)))
                       for _ in range(len(STARTS))])
    return dict(idx=idx, fam=fam, gen=gen, ev_alt=ev_alt, f_type=f_type, d0=d0, alpha=alpha, P=P, q=q, theta_q=theta_q,
                q_seed=int(rng.integers(1 << 31)), mc=mc, swap=swap, tsign=tsign,
                slot_perm=rng.permutation(len(STARTS)), ev=ev, mc_shift_anom=mc_shift_anom, f=f)


def build_pool(pr, label, k=0):
    """-> x_q, list of 22 x windows (slot order), copy flags. label 1 = evidence differs from the query along the type axis."""
    fam, d0, ft = pr["fam"], pr["d0"], pr["f_type"]
    mc = pr["mc"] + (pr["mc_shift_anom"] if label == 1 else 0)
    mc = int(np.clip(mc, 0, len(STARTS) - 1))
    xq = make_x(pr["q"], pr["q_seed"])
    tau_e = d0 * np.sqrt(ft / 2)
    var_t = GEN[pr["gen"]][1][pr["swap"]]
    wins, copy = [], []
    for slot in range(len(STARTS)):
        r = int(np.where(pr["slot_perm"] == slot)[0][0])
        if r < mc:
            wins.append(xq.copy()); copy.append(True)
            continue
        e = pr["ev"][r] if (label == 0 or k == 0) else pr["ev_alt"][k - 1][r]
        s = dict(pr["P"]); s["col"] = e["col"]
        th = dict(e["theta"])
        if label == 1:
            if tau_e > 0:
                s = apply_variant(s, var_t, pr["tsign"], inv_cal(fam, var_t, pr["tsign"], tau_e * e["tjit"]))
            th = {v: th[v] + pr["alpha"] * pr["theta_q"][v] for v in th}
        s = apply_theta(s, th)
        wins.append(make_x(s, e["seed"])); copy.append(False)
    return xq, wins, np.array(copy)


def target_idx(Pq, tpl):
    dev = np.linalg.norm(Pq - tpl, axis=1).reshape(GRID, GRID)
    cq = int(np.argmax(dev.sum(0)))
    cols = [c for c in (cq - 1, cq, cq + 1) if 0 <= c < GRID]
    cand = np.array([r * GRID + c for c in cols for r in range(GRID)])
    return cand[np.argsort(-dev.reshape(-1)[cand])[:8]]


def cal_task(args):
    """label-free geometry: mean best-match distance of the 8 target patches, base vs varied window, over n base draws."""
    fam, var, sign, mu, n = args
    rng = np.random.default_rng([777, zlib.crc32((fam + var).encode()) % 100000, int(sign + 2), int(round(mu * 1000))])
    tpl = template_patches()
    ds = []
    for i in range(n):
        P = proto_spec(fam, np.random.default_rng([4242, i, 1 if fam == "train" else 2]))
        seed = int(rng.integers(1 << 30))
        Pb = ink_patches(render_x(make_x(P, seed))[0])
        Pv = ink_patches(render_x(make_x(apply_variant(P, var, sign, mu), seed))[0])
        E = Embedder("raw")(np.stack([Pb, Pv]))
        tg = target_idx(Pb, tpl)
        ds.append((0.5 * (1 - E[0][tg] @ E[1].T)).min(1).mean())
    return fam, var, sign, mu, float(np.mean(ds))


def build_cal(ex, n=14):
    jobs = [(fam, v, sg, float(mu), n) for fam in FAMILIES for v in ALL_VARS for sg in (-1, 1) for mu in MU_GRID[v]]
    out = list(ex.map(cal_task, jobs, chunksize=4))
    cal = {fam: {} for fam in FAMILIES}
    for fam in FAMILIES:
        for v in ALL_VARS:
            for sg in (-1, 1):
                rows = sorted([(mu, d) for (fa, va, sa, mu, d) in out if fa == fam and va == v and sa == sg])
                cal[fam][(v, sg)] = (np.array([r[0] for r in rows]), np.array([r[1] for r in rows]))
    return cal


# --------------------------------------------------------------------------------------------- tokens (proxy)
from scipy.ndimage import gaussian_filter  # noqa: E402

_TPL = {}


def ink_patches(im):
    """uint8 image -> [225, 256] blurred ink patch vectors, position index = row*15+col."""
    ink = (255.0 - im.astype(np.float32)) / 255.0
    ink = gaussian_filter(ink, BLUR)
    return ink.reshape(GRID, 16, GRID, 16).transpose(0, 2, 1, 3).reshape(GRID * GRID, 256)


def template_patches():
    if "t" not in _TPL:
        im, _ = render_x(np.zeros(W))
        _TPL["t"] = ink_patches(im)
    return _TPL["t"]


class Embedder:
    """mode: raw | frozen (family-level PCW from label-balanced calibration windows) | persample (PCW from the sample's own windows)."""

    def __init__(self, mode, stats=None, k=32, ridge=1e-2):
        self.mode, self.stats, self.k, self.ridge = mode, stats, k, ridge

    @staticmethod
    def fit_stats(P_all, k=32, ridge=1e-2):
        """P_all [n_win, 225, 256] -> per-position mean and whitening matrix (ZCA on top-k PCs, ridge on eigenvalues)."""
        mu = P_all.mean(0)                                   # [225,256]
        Pc = (P_all - mu).reshape(-1, 256)
        C = Pc.T @ Pc / len(Pc)
        ev, V = np.linalg.eigh(C)
        ev, V = ev[::-1][:k], V[:, ::-1][:, :k]
        Wm = V @ np.diag(1.0 / np.sqrt(ev + ridge * ev[0])) @ V.T
        return dict(mu=mu.astype(np.float32), W=Wm.astype(np.float32))

    def __call__(self, P, own=None):
        """P [n,225,256] (n windows) -> unit vectors [n,225,256]."""
        if self.mode == "raw":
            Z = P + 1e-3
        else:
            st = self.stats if self.mode == "frozen" else Embedder.fit_stats(own, self.k, self.ridge)
            Z = (P - st["mu"]) @ st["W"]
        return (Z / (np.linalg.norm(Z, axis=-1, keepdims=True) + 1e-12)).astype(np.float32)


def greedy_select(m_row, starts, k=K_SEL, gap=DEDUP):
    """windows ordered by distance asc (ties: smaller start first), skip any within `gap` of a chosen start."""
    order = np.lexsort((starts, m_row))
    chosen = []
    for j in order:
        if all(abs(starts[j] - starts[c]) >= gap for c in chosen):
            chosen.append(int(j))
            if len(chosen) == k:
                break
    return chosen


def pool_features(Pq, Pp, tpl, Emb, xs, raw_lohi):
    """Pq [225,256] query ink patches, Pp [22,225,256] pool ink patches -> dict of scalar + vector features."""
    own = np.concatenate([Pp, Pq[None]], 0) if Emb.mode == "persample" else None
    E = Emb(np.concatenate([Pq[None], Pp], 0), own=own)
    Eq, Ep = E[0], E[1:]
    n_w = Ep.shape[0]
    sim = Eq @ Ep.reshape(-1, D).T                               # [225, 22*225]
    d = 0.5 * (1.0 - sim.reshape(GRID * GRID, n_w, GRID * GRID))
    m = d.min(2)                                                 # [225,22] window-level best match (OEWK cross mode)
    arg = d.argmin(2)
    # target patches: 8 patches with largest ink deviation from flat baseline within event column +-1
    tgt = target_idx(Pq, tpl)
    feats = {}
    dprof, dt1, mindt, mindt_nc, ncopy, k3, x30, mn = [], [], [], [], [], [], [], []
    res, qv, rv, align, res2 = [], [], [], [], []
    for p in tgt:
        sel = greedy_select(m[p], STARTS)
        dd = [m[p, j] for j in sel]
        dd = dd + [dd[-1]] * (6 - len(dd)) if len(dd) < 6 else dd[:6]
        dprof.append(dd)
        dts = [(STARTS[j] - QSTART) / 240.0 for j in sel]
        dt1.append(dts[0])
        mindt.append(min(abs(x) for x in dts))
        nc = [j for j in sel if m[p, j] > EPS_COPY]
        mindt_nc.append(min([abs((STARTS[j] - QSTART) / 240.0) for j in nc]) if nc else 5.0)
        ms = np.sort(m[p])
        ncopy.append(float((m[p] < EPS_COPY).sum()))
        k3.append(ms[2]); x30.append(ms[:7].mean()); mn.append(ms[0])
        ee = []
        for j in nc:
            r = Ep[j, arg[p, j]]
            res.append(Eq[p] - r)
            ee.append(Eq[p] - r)
            rv.append(r)
        if ee:
            ee = np.stack(ee)
            align.append(np.linalg.norm(ee.mean(0)) / (np.linalg.norm(ee, axis=1).mean() + 1e-12))
        qv.append(Eq[p])
        if ee is not None and len(ee):
            res2.append((ee ** 2).mean(0))
    f = {}
    f["dprof"] = np.mean(dprof, 0)
    f["dt1"] = float(np.mean(dt1)); f["mindt"] = float(np.mean(mindt)); f["mindt_nc"] = float(np.mean(mindt_nc))
    f["ncopy"] = float(np.mean(ncopy)); f["k3"] = float(np.mean(k3)); f["x30"] = float(np.mean(x30)); f["min"] = float(np.mean(mn))
    # per-column RR-like profile over the full grid: k3 and x30 of window-level distances, mean over 15 rows
    ms_all = np.sort(m, axis=1)
    f["colk3"] = ms_all[:, 2].reshape(GRID, GRID).mean(0)
    f["colx30"] = ms_all[:, :7].mean(1).reshape(GRID, GRID).mean(0)
    f["res"] = np.mean(res, 0) if res else np.zeros(D, np.float32)
    f["rmean"] = np.mean(rv, 0) if rv else np.zeros(D, np.float32)
    f["qmean"] = np.mean(qv, 0)
    f["align"] = float(np.mean(align)) if align else 0.0
    f["res2"] = np.mean(res2, 0) if res2 else np.zeros(D, np.float32)
    # Gram-type rule statistic: residual of (q - r_bar) outside the span of the references' own variability (needs ref-ref geometry)
    # sub  : up to 12 nearest NON-copy windows without the 240-dedup (upper bound on what a full-pool reader could use)
    # sub6 : the K=8 / 240-dedup selection actually available to the W2 arm (<= 6 positions, minus copies), needs >= 3 refs
    def _gram(sel, kmax):
        R_ = np.stack([Ep[j, arg[p, j]] for j in sel]); rb = R_.mean(0); Z_ = R_ - rb
        _, S_, Vt_ = np.linalg.svd(Z_, full_matrices=False)
        kk = min(kmax, len(S_) - 1)
        e_ = Eq[p] - rb
        out_ = e_ - Vt_[:kk].T @ (Vt_[:kk] @ e_)
        return [np.sum(out_ ** 2) / (np.sum(e_ ** 2) + 1e-12), np.sum(out_ ** 2), np.sum(e_ ** 2), np.sum(Z_ ** 2) / len(sel)]
    sub, sub6 = [], []
    for p in tgt:
        full = [int(j) for j in np.argsort(m[p]) if m[p, j] > EPS_COPY][:12]
        if len(full) >= 5:
            sub.append(_gram(full, 3))
        d6 = [j for j in greedy_select(m[p], STARTS) if m[p, j] > EPS_COPY]
        if len(d6) >= 3:
            sub6.append(_gram(d6, 2))
    f["sub6"] = np.mean(sub6, 0) if sub6 else np.zeros(4)
    f["sub"] = np.mean(sub, 0) if sub else np.zeros(4)
    f["nres"] = len(res)
    return f


def pool_scalars(xq, xs, imq, ims, Pq, Pp, lohi):
    """q-only and pool-level (reference-only) scalar summaries, not distances."""
    f = {}
    f["q_ink"] = float(Pq.sum()); f["q_tv"] = float(np.abs(np.diff(xq)).sum()); f["q_max"] = float(xq.max())
    f["q_cent"] = float((Pq.reshape(GRID, GRID, 256).sum((1, 2)) * np.arange(GRID)).sum() / (Pq.sum() + 1e-9))
    tv = np.array([np.abs(np.diff(x)).sum() for x in xs])
    ink = Pp.sum((1, 2))
    f["p_tv_mean"] = float(tv.mean()); f["p_tv_std"] = float(tv.std())
    f["p_ink_mean"] = float(ink.mean()); f["p_ink_std"] = float(ink.std())
    g = np.stack([gaussian_filter((255.0 - im.astype(np.float32)) / 255.0, 6)[::12, ::12].ravel() for im in ims])
    g = g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-9)
    s = g @ g.T
    f["p_spread"] = float((1 - s)[np.triu_indices(len(g), 1)].mean())
    f["lo"], f["hi"] = float(lohi[0]), float(lohi[1])
    f["d_ink"] = f["q_ink"] - f["p_ink_mean"]; f["d_tv"] = f["q_tv"] - f["p_tv_mean"]
    return f


def render_pool(pr, label, norm="fixed", k=0):
    xq, wins, copy = build_pool(pr, label, k)
    allx = np.concatenate([xq] + wins)
    lo, hi = float(allx.min()), float(allx.max())
    if norm == "minmax":
        imq, zq = render_x(xq, lo, hi)
        ims = [render_x(w, lo, hi)[0] for w in wins]
    else:
        imq, zq = render_x(xq)
        ims = [render_x(w)[0] for w in wins]
    return xq, wins, copy, imq, ims, (lo, hi)


def process_pool(pr, label, modes, stats, norm="fixed", k=0):
    xq, wins, copy, imq, ims, lohi = render_pool(pr, label, norm, k)
    tpl = template_patches()
    Pq = ink_patches(imq)
    Pp = np.stack([ink_patches(im) for im in ims])
    out = {"label": label, "idx": pr["idx"], "fam": pr["fam"], "mc": int(copy.sum()), "swap": pr["swap"],
           "q_hash": hashlib.sha1(imq.tobytes()).hexdigest()[:12]}
    out["scal"] = pool_scalars(xq, wins, imq, ims, Pq, Pp, lohi)
    for md in modes:
        Emb = Embedder(md, stats.get(md) if stats else None)
        out[md] = pool_features(Pq, Pp, tpl, Emb, wins, lohi)
    return out


def calib_patches(pr, norm="fixed"):
    """windows of both labels for the frozen-PCW calibration (label-balanced)."""
    out = []
    for label in (0, 1):
        _, _, _, imq, ims, _ = render_pool(pr, label, norm)
        out.append(np.stack([ink_patches(imq)] + [ink_patches(im) for im in ims]))
    return np.concatenate(out, 0)


# --- process-pool entry points -------------------------------------------------------------------------
_G = {}


def _init(stats, cal=None):
    global CAL
    _G["stats"] = stats
    if cal is not None:
        CAL = cal


def work_calib(args):
    pr, norm = args
    return calib_patches(pr, norm)


def _pdist(a, b):
    """profile distance between two pools (raw-mode features): log d1..d6, k3, x30, min"""
    ea, eb = a["raw"], b["raw"]
    va = np.log(np.concatenate([ea["dprof"], [ea["k3"], ea["x30"]]]) + 3e-3)
    vb = np.log(np.concatenate([eb["dprof"], [eb["k3"], eb["x30"]]]) + 3e-3)
    return float(np.abs(va - vb).mean())


def work_pair(args):
    pr, modes, norm, tries = args
    n = process_pool(pr, 0, modes, _G.get("stats"), norm)
    best = process_pool(pr, 1, modes, _G.get("stats"), norm, 0)
    bd, bk = _pdist(n, best), 0
    for k in range(1, tries + 1):
        if bd < 0.08:
            break
        c = process_pool(pr, 1, modes, _G.get("stats"), norm, k)
        dk = _pdist(n, c)
        if dk < bd:
            best, bd, bk = c, dk, k
    best["match_k"], best["match_dist"] = bk, bd
    n["match_k"], n["match_dist"] = 0, bd
    return [n, best]
