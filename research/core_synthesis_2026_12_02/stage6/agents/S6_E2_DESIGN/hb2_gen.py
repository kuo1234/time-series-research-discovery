"""hb2_gen: 宿主綁定生成器 HB-2（固定種子結構 + scalar-null 型態軸）。只依賴 numpy/scipy（渲染另需 matplotlib/PIL）。

與 hb_sim.py（第一輪）的差異：
  * 每個隨機用途（proto/mc/bind/thq/ev{r}/slots/...）使用獨立子種子 SeedSequence([MASTER, crc32(用途), 組別 id, ...])，
    因此之後新增或重排任何抽樣都不會改變其他抽樣。
  * 型態軸（h10, h11）投影到「nuisance 模板 h0–h9 與 6 個純量梯度」的正交補空間（scalar-null）。
  * 不再有 structured / 3 軸版本；nuisance 固定 10 軸。
  * 校準表 Cal 與空間（像素代理或 CLIP token）無關，由驅動程式提供距離。
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

MASTER = 20261211
W = 240
STARTS = np.arange(0, 1261, 60)
NSLOT = len(STARTS)          # 22
QSTART = 1500
GRID = 15
ZSCALE = 0.22
BUMP_AMP = 1.0
RIPPLE_AMP = 0.20
EPS_COPY = 1e-5
DEDUP = 240
PART_BASE = dict(fit=0, idtest=100000, heldout=200000, calib=300000, axcal=400000, alpha=500000,
                 idtestB=600000, heldoutB=700000)   # B：事後新增的條件使用全新的評估抽樣
NUIS = tuple(f"h{i}" for i in range(10))
TYPE = ("h10", "h11")
ALL_AXES = NUIS + TYPE
MU_GRID = np.array([0, .01, .02, .04, .06, .08, .1, .13, .16, .2, .25, .3, .4, .5, .7, .9, 1.2])

FAMILIES = {
    "train": dict(widths=[(6, 9), (7, 10)], periods=[(8, 11), (9, 12)], a0=(0.9, 1.1), mc=[0, 1, 2, 3],
                  cols=list(range(3, 9)), noise=0.02),
    "heldout": dict(widths=[(8, 12)], periods=[(10, 14)], a0=(1.2, 1.4), mc=[4, 5],
                    cols=list(range(9, 12)), noise=0.025),
}


def fam_of(part: str) -> str:
    return "heldout" if part.startswith("heldout") else "train"


def rng(purpose: str, *ids) -> np.random.Generator:
    ss = np.random.SeedSequence([MASTER, zlib.crc32(purpose.encode()), *[int(i) for i in ids]])
    return np.random.Generator(np.random.PCG64(ss))


@dataclass(frozen=True)
class Cfg:
    d0: float = 0.04          # 單位：calibrate 空間的 patch 距離（0.5*(1-cos)）
    f: float = 0.75           # 型態能量比 tau^2 = f * d0^2 / 2
    design: str = "alpha"     # 'naive' | 'alpha' | 'decoy'
    alpha_adj: float = 1.0
    null: bool = True         # 型態軸 scalar-null
    align: bool = False       # 參考事件與 query 同欄
    mc_shift: int = 0         # 僅用於負對照：異常池副本數 + mc_shift

    def tag(self):
        return f"{self.design}_f{self.f}_{'null' if self.null else 'raw'}{'_al' if self.align else ''}" + (f"_mcs{self.mc_shift}" if self.mc_shift else "")


# ----------------------------------------------------------------------------------------------- 模板
_T: dict = {}


def _raw_template(fam: str, var: str):
    from scipy.ndimage import gaussian_filter1d
    o = np.arange(-60, 61, dtype=float)
    g = np.random.default_rng([zlib.crc32((fam + var).encode()), 31337]).normal(size=len(o))
    g = gaussian_filter1d(g, 2.5) * np.exp(-0.5 * (o / 16.0) ** 2)
    g = g - g.mean()
    return o, g / np.abs(g).max()


def scalars_x(x: np.ndarray) -> np.ndarray:
    d = np.abs(np.diff(x))
    tv = d.sum()
    cent = (d * np.arange(len(d))).sum() / (tv + 1e-9)
    return np.array([tv, x.max(), x.min(), x.mean(), (x ** 2).sum(), cent])


def proto_spec(fam: str, r: np.random.Generator) -> dict:
    f = FAMILIES[fam]
    w = f["widths"][int(r.integers(len(f["widths"])))][int(r.integers(2))]
    p = f["periods"][int(r.integers(len(f["periods"])))][int(r.integers(2))]
    return dict(fam=fam, col=int(r.choice(f["cols"])), tau=0.0, a0=float(r.uniform(*f["a0"])), noise=f["noise"],
                w=float(w), p=float(p), g={})


def make_x(spec: dict, noise_seed: int, null: bool = True) -> np.ndarray:
    t = np.arange(W, dtype=float)
    c = 16 * spec["col"] + 8 + spec["tau"]
    x = np.random.default_rng(noise_seed).normal(0, spec["noise"], W)
    x += spec["a0"] * BUMP_AMP * np.exp(-0.5 * ((t - c) / spec["w"]) ** 2)
    env = np.exp(-0.5 * ((t - c) / 14.0) ** 2)
    x += RIPPLE_AMP * spec["a0"] * np.sin(2 * np.pi * (t - c) / spec["p"]) * env
    if spec["g"]:
        T = templates(spec["fam"], null)
        o = np.arange(-60, 61, dtype=float)
        for var, coef in spec["g"].items():
            x += coef * spec["a0"] * BUMP_AMP * np.interp(t - c, o, T[var], left=0.0, right=0.0)
    return x


_GRAD: dict = {}


def scalar_grad(fam: str) -> np.ndarray:
    """6 個純量對 x[c+o] 的導數（24 個含雜訊基底視窗平均，ε=0.02）。與型態軸是否 null 無關。"""
    if fam in _GRAD:
        return _GRAD[fam]
    eps = 0.02
    G = np.zeros((6, 121))
    for i in range(24):
        sp = proto_spec(fam, rng("nullbase", zlib.crc32(fam.encode()), i))
        sp["col"] = 6
        x0 = make_x(sp, int(rng("nullseed", zlib.crc32(fam.encode()), i).integers(1 << 31)), False)
        c = 16 * 6 + 8
        for k, o in enumerate(range(-60, 61)):
            xp, xm = x0.copy(), x0.copy()
            xp[c + o] += eps
            xm[c + o] -= eps
            G[:, k] += (scalars_x(xp) - scalars_x(xm)) / (2 * eps)
    _GRAD[fam] = G / 24
    return _GRAD[fam]


def templates(fam: str, null: bool = True) -> dict:
    key = (fam, null)
    if key in _T:
        return _T[key]
    T = {v: _raw_template(fam, v)[1] for v in ALL_AXES}
    info = {}
    G = scalar_grad(fam)
    Bm = np.column_stack([T[v] for v in NUIS] + [G[k] / (np.linalg.norm(G[k]) + 1e-12) for k in range(6)])
    if null:
        for v in TYPE:
            g = T[v]
            coef = np.linalg.lstsq(Bm, g, rcond=None)[0]
            g2 = g - Bm @ coef
            info[v] = dict(resid_norm_ratio=float(np.linalg.norm(g2) / np.linalg.norm(g)),
                           first_order_scalar_effect_before=(G @ g).round(4).tolist(),
                           first_order_scalar_effect_after=(G @ g2).round(6).tolist())
            T[v] = g2 / np.abs(g2).max()
    # nuisance 係數空間中使 6 個純量一階效應為零的子空間（誘餌偏移用）：J c = 0
    J = G @ np.column_stack([T[v] for v in NUIS])           # 6 x 10
    _, S, Vt = np.linalg.svd(J)
    T["_decoy_basis"] = Vt[len(S[S > 1e-9 * S.max()]):].T   # 10 x 4
    T["_info"] = info
    _T[key] = T
    return T


# ----------------------------------------------------------------------------------------------- 校準表
class Cal:
    """Cal[(fam,var,sign)] = (mu grid, distance)。distance 由驅動程式在目標空間（像素代理或 CLIP token）量得。"""

    def __init__(self, table=None, name=""):
        self.t, self.name = table or {}, name

    def inv(self, fam, var, sign, d):
        mu, dist = self.t[(fam, var, int(sign))]
        return float(np.interp(d, np.maximum.accumulate(dist), mu))

    def to_json(self, path):
        json.dump({"name": self.name, "t": {f"{k[0]}|{k[1]}|{k[2]}": [v[0].tolist(), v[1].tolist()] for k, v in self.t.items()}},
                  open(path, "w"))

    @staticmethod
    def from_json(path):
        j = json.load(open(path))
        return Cal({(k.split("|")[0], k.split("|")[1], int(k.split("|")[2])): (np.array(v[0]), np.array(v[1]))
                    for k, v in j["t"].items()}, j.get("name", ""))


def cal_jobs(fam: str, null: bool, n_base: int = 8):
    """標籤無關的校準工作：[(key, x_base, x_var)]，key=(fam,var,sign,mu_index,base_index)。"""
    jobs = []
    for i in range(n_base):
        sp = proto_spec(fam, rng("calbase", zlib.crc32(fam.encode()), i))
        seed = int(rng("calseed", zlib.crc32(fam.encode()), i).integers(1 << 31))
        xb = make_x(sp, seed, null)
        for v in ALL_AXES:
            for sg in (-1, 1):
                for mi, mu in enumerate(MU_GRID):
                    s2 = dict(sp); s2["g"] = {v: sg * float(mu)}
                    jobs.append(((fam, v, sg, mi, i), xb, make_x(s2, seed, null) if mu > 0 else xb))
    return jobs


# ----------------------------------------------------------------------------------------------- 抽樣
def nuis_theta(r: np.random.Generator, nu: float, fam: str, cal: Cal) -> dict:
    signs = r.choice([-1, 1], len(NUIS))
    jit = np.exp(r.normal(0, 0.15, len(NUIS)))
    e = nu / np.sqrt(len(NUIS))
    return {v: float(int(signs[k]) * cal.inv(fam, v, int(signs[k]), e * jit[k])) for k, v in enumerate(NUIS)}


def draw_pair(idx: int, part: str, cfg: Cfg, cal: Cal) -> dict:
    fam = fam_of(part)
    f = FAMILIES[fam]
    gid = PART_BASE[part] + idx
    P = proto_spec(fam, rng("proto", gid))
    mc = int(rng("mc", gid).choice(f["mc"]))
    rb = rng("bind", gid)
    swap, tsign = int(rb.integers(2)), int(rb.choice([-1, 1]))
    theta_q = nuis_theta(rng("thq", gid), cfg.d0 / np.sqrt(2), fam, cal)
    Tn = templates(fam, cfg.null)
    dec = rng("decoy", gid).normal(size=Tn["_decoy_basis"].shape[1])
    c = Tn["_decoy_basis"] @ (dec / np.linalg.norm(dec))
    ev = []
    for rank in range(NSLOT):
        rr = rng("ev", gid, rank)
        ev.append(dict(col=P["col"] if cfg.align else int(rr.integers(3, 12)),
                       theta=nuis_theta(rr, cfg.d0 / np.sqrt(2), fam, cal),
                       tjit=float(np.exp(rr.normal(0, 0.15))), seed=int(rr.integers(1 << 31))))
    return dict(idx=idx, part=part, fam=fam, gid=gid, P=P, mc=mc, swap=swap, tsign=tsign, theta_q=theta_q,
                q_seed=int(rng("qseed", gid).integers(1 << 31)), slot_perm=rng("slots", gid).permutation(NSLOT).tolist(),
                ev=ev, decoy_c=c.tolist(), tau=cfg.d0 * np.sqrt(cfg.f / 2), alpha=cfg.alpha_adj * (1 - np.sqrt(max(1 - cfg.f, 0.0))) if cfg.design == "alpha" else 0.0)


def _spec_with(P, col, theta):
    s = dict(P); s["col"] = col; s["g"] = dict(theta)
    return s


def build_pool(sp: dict, label: int, cfg: Cfg, cal: Cal):
    """-> xq, wins(22, slot 順序), copy 旗標, 各視窗事件欄"""
    fam, P = sp["fam"], sp["P"]
    q = _spec_with(P, P["col"], sp["theta_q"])
    xq = make_x(q, sp["q_seed"], cfg.null)
    mc = int(np.clip(sp["mc"] + (cfg.mc_shift if label == 1 else 0), 0, NSLOT - 1))
    vt = TYPE[sp["swap"]]
    wins, copy, cols = [], [], []
    for slot in range(NSLOT):
        r = sp["slot_perm"].index(slot)
        if r < mc:
            wins.append(xq.copy()); copy.append(True); cols.append(P["col"])
            continue
        e = sp["ev"][r]
        th = dict(e["theta"])
        if label == 1:
            th = {v: th[v] + sp["alpha"] * sp["theta_q"][v] for v in th}
            th[vt] = sp["tsign"] * cal.inv(fam, vt, sp["tsign"], sp["tau"] * e["tjit"]) if sp["tau"] > 0 else 0.0
        elif cfg.design == "decoy":
            # N 池：所有參考共同偏移（誘餌）。長度 = kappa * 型態位移的係數範數，方向在 nuisance 的純量零空間內
            mu_t = cal.inv(fam, vt, sp["tsign"], sp["tau"])
            th = {v: th[v] + cfg.alpha_adj * mu_t * sp["decoy_c"][k] for k, v in enumerate(NUIS)}
        wins.append(make_x(_spec_with(P, e["col"], th), e["seed"], cfg.null))
        copy.append(False); cols.append(e["col"])
    return xq, wins, np.array(copy), np.array(cols)


def type_pair(sp: dict, cfg: Cfg, cal: Cal):
    """oracle 用：query 位置、乾淨基底 P 與 P+型態位移（同一雜訊種子）"""
    fam, P = sp["fam"], sp["P"]
    vt = TYPE[sp["swap"]]
    mu = sp["tsign"] * cal.inv(fam, vt, sp["tsign"], sp["tau"])
    xb = make_x(_spec_with(P, P["col"], {}), sp["q_seed"], cfg.null)
    xv = make_x(_spec_with(P, P["col"], {vt: mu}), sp["q_seed"], cfg.null)
    return xb, xv


def pair_windows(sp: dict, cfg: Cfg, cal: Cal) -> dict:
    out = {}
    for lab_ in (0, 1):
        xq, wins, copy, cols = build_pool(sp, lab_, cfg, cal)
        out[lab_] = dict(xq=xq, wins=wins, copy=copy, cols=cols)
    out["xb"], out["xv"] = type_pair(sp, cfg, cal)
    return out


# ----------------------------------------------------------------------------------------------- 渲染與像素代理
_PL = None


def _pipeline():
    global _PL
    if _PL is None:
        here = Path(__file__).resolve().parent
        cands = [os.environ.get("HB2_VENDOR", ""), str(here / "vendor_i94"),
                 str(here.parents[2].parent / "i96_r1_temporal_refinement_2026_11_27/code/vendor_i94")]
        for c in cands:
            if c and Path(c, "i94_pipeline.py").exists():
                sys.path.insert(0, c)
                break
        import i94_pipeline as pl
        _PL = pl
    return _PL


def render(x: np.ndarray) -> np.ndarray:
    """固定正規化 z = 0.5 + 0.22 x，clip；renderer = vendored upstream-parity draw（與 lab.draw 同一函式）。"""
    z = np.clip(0.5 + ZSCALE * np.asarray(x, float), 0.0, 1.0)
    return _pipeline().draw(z, 0)


def img_hash(im):
    return hashlib.sha1(np.ascontiguousarray(im).tobytes()).hexdigest()[:12]


def ink_patches(im, blur=2.0):
    from scipy.ndimage import gaussian_filter
    ink = gaussian_filter((255.0 - im.astype(np.float32)) / 255.0, blur)
    return ink.reshape(GRID, 16, GRID, 16).transpose(0, 2, 1, 3).reshape(GRID * GRID, 256)


def target_idx(ink_q, ink_tpl):
    dev = np.linalg.norm(ink_q - ink_tpl, axis=1).reshape(GRID, GRID)
    cq = int(np.argmax(dev.sum(0)))
    cols = [c for c in (cq - 1, cq, cq + 1) if 0 <= c < GRID]
    cand = np.array([r * GRID + c for c in cols for r in range(GRID)])
    return cand[np.argsort(-dev.reshape(-1)[cand], kind="stable")[:8]]


_TPL = {}


def ink_template():
    if "t" not in _TPL:
        _TPL["t"] = ink_patches(render(np.zeros(W)))
    return _TPL["t"]


def pool_pixel_scalars(xq, xs, imq, ims):
    from scipy.ndimage import gaussian_filter
    Pq = ink_patches(imq)
    Pp = np.stack([ink_patches(i) for i in ims])
    s = {}
    tv_q = np.abs(np.diff(xq)).sum()
    s["q_ink"] = float(Pq.sum()); s["q_tv"] = float(tv_q); s["q_max"] = float(xq.max())
    s["q_cent"] = float((Pq.reshape(GRID, GRID, 256).sum((1, 2)) * np.arange(GRID)).sum() / (Pq.sum() + 1e-9))
    tv = np.array([np.abs(np.diff(x)).sum() for x in xs]); ink = Pp.sum((1, 2))
    s["p_tv_mean"] = float(tv.mean()); s["p_tv_std"] = float(tv.std())
    s["p_ink_mean"] = float(ink.mean()); s["p_ink_std"] = float(ink.std())
    g = np.stack([gaussian_filter((255.0 - im.astype(np.float32)) / 255.0, 6)[::12, ::12].ravel() for im in ims])
    g = g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-9)
    s["p_spread"] = float((1 - g @ g.T)[np.triu_indices(len(g), 1)].mean())
    s["d_ink"] = s["q_ink"] - s["p_ink_mean"]; s["d_tv"] = s["q_tv"] - s["p_tv_mean"]
    lo, hi = float(min(xq.min(), *(x.min() for x in xs))), float(max(xq.max(), *(x.max() for x in xs)))
    s["lo"], s["hi"] = lo, hi
    return s


def code_sha():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
