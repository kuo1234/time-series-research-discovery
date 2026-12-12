"""hb2_geom: token 空間幾何（numpy 與 torch 兩種後端、同一份邏輯）+ 紀錄格式 + 特徵 + oracle。

紀錄（每個池、每個空間）：
  m_all [225,22] f32   視窗級最佳匹配距離（對 225 個 query patch；cross 模式；0.5*(1-cos)）
  Eq_t [8,D], Rsel_t [8,22,D] f16   標的 patch 的 query token 與各參考視窗中的最佳匹配 token（單位化後）
  dhat_t [8,D] f16     已知型態軸在 token 空間的單位方向（oracle 用；由 P 與 P+型態位移的同位置 token 差而得）
  orc_al float         已知對齊的 oracle（參考事件欄位已知；不做最佳匹配）
  tscal [4]            token 層級的池整體統計
"""
from __future__ import annotations

import numpy as np

import sys

torch = None          # 延遲取得：spawn 的渲染 worker 不應匯入 torch（記憶體）；Mac 沒有 torch

from hb2_gen import DEDUP, EPS_COPY, GRID, NSLOT, STARTS

K_SEL = 8
NT = 8


def is_t(x):
    global torch
    if torch is None:
        torch = sys.modules.get("torch")
    return torch is not None and isinstance(x, torch.Tensor)


def unit(Z):
    if is_t(Z):
        return torch.nn.functional.normalize(Z, dim=-1, eps=1e-12)
    return Z / np.maximum(np.linalg.norm(Z, axis=-1, keepdims=True), 1e-12)


# ----------------------------------------------------------------------------------------------- PCW
class PCWAccum:
    """串流估計 PCW（逐位置置中 + 收縮 ZCA，shrinkage=.1），數學上等同 s6_scoring.fit_pcw_state / e8_pw_design.pw。"""

    def __init__(self, shrink=0.1):
        self.shrink, self.n, self.S1, self.S2 = shrink, 0, None, None

    def add(self, Z):                      # Z [n,225,D]
        if is_t(Z):
            Zd = Z.double()
            if self.S1 is None:
                D = Z.shape[-1]
                self.S1 = torch.zeros(Z.shape[1], D, dtype=torch.float64, device=Z.device)
                self.S2 = torch.zeros(D, D, dtype=torch.float64, device=Z.device)
            self.S1 += Zd.sum(0)
            f = Zd.reshape(-1, Zd.shape[-1])
            self.S2 += f.T @ f
        else:
            Zd = Z.astype(np.float64)
            if self.S1 is None:
                D = Z.shape[-1]
                self.S1 = np.zeros((Z.shape[1], D)); self.S2 = np.zeros((D, D))
            self.S1 += Zd.sum(0)
            f = Zd.reshape(-1, Zd.shape[-1])
            self.S2 += f.T @ f
        self.n += Z.shape[0]

    def state(self):
        n, S1, S2 = self.n, self.S1, self.S2
        pm = S1 / n
        npos = pm.shape[0]
        if is_t(pm):
            cov = (S2 - n * (pm.T @ pm)) / (n * npos)
            D = cov.shape[0]
            cov = (1 - self.shrink) * cov + self.shrink * torch.trace(cov) / D * torch.eye(D, dtype=torch.float64, device=cov.device)
            w, V = torch.linalg.eigh(cov)
            Wm = (V * (w ** -0.5)) @ V.T
            return pm.float(), Wm.float()
        cov = (S2 - n * (pm.T @ pm)) / (n * npos)
        D = cov.shape[0]
        cov = (1 - self.shrink) * cov + self.shrink * np.trace(cov) / D * np.eye(D)
        w, V = np.linalg.eigh(cov)
        return pm.astype(np.float32), ((V * (w ** -0.5)) @ V.T).astype(np.float32)


def apply_pcw(Z, state):
    pm, Wm = state
    if is_t(Z):
        return ((Z - pm) @ Wm)
    return (Z - pm) @ Wm


def space_transform(kind, Z, state=None):
    """Z [n,225,D] raw -> unit tokens in the space"""
    if kind == "raw":
        return unit(Z)
    return unit(apply_pcw(Z, state))


# ----------------------------------------------------------------------------------------------- 幾何
def geometry(Eq, Ep):
    """Eq [225,D] unit, Ep [n,225,D] unit -> m [225,n], arg [225,n]（cross 模式：每個參考視窗取所有位置的最大相似）"""
    n, N, D = Ep.shape
    if is_t(Eq):
        sim = (Eq @ Ep.reshape(-1, D).T).view(N, n, N)
        mx, arg = sim.max(2)
        return 0.5 * (1 - mx), arg
    sim = (Eq @ Ep.reshape(-1, D).T).reshape(N, n, N)
    return 0.5 * (1 - sim.max(2)), sim.argmax(2)


def to_np(x, dt=np.float32):
    if is_t(x):
        return x.detach().cpu().numpy().astype(dt)
    return np.asarray(x, dt)


def build_record(Zq, Zp, kind, state, tgt, copy, cols, qcol, Zb=None, Zv=None):
    """Zq [225,D] raw, Zp [22,225,D] raw（slot 順序）, tgt [8], copy [22] bool, cols [22] 事件欄。
    Zb/Zv: 乾淨基底與型態位移視窗 raw tokens（oracle）。回傳 dict（numpy）。"""
    Eq = space_transform(kind, Zq[None], state)[0]
    Ep = space_transform(kind, Zp, state)
    m, arg = geometry(Eq, Ep)
    tg = list(map(int, tgt))
    arg_t = arg[tg]                                            # [8,22]
    if is_t(Ep):
        Rsel = torch.stack([Ep[torch.arange(NSLOT, device=Ep.device), arg_t[i]] for i in range(NT)])   # [8,22,D]
    else:
        Rsel = np.stack([Ep[np.arange(NSLOT), arg_t[i]] for i in range(NT)])
    Eq_t = Eq[tg]
    rec = dict(m_all=to_np(m), Eq_t=to_np(Eq_t, np.float16), Rsel_t=to_np(Rsel, np.float16), arg_t=to_np(arg_t, np.int16))
    # 已知型態軸方向
    if Zb is not None:
        Eb = space_transform(kind, Zb[None], state)[0]
        Ev = space_transform(kind, Zv[None], state)[0]
        dv = Ev[tg] - Eb[tg]
        nrm = dv.norm(dim=-1, keepdim=True).clamp_min(1e-12) if is_t(dv) else np.maximum(np.linalg.norm(dv, axis=-1, keepdims=True), 1e-12)
        dv = dv / nrm
        rec["dhat_t"] = to_np(dv, np.float16)
        # 對齊 oracle：已知參考事件欄位，取同列、欄位平移後的 token
        e_al = []
        copy_ = np.asarray(copy)
        for i, p in enumerate(tg):
            r_, c_ = divmod(p, GRID)
            es = []
            for j in range(NSLOT):
                if copy_[j]:
                    continue
                c2 = c_ + int(cols[j]) - int(qcol)
                if 0 <= c2 < GRID:
                    es.append(Eq[p] - Ep[j, r_ * GRID + c2])
            if es:
                e = (torch.stack(es) if is_t(Eq) else np.stack(es)).mean(0)
                d = dv[i]
                if is_t(e):
                    e_al.append(float((e @ d).abs() / e.norm().clamp_min(1e-12)))
                else:
                    e_al.append(float(abs(e @ d) / max(np.linalg.norm(e), 1e-12)))
        rec["orc_al"] = float(np.mean(e_al)) if e_al else float("nan")
    # token 層級池整體統計（視窗平均 token 的距離）
    Wm = unit(Ep.mean(1)); qm = unit(Eq.mean(0, keepdim=True) if is_t(Eq) else Eq.mean(0, keepdims=True))
    if is_t(Wm):
        S = 0.5 * (1 - Wm @ Wm.T); iu = torch.triu_indices(NSLOT, NSLOT, 1, device=Wm.device)
        disp = S[iu[0], iu[1]].mean(); dq = (0.5 * (1 - qm @ Wm.T))[0]
        rec["tscal"] = to_np(torch.stack([disp, dq.mean(), dq.min(), dq.std()]))
    else:
        S = 0.5 * (1 - Wm @ Wm.T); iu = np.triu_indices(NSLOT, 1)
        dq = (0.5 * (1 - qm @ Wm.T))[0]
        rec["tscal"] = np.array([S[iu].mean(), dq.mean(), dq.min(), dq.std()], np.float32)
    return rec


# ----------------------------------------------------------------------------------------------- 特徵
def greedy_select(mrow, k=K_SEL, gap=DEDUP):
    order = np.lexsort((STARTS, mrow))
    chosen = []
    for j in order:
        if all(abs(STARTS[j] - STARTS[c]) >= gap for c in chosen):
            chosen.append(int(j))
            if len(chosen) == k:
                break
    return chosen


def features(rec):
    m = rec["m_all"]
    tg = rec["tgt"]
    Eq = rec["Eq_t"].astype(np.float32); R = rec["Rsel_t"].astype(np.float32)
    D = Eq.shape[-1]
    f = {}
    dprof, dt1, mindt, mindt_nc, ncopy, k3, x30, mn = [], [], [], [], [], [], [], []
    res, res2, qv, rv, align, sub, sub6 = [], [], [], [], [], [], []
    for i, p in enumerate(tg):
        mr = m[p]
        sel = greedy_select(mr)
        dd = [mr[j] for j in sel]
        dd = (dd + [dd[-1]] * (K_SEL - len(dd)))[:K_SEL]
        dprof.append(dd)
        dts = [(STARTS[j] - 1500) / 240.0 for j in sel]
        dt1.append(dts[0]); mindt.append(min(abs(x) for x in dts))
        nc = [j for j in sel if mr[j] > EPS_COPY]
        mindt_nc.append(min([abs((STARTS[j] - 1500) / 240.0) for j in nc]) if nc else 5.0)
        ms = np.sort(mr)
        ncopy.append(float((mr < EPS_COPY).sum())); k3.append(ms[2]); x30.append(ms[:7].mean()); mn.append(ms[0])
        ee = []
        for j in nc:
            e = Eq[i] - R[i, j]
            res.append(e); ee.append(e); rv.append(R[i, j]); res2.append(e ** 2)
        if ee:
            ee = np.stack(ee)
            align.append(np.linalg.norm(ee.mean(0)) / (np.linalg.norm(ee, axis=1).mean() + 1e-12))
        qv.append(Eq[i])

        def _gram(sl, kmax):
            Rm = R[i, sl]; rb = Rm.mean(0); Z = Rm - rb
            _, S, Vt = np.linalg.svd(Z, full_matrices=False)
            kk = min(kmax, len(S) - 1)
            e = Eq[i] - rb
            o = e - Vt[:kk].T @ (Vt[:kk] @ e)
            return [np.sum(o ** 2) / (np.sum(e ** 2) + 1e-12), np.sum(o ** 2), np.sum(e ** 2), np.sum(Z ** 2) / len(sl)]
        full = [int(j) for j in np.argsort(mr) if mr[j] > EPS_COPY][:12]
        if len(full) >= 5:
            sub.append(_gram(full, 3))
        if len(nc) >= 3:
            sub6.append(_gram(nc, 2))
    f["dprof"] = np.mean(dprof, 0)
    f["dt1"] = float(np.mean(dt1)); f["mindt"] = float(np.mean(mindt)); f["mindt_nc"] = float(np.mean(mindt_nc))
    f["ncopy"] = float(np.mean(ncopy)); f["k3"] = float(np.mean(k3)); f["x30"] = float(np.mean(x30)); f["min"] = float(np.mean(mn))
    ms_all = np.sort(m, axis=1)
    f["colk3"] = ms_all[:, 2].reshape(GRID, GRID).mean(0)
    f["colx30"] = ms_all[:, :7].mean(1).reshape(GRID, GRID).mean(0)
    f["res"] = np.mean(res, 0) if res else np.zeros(D, np.float32)
    f["res2"] = np.mean(res2, 0) if res2 else np.zeros(D, np.float32)
    f["rmean"] = np.mean(rv, 0) if rv else np.zeros(D, np.float32)
    f["qmean"] = np.mean(qv, 0)
    f["align"] = float(np.mean(align)) if align else 0.0
    f["sub"] = np.mean(sub, 0) if sub else np.zeros(4)
    f["sub6"] = np.mean(sub6, 0) if sub6 else np.zeros(4)
    f["nres"] = len(res)
    f["tscal"] = np.asarray(rec["tscal"], float)
    return f


# ----------------------------------------------------------------------------------------------- oracle
def oracle_scores(rec, donor=None):
    """固定、不學習的統計量：殘差（q - 各非副本參考的最佳匹配 token）平均後，在已知型態軸方向上的投影。
    primary = mean_p |<e_p, dhat_p>| / |e_p|；energy = mean_p |<e_p, dhat_p>|。
    donor 給定時（gate 3 的跨池打亂）：參考 token 與副本旗標取自 donor 池，query 與 dhat 仍取自本池。"""
    Eq = rec["Eq_t"].astype(np.float32)
    dh = rec["dhat_t"].astype(np.float32)
    src = rec if donor is None else donor
    R = src["Rsel_t"].astype(np.float32)
    nc = np.where(~np.asarray(src["copy"], bool))[0]
    a, b = [], []
    for i in range(len(rec["tgt"])):
        e = (Eq[i][None] - R[i, nc]).mean(0)
        pr = abs(float(e @ dh[i]))
        a.append(pr / max(float(np.linalg.norm(e)), 1e-12)); b.append(pr)
    return float(np.mean(a)), float(np.mean(b))
