"""hb2_run: 後端（像素代理 / CLIP）、校準、資料集建立、條件分析。固定種子；每次條件變更都由 run_all 重跑全部條件。

用法（像素代理，Mac CPU）：  python3 hb2_run.py proxy
用法（CLIP，lab GPU）：      python3 hb2_run.py clip_stage1 | clip_stage2 | clip_final   （環境變數見 README／備忘錄）
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

import hb2_audit as A
import hb2_gen as H
import hb2_geom as G

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("HB2_OUT", HERE / "results2"))
SCR = Path(os.environ.get("HB2_SCRATCH", "/tmp/hb2_scratch"))
NPROC = int(os.environ.get("HB2_NPROC", "6"))
OUT.mkdir(parents=True, exist_ok=True)
SCR.mkdir(parents=True, exist_ok=True)
N_FIT, N_ID, N_HO, N_CALIB, N_ALPHA = [int(v) for v in os.environ.get('HB2_N', '300,150,150,50,60').split(',')]


# ------------------------------------------------------------------------------------------- 後端
class ProxyBackend:
    name, D = "proxy", 256

    def embed(self, imgs):
        return np.stack([H.ink_patches(i) + 1e-3 for i in imgs]).astype(np.float32)


class ClipBackend:
    name, D = "clip", 896

    def __init__(self, weights, device="cuda", bs=32, mem_fraction=0.10):
        import torch
        import s2_fork_encoder as fe
        self.torch = torch
        if device == "cuda":
            torch.cuda.set_per_process_memory_fraction(mem_fraction)
        torch.set_num_threads(int(os.environ.get("HB2_TORCH_THREADS", "4")))
        self.enc = fe.ForkEncoder(weights, device=device, bs=bs)
        self.device = device
        self.n_images, self.gpu_seconds = 0, 0.0

    def embed(self, imgs):
        torch = self.torch
        t0 = time.perf_counter()
        out = self.enc.tokens(np.asarray(imgs), layers=(12,))[12]          # [n,15,15,896] float32 (cuda)
        if self.device == "cuda":
            torch.cuda.synchronize()
        self.gpu_seconds += time.perf_counter() - t0
        self.n_images += len(imgs)
        return out.reshape(len(imgs), 225, -1)


# ------------------------------------------------------------------------------------------- 渲染 worker
_EX = None


def get_ex():
    """單一全域 spawn executor（在 CUDA 初始化之前也可建立；任務自帶 cfg 與 cal）。"""
    global _EX
    if _EX is None:
        import multiprocessing as mp
        _EX = ProcessPoolExecutor(NPROC, mp_context=mp.get_context("spawn"))
    return _EX


def render_pair(args):
    idx, part, cfg, cal = args
    sp = H.draw_pair(idx, part, cfg, cal)
    pw = H.pair_windows(sp, cfg, cal)
    imgs = [H.render(pw[0]["xq"]), H.render(pw["xb"]), H.render(pw["xv"])]
    maps, scal = {}, {}
    for lab in (0, 1):
        mp = []
        ims = []
        for j in range(H.NSLOT):
            if pw[lab]["copy"][j]:
                mp.append(0); ims.append(imgs[0])
            else:
                imgs.append(H.render(pw[lab]["wins"][j])); mp.append(len(imgs) - 1); ims.append(imgs[-1])
        maps[lab] = mp
        scal[lab] = H.pool_pixel_scalars(pw[lab]["xq"], pw[lab]["wins"], imgs[0], ims)
    tgt = H.target_idx(H.ink_patches(imgs[0]), H.ink_template())
    return dict(idx=idx, part=part, fam=sp["fam"], mc=sp["mc"], imgs=np.stack(imgs), maps=maps, scal=scal, tgt=tgt,
                copy={l: pw[l]["copy"] for l in (0, 1)}, cols={l: pw[l]["cols"] for l in (0, 1)}, qcol=sp["P"]["col"],
                q_hash=H.img_hash(imgs[0]), swap=sp["swap"], tsign=sp["tsign"])


# ------------------------------------------------------------------------------------------- 校準
def _render_x(x):
    return H.render(x)


def build_cal(backend, null=True, ex=None, n_base=8):
    """空間內的軸校準（標籤無關）與雜訊底。回傳 (Cal, info)"""
    table, floors = {}, []
    tpl = H.ink_template()
    ex = ex or get_ex()
    for fam in H.FAMILIES:
        jobs = H.cal_jobs(fam, null, n_base)
        # 雜訊底：同一 P、不同雜訊種子
        floor_x = []
        for i in range(n_base):
            sp = H.proto_spec(fam, H.rng("calbase", __import__("zlib").crc32(fam.encode()), i))
            s0 = int(H.rng("calseed", __import__("zlib").crc32(fam.encode()), i).integers(1 << 31))
            floor_x.append((H.make_x(sp, s0, null), H.make_x(sp, s0 + 1, null)))
        xs = []
        for _, xb, xv in jobs:
            xs.append(xv)
        bases = {}
        for key, xb, xv in jobs:
            bases.setdefault(key[4], xb)
        allx = [bases[i] for i in range(n_base)] + xs + [a for pair in floor_x for a in pair]
        imgs = list(ex.map(_render_x, allx, chunksize=16))
        base_im = imgs[:n_base]
        var_im = imgs[n_base:n_base + len(xs)]
        fl_im = imgs[n_base + len(xs):]
        per = {}                                           # (var,sign,mi) -> list of d over bases
        k = 0
        for bi in range(n_base):
            tg = H.target_idx(H.ink_patches(base_im[bi]), tpl)
            Zb = G.unit(backend.embed(np.stack([base_im[bi]])))[0]
            for key, _, _ in [j for j in jobs if j[0][4] == bi]:
                pass
            sel = [(ji, j[0]) for ji, j in enumerate(jobs) if j[0][4] == bi]
            Zv = G.unit(_chunk_embed(backend, np.stack([var_im[ji] for ji, _ in sel])))
            d = _min_dist(Zb[tg], Zv)
            for (ji, key), dd in zip(sel, d):
                per.setdefault((key[1], key[2], key[3]), []).append(dd)
        for v in H.ALL_AXES:
            for sg in (-1, 1):
                dist = np.array([np.mean(per[(v, sg, mi)]) for mi in range(len(H.MU_GRID))])
                dist[0] = 0.0
                table[(fam, v, sg)] = (H.MU_GRID.copy(), dist)
        for bi in range(n_base):
            tg = H.target_idx(H.ink_patches(fl_im[2 * bi]), tpl)
            Za = G.unit(backend.embed(np.stack([fl_im[2 * bi]])))[0]
            Zc = G.unit(backend.embed(np.stack([fl_im[2 * bi + 1]])))
            floors.append(float(_min_dist(Za[tg], Zc)[0]))
    return H.Cal(table, backend.name), dict(noise_floor_median=float(np.median(floors)), noise_floor_all=floors)


def _chunk_embed(backend, imgs, bs=64):
    outs = [backend.embed(imgs[i:i + bs]) for i in range(0, len(imgs), bs)]
    if G.is_t(outs[0]):
        import torch
        return torch.cat(outs)
    return np.concatenate(outs)


def _min_dist(Eb_t, Zv):
    """Eb_t [8,D] unit; Zv [n,225,D] unit -> [n] 8 個標的 patch 到變體視窗所有 patch 的最小距離之平均"""
    if G.is_t(Zv):
        import torch
        s = torch.einsum("td,npd->ntp", Eb_t, Zv).amax(-1)
        return (0.5 * (1 - s)).mean(1).cpu().numpy()
    s = np.einsum("td,npd->ntp", Eb_t, Zv).max(-1)
    return (0.5 * (1 - s)).mean(1)


# ------------------------------------------------------------------------------------------- 資料集
def process_part(backend, cfg, cal, part, n, spaces, state, ex, collect=None, persample=False):
    """回傳 pools 清單（每個配對兩個池）。collect: PCWAccum（只累積 token，不建紀錄）。"""
    pools = []
    for res in ex.map(render_pair, [(i, part, cfg, cal) for i in range(n)], chunksize=1):
        T = backend.embed(res["imgs"])
        if collect is not None:
            collect.add(T)
            continue
        Zq, Zb, Zv = T[0], T[1], T[2]
        for lab in (0, 1):
            Zp = T[res["maps"][lab]]
            recs = {}
            for sp_ in spaces:
                st = state if sp_ == "frozen" else None
                if sp_ == "persample":
                    acc = G.PCWAccum(); acc.add(Zp); st = acc.state()
                rec = G.build_record(Zq, Zp, "raw" if sp_ == "raw" else "pcw", st, res["tgt"], res["copy"][lab], res["cols"][lab],
                                     res["qcol"], Zb, Zv)
                rec["tgt"] = np.asarray(res["tgt"]); rec["copy"] = np.asarray(res["copy"][lab])
                recs[sp_] = rec
            pools.append(dict(label=lab, idx=res["idx"], part=part, fam=res["fam"], mc=res["mc"], q_hash=res["q_hash"],
                              scal=res["scal"][lab], spaces=recs))
    return pools


def frozen_state(backend, cfg, cal, ex):
    acc = G.PCWAccum()
    process_part(backend, cfg, cal, "calib", N_CALIB, (), None, ex, collect=acc)
    return acc.state()


def calibrate_alpha(backend, cfg0, cal, log=print, iters=6):
    """標籤無關的距離位準校準：調 alpha_adj 使異常池與正常池的 x30、k3 平均（對數）相等。
    割線法（初始斜率 -0.3，來自煙霧測試的量級：alpha 越大異常池越近），範圍 [-1.5, 3]；取 |誤差| 最小的一次。"""
    a, hist = cfg0.alpha_adj, []
    slope = -0.3
    for it in range(iters):
        cfg = replace(cfg0, alpha_adj=a)
        pools = process_part(backend, cfg, cal, "alpha", N_ALPHA, ("raw",), None, get_ex())
        A.ensure_feats(pools, "raw")
        f = lambda lab, k: np.mean([p["feat"]["raw"][k] for p in pools if p["label"] == lab])
        e = float(0.5 * (np.log(f(1, "x30") / f(0, "x30")) + np.log(f(1, "k3") / f(0, "k3"))))
        hist.append(dict(alpha_adj=float(a), log_ratio_x30_k3=e))
        log(f"   alpha_adj iter {it}: {a:.3f}  log(A/N)[x30,k3]={e:+.3f}")
        if len(hist) >= 2:
            da = hist[-1]["alpha_adj"] - hist[-2]["alpha_adj"]
            de = hist[-1]["log_ratio_x30_k3"] - hist[-2]["log_ratio_x30_k3"]
            if abs(da) > 1e-6 and de / da < -0.05:
                slope = de / da
        a = float(np.clip(a - e / slope, -1.5, 3.0))
    best = min(hist, key=lambda h: abs(h["log_ratio_x30_k3"]))
    return best["alpha_adj"], hist


def build_condition(backend, cfg, cal, name, stages=("eval",), spaces=("raw", "frozen"), log=print):
    """stage 'eval' = idtest + heldout；'fit' = fit。每個 stage 存成 pickle。"""
    got = {}
    ex = get_ex()
    st = frozen_state(backend, cfg, cal, ex) if "frozen" in spaces else None
    for stg in stages:
        f = SCR / f"{backend.name}_{name}_{stg}{os.environ.get('HB2_EVALSET', '') if stg == 'eval' else ''}.pkl"
        if f.exists():
            got[stg] = pickle.load(open(f, "rb"))
            continue
        t0 = time.time()
        sfx = os.environ.get("HB2_EVALSET", "")            # "B"：全新的評估抽樣（事後新增條件用）
        parts = [("idtest" + sfx, N_ID), ("heldout" + sfx, N_HO)] if stg == "eval" else [("fit", N_FIT)]
        pools = []
        for part, n in parts:
            ps = process_part(backend, cfg, cal, part, n, spaces, st, ex)
            for p in ps:
                p["part"] = p["part"].rstrip("B")
            pools += ps
        log(f"   [{name}] stage {stg}: {len(pools)} pools in {time.time() - t0:.0f}s")
        pickle.dump(pools, open(f, "wb"))
        got[stg] = pools
    return [p for s in stages for p in got[s]]


# ------------------------------------------------------------------------------------------- 分析
def analyze(pools, spaces, gates=("g1",), groups=None):
    """gates: g1（oracle）, g2（捷徑審計；需 fit）, g3（消融／打亂）。"""
    res = {}
    donors = A.make_donors(pools)
    for sp_ in spaces:
        r = {}
        A.ensure_feats(pools, sp_)
        r["match"] = A.match_stats(pools, sp_)
        if "g1" in gates:
            r["g1"] = {k: A.oracle_auc(pools, sp_, k) for k in ("primary", "energy", "aligned")}
        if "g3" in gates and sp_ != "persample":
            r["g3"] = {"oracle_primary_shuffled_refs": A.oracle_auc(pools, sp_, "primary", donors),
                       "oracle_primary_zeroed_vectors": "AUC = .5 by construction (statistic identically 0)"}
        if "g2" in gates:
            gs = groups or ["dt", "dprof", "copies_x30", "colrr", "prereg", "qonly", "pool_px", "sdiff_px", "norm_px", "tscal", "ext", "gram", "res2"]
            r["g2"] = {}
            for g in gs:
                for m in ("lr", "gbm"):
                    r["g2"][f"{g}|{m}"] = A.fit_eval(pools, g, sp_, m)
        res[sp_] = r
    return res


def jdump(obj, path):
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    json.dump(obj, open(path, "w"), ensure_ascii=False, indent=1, default=conv)


def brief(r):
    g = r.get("g2", {})
    out = {}
    for k in ("prereg|lr", "prereg|gbm", "ext|lr", "ext|gbm", "pool_px|lr", "sdiff_px|lr", "tscal|lr", "tscal|gbm"):
        if k in g:
            out[k] = f"{g[k]['id'][0]:.3f}/{g[k]['ho'][0]:.3f}"
    if "g1" in r:
        out["oracle"] = f"{r['g1']['primary']['id'][0]:.3f}/{r['g1']['primary']['ho'][0]:.3f}"
        out["oracle_al"] = f"{r['g1']['aligned']['id'][0]:.3f}/{r['g1']['aligned']['ho'][0]:.3f}"
    if "g3" in r:
        s = r["g3"]["oracle_primary_shuffled_refs"]
        out["oracle_shuffled"] = f"{s['id'][0]:.3f}/{s['ho'][0]:.3f}"
    return out


# ------------------------------------------------------------------------------------------- 像素代理
PROXY_CONDS = [  # 預先指定（在看到 CLIP token 結果之前固定）；用來確認像素層級洩漏的修正
    ("alpha", 0.75, False), ("alpha", 0.75, True), ("alpha", 1.0, False), ("alpha", 1.0, True), ("alpha", 0.5, True),
    ("naive", 0.75, True), ("naive", 0.75, False),
    ("decoy", 0.5, True), ("decoy", 0.75, True), ("decoy", 1.0, True),
    ("decoy", 0.5, False), ("decoy", 0.75, False), ("decoy", 1.0, False),
]


def run_proxy():
    be = ProxyBackend()
    log = lambda *a: print(*a, flush=True)
    summary = {}
    cal_cache = {}
    for design, f, null in PROXY_CONDS:
        if null not in cal_cache:
            t0 = time.time()
            cal_cache[null], info = build_cal(be, null)
            log(f"[cal proxy null={null}] {time.time() - t0:.0f}s noise_floor={info['noise_floor_median']:.4f}")
            cal_cache[(null, "info")] = info
        cal = cal_cache[null]
        d0 = round(4 * cal_cache[(null, "info")]["noise_floor_median"], 4)
        cfg0 = H.Cfg(d0=d0, f=f, design=design, null=null)
        if design in ("alpha", "decoy"):
            a, hist = calibrate_alpha(be, cfg0, cal, log)
            cfg0 = replace(cfg0, alpha_adj=a)
        else:
            hist = []
        name = cfg0.tag()
        log(f"== {name} d0={d0} alpha_adj={cfg0.alpha_adj:.3f}")
        pools = build_condition(be, cfg0, cal, name, stages=("eval", "fit"), spaces=("raw", "frozen"), log=log)
        r = analyze(pools, ["raw", "frozen"], gates=("g1", "g2", "g3"))
        r["cfg"] = asdict(cfg0); r["alpha_hist"] = hist; r["code_sha"] = H.code_sha()
        r["q_pixels_identical"] = float(np.mean([a_["q_hash"] == b_["q_hash"] for a_, b_ in
                                                 zip([p for p in pools if p["label"] == 0], [p for p in pools if p["label"] == 1])]))
        jdump(r, OUT / f"proxy_{name}.json")
        for sp_ in ("raw", "frozen"):
            log("  ", sp_, json.dumps(brief(r[sp_])))
        summary[name] = {sp_: brief(r[sp_]) for sp_ in ("raw", "frozen")}
    jdump(summary, OUT / "proxy_summary.json")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "proxy"
    if mode == "proxy":
        run_proxy()
    else:
        import hb2_clip
        hb2_clip.main(mode)
