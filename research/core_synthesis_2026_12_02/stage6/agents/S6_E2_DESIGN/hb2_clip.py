"""hb2_clip: CLIP layer-12 token 層級審計（lab GPU）。不訓練任何模型；oracle 是固定統計量。

環境變數：HB2_WEIGHTS（ViT-B-16-plus-240 權重）、HB2_VENDOR（vendor_i94）、HB2_OUT、HB2_SCRATCH、HB2_NPROC、HB2_TORCH_THREADS、
          S4LAB_SP/S4LAB_CACHE/S4LAB_LEDGER/S4LAB_DEVICE（只給 lab.py 的 knn_grid parity 用）。
模式：clip_parity | clip_stage1 | clip_stage2（只跑通過 gate 1 的條件）| clip_final
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

import hb2_audit as A
import hb2_gen as H
import hb2_geom as G
import hb2_run as R

WEIGHTS = os.environ.get("HB2_WEIGHTS", str(Path.home() / "HDD/s6_e1_test/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt"))
LEDGER = Path(os.environ.get("HB2_LEDGER", Path.home() / "HDD/e2_hb/ledger/e2_hb_ledger.jsonl"))
OUT = R.OUT

# 預先指定的 CLIP 條件（在看到任何 token 結果之前固定）
CLIP_CONDS = [("decoy", 0.75, False), ("decoy", 0.5, False), ("decoy", 1.0, False),
              ("decoy", 0.75, True), ("decoy", 0.5, True), ("decoy", 1.0, True),
              ("alpha", 0.75, True), ("alpha", 0.5, True), ("alpha", 1.0, True), ("alpha", 0.75, False), ("naive", 0.75, False)]
GATE1 = 0.75


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def ledger(be, purpose, extra=None):
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    rec = dict(agent="S6_E2_DESIGN", utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), purpose=purpose,
               n_forward=int(be.n_images), gpu_seconds=round(be.gpu_seconds, 2), device=be.device,
               code_sha256=H.code_sha(), status="ok", **(extra or {}))
    with open(LEDGER, "a") as fh:
        fh.write(json.dumps(rec) + "\n")


def gpu_snapshot():
    import subprocess
    try:
        o = subprocess.run(["/usr/lib/wsl/lib/nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:
        o = f"n/a ({e})"
    return o


# ------------------------------------------------------------------------------------------- parity
def parity(be):
    import torch
    res = {"host": os.uname().nodename, "torch": torch.__version__, "device": be.device}
    # 1. 渲染 / 生成器決定性：固定 20 個視窗的 x 與影像 hash（與本機比對）
    rng_hash = []
    for i in range(20):
        sp = H.proto_spec("train", H.rng("parity", i))
        x = H.make_x(sp, int(H.rng("parityseed", i).integers(1 << 31)), True)
        rng_hash.append([hashlib.sha1(x.tobytes()).hexdigest()[:12], H.img_hash(H.render(x))])
    res["gen_render_hashes"] = rng_hash
    import matplotlib, PIL
    res["matplotlib"], res["PIL"], res["numpy"] = matplotlib.__version__, PIL.__version__, np.__version__
    # 2. knn_grid parity（torch 原版）：真實 token，raw 與 frozen PCW
    sys.path.insert(0, str(Path(os.environ.get("HB2_CODE", Path(__file__).resolve().parent))))
    import lab
    cal_f = OUT / "cal_clip_null.json"
    d0 = round(4 * json.load(open(OUT / "cal_clip_null_info.json"))["noise_floor_median"], 5)
    cfg = H.Cfg(d0=d0, f=0.75, design="naive")
    cal = H.Cal.from_json(cal_f)
    outs = [R.render_pair((i, "alpha", cfg, cal)) for i in range(12)]
    Ts = [be.embed(o["imgs"]) for o in outs]
    acc = G.PCWAccum()
    for T in Ts:
        acc.add(T)
    state = acc.state()
    mx = {"raw": 0.0, "pcw": 0.0}
    mx_copy = 0.0
    for o, T in zip(outs, Ts):
        for lab_ in (0, 1):
            Zp = T[o["maps"][lab_]]
            for kind in ("raw", "pcw"):
                Eq = G.space_transform(kind, T[0][None], state)[0]
                Ep = G.space_transform(kind, Zp, state)
                m, arg = G.geometry(Eq, Ep)
                srt = torch.sort(m, dim=1).values.cpu().numpy()                         # [225,22]
                src_q = (Eq.cpu().numpy(), Ep.cpu().numpy())
                if kind == "raw":
                    zq, zp = T[0][None].cpu().numpy(), Zp.cpu().numpy()
                else:
                    zq = (G.apply_pcw(T[0][None], state)).cpu().numpy(); zp = (G.apply_pcw(Zp, state)).cpu().numpy()
                for k in (1, 2, 3, 5, 8):
                    kg = lab.knn_grid(zq, zp, np.zeros((1, NS), bool), k=k, mode="cross")[0]
                    mx[kind] = max(mx[kind], float(np.abs(kg - srt[:, k - 1]).max()))
            cp = np.where(o["copy"][lab_])[0]
            if len(cp):
                mr, _ = G.geometry(G.space_transform("raw", T[0][None])[0], G.space_transform("raw", Zp[cp]))
                mx_copy = max(mx_copy, float(mr[list(map(int, o["tgt"]))].max()))
    res["knn_grid_parity_max_abs_diff"] = mx
    res["knn_grid_parity_pass_2e-3"] = bool(max(mx.values()) <= 2e-3)
    res["exact_copy_min_distance_max"] = mx_copy
    # 3. PCW 與 e8_pw_design.pw 的等價（同一批 token；shrink .1）
    Zall = torch.cat(Ts)[:200]
    acc2 = G.PCWAccum(); acc2.add(Zall); st2 = acc2.state()
    mine = G.apply_pcw(Zall, st2).cpu().numpy()
    z = Zall.double().cpu().numpy()
    zc = (z - z.mean(0, keepdims=True)).reshape(-1, z.shape[-1])
    mu = zc.mean(0); Xc = zc - mu
    C = Xc.T @ Xc / len(Xc); C = 0.9 * C + 0.1 * np.trace(C) / C.shape[0] * np.eye(C.shape[0])
    w, V = np.linalg.eigh(C); Wm = V @ np.diag(w ** -0.5) @ V.T
    ref = ((zc - mu) @ Wm).reshape(z.shape).astype(np.float32)
    res["pcw_vs_e8pw_max_abs_diff"] = float(np.abs(mine - ref).max())
    res["pcw_vs_e8pw_ref_scale"] = float(np.abs(ref).max())
    res["pcw_parity_rel"] = res["pcw_vs_e8pw_max_abs_diff"] / res["pcw_vs_e8pw_ref_scale"]
    R.jdump(res, OUT / "clip_parity.json")
    log("parity:", json.dumps({k: v for k, v in res.items() if k != "gen_render_hashes"}))
    return res


NS = H.NSLOT


# ------------------------------------------------------------------------------------------- stage 1
def get_cal(be, null):
    f = OUT / f"cal_clip_{'null' if null else 'raw'}.json"
    fi = OUT / f"cal_clip_{'null' if null else 'raw'}_info.json"
    if f.exists():
        return H.Cal.from_json(f), json.load(open(fi))
    t0 = time.time()
    cal, info = R.build_cal(be, null)
    cal.to_json(f)
    info["seconds"] = time.time() - t0
    # 軸的最大可達距離（飽和檢查）
    info["max_axis_distance"] = {f"{k[0]}|{k[1]}|{k[2]}": float(np.max(v[1])) for k, v in cal.t.items()}
    R.jdump(info, fi)
    log(f"[cal clip null={null}] {time.time() - t0:.0f}s noise_floor={info['noise_floor_median']:.5f}")
    return cal, info


def stage1(be, conds=CLIP_CONDS, stages=("eval",), gates=("g1", "g3"), spaces=("raw", "frozen")):
    t_start = time.time()
    cal_n, info_n = get_cal(be, True)
    d0 = round(4 * info_n["noise_floor_median"], 5)
    R.jdump(dict(d0=d0, rule="d0 = 4 x median same-P different-noise min-patch distance (null=True calibration)",
                 noise_floor_median=info_n["noise_floor_median"], gpu=gpu_snapshot()), OUT / "clip_calibration_info.json")
    log(f"d0={d0}")
    cals = {True: cal_n}
    summary = {}
    for cond in conds:
        design, f, null = cond[:3]
        align = bool(cond[3]) if len(cond) > 3 else False
        if null not in cals:
            cals[null], _ = get_cal(be, null)
        cal = cals[null]
        cfg0 = H.Cfg(d0=d0, f=f, design=design, null=null, align=align)
        hist = []
        if design in ("alpha", "decoy"):
            a, hist = R.calibrate_alpha(be, cfg0, cal, log)
            cfg0 = replace(cfg0, alpha_adj=a)
        name = cfg0.tag()
        log(f"== {name} alpha_adj={cfg0.alpha_adj:.3f}  gpu: {gpu_snapshot()}")
        pools = R.build_condition(be, cfg0, cal, name, stages=stages, spaces=spaces, log=log)
        r = R.analyze(pools, list(spaces), gates=gates)
        r["cfg"] = asdict(cfg0); r["alpha_hist"] = hist; r["code_sha"] = H.code_sha(); r["d0"] = d0
        r["q_pixels_identical"] = float(np.mean([a_["q_hash"] == b_["q_hash"] for a_, b_ in
                                                 zip([p for p in pools if p["label"] == 0], [p for p in pools if p["label"] == 1])]))
        r["gate1_pass_frozen"] = bool(r["frozen"]["g1"]["primary"]["id"][0] >= GATE1 and r["frozen"]["g1"]["primary"]["ho"][0] >= GATE1) if "g1" in gates else None
        r["gate1_pass_raw"] = bool(r["raw"]["g1"]["primary"]["id"][0] >= GATE1 and r["raw"]["g1"]["primary"]["ho"][0] >= GATE1) if "g1" in gates else None
        R.jdump(r, OUT / f"clip_{name}_{'_'.join(stages)}{os.environ.get('HB2_SUFFIX', '')}.json")
        for sp_ in spaces:
            log("  ", sp_, json.dumps(R.brief(r[sp_])))
        summary[name] = {sp_: R.brief(r[sp_]) for sp_ in spaces}
        summary[name]["gate1_pass_frozen"] = r["gate1_pass_frozen"]; summary[name]["gate1_pass_raw"] = r["gate1_pass_raw"]
        ledger(be, f"stage1 {name}", dict(wall_seconds=round(time.time() - t_start, 1)))
    cost = dict(n_images=be.n_images, gpu_seconds=be.gpu_seconds, wall_seconds=time.time() - t_start, gpu_after=gpu_snapshot())
    summary["_cost"] = cost
    R.jdump(summary, OUT / f"clip_summary_{'_'.join(stages)}{os.environ.get('HB2_SUFFIX', '')}.json")
    log("cost", cost)


def main(mode):
    be = R.ClipBackend(WEIGHTS, "cuda", bs=32, mem_fraction=0.10)
    R.get_ex()
    log("host", os.uname().nodename, "gpu", gpu_snapshot())
    if mode == "clip_parity":
        get_cal(be, True)
        parity(be)
        ledger(be, "parity")
    elif mode == "clip_stage1":
        conds = [tuple(c) for c in json.loads(os.environ["HB2_CONDS"])] if os.environ.get("HB2_CONDS") else CLIP_CONDS
        stage1(be, conds=conds)
    elif mode == "clip_stage2":
        passed = json.loads(os.environ["HB2_CONDS"]) if os.environ.get("HB2_CONDS") else json.load(open(OUT / "clip_gate1_passed.json"))
        conds = [tuple(c) for c in passed]
        stage1(be, conds=conds, stages=("eval", "fit"), gates=("g1", "g2", "g3"), spaces=("raw", "frozen", "persample"))
    else:
        raise SystemExit(mode)
    ledger(be, mode)
