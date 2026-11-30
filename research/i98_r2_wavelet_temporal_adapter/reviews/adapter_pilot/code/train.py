"""Train one adapter run (arm, seed) under the frozen PILOT_PROTOCOL §5 contract.  Run on kuo (GPU).
usage: python train.py <arm> <seed> <out_dir> [--smoke N]
arms: MOR, STFT, RAWD, NONE, NUMONLY.   Hyper-parameters are the protocol's; nothing is tuned per arm."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import guides as G
import pilot_events as pe
import adapter as ad
import i96_core as core
import i94_eval as ev

TEACHER = Path.home() / "i96_r1" / "teacher"
DATA = Path.home() / "i98_adapter" / "pilot" / "data"
CFG = dict(hid=128, lr=1e-3, wd=0.01, lr_min_frac=0.1, max_steps=600, batch_events=4, batch_normals=4, eval_every=50, patience=3,
           kappa=4.0, w_tail=0.2, w_delta=0.05, wall_cap_s=480.0)
ARM_GUIDE = {"MOR": "MORLET", "STFT": "STFT", "RAWD": "RAWD", "NONE": None, "NUMONLY": "MORLET"}


def z_from_windows(w):
    z = np.zeros(pe.T)
    for a, win in zip(G.STARTS, w):
        z[a:a + G.WIN] = win
    return z


class Bank:
    """tokens fp16 on GPU [S,21,15,15,896]; guides [S,21,15,Din]; label masks; z"""

    def __init__(self, tok, z, masks, names):
        self.tok, self.z, self.masks, self.names = tok, z, masks, names
        self.guides = {}

    def build_guides(self, kinds=("MORLET", "STFT", "RAWD")):
        for k in kinds:
            self.guides[k] = torch.as_tensor(np.stack([G.series_guide(z, k) for z in self.z]))

    def guide(self, kind, i, dev):
        if kind is None:
            return torch.zeros(21, 15, 4 * G.SUB, device=dev)
        return self.guides[kind][i].to(dev)


def load_normals(split, dev):
    meta = json.loads((TEACHER / f"{split}_meta.json").read_text())["series"]
    coarse = np.load(TEACHER / f"{split}_coarse.npy", mmap_mode="r")
    zc = np.load(TEACHER / f"{split}_z.npy", mmap_mode="r")
    sel = pe.teacher_plan(split)
    tok = torch.empty((len(sel), 21, 15, 15, 896), dtype=torch.float16, device=dev)
    zs, names = [], []
    for j, (g, s, i) in enumerate(sel):
        r0, r1 = meta[i]["rows"]
        tok[j] = torch.from_numpy(np.asarray(coarse[r0:r1])).to(dev)
        zs.append(z_from_windows(np.asarray(zc[r0:r1], np.float64)))
        names.append(f"{g}_{s}")
    return Bank(tok, zs, [None] * len(sel), names)


def load_events(split, dev):
    meta = json.loads((DATA / "events_meta.json").read_text())
    idx = [m["index"] for m in meta if m["split"] == split]
    toks = np.load(DATA / "events_tokens.npy", mmap_mode="r")
    zs = np.load(DATA / "events_z.npy")
    tok = torch.stack([torch.from_numpy(np.asarray(toks[i])) for i in idx]).to(dev)
    masks, z = [], []
    for i in idx:
        m = np.zeros(pe.T, bool)
        for e in meta[i]["labels"]["events"]:
            m[e["start"]:e["end"]] = True
        masks.append(m)
        z.append(zs[i])
    return Bank(tok, z, masks, [f"E{meta[i]['event_id']}" for i in idx])


def run_series(model, bank, i, kind, arm, dev, with_grad):
    x = bank.tok[i].to(torch.float32).reshape(21, 225, 896)
    g = ad.tok_guide(bank.guide(kind, i, dev))
    base = None
    if arm == "NUMONLY":
        base = x.median(dim=0, keepdim=True).values.median(dim=1, keepdim=True).values.expand_as(x)
        x = torch.zeros_like(x)
    delta = model.delta(x, g)
    xp = (x if base is None else base) + delta
    return xp, delta


@torch.no_grad()
def val_ap(model, ev_bank, kind, arm, dev):
    aps = []
    for i in range(len(ev_bank.names)):
        xp, _ = run_series(model, ev_bank, i, kind, arm, dev, False)
        s = ad.p_scores(xp).cpu().numpy()
        aps.append(ev.ap_tieaware(ev_bank.masks[i], s))
    return float(np.mean(aps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=list(ARM_GUIDE))
    ap.add_argument("seed", type=int)
    ap.add_argument("out", type=Path)
    ap.add_argument("--smoke", type=int, default=0)
    a = ap.parse_args()
    dev = "cuda"
    kind = ARM_GUIDE[a.arm]
    a.out.mkdir(parents=True, exist_ok=True)
    seed = 20261201 + a.seed
    torch.manual_seed(seed)
    tr_n, tr_e = load_normals("train", dev), load_events("train", dev)
    va_e = load_events("val", dev)
    for b in (tr_n, tr_e, va_e):
        b.build_guides(("MORLET", "STFT", "RAWD"))
    model = ad.Adapter(din=(G.GUIDE_DIM[kind] if kind else 4 * G.SUB), hid=CFG["hid"], use_tok=(a.arm != "NUMONLY"), zero_init=(a.arm != "NUMONLY")).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["wd"])
    steps = a.smoke or CFG["max_steps"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: CFG["lr_min_frac"] + (1 - CFG["lr_min_frac"]) * 0.5 * (1 + np.cos(np.pi * min(t, steps) / steps)))
    rng = np.random.default_rng(seed)                                     # sampler depends on seed only (not on arm)
    plan = [(rng.choice(len(tr_e.names), CFG["batch_events"], replace=False), rng.choice(len(tr_n.names), CFG["batch_normals"], replace=False))
            for _ in range(steps)]
    halo_e = [torch.as_tensor(pe.halo_mask(m), device=dev) for m in tr_e.masks]
    y_e = [torch.as_tensor(m, device=dev) for m in tr_e.masks]
    log, best, best_step, bad = [], -1.0, 0, 0
    val_ap0 = val_ap(model, va_e, kind, a.arm, dev)          # reference only (== BASE_P on val for the zero-init arms); not a selection candidate
    print('val_ap step0', val_ap0, flush=True)
    best_state = None
    torch.cuda.synchronize()
    t0 = time.time()
    for step in range(steps):
        eids, nids = plan[step]
        opt.zero_grad(set_to_none=True)
        tot = {"rank": 0.0, "tail": 0.0, "delta": 0.0}
        for i in eids:
            xp, d = run_series(model, tr_e, int(i), kind, a.arm, dev, True)
            s = ad.p_scores(xp)
            lr_, ld_ = ad.rank_loss(s, y_e[int(i)], halo_e[int(i)], CFG["kappa"]), ad.delta_penalty(d, tr_e.tok[int(i)].to(torch.float32).reshape(21, 225, 896))
            ((lr_ + CFG["w_delta"] * ld_) / (len(eids) + len(nids))).backward()
            tot["rank"] += float(lr_); tot["delta"] += float(ld_)
        for i in nids:
            xp, d = run_series(model, tr_n, int(i), kind, a.arm, dev, True)
            s = ad.p_scores(xp)
            lt_ = ad.tail_loss(s)
            ld_ = ad.delta_penalty(d, tr_n.tok[int(i)].to(torch.float32).reshape(21, 225, 896))
            ((CFG["w_tail"] * lt_ + CFG["w_delta"] * ld_) / (len(eids) + len(nids))).backward()
            tot["tail"] += float(lt_); tot["delta"] += float(ld_)
        opt.step(); sched.step()
        rec = dict(step=step + 1, rank=tot["rank"] / len(eids), tail=tot["tail"] / len(nids), delta=tot["delta"] / (len(eids) + len(nids)))
        if (step + 1) % CFG["eval_every"] == 0 or step + 1 == steps:
            v = val_ap(model, va_e, kind, a.arm, dev)
            rec["val_ap"] = v
            if v > best:
                best, best_step, bad = v, step + 1, 0
                best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
            else:
                bad += 1
        log.append(rec)
        if step % 10 == 0 or "val_ap" in rec:
            print(rec, flush=True)
        if bad >= CFG["patience"] and not a.smoke:
            print("early stop", step + 1, flush=True)
            break
        torch.cuda.synchronize()
        if time.time() - t0 > CFG["wall_cap_s"] and not a.smoke:
            print("wall cap", flush=True)
            break
    torch.cuda.synchronize()
    gpu_s = time.time() - t0
    # initial (step 0) val AP reference is NOT computed (would be BASE_P); keep best step
    if best_state is None:
        best_state, best_step = {k: t.detach().clone() for k, t in model.state_dict().items()}, len(log)
    ck = a.out / f"{a.arm}_s{a.seed}.pt"
    torch.save(best_state, ck)
    led = dict(arm=a.arm, seed=a.seed, guide=kind, params=model.n_params(), flops_per_series_fwd=model.flops_per_series(),
               steps_run=len(log), best_step=best_step, best_val_ap=best, val_ap_step0=val_ap0, gpu_busy_seconds=gpu_s, smoke=a.smoke, cfg=CFG,
               checkpoint_sha256=hashlib.sha256(ck.read_bytes()).hexdigest(), torch=torch.__version__, device=torch.cuda.get_device_name())
    (a.out / f"{a.arm}_s{a.seed}.json").write_text(json.dumps(dict(ledger=led, log=log), indent=1))
    print("DONE", led, flush=True)


if __name__ == "__main__":
    main()
