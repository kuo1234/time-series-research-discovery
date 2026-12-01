"""P3 readout-aligned training (P3_PROTOCOL §4).  Identical to P2 A4 (EB objective, family-balanced sampling, view common-mode removal,
normal-geometry preservation, VAL_BAL selection, same data/seeds/hyper-parameters/max steps) EXCEPT that every readout-dependent term uses
the inference LMP readout (lmp_torch, parity-tested against the sealed scorer) instead of the P-scale surrogate:
  rank loss and tail loss on LMP point scores; geometry preservation on the three per-scale patch maps (L, M, P) of normal series;
  VAL_BAL computed on LMP scores.
usage: python p3_train.py R4 <seed> <out_dir> [--smoke N]"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

import adapter as ad
import guides as G
import lmp_torch as LT
import p2_lib as L
import pilot_events as pe
import train as p1

CFG = dict(p1.CFG, w_geo=1.0, local_r=L.LOCAL_R, val="VAL_BAL[LMP]", readout="LMP", wall_cap_s=1500.0)


def geo_maps(m_adapt, m_base):
    out = 0.0
    for s in ("L", "M", "P"):
        b = m_base[s]
        q = torch.quantile(b.flatten().float(), torch.tensor([0.1, 0.9], device=b.device))
        sc = (q[1] - q[0]).clamp_min(1e-8)
        out = out + (((m_adapt[s].float() - b.float()) / sc) ** 2).mean()
    return out / 3


def delta_of(model, x, zero):
    return L.centre_views(model.delta(x, zero))


@torch.no_grad()
def val_score(model, va, vmeta, zero):
    S = []
    for i in range(len(va.names)):
        x = va.tok[i].to(torch.float32).reshape(21, 225, 896)
        S.append(LT.readout(x + delta_of(model, x, zero)).cpu().numpy())
    return L.val_bal(S, [m["labels"] for m in vmeta], [m["family"] for m in vmeta])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=["R4"])
    ap.add_argument("seed", type=int)
    ap.add_argument("out", type=Path)
    ap.add_argument("--smoke", type=int, default=0)
    a = ap.parse_args()
    dev = "cuda"
    a.out.mkdir(parents=True, exist_ok=True)
    seed = 20261201 + a.seed
    torch.manual_seed(seed)
    meta = json.loads((p1.DATA / "events_meta.json").read_text())
    tmeta = [m for m in meta if m["split"] == "train"]
    vmeta = [m for m in meta if m["split"] == "val"]
    tr_n, tr_e, va_e = p1.load_normals("train", dev), p1.load_events("train", dev), p1.load_events("val", dev)
    model = ad.Adapter(din=4 * G.SUB, hid=CFG["hid"]).to(dev)
    zero = ad.tok_guide(torch.zeros(21, 15, 4 * G.SUB, device=dev))
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["wd"])
    steps = a.smoke or CFG["max_steps"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: CFG["lr_min_frac"] + (1 - CFG["lr_min_frac"]) * 0.5 * (1 + np.cos(np.pi * min(t, steps) / steps)))
    rng = np.random.default_rng(seed)                     # identical family-balanced sampler to P2 EB arms
    fam_idx = {f: [i for i, m in enumerate(tmeta) if m["family"] == f] for f in L.FAMILIES}
    plan = [(np.array([rng.choice(fam_idx[f]) for f in L.FAMILIES]), rng.choice(len(tr_n.names), CFG["batch_normals"], replace=False))
            for _ in range(steps)]
    sets_e = [[tuple(torch.as_tensor(v, device=dev) for v in t) for t in L.event_index_sets(m["labels"])] for m in tmeta]
    with torch.no_grad():
        m_base = [{k: v.detach() for k, v in LT.scale_maps(tr_n.tok[i].to(torch.float32).reshape(21, 225, 896)).items()} for i in range(len(tr_n.names))]
    v0, v0f = val_score(model, va_e, vmeta, zero)
    print("val step0", v0, v0f, flush=True)
    best, best_step, bad, best_state, log = -1.0, 0, 0, None, []
    torch.cuda.synchronize()
    t0 = time.time()
    for step in range(steps):
        eids, nids = plan[step]
        opt.zero_grad(set_to_none=True)
        tot = {"rank": 0.0, "tail": 0.0, "delta": 0.0, "geo": 0.0}
        nb = len(eids) + len(nids)
        for i in map(int, eids):
            x = tr_e.tok[i].to(torch.float32).reshape(21, 225, 896)
            d = delta_of(model, x, zero)
            s = LT.readout(x + d)
            lr_, ld_ = L.eb_rank_loss(s, sets_e[i], CFG["kappa"]), ad.delta_penalty(d, x)
            ((lr_ + CFG["w_delta"] * ld_) / nb).backward()
            tot["rank"] += float(lr_.detach()); tot["delta"] += float(ld_.detach())
        for i in map(int, nids):
            x = tr_n.tok[i].to(torch.float32).reshape(21, 225, 896)
            d = delta_of(model, x, zero)
            xp = x + d
            maps = LT.scale_maps(xp)
            s = LT.readout(xp, maps=maps)
            lt_, ld_, lg_ = ad.tail_loss(s), ad.delta_penalty(d, x), geo_maps(maps, m_base[i])
            ((CFG["w_tail"] * lt_ + CFG["w_delta"] * ld_ + CFG["w_geo"] * lg_) / nb).backward()
            tot["tail"] += float(lt_.detach()); tot["delta"] += float(ld_.detach()); tot["geo"] += float(lg_.detach())
        opt.step(); sched.step()
        rec = dict(step=step + 1, rank=tot["rank"] / len(eids), tail=tot["tail"] / len(nids), delta=tot["delta"] / nb, geo=tot["geo"] / len(nids))
        if (step + 1) % CFG["eval_every"] == 0 or step + 1 == steps:
            v, vf = val_score(model, va_e, vmeta, zero)
            rec["val"], rec["val_fam"] = v, vf
            if v > best:
                best, best_step, bad = v, step + 1, 0
                best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
            else:
                bad += 1
        log.append(rec)
        if step % 10 == 0 or "val" in rec:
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
    if best_state is None:
        best_state, best_step = {k: t.detach().clone() for k, t in model.state_dict().items()}, len(log)
    ck = a.out / f"{a.arm}_s{a.seed}.pt"
    torch.save(best_state, ck)
    led = dict(arm=a.arm, seed=a.seed, params=model.n_params(), steps_run=len(log), best_step=best_step, best_val=best, val_step0=v0, val_step0_fam=v0f,
               gpu_busy_seconds=gpu_s, smoke=a.smoke, cfg=CFG, checkpoint_sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),
               torch=torch.__version__, device=torch.cuda.get_device_name())
    (a.out / f"{a.arm}_s{a.seed}.json").write_text(json.dumps(dict(ledger=led, log=log), indent=1))
    print("DONE", led, flush=True)


if __name__ == "__main__":
    main()
