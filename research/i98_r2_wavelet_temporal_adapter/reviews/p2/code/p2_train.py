"""Train one P2 run (arm, seed) under P2_PROTOCOL §4.  Run on kuo (GPU) with PYTHONPATH = P1 pilot code + this directory.
usage: python p2_train.py <arm A1..A6> <seed> <out_dir> [--smoke N]
Everything not listed in P2_PROTOCOL §4.3 is the P1 contract (train.py CFG), unchanged."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

import adapter as ad
import guides as G
import pilot_events as pe
import train as p1
import p2_lib as L

CFG = dict(p1.CFG, w_geo=1.0, local_r=L.LOCAL_R, val="VAL_BAL")


def make_delta(model, x, g, gp):
    d = model.delta(x, g)
    return L.centre_views(d) if gp else d


def guide_of(bank, kind, i, dev):
    return ad.tok_guide(bank.guide(kind, i, dev))


@torch.no_grad()
def val_score(model, va, vmeta, kind, gp, dev):
    S = []
    for i in range(len(va.names)):
        x = va.tok[i].to(torch.float32).reshape(21, 225, 896)
        S.append(ad.p_scores(x + make_delta(model, x, guide_of(va, kind, i, dev), gp)).cpu().numpy())
    return L.val_bal(S, [m["labels"] for m in vmeta], [m["family"] for m in vmeta])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=list(L.ARMS))
    ap.add_argument("seed", type=int)
    ap.add_argument("out", type=Path)
    ap.add_argument("--smoke", type=int, default=0)
    a = ap.parse_args()
    dev = "cuda"
    obj, gp, kind = L.ARMS[a.arm]
    a.out.mkdir(parents=True, exist_ok=True)
    seed = 20261201 + a.seed
    torch.manual_seed(seed)
    meta = json.loads((p1.DATA / "events_meta.json").read_text())
    tmeta = [m for m in meta if m["split"] == "train"]
    vmeta = [m for m in meta if m["split"] == "val"]
    tr_n, tr_e, va_e = p1.load_normals("train", dev), p1.load_events("train", dev), p1.load_events("val", dev)
    for b in (tr_n, tr_e, va_e):
        b.build_guides(("MORLET", "STFT"))
    din = G.GUIDE_DIM[kind] if kind else 4 * G.SUB
    model = ad.Adapter(din=din, hid=CFG["hid"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["wd"])
    steps = a.smoke or CFG["max_steps"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: CFG["lr_min_frac"] + (1 - CFG["lr_min_frac"]) * 0.5 * (1 + np.cos(np.pi * min(t, steps) / steps)))
    rng = np.random.default_rng(seed)
    if obj == "P1O":           # identical sampler to P1 train.py
        plan = [(rng.choice(len(tr_e.names), CFG["batch_events"], replace=False), rng.choice(len(tr_n.names), CFG["batch_normals"], replace=False))
                for _ in range(steps)]
    else:                      # family-balanced: one series of each family per step
        fam_idx = {f: [i for i, m in enumerate(tmeta) if m["family"] == f] for f in L.FAMILIES}
        plan = [(np.array([rng.choice(fam_idx[f]) for f in L.FAMILIES]), rng.choice(len(tr_n.names), CFG["batch_normals"], replace=False))
                for _ in range(steps)]
    y_e = [torch.as_tensor(m, device=dev) for m in tr_e.masks]
    halo_e = [torch.as_tensor(pe.halo_mask(m), device=dev) for m in tr_e.masks]
    sets_e = [[tuple(torch.as_tensor(v, device=dev) for v in t) for t in L.event_index_sets(m["labels"])] for m in tmeta]
    d_base = None
    if gp:
        with torch.no_grad():
            d_base = [L.token_dist(tr_n.tok[i].to(torch.float32).reshape(21, 225, 896)) for i in range(len(tr_n.names))]
    v0, v0f = val_score(model, va_e, vmeta, kind, gp, dev)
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
            d = make_delta(model, x, guide_of(tr_e, kind, i, dev), gp)
            s = ad.p_scores(x + d)
            lr_ = ad.rank_loss(s, y_e[i], halo_e[i], CFG["kappa"]) if obj == "P1O" else L.eb_rank_loss(s, sets_e[i], CFG["kappa"])
            ld_ = ad.delta_penalty(d, x)
            ((lr_ + CFG["w_delta"] * ld_) / nb).backward()
            tot["rank"] += float(lr_); tot["delta"] += float(ld_)
        for i in map(int, nids):
            x = tr_n.tok[i].to(torch.float32).reshape(21, 225, 896)
            d = make_delta(model, x, guide_of(tr_n, kind, i, dev), gp)
            xp = x + d
            s = ad.p_scores(xp)
            lt_ = ad.tail_loss(s)
            ld_ = ad.delta_penalty(d, x)
            loss = CFG["w_tail"] * lt_ + CFG["w_delta"] * ld_
            if gp:
                lg_ = L.geo_loss(L.token_dist(xp), d_base[i])
                loss = loss + CFG["w_geo"] * lg_
                tot["geo"] += float(lg_)
            (loss / nb).backward()
            tot["tail"] += float(lt_); tot["delta"] += float(ld_)
        opt.step(); sched.step()
        rec = dict(step=step + 1, rank=tot["rank"] / len(eids), tail=tot["tail"] / len(nids), delta=tot["delta"] / nb, geo=tot["geo"] / len(nids))
        if (step + 1) % CFG["eval_every"] == 0 or step + 1 == steps:
            v, vf = val_score(model, va_e, vmeta, kind, gp, dev)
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
    led = dict(arm=a.arm, objective=obj, gp=gp, guide=kind, seed=a.seed, params=model.n_params(), flops_per_series_fwd=model.flops_per_series(),
               steps_run=len(log), best_step=best_step, best_val=best, val_step0=v0, val_step0_fam=v0f, gpu_busy_seconds=gpu_s, smoke=a.smoke,
               cfg=CFG, checkpoint_sha256=hashlib.sha256(ck.read_bytes()).hexdigest(), torch=torch.__version__, device=torch.cuda.get_device_name())
    (a.out / f"{a.arm}_s{a.seed}.json").write_text(json.dumps(dict(ledger=led, log=log), indent=1))
    print("DONE", led, flush=True)


if __name__ == "__main__":
    main()
