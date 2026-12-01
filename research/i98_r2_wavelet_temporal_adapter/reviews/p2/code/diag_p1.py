"""P2 self-audit diagnostics on the FROZEN P1 checkpoints (0 encode, 0 training).  Run on kuo (GPU) from ~/i98_adapter/pilot/code
with PYTHONPATH including this file's directory.
usage: python diag_p1.py <runs_dir> <out_dir>

D1  per-family / per-class P-readout AP on the train-generator VAL events (in-distribution) vs E1 (DEV generators): base vs adapted
D2  residual geometry: relative residual, view-common-mode energy fraction of delta, cos(x,x'), Spearman of per-token OEWK distances,
    Jaccard of the k=3 nearest reference views (reference ranking) -- on val normals, val events, E1, E2
D3  column profile of the per-token distance change (adapted - base) vs distance from the weak-event centre, inside views that contain the
    weak event and in views that do not (E1 W / WS)
D4  loss / gradient share per event class at initialisation (zero-init D: only D receives gradient) and at the frozen checkpoint
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import adapter as ad
import guides as G
import pilot_events as pe
import score_pilot as sp
import train as tr
import i94_eval as ev

DEV = "cuda"
ARMS = ("MOR", "NONE", "STFT")


def view_dist(x):
    """x [21,225,896] -> per-token per-view min cosine distance [21,225,21] (same as core.oewk before the k-th selection)"""
    z = F.normalize(x.float(), dim=-1)
    n, N, D = z.shape
    out = torch.empty(n, N, n, device=x.device)
    flat = z.reshape(n * N, D)
    for a in range(n):
        out[a] = (0.5 * (1 - (z[a] @ flat.T).view(N, n, N).amax(-1)))
    return out


def oewk_and_refs(x):
    vd = view_dist(x)
    d, refs = [], []
    for i in range(21):
        v = vd[i][:, ad.SETS[i]]
        k = min(3, v.shape[1])
        vals, idx = torch.topk(v, k, dim=1, largest=False)
        d.append(vals[:, -1])
        refs.append(torch.as_tensor(ad.SETS[i], device=x.device)[idx])
    return torch.stack(d), torch.stack(refs)                 # [21,225], [21,225,3]


def spearman(a, b):
    ra = a.argsort().argsort().float()
    rb = b.argsort().argsort().float()
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra * rb).sum() / (ra.norm() * rb.norm() + 1e-12))


def geom(x, xp, delta):
    d0, r0 = oewk_and_refs(x)
    d1, r1 = oewk_and_refs(xp)
    inter = (r0[..., :, None] == r1[..., None, :]).any(-1).float().sum(-1)
    jac = float((inter / (6 - inter)).mean())
    cm = delta.mean(dim=1, keepdim=True)
    return dict(rel=float((delta.pow(2).sum(-1) / x.pow(2).sum(-1)).mean()),
                cm_frac=float(cm.pow(2).sum(-1).mean() / delta.pow(2).sum(-1).mean().clamp_min(1e-12)),
                cos=float(F.cosine_similarity(x, xp, dim=-1).mean()),
                rho=spearman(d0.flatten(), d1.flatten()), jac=jac), d0, d1


def load_models(runs):
    out = {}
    for arm in ARMS:
        for s in range(3):
            out[(arm, s)] = sp.load_model(runs / f"{arm}_s{s}.pt", arm, DEV)
    return out


def adapt(m, arm, x, z):
    kind = sp.ARM_GUIDE[arm]
    g = torch.zeros(21, 15, 4 * G.SUB, device=DEV) if kind is None else torch.as_tensor(G.series_guide(z, kind)).to(DEV)
    with torch.no_grad():
        delta = m.delta(x, ad.tok_guide(g))
    return x + delta, delta


def local_ap(s, mask, radius=240, buffer=16):
    pos = mask
    near = pe.halo_mask(mask, radius)
    neg = near & ~pe.halo_mask(mask, buffer)
    sel = pos | neg
    return ev.ap_tieaware(pos[sel].astype(int), s[sel])


def class_masks(labels):
    out = {}
    for e in labels["events"]:
        m = np.zeros(pe.T, bool)
        m[e["start"]:e["end"]] = True
        out[e["cls"]] = out.get(e["cls"], np.zeros(pe.T, bool)) | m
    return out


def main():
    runs, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    models = load_models(runs)
    meta = json.loads((tr.DATA / "events_meta.json").read_text())
    rows_d1, rows_d2, rows_d3 = [], [], []

    # ---- val events (train generators) and val normals
    va = tr.load_events("val", DEV)
    vmeta = [m for m in meta if m["split"] == "val"]
    vn = tr.load_normals("val", DEV)
    sets = [("VAL_EV", i, va.tok[i].float().reshape(21, 225, 896), va.z[i], vmeta[i]["labels"], vmeta[i]["family"],
             vmeta[i]["spec"].get("fqt", {}).get("kind", vmeta[i]["spec"].get("weak", {}).get("name", "")))
            for i in range(len(va.names))]
    sets += [("VAL_N", i, vn.tok[i].float().reshape(21, 225, 896), vn.z[i], None, "NORMAL", vn.names[i].split("_")[0])
             for i in range(len(vn.names))]
    for c in sp.e1_cases():
        x = torch.from_numpy(c["tok"]()).float().to(DEV).reshape(21, 225, 896)
        fam = c["cond"].split("|")[0]
        sets.append(("E1", c["base"] + "|" + c["cond"], x, sp.pl.Own()(c["x"]), c["labels"], fam, c["base"].split("_")[0]))
    for c in sp.e2_cases():
        x = torch.from_numpy(c["tok"]()).float().to(DEV).reshape(21, 225, 896)
        sets.append(("E2", c["base"] + "|" + c["cond"], x, sp.pl.Own()(c["x"]), c["labels"], c["cond"], ""))

    for set_, key, x, z, labels, fam, sub in sets:
        s0 = ad.p_scores(x).cpu().numpy()
        masks = class_masks(labels) if labels else {}
        def d1row(arm, seed, s):
            r = dict(set=set_, key=str(key), fam=fam, sub=sub, arm=arm, seed=seed)
            if masks:
                allm = np.zeros(pe.T, bool)
                for m in masks.values():
                    allm |= m
                r["ap_all"] = ev.ap_tieaware(allm.astype(int), s)
                for cls, m in masks.items():
                    r[f"ap_local_{cls}"] = local_ap(s, m)
            return r
        rows_d1.append(d1row("BASE", -1, s0))
        cw = None
        if set_ == "E1" and "weak" in masks:
            idx = np.flatnonzero(masks["weak"])
            cw = int(idx.mean())
        for (arm, seed), m in models.items():
            xp, delta = adapt(m, arm, x, z)
            s1 = ad.p_scores(xp).cpu().numpy()
            rows_d1.append(d1row(arm, seed, s1))
            g, d0, dd1 = geom(x, xp, delta)
            rows_d2.append(dict(set=set_, key=str(key), fam=fam, sub=sub, arm=arm, seed=seed, **g))
            if cw is not None:
                # column-level distance change, mean over rows, per view
                dd = (dd1 - d0).view(21, 15, 15).mean(1).cpu().numpy()          # [view, col]
                base_lvl = d0.view(21, 15, 15).mean(1).cpu().numpy()
                for v, st in enumerate(ad.STARTS):
                    inside = st <= cw < st + ad.WIN
                    for c in range(15):
                        ctr = st + 16 * c + 7.5
                        rows_d3.append(dict(key=str(key), fam=fam, gen=sub, arm=arm, seed=seed, view_has_weak=int(inside),
                                            dist=abs(ctr - cw), ddist=float(dd[v, c]), d0=float(base_lvl[v, c])))
        print(set_, key, flush=True)

    import pandas as pd
    pd.DataFrame(rows_d1).to_csv(out / "d1_class_ap.csv.gz", index=False)
    pd.DataFrame(rows_d2).to_csv(out / "d2_geometry.csv.gz", index=False)
    pd.DataFrame(rows_d3).to_csv(out / "d3_column_profile.csv.gz", index=False)

    # ---- D4 loss / gradient share per event class (train events), at init (zero D) and at checkpoint
    trn = tr.load_events("train", DEV)
    tmeta = [m for m in meta if m["split"] == "train"]
    rows_d4 = []
    for arm in ("MOR", "NONE"):
        for state in ("init", "s0"):
            m = ad.Adapter(din=(G.GUIDE_DIM[sp.ARM_GUIDE[arm]] if sp.ARM_GUIDE[arm] else 4 * G.SUB)).to(DEV)
            if state != "init":
                m.load_state_dict(torch.load(runs / f"{arm}_{state}.pt", map_location=DEV))
            kind = sp.ARM_GUIDE[arm]
            for i in range(len(trn.names)):
                x = trn.tok[i].float().reshape(21, 225, 896)
                g = torch.zeros(21, 15, 4 * G.SUB, device=DEV) if kind is None else torch.as_tensor(G.series_guide(trn.z[i], kind)).to(DEV)
                lab = tmeta[i]["labels"]
                y = torch.as_tensor(trn.masks[i], device=DEV)
                halo = torch.as_tensor(pe.halo_mask(trn.masks[i]), device=DEV)
                m.zero_grad()
                s = ad.p_scores(x + m.delta(x, ad.tok_guide(g)))
                sd = s.detach()
                scale = (torch.quantile(sd, 0.9) - torch.quantile(sd, 0.1)).clamp_min(1e-8)
                neg = s[~halo]
                pair = F.softplus((neg[None, :] - s[y][:, None]) * (4.0 / scale))       # [n_pos, n_neg]
                tot = pair.mean()
                ypos = torch.nonzero(y).flatten().cpu().numpy()
                for e in lab["events"]:
                    sel = torch.as_tensor((ypos >= e["start"]) & (ypos < e["end"]), device=DEV)
                    contrib = pair[sel].sum() / pair.numel()
                    m.zero_grad()
                    contrib.backward(retain_graph=True)
                    gn = float(torch.sqrt(sum((p.grad.pow(2).sum() for p in m.parameters() if p.grad is not None))))
                    # negatives near (16..240 from the event) vs far
                    negidx = torch.nonzero(~halo).flatten().cpu().numpy()
                    dist = np.minimum(np.abs(negidx - e["start"]), np.abs(negidx - (e["end"] - 1)))
                    near = torch.as_tensor(dist <= 240, device=DEV)
                    pe_ = pair[sel]
                    rows_d4.append(dict(arm=arm, state=state, i=i, family=tmeta[i]["family"], cls=e["cls"], L=e["end"] - e["start"],
                                        n_pos=int(sel.sum()), loss_share=float(contrib / tot.clamp_min(1e-12)), grad_norm=gn,
                                        mean_pair_near=float(pe_[:, near].mean()) if near.any() else np.nan,
                                        mean_pair_far=float(pe_[:, ~near].mean()) if (~near).any() else np.nan))
            print("D4", arm, state, flush=True)
    pd.DataFrame(rows_d4).to_csv(out / "d4_loss_share.csv.gz", index=False)
    print("DONE")


if __name__ == "__main__":
    main()
