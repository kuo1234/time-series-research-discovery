"""Build + encode the P3 confirmation set H3 (P3_PROTOCOL §5).  Run on kuo (GPU) ONLY after the P3 candidates are frozen.
usage: python p3_heldout.py <out_dir> [--dry]
H3D: i94_fixture AR2/SEAS/RWS, new seeds 202612996001-004 (12 bases) x 9 conditions incl. benign BEN_LVL/BEN_AMP
H3F: frequency_fixture generator, new namespace + seeds 202612997001-012 (12 bases) x {N0,N1,BURST,FREQ,PHASE}
H3X (stored as set H3F, cond FREQX): frequency extrapolation on the SAME H3F bases (shares their N0/N1 for LOBO thresholds): FREQX = the H3F FREQ packet with a subtler carrier ratio
     U(1.15, 1.25) (fixture 1.38-1.53; training FQT ratio 1.8-3.0), same normal packet, same support, event component RMS matched.
Budget: (108 + 60 + 12) x 21 = 3,780 images."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import adapter as ad
import i96_core as core
import i94_fixture as fx
import p2_heldout as p2h
import lmp_torch as LT
from i96_core import pl

HOME = Path.home()
H3D_SEEDS = tuple(range(202612996001, 202612996005))
H3F_SEEDS = tuple(range(202612997001, 202612997013))
H3F_NS = "i98:r2:frequency-pairs:heldout-p3:v1"
H3D_SPLIT = "R2P3_HOLD"
H3D_CONDS = (("N0", None, None, None), ("N1", None, None, None), ("BEN_LVL", None, None, None), ("BEN_AMP", None, None, None),
             ("W", "SPIKE4_a0.4", None, None), ("W", "SHIFT32_a0.4", None, None),
             ("WS", "SPIKE4_a0.4", "SHIFT128_a3", "NEAR"), ("WS", "SHIFT32_a0.4", "SPIKE4_a5", "NEAR"), ("WS", "SPIKE4_a0.4", "SPIKE4_a5", "FAR"))
FREQX_RATIO = (1.15, 1.25)
N_IMAGES = (len(H3D_SEEDS) * 3 * len(H3D_CONDS) + len(H3F_SEEDS) * 6) * 21


def check_seeds():
    used = set(s for r in p2h.USED_SEED_RANGES for s in r) | set(p2h.H1_SEEDS) | set(p2h.H2_SEEDS)
    new = set(H3D_SEEDS) | set(H3F_SEEDS)
    assert not new & used and not set(H3D_SEEDS) & set(H3F_SEEDS)


def h3d_cases():
    out, k = [], 0
    for s in H3D_SEEDS:
        for gen in fx.GENERATORS:
            b = fx.make_base(gen, s, k, H3D_SPLIT)
            k += 1
            for kind, w, st, p in H3D_CONDS:
                r = fx.build(b, kind, weak=w, strong=st, pos=p)
                out.append(dict(set="H3D", base=b.name, cond=r["name"], x=np.asarray(r["x"], float), labels=r["labels"]))
    return out


def h3f_cases():
    sys.path.insert(0, str(HOME / "i98_r2" / "code"))
    import frequency_fixture as ff
    ff.SEED_NAMESPACE, ff.BASE_SEEDS = H3F_NS, H3F_SEEDS
    out = []
    for r in ff.cases():
        out.append(dict(set="H3F", base=r["base"].replace("I98F_", "H3F_"), cond=r["cond"], x=np.asarray(r["x"], float), labels=r["labels"]))
    # FREQX: rebuild the N0 FREQ packet with a subtler ratio
    for seed in H3F_SEEDS:
        background, packets = ff._normal_draw(seed, "N0")
        n0 = background.copy()
        for st, en, normal, _, _ in packets.values():
            n0[st:en] += normal
        st, en, normal, event, params = packets["FREQ"]
        g = ff._rng(seed, "N0:FREQ")                       # replay the packet draws to recover carrier angle and period
        angle, period = g.uniform(0, 2 * np.pi), g.uniform(17.0, 22.0)
        assert abs(period - params["normal_period"]) < 1e-12
        ratio = ff._rng(seed, "FREQX:ratio").uniform(*FREQX_RATIO)
        w = en - st
        t = np.arange(w)
        taper = np.sin(np.pi * t / (w - 1)) ** 2
        taper[[0, -1]] = 0.0
        carrier = np.sin(ratio * 2 * np.pi * t / period + angle)
        comp = taper * (carrier - np.average(carrier, weights=taper))
        comp = comp * ff._rms(event) / ff._rms(comp)
        x = n0.copy()
        x[st:en] = background[st:en] + comp
        out.append(dict(set="H3F", base=f"H3F_{seed}", cond="FREQX", x=x, ratio=ratio,
                        labels={"T": 1440, "kind": "anomalous", "events": [{"id": "freqx0", "cls": "weak", "start": st, "end": en}]}))
    return out


def all_cases():
    return h3d_cases() + h3f_cases()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    check_seeds()
    t_all = time.time()
    cases = all_cases()
    assert len(cases) * 21 == N_IMAGES == 3780, (len(cases), N_IMAGES)
    shas = [p2h.raw_sha(c["x"]) for c in cases]
    assert len(set(shas)) == len(shas)
    print(len(cases), "series", N_IMAGES, "images", flush=True)
    if a.dry:
        return
    import score_pilot as sp
    (a.out / "tokens").mkdir(parents=True, exist_ok=True)
    enc = core.Encoder(sp.WEIGHTS, device="cuda", bs=64)
    plan, base_scores, gpu_s = [], {}, 0.0
    for i, c in enumerate(cases):
        z = pl.Own()(c["x"])
        imgs = np.stack([pl.draw(z[s:s + core.WIN], s) for s in core.STARTS60])
        torch.cuda.synchronize(); t0 = time.time()
        t = enc.tokens(imgs)[12]
        torch.cuda.synchronize(); gpu_s += time.time() - t0
        assert tuple(t.shape) == (21, 15, 15, 896) and t.isfinite().all()
        tok = t.float().cpu().numpy()
        name = f"{c['set']}_{c['base']}_{c['cond'].replace('|', '+')}"
        np.save(a.out / "tokens" / f"{name}.npy", tok)
        key = f"{c['set']}|{c['base']}|{c['cond']}"
        x = torch.from_numpy(tok).reshape(21, 225, 896).cuda().double()
        base_scores[key + "::BASE_LMP"] = LT.readout(x).cpu().numpy()
        plan.append(dict(index=i, set=c["set"], base=c["base"], cond=c["cond"], token_file=f"tokens/{name}.npy", raw_sha256=p2h.raw_sha(c["x"]),
                         z_sha256=p2h.raw_sha(z), img_sha256=p2h.sha(imgs.tobytes()),
                         token_sha256=p2h.sha((a.out / "tokens" / f"{name}.npy").read_bytes()), labels=c["labels"],
                         **({"freqx_ratio": c["ratio"]} if "ratio" in c else {})))
        if i % 20 == 0:
            print(i, key, round(gpu_s, 1), flush=True)
    assert enc.n_images == N_IMAGES
    np.savez_compressed(a.out / "base_scores.npz", **base_scores)
    (a.out / "plan.json").write_text(json.dumps(dict(h3d_seeds=H3D_SEEDS, h3f_seeds=H3F_SEEDS, h3f_namespace=H3F_NS, h3d_split=H3D_SPLIT,
                                                     freqx_ratio=FREQX_RATIO, cases=plan)))
    led = dict(images_encoded=enc.n_images, encode_gpu_seconds=gpu_s, process_wall_seconds=time.time() - t_all,
               device=torch.cuda.get_device_name(), base_scores_sha256=p2h.sha((a.out / "base_scores.npz").read_bytes()))
    (a.out / "encode_ledger.json").write_text(json.dumps(led, indent=1))
    print(led)


if __name__ == "__main__":
    main()
