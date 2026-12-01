"""Build + encode the P2 held-out confirmation sets H1/H2 (P2_PROTOCOL §5).  Run on kuo (GPU).
usage: python p2_heldout.py <out_dir> [--dry]
H1: i94_fixture generators AR2/SEAS/RWS, new seeds 202612993001-003 (9 bases) x 12 conditions
H2: frequency_fixture generator, new namespace + seeds 202612994001-012 (12 bases) x {N0,N1,BURST,FREQ,PHASE}
Writes tokens/<set>_<base>_<cond>.npy (float32 [21,15,15,896]), plan.json (raw sha256, labels, image sha), base scores
(BASE_LMP via the sealed upstream OEWK readout, BASE_P via i96 score_grid), encode ledger.  Budget asserted: 3,528 images."""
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
from i96_core import pl

HOME = Path.home()
H1_SEEDS = (202612993001, 202612993002, 202612993003)
H2_SEEDS = tuple(range(202612994001, 202612994013))
H2_NS = "i98:r2:frequency-pairs:heldout-p2:v1"
H1_SPLIT = "R2P2_HOLD"
H1_CONDS = (("N0", None, None, None), ("N1", None, None, None), ("W", "SPIKE4_a0.4", None, None), ("W", "SHIFT32_a0.4", None, None)) + tuple(
    ("WS", w, s, p) for w in ("SPIKE4_a0.4", "SHIFT32_a0.4") for s in ("SPIKE4_a5", "SHIFT128_a3") for p in ("NEAR", "FAR"))
N_IMAGES = (len(H1_SEEDS) * 3 * len(H1_CONDS) + len(H2_SEEDS) * 5) * 21
USED_SEED_RANGES = [fx.DEV_SEEDS, fx.CONFIRM_SEEDS, fx.SMOKE_SEEDS, fx.R3_SEEDS, tuple(range(202612980001, 202612980013)),
                    tuple(range(202612990101, 202612990101 + 190)), tuple(range(202612110001, 202612110401)), tuple(range(202612120001, 202612120041))]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def raw_sha(x):
    return sha(np.ascontiguousarray(x, dtype="<f8").view(np.uint8))


def check_seeds():
    used = set(s for r in USED_SEED_RANGES for s in r)
    assert not (set(H1_SEEDS) | set(H2_SEEDS)) & used
    assert not set(H1_SEEDS) & set(H2_SEEDS)


def h1_cases():
    out = []
    k = 0
    for s in H1_SEEDS:
        for gen in fx.GENERATORS:
            b = fx.make_base(gen, s, k, H1_SPLIT)
            k += 1
            for kind, w, st, p in H1_CONDS:
                r = fx.build(b, kind, weak=w, strong=st, pos=p)
                out.append(dict(set="H1", base=b.name, cond=r["name"], x=np.asarray(r["x"], float), labels=r["labels"]))
    return out


def h2_cases():
    sys.path.insert(0, str(HOME / "i98_r2" / "code"))
    import frequency_fixture as ff
    ff.SEED_NAMESPACE, ff.BASE_SEEDS = H2_NS, H2_SEEDS
    out = [dict(set="H2", base=r["base"].replace("I98F_", "H2F_"), cond=r["cond"], x=np.asarray(r["x"], float), labels=r["labels"]) for r in ff.cases()]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    check_seeds()
    t_all = time.time()
    cases = h1_cases() + h2_cases()
    assert len(cases) * 21 == N_IMAGES == 3528, (len(cases), N_IMAGES)
    shas = [raw_sha(c["x"]) for c in cases]
    assert len(set(shas)) == len(shas), "duplicate series"
    print(len(cases), "series", N_IMAGES, "images", flush=True)
    if a.dry:
        return
    (a.out / "tokens").mkdir(parents=True, exist_ok=True)
    import score_pilot as sp
    enc = core.Encoder(sp.WEIGHTS, device="cuda", bs=64)
    light = pl.ViT4TSScorer(sp.UPSTREAM, sp.WEIGHTS, device="cpu", nthreads=16)
    plan, base_scores, gpu_s, lmp_s = [], {}, 0.0, 0.0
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
        x = torch.from_numpy(tok).reshape(21, 225, 896)
        base_scores[key + "::BASE_P"] = ad.p_scores(x.cuda()).cpu().numpy()
        tl = time.time()
        base_scores[key + "::BASE_LMP"] = np.asarray(light.arms(x, None, which=("OEWK",))["OEWK"], float)
        lmp_s += time.time() - tl
        plan.append(dict(index=i, set=c["set"], base=c["base"], cond=c["cond"], token_file=f"tokens/{name}.npy", raw_sha256=raw_sha(c["x"]),
                         z_sha256=raw_sha(z), img_sha256=sha(imgs.tobytes()), token_sha256=sha((a.out / "tokens" / f"{name}.npy").read_bytes()),
                         labels=c["labels"]))
        if i % 20 == 0:
            print(i, key, round(gpu_s, 1), round(lmp_s, 1), flush=True)
    assert enc.n_images == N_IMAGES
    np.savez_compressed(a.out / "base_scores.npz", **base_scores)
    (a.out / "plan.json").write_text(json.dumps(dict(h1_seeds=H1_SEEDS, h2_seeds=H2_SEEDS, h2_namespace=H2_NS, h1_split=H1_SPLIT, cases=plan)))
    led = dict(images_encoded=enc.n_images, encode_gpu_seconds=gpu_s, base_lmp_cpu_seconds=lmp_s, process_wall_seconds=time.time() - t_all,
               device=torch.cuda.get_device_name(), weights_sha256=getattr(pl, "WEIGHTS_SHA", None),
               base_scores_sha256=sha((a.out / "base_scores.npz").read_bytes()))
    (a.out / "encode_ledger.json").write_text(json.dumps(led, indent=1))
    print(led)


if __name__ == "__main__":
    main()
