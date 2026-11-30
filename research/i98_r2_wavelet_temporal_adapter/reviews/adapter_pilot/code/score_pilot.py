"""Score the evaluation sets with the frozen checkpoints (PILOT_PROTOCOL §6).  Run on kuo AFTER the checkpoints are frozen/hashed.
usage: python score_pilot.py <runs_dir> <out_dir> [--arms MOR_s0,...] [--parity-only]
E1 = #97 P1 tokens (6 DEV bases x 24 conditions); E2 = #99 frequency fixture tokens (12 bases x 5).  Writes one npz per (arm, seed, variant):
keys '<set>|<base>|<cond>::P' (adapted-token P readout = AD_P) and '::LMP' (upstream OEWK L/M/P readout on adapted tokens = AD_LMP).
Also writes baselines.npz: BASE_LMP/BASE_P (sealed), guide-only kNN (MORLET/STFT/RAWD) and NUM_knn1_m4 (E1 only), plus a parity record."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import guides as G
import adapter as ad
import numeric_controls as nc
import i96_core as core
import i94_fixture as fx
from i96_core import pl

HOME = Path.home()
P1 = HOME / "i96_r1" / "p1" / "run"
STAGEA = HOME / "i96_r1" / "stageA"
NUMD = HOME / "i96_r1" / "numeric"
FC = HOME / "i98_r2" / "out" / "frequency_clip"
WEIGHTS = HOME / ".claude-science-scratch" / "weights" / "vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
UPSTREAM = HOME / "vlm4ts_phase_r" / "VLM4TS" / "src"
SHIFT = 120


def raw_sha(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f8").view(np.uint8)).hexdigest()


def e1_cases():
    plan = json.loads((P1 / "plan.json").read_text())["cases"]
    bases = {b.name: b for b in fx.bases("DEV")}
    cache = {}
    out = []
    for c in plan:
        b = c["base"]
        if b not in cache:
            cache[b] = fx.conditions(bases[b])
        r = cache[b][c["cond"]]
        assert raw_sha(r["x"]) == c["raw_sha256"], (b, c["cond"])
        out.append(dict(set="E1", base=b, cond=c["cond"], x=np.asarray(r["x"], float), labels=r["labels"],
                        tok=lambda i=c["index"]: np.load(P1 / "tokens" / f"{i:03d}.npz")["global"]))
    return out


def e2_cases():
    sys.path.insert(0, str(HOME / "i98_r2" / "code"))
    from frequency_fixture import cases
    plan = {(f["base"], f["cond"]): f for f in json.loads((FC / "plan.json").read_text())["fixture"]}
    out = []
    for r in cases():
        assert raw_sha(r["x"]) == plan[(r["base"], r["cond"])]["raw_sha256"]
        out.append(dict(set="E2", base=r["base"], cond=r["cond"], x=np.asarray(r["x"], float), labels=r["labels"],
                        tok=lambda b=r["base"], c=r["cond"]: np.load(FC / "tokens" / f"{b}_{c}.npy")))
    return out


def sealed(case):
    if case["set"] == "E1":
        z = np.load(STAGEA / "scores" / f"{case['base']}.npz")
        n = np.load(NUMD / "scores" / f"{case['base']}.npz")
        return z[f"BASE_LMP|{case['cond']}"], z[f"BASE_P|{case['cond']}"], n[f"NUM_knn1_m4|{case['cond']}"]
    z = np.load(FC / "scores" / f"{case['base']}.npz")
    return z[f"BASE_LMP|{case['cond']}"], z[f"BASE_P|{case['cond']}"], None


def load_model(ck, arm, dev):
    kind = ARM_GUIDE[arm]
    m = ad.Adapter(din=(G.GUIDE_DIM[kind] if kind else 4 * G.SUB), use_tok=(arm != "NUMONLY"), zero_init=(arm != "NUMONLY")).to(dev)
    m.load_state_dict(torch.load(ck, map_location=dev))
    return m.eval()


ARM_GUIDE = {"MOR": "MORLET", "STFT": "STFT", "RAWD": "RAWD", "NONE": None, "NUMONLY": "MORLET"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--parity-only", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    light = pl.ViT4TSScorer(UPSTREAM, WEIGHTS, device="cpu", nthreads=16)
    cases = e1_cases() + e2_cases()
    # (arm, seed, variant) jobs
    jobs = []
    for ckp in sorted(a.runs.glob("*_s?.pt")):
        arm, seed = ckp.stem.split("_s")
        jobs.append((arm, int(seed), "base", ckp))
        if arm == "MOR":
            jobs += [(arm, int(seed), "g0", ckp), (arm, int(seed), "gshift", ckp)]
    models = {(arm, seed): load_model(ckp, arm, dev) for arm, seed, v, ckp in jobs if v == "base"}
    base_rows, S = {}, {}
    labels = {f"{c['set']}|{c['base']}|{c['cond']}": c["labels"] for c in cases}
    (a.out / "labels.json").write_text(json.dumps(labels))
    parity = dict(lmp=[], p=[])
    t_lmp = 0.0
    n_lmp = 0
    t0 = time.time()
    for ci, c in enumerate(cases):
        key = f"{c['set']}|{c['base']}|{c['cond']}"
        tok = torch.from_numpy(c["tok"]()).float().to(dev)                       # [21,15,15,896]
        z = pl.Own()(c["x"])
        blmp, bp, num = sealed(c)
        base_rows[key + "::BASE_LMP"], base_rows[key + "::BASE_P"] = blmp, bp
        if num is not None:
            base_rows[key + "::NUM_knn1_m4"] = num
        for gname in ("MORLET", "STFT", "RAWD"):
            base_rows[key + f"::GO_{gname}"] = nc.knn_profile(G.guide_only_features(z, gname))
        # parity of the evaluation path with the sealed scores (every 12th series)
        if ci % 12 == 0:
            x = tok.reshape(21, 225, 896)
            parity["p"].append(float(np.abs(ad.p_scores(x).cpu().numpy() - bp).max()))
            parity["lmp"].append(float(np.abs(light.arms(x.cpu(), None, which=("OEWK",))["OEWK"] - blmp).max()))
        if a.parity_only:
            continue
        guides = {g: torch.as_tensor(G.series_guide(z, g)).to(dev) for g in ("MORLET", "STFT", "RAWD")}
        zsh = np.roll(z, SHIFT)
        gsh = torch.as_tensor(G.series_guide(zsh, "MORLET")).to(dev)
        xt = tok.reshape(21, 225, 896)
        for arm, seed, var, ckp in jobs:
            m = models[(arm, seed)]
            kind = ARM_GUIDE[arm]
            if kind is None or var == "g0":
                g = torch.zeros(21, 15, (G.GUIDE_DIM[kind] if kind else 4 * G.SUB), device=dev)
            elif var == "gshift":
                g = gsh
            else:
                g = guides[kind]
            with torch.no_grad():
                if arm == "NUMONLY":
                    base = xt.median(dim=0, keepdim=True).values.median(dim=1, keepdim=True).values.expand_as(xt)
                    xp = base + m.delta(torch.zeros_like(xt), ad.tok_guide(g))
                else:
                    xp = xt + m.delta(xt, ad.tok_guide(g))
                sp = ad.p_scores(xp).cpu().numpy()
            tl = time.time()
            sl = light.arms(xp.cpu(), None, which=("OEWK",))["OEWK"]
            t_lmp += time.time() - tl
            n_lmp += 1
            name = f"{arm}_s{seed}" + ("" if var == "base" else f"_{var}")
            S.setdefault(name, {})[key + "::P"] = sp
            S[name][key + "::LMP"] = np.asarray(sl, float)
        if ci % 20 == 0:
            print(ci, len(cases), round(time.time() - t0, 1), flush=True)
    np.savez_compressed(a.out / "baselines.npz", **base_rows)
    for name, d in S.items():
        np.savez_compressed(a.out / f"{name}.npz", **d)
    led = dict(n_series=len(cases), n_models=len(jobs), lmp_cpu_seconds=t_lmp, lmp_calls=n_lmp, wall_seconds=time.time() - t0,
               parity_max_abs_p=max(parity["p"]), parity_max_abs_lmp=max(parity["lmp"]), parity_n=len(parity["p"]), shift=SHIFT,
               torch=torch.__version__)
    (a.out / "score_ledger.json").write_text(json.dumps(led, indent=1))
    print(led)


if __name__ == "__main__":
    main()
