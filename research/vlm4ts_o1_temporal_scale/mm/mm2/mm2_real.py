"""MM-2 real-data scorer (label-free). Reuses the sealed MM-1 mm_score.py UNCHANGED (all_arms, vit_tokens, CLIP).
Groups/paths follow E-CONFIRM ec_sets.py: A3, NABDEV (Phase R checkout) and A4, NABU (E-CONFIRM checkout); all already read.
Per series: encode the existing w240 line images once, compute the 15 MM-1 arms, and gate M0 against the saved
E-CONFIRM/E-ALIGN FIXED vector (max|d| <= 1e-6 for EVERY series). Labels are never opened here.
Usage: python mm2_real.py <RUN> <unused> <OUT>"""
import sys, json, time, pathlib, hashlib, ast
import numpy as np, pandas as pd, torch
import mm_score as ms                       # parses argv (RUN, E, OUT), chdirs to upstream src, defines helpers
RUN, OUT = ms.RUN, ms.OUT
sys.path.insert(0, str(RUN / "e_confirm_scripts")); import ec_sets
def img_path(G, ds, f):
    base = RUN / "VLM4TS" if G in ("A3", "NABDEV") else RUN / "e_confirm" / "VLM4TS"
    return base / "results" / ds / f / f"{f}_line_img.npy"
def main():
    t0 = time.time(); sd = OUT / "scores"; sd.mkdir(parents=True, exist_ok=True)
    clip = ms.CLIP_AD(model_name="ViT-B-16-plus-240", device=ms.DEV).eval(); info, gate = {}, {}
    for G in ("A3", "NABDEV", "A4", "NABU"):
        data = ec_sets.data_dir(RUN, G); (sd / G).mkdir(exist_ok=True)
        for ds, f in ec_sets.members(RUN, G):
            imgs = np.load(img_path(G, ds, f), mmap_mode="r"); x = pd.read_csv(data / f"{f}.csv")["value"].values
            ts = time.time()
            with torch.no_grad():
                P = ms.vit_tokens(clip.model, imgs); torch.cuda.synchronize(); te = time.time() - ts
                arms, inf = ms.all_arms(P, x)
            ref = np.load(ec_sets.vit_score_path(RUN, G, f))
            d = float(np.max(np.abs(arms["M0"] - ref["FIXED"]))); gate[f"{G}/{f}"] = d
            arms["ORIG"] = ref["ORIG"]
            np.savez(sd / G / f"{f}.npz", **arms)
            inf.update(group=G, dataset=ds, windows=int(imgs.shape[0]), encode_s=round(te, 3), arms_s=round(time.time() - ts - te, 3))
            info[f"{G}/{f}"] = inf
        print(G, round(time.time() - t0, 1), flush=True)
    ok = all(v <= 1e-6 for v in gate.values())
    (OUT / "gate_real.json").write_text(json.dumps({"pass": ok, "n": len(gate), "max": max(gate.values()), "series": gate}, indent=1))
    (OUT / "real_info.json").write_text(json.dumps(info, indent=1))
    man = {str(p.relative_to(OUT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(sd.rglob("*.npz"))}
    (OUT / "scores_manifest.json").write_text(json.dumps(man, indent=0))
    print("GATE_REAL", ok, len(gate), max(gate.values()), round(time.time() - t0, 1)); sys.exit(0 if ok else 7)
if __name__ == "__main__":
    main()
