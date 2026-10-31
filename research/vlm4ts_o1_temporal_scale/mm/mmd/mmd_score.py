"""MM-D GPU scorer (owner grant 2026-10-31; Reviewer 5723359640 conditional design). Label-free.
Scope (sealed): E-CONFIRM groups A3 (100), NABDEV (11), NABU (34) = 145 series; encode cap 6,917 (asserted before any encode).
Reuses the sealed MM-1 mm_score.py UNCHANGED (vit_tokens, multi_scale_aggregation, medref, pairdist, ostat, fuse).
Eligibility (label-free, immutable): T >= 240, all values finite, and every query has |V_i| >= 3 under overlap exclusion
(n_windows >= 10). Ineligible series are excluded from ALL arms and listed; no min(k,|V|) fallback exists in any arm.
Arms (one shared token cache per series): M0; AP_{k1,k3,med}_{self,ovl}; RX_{k1,k3,med}_d{0..4}.
RX (cardinality-matched random exclusion): for query i, e_i = #{j != i : |i-j| <= 3}; exclude self plus e_i windows drawn
uniformly without replacement from {j != i} (no temporal information), rng = default_rng([20261101, d, h(series), i]),
h = first 8 hex of sha256(series name). Hence |V_i^RX| = |V_i^ovl| exactly.
Gates (per series, STOP on first failure): M0 vs saved FIXED <= 1e-6; AP_k1_ovl, AP_k3_ovl, AP_k1_self, AP_k3_self,
AP_med_self, AP_med_ovl vs saved MM-2 scores <= 1e-6. Patch tokens are cached (fp32) with sha256.
Usage: python mmd_score.py <RUN> <MM2_SCORES_DIR> <OUT> <TOKDIR>   (ABSOLUTE paths; mm_score chdirs on import)"""
import sys, json, time, pathlib, hashlib
import numpy as np, pandas as pd, torch
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[3], sys.argv[3], sys.argv[2], sys.argv[4]]  # mm_score parses argv[1:4]
import mm_score as ms
RUN, OUT = ms.RUN, ms.OUT; MM2 = pathlib.Path(sys.argv[4]); TOK = pathlib.Path(sys.argv[5]); assert MM2.is_absolute() and TOK.is_absolute()
sys.path.insert(0, str(RUN / "e_confirm_scripts")); import ec_sets
GROUPS = ("A3", "NABDEV", "NABU"); CAP = 6917; ND = 5; SEED = 20261101; OVL = 3
def img_path(G, ds, f):
    base = RUN / "VLM4TS" if G in ("A3", "NABDEV") else RUN / "e_confirm" / "VLM4TS"
    return base / "results" / ds / f / f"{f}_line_img.npy"
def eligible(G, ds, f):
    x = pd.read_csv(ec_sets.data_dir(RUN, G) / f"{f}.csv")["value"].to_numpy(float); n = int(np.load(img_path(G, ds, f), mmap_mode="r").shape[0])
    why = [w for w, bad in (("T<240", len(x) < 240), ("non_finite", not np.all(np.isfinite(x))), ("n_windows<10", n < 10)) if bad]
    return n, why
def rx_sets(n, f, d):
    h = int(hashlib.sha256(f.encode()).hexdigest()[:8], 16); out = []
    for i in range(n):
        others = [j for j in range(n) if j != i]; e = sum(1 for j in others if abs(i - j) <= OVL)
        g = np.random.default_rng([SEED, d, h, i]); drop = set(g.choice(others, size=e, replace=False).tolist()) if e else set()
        out.append([j for j in others if j not in drop])
    return out
def main():
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True); TOK.mkdir(parents=True, exist_ok=True)
    claim = RUN / "mmd.claim"
    if claim.exists(): print("MMD_ALREADY_RUN"); sys.exit(2)
    scope, excl = [], []
    for G in GROUPS:
        for ds, f in ec_sets.members(RUN, G):
            n, why = eligible(G, ds, f); (excl.append(dict(group=G, series=f, reasons=why)) if why else scope.append((G, ds, f, n)))
    total = sum(s[3] for s in scope)
    (OUT / "scope.json").write_text(json.dumps({"n_series": len(scope), "encodes": total, "cap": CAP, "excluded": excl,
                                                 "series": [dict(group=a, dataset=b, series=c, windows=d) for a, b, c, d in scope]}, indent=1))
    print("SCOPE", len(scope), total, "excluded", len(excl), flush=True)
    if total > CAP or (not excl and total != CAP): print("MMD_CAP_STOP", total); sys.exit(4)
    claim.write_text(time.strftime("%FT%TZ", time.gmtime()))
    clip = ms.CLIP_AD(model_name="ViT-B-16-plus-240", device=ms.DEV).eval(); sd = OUT / "scores"; info, gate, man = {}, {}, {}
    enc_done = 0
    for G, ds, f, n in scope:
        (sd / G).mkdir(parents=True, exist_ok=True); (TOK / G).mkdir(parents=True, exist_ok=True)
        imgs = np.load(img_path(G, ds, f), mmap_mode="r"); assert imgs.shape[0] == n
        if enc_done + n > CAP: print("MMD_CAP_STOP_MIDRUN"); sys.exit(4)
        torch.cuda.reset_peak_memory_stats(); ts = time.time()
        with torch.no_grad():
            P = ms.vit_tokens(clip.model, imgs); torch.cuda.synchronize(); te = time.time() - ts; enc_done += n
            tp = TOK / G / f"{f}.pt"; torch.save(P.cpu(), tp); man[f"{G}/{f}"] = hashlib.sha256(tp.read_bytes()).hexdigest()
            ta = time.time(); L, M, Lm, Mm = ms.multi_scale_aggregation(P, 16, ms.MASK); Z = {"L": L, "M": M, "P": P}
            ids = list(range(n)); slf = [[j for j in ids if j != i] for i in ids]; ovl = [[j for j in ids if abs(i - j) > OVL] for i in ids]
            assert min(len(v) for v in ovl) >= 3
            rxs = [rx_sets(n, f, d) for d in range(ND)]
            assert all(len(a) == len(b) for r in rxs for a, b in zip(r, ovl))
            sc = {}
            def put(name, s, v): sc.setdefault(name, {})[s] = v
            for s in ("L", "M", "P"):
                put("M0", s, ms.medref(Z[s], [ids] * n)); Dt = ms.pairdist(Z[s])
                for q in ("k1", "k3", "med"):
                    put(f"AP_{q}_self", s, ms.ostat(Dt, slf, q)); put(f"AP_{q}_ovl", s, ms.ostat(Dt, ovl, q))
                    for d in range(ND): put(f"RX_{q}_d{d}", s, ms.ostat(Dt, rxs[d], q))
                del Dt
            Am = {"L": ms.member(Lm), "M": ms.member(Mm)}; arms = {a: ms.fuse(v, Am) for a, v in sc.items()}
            torch.cuda.synchronize(); tarm = time.time() - ta
        ref = np.load(ec_sets.vit_score_path(RUN, G, f)); old = np.load(MM2 / G / f"{f}.npz")
        g = {"M0_vs_FIXED": float(np.max(np.abs(arms["M0"] - ref["FIXED"])))}
        for a in ("AP_k1_ovl", "AP_k3_ovl", "AP_k1_self", "AP_k3_self", "AP_med_self", "AP_med_ovl"):
            g[f"{a}_vs_MM2"] = float(np.max(np.abs(arms[a] - old[a])))
        gate[f"{G}/{f}"] = g; np.savez(sd / G / f"{f}.npz", **arms)
        info[f"{G}/{f}"] = dict(group=G, windows=n, encode_s=round(te, 3), arms_s=round(tarm, 3), peak_gpu_mb=round(torch.cuda.max_memory_allocated() / 2**20, 1),
                                 pairwise_all_scales=int(n * (n - 1) * (225 ** 2 + 196 ** 2 + 169 ** 2)), refset_ovl_min=min(len(v) for v in ovl), refset_ovl_median=float(np.median([len(v) for v in ovl])))
        if max(g.values()) > 1e-6:
            (OUT / "gate.json").write_text(json.dumps({"pass": False, "failed": f"{G}/{f}", "series": gate}, indent=1)); print("MMD_GATE_STOP", f, g); sys.exit(7)
    (OUT / "gate.json").write_text(json.dumps({"pass": True, "n": len(gate), "max": max(max(v.values()) for v in gate.values()), "series": gate}, indent=1))
    (OUT / "info.json").write_text(json.dumps(info, indent=1)); (OUT / "token_manifest.json").write_text(json.dumps(man, indent=0))
    sm = {str(p.relative_to(OUT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(sd.rglob("*.npz"))}
    (OUT / "scores_manifest.json").write_text(json.dumps(sm, indent=0))
    print("MMD_SCORE_DONE", len(info), "encodes", enc_done, "wall", round(time.time() - t0, 1))
if __name__ == "__main__":
    main()
