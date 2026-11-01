"""MM-D follow-up RX_far (RXF) GPU scorer (owner grant 2026-11-01: one-shot GPU patch matching, 0 encodes). Label-free.
Scope = MM-D scope.json (145 series, A3/NABDEV/NABU). Tokens are loaded from the MM-D fp32 cache ($RUN/mmd_tokens_w240) and
their sha256 must equal MM-D token_manifest.json (STOP otherwise). No CLIP model is constructed; encode count is 0 by construction.
Reuses the sealed MM-1 mm_score.py UNCHANGED (multi_scale_aggregation, pairdist, ostat, fuse, member).
Arms: AP_{k1,k3,med}_{self,ovl}, RX_{k1,k3,med}_d{0..4} (MM-D, parity only), RXF_{k1,k3,med}_d{0..4} (new; see rxf_sets.py).
Gate (per series, STOP on first failure): all AP_* and RX_* arms vs saved MM-D scores max|d| <= 1e-6.
Usage: python rxf_score.py <RUN> <MMD_OUT> <OUT> <TOKDIR>   (ABSOLUTE paths; mm_score chdirs on import)"""
import sys, json, time, pathlib, hashlib, os
import numpy as np, torch
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import rxf_sets as R
MMD = pathlib.Path(sys.argv[2]); TOK = pathlib.Path(sys.argv[4]); assert MMD.is_absolute() and TOK.is_absolute()
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[3], sys.argv[3]]  # mm_score parses argv[1:4] = RUN, E, OUT
import mm_score as ms
RUN, OUT = ms.RUN, ms.OUT; ND = 5; OVL = R.OVL
def main():
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True)
    claim = RUN / "rxf.claim"
    if claim.exists(): print("RXF_ALREADY_RUN"); sys.exit(2)
    scope = json.loads((MMD / "scope.json").read_text()); man = json.loads((MMD / "token_manifest.json").read_text())
    assert scope["n_series"] == 145 and not scope["excluded"]
    (OUT / "scope.json").write_text(json.dumps({"n_series": scope["n_series"], "encodes": 0, "source_scope": str(MMD / "scope.json")}, indent=1))
    claim.write_text(time.strftime("%FT%TZ", time.gmtime()))
    sd = OUT / "scores"; info, gate = {}, {}
    for s in scope["series"]:
        G, f, n = s["group"], s["series"], s["windows"]; (sd / G).mkdir(parents=True, exist_ok=True)
        tp = TOK / G / f"{f}.pt"; hs = hashlib.sha256(tp.read_bytes()).hexdigest()
        if hs != man[f"{G}/{f}"]: print("RXF_TOKEN_SHA_STOP", G, f); sys.exit(6)
        torch.cuda.reset_peak_memory_stats(); ta = time.time()
        with torch.no_grad():
            P = torch.load(tp).to(ms.DEV); assert P.shape[0] == n
            L, M, Lm, Mm = ms.multi_scale_aggregation(P, 16, ms.MASK); Z = {"L": L, "M": M, "P": P}
            ids = list(range(n)); slf = [[j for j in ids if j != i] for i in ids]; ovl = [[j for j in ids if abs(i - j) > OVL] for i in ids]
            rxs = [R.rx_sets(n, f, d) for d in range(ND)]; rxf = [R.rxf_sets(n, f, d) for d in range(ND)]
            for r in rxf:
                for i, V in enumerate(r):
                    assert len(V) == len(ovl[i]) and {j for j in ids if j != i and abs(i - j) <= OVL} <= set(V)
            sc = {}
            def put(name, s_, v): sc.setdefault(name, {})[s_] = v
            for s_ in ("L", "M", "P"):
                Dt = ms.pairdist(Z[s_])
                for q in ("k1", "k3", "med"):
                    put(f"AP_{q}_self", s_, ms.ostat(Dt, slf, q)); put(f"AP_{q}_ovl", s_, ms.ostat(Dt, ovl, q))
                    for d in range(ND):
                        put(f"RX_{q}_d{d}", s_, ms.ostat(Dt, rxs[d], q)); put(f"RXF_{q}_d{d}", s_, ms.ostat(Dt, rxf[d], q))
                del Dt
            Am = {"L": ms.member(Lm), "M": ms.member(Mm)}; arms = {a: ms.fuse(v, Am) for a, v in sc.items()}
            torch.cuda.synchronize(); tarm = time.time() - ta
        old = np.load(MMD / "scores" / G / f"{f}.npz")
        g = {f"{a}_vs_MMD": float(np.max(np.abs(arms[a] - old[a]))) for a in arms if not a.startswith("RXF_")}
        gate[f"{G}/{f}"] = g; np.savez(sd / G / f"{f}.npz", **arms)
        info[f"{G}/{f}"] = dict(group=G, windows=n, arms_s=round(tarm, 3), peak_gpu_mb=round(torch.cuda.max_memory_allocated() / 2**20, 1))
        if max(g.values()) > 1e-6:
            (OUT / "gate.json").write_text(json.dumps({"pass": False, "failed": f"{G}/{f}", "series": gate}, indent=1)); print("RXF_GATE_STOP", f, g); sys.exit(7)
    (OUT / "gate.json").write_text(json.dumps({"pass": True, "n": len(gate), "max": max(max(v.values()) for v in gate.values()), "series": gate}, indent=1))
    (OUT / "info.json").write_text(json.dumps(info, indent=1))
    sm = {str(p.relative_to(OUT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(sd.rglob("*.npz"))}
    (OUT / "scores_manifest.json").write_text(json.dumps(sm, indent=0))
    print("RXF_SCORE_DONE", len(info), "encodes 0 wall", round(time.time() - t0, 1))
if __name__ == "__main__":
    main()
