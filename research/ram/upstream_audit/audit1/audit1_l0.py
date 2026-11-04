#!/usr/bin/env python3
"""AUDIT-1 L0 runner (sealed with protocol d1). CPU only; no CLIP weights, no encode, NO LABELS.
usage: audit1_l0.py <RUN> <token_manifest.json> <rerender_root> <OUT>
  rerender_root: directory where run_audit1.sh re-rendered images with upstream preprocess.py (no anomalies.csv).
Exit codes: 0 ok | 10 TECH_BLOCKED_DATA | 11 TECH_BLOCKED_ENV | 12 TECH_BLOCKED_PROVENANCE | 13 TECH_BLOCKED_MECHANISM |
            14 INSUFFICIENT_DATA
"""
import sys, os, json, hashlib, pathlib, importlib.util, platform, time
import numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(8)
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import audit1_core as C

RUN = pathlib.Path(sys.argv[1]).resolve(); TOKMAN = json.loads(pathlib.Path(sys.argv[2]).read_text())
RR = pathlib.Path(sys.argv[3]).resolve(); OUT = pathlib.Path(sys.argv[4]).resolve(); (OUT / "series").mkdir(parents=True, exist_ok=True)
SRC = RUN / "VLM4TS" / "src"; TOK = RUN / "mmd_tokens_w240"
PIN = {"matplotlib": "3.10.7", "PIL": "12.0.0"}
W_, S_ = 240, 60; A3_EXCL_CAP = 10
log = open(OUT / "l0.log", "w")
def say(*a): print(*a, flush=True); print(*a, file=log, flush=True)
def sha(p): return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def stop(code, label, **kw):
    (OUT / "l0_stop.json").write_text(json.dumps({"label": label, **kw}, indent=1, default=str)); say("STOP", label, kw); sys.exit(code)

# upstream modules (no labels): model_utils / clip_vision helpers and evaluation_utils.align_anomaly_vector
os.chdir(SRC); sys.path.insert(0, str(SRC))
import models.model_utils as mu
from models.clip_vision import multi_scale_aggregation
from models.model_utils import patch_scale
spec = importlib.util.spec_from_file_location("eu", SRC / "evaluation" / "evaluation_utils.py"); eu = importlib.util.module_from_spec(spec); spec.loader.exec_module(eu)
sys.path.insert(0, str(RUN / "e_confirm_scripts")); import ec_sets
MASK = patch_scale(image_size=(240, 240))

import matplotlib, PIL
env = {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__, "matplotlib": matplotlib.__version__,
       "PIL": PIL.__version__, "threads": torch.get_num_threads(), "core_sha": sha(HERE / "audit1_core.py"), "l0_sha": sha(__file__),
       "upstream_model_utils_sha": sha(SRC / "models" / "model_utils.py"), "upstream_eval_utils_sha": sha(SRC / "evaluation" / "evaluation_utils.py")}
env["env_pinned"] = all(env[k] == v for k, v in PIN.items()); say("ENV", json.dumps(env))
# upstream readout == verbatim copy (guard against a modified checkout)
_t = np.random.default_rng(0).random((240, 240)).astype(np.float32)
assert np.array_equal(mu.aggregate_anomaly_map(_t, 0.25), C.aggregate_anomaly_map(_t, 0.25)), "upstream aggregate differs from verbatim copy"

def member(mask):
    m = mask.T.long(); A = torch.zeros(225, m.shape[0], dtype=torch.bool)
    for r in range(m.shape[0]): A[m[r], r] = True
    return A
def harmonic_fast(sim, A):                 # identical to sealed mm_score.harmonic_fast (FIXED isin(idx)), CPU
    inv = 1.0 / sim.double(); num = A.sum(1).double()
    den = torch.where(A.unsqueeze(0), inv.unsqueeze(1), torch.zeros((), dtype=torch.float64)).sum(-1)
    return (num / den).view(-1, 15, 15)
def medref_all(Z):                         # M0: median over ALL windows incl. the query (upstream build_memory + few_shot)
    zq = F.normalize(Z, dim=-1); mem = F.normalize(torch.median(Z, dim=0).values, dim=-1)
    return 0.5 * (1.0 - zq @ mem.T).min(dim=-1).values
def img_path(G, ds, f):                    # as in sealed mmd_score.img_path
    base = RUN / "VLM4TS" if G in ("A3", "NABDEV") else RUN / "e_confirm" / "VLM4TS"
    return base / "results" / ds / f / f"{f}_line_img.npy"
def rr_path(G, ds, f):
    base = RR / ("VLM4TS" if G in ("A3", "NABDEV") else "EC")
    return base / "results" / ds / f / f"{f}_line_img.npy"

keys = sorted(TOKMAN); assert len(keys) == 145, len(keys)
dsmap = {(G, f): ds for G in ("A3", "NABDEV", "NABU") for ds, f in ec_sets.members(RUN, G)}
# ---- P1 token sha (global stop) ----
bad = [k for k in keys if not (TOK / f"{k}.pt").exists() or sha(TOK / f"{k}.pt") != TOKMAN[k]]
if bad: stop(10, "TECH_BLOCKED_DATA", reason="token_sha", bad=bad)
say("P1 token sha OK", len(keys))
# ---- P2 re-render byte identity ----
rr_bad = {}
for k in keys:
    G, f = k.split("/"); ds = dsmap[(G, f)]; a, b = img_path(G, ds, f), rr_path(G, ds, f)
    if not a.exists() or not b.exists() or sha(a) != sha(b): rr_bad[k] = {"cached": a.exists(), "rerendered": b.exists()}
a3_bad = [k for k in rr_bad if k.startswith("A3/")]
if a3_bad:
    if not env["env_pinned"]: stop(11, "TECH_BLOCKED_ENV", n_mismatch=len(a3_bad), env=env)
    stop(12, "TECH_BLOCKED_PROVENANCE", n_mismatch=len(a3_bad), first=a3_bad[:5])
nab_excl = sorted(rr_bad); say("P2 re-render: A3 byte-identical", sum(k.startswith("A3/") for k in keys), "; NAB mismatches excluded:", len(nab_excl))
# ---- P3 per series ----
recs, excl, outman = [], {}, {}
FIX_TOL = 1e-6
for sidx, k in enumerate(keys):
    G, f = k.split("/"); ds = dsmap[(G, f)]
    if k in rr_bad: excl[k] = "rerender_mismatch"; continue
    t0 = time.time(); P = torch.load(TOK / f"{k}.pt", map_location="cpu").float(); n = P.shape[0]
    imgs = np.load(img_path(G, ds, f)); assert P.shape[1:] == (225, 896)
    if imgs.shape[0] != n: excl[k] = "window_count"; continue
    with torch.no_grad():
        L, M, Lm, Mm = multi_scale_aggregation(P, 16, MASK)
        sc = {"L": medref_all(L), "M": medref_all(M), "P": medref_all(P)}
        l2 = harmonic_fast(sc["L"], member(Lm)); m2 = harmonic_fast(sc["M"], member(Mm)); p2 = sc["P"].reshape(-1, 15, 15)
        fz = torch.nan_to_num((l2 + m2 + p2) / 3.0, nan=0.0, posinf=0.0, neginf=0.0)
        nonfinite = float((~torch.isfinite((l2 + m2 + p2) / 3.0)).float().mean())
        maps = F.interpolate(fz.unsqueeze(1), size=(240, 240), mode="bilinear").squeeze(1).numpy()
    if nonfinite > 0.01: excl[k] = f"nonfinite_{nonfinite:.4f}"; continue
    s_off_st = mu.stitch_anomaly_maps(maps, 4, 0.25)
    ref = np.load(ec_sets.vit_score_path(RUN, G, f))["FIXED"]
    par = float(np.max(np.abs(s_off_st - ref))) if ref.shape == s_off_st.shape else float("inf")
    if not par <= FIX_TOL: excl[k] = f"parity_{par:.2e}"; continue
    vo, vf, vp, vf1, vf2, st = [], [], [], [], [], {"E": [], "ov": [], "Esum": [], "white": [], "notall": [], "rough": [], "shift": [], "imgrange": []}
    for w in range(n):
        up = maps[w]; ik = C.ink(imgs[w]); ff = C.fg_frac(ik)
        el = C.eligible_mask(ff, 0.0); pm, s, ov = C.placebo_shift(el, sidx, w)
        ro = C.aggregate_anomaly_map(up, 0.25); rf, flf = C.readout_masked(up, el); rp, _ = C.readout_masked(up, pm)
        vo.append(ro); vf.append(rf); vp.append(rp)
        vf1.append(C.readout_masked(up, C.eligible_mask(ff, 1 / 255))[0]); vf2.append(C.readout_masked(up, C.eligible_mask(ff, 0.1))[0])
        E = el.sum(0); st["E"].append(E); st["ov"].append(ov); st["Esum"].append(int(E.sum())); st["shift"].append(s)
        st["white"].append(float((ik == 0).mean())); st["imgrange"].append([float(imgs[w].min()), float(imgs[w].max())])
        top = np.argsort(-up, axis=0, kind="stable")[:C.K]              # official top-60 rows per column
        st["notall"].append(float(np.mean(~np.take_along_axis(el, top, 0).all(0))))
        st["rough"].append([C.roughness(ro), C.roughness(rf), C.roughness(rp)])
    vo, vf, vp = np.array(vo), np.array(vf), np.array(vp)
    so = C.stitch_vec(vo); assert np.array_equal(so, s_off_st), f"stitch mismatch {k}"
    import pandas as pd
    x = pd.read_csv(ec_sets.data_dir(RUN, G) / f"{f}.csv")["value"].to_numpy(float); T = len(x)   # values only, no labels
    if int((T - W_) / S_) + 1 != n: excl[k] = "window_count_T"; continue                            # E-CONFIRM n convention
    al = lambda v: eu.align_anomaly_vector(v, T, W_, S_, n)
    out = {"s_off": al(so), "s_fg": al(C.stitch_vec(vf)), "s_pl": al(C.stitch_vec(vp)),
           "s_fg_t1": al(C.stitch_vec(np.array(vf1))), "s_fg_t2": al(C.stitch_vec(np.array(vf2)))}
    p = OUT / "series" / f"{G}__{f}.npz"; np.savez(p, **out); outman[k] = sha(p)
    Eall = np.concatenate(st["E"])
    recs.append({"key": k, "group": G, "series_idx": sidx, "n": n, "T": T, "parity": par, "nonfinite": nonfinite,
                 "E_median": float(np.median(Eall)), "E_share240": float(np.mean(Eall == 240)), "E_share_lt60": float(np.mean(Eall < 60)),
                 "white_median": float(np.median(st["white"])), "img_min": min(r[0] for r in st["imgrange"]), "img_max": max(r[1] for r in st["imgrange"]),
                 "notall_mean": float(np.mean(st["notall"])), "overlap_rate": float(np.sum(st["ov"]) / max(1, np.sum(st["Esum"]))),
                 "rough_off": float(np.mean([r[0] for r in st["rough"]])), "rough_fg": float(np.mean([r[1] for r in st["rough"]])),
                 "rough_pl": float(np.mean([r[2] for r in st["rough"]])), "mean_abs_fg_off": float(np.mean(np.abs(out["s_fg"] - out["s_off"]))),
                 "sec": round(time.time() - t0, 2)})
    say(k, recs[-1]["E_median"], round(par, 9), recs[-1]["sec"])
# ---- P4 exclusions / sufficiency ----
a3_ex = [k for k in excl if k.startswith("A3/")]
summary = {"env": env, "n_done": len(recs), "excluded": excl, "nab_rerender_excluded": nab_excl}
if len(a3_ex) > A3_EXCL_CAP:
    (OUT / "l0_summary.json").write_text(json.dumps(summary, indent=1)); stop(14, "INSUFFICIENT_DATA", a3_excluded=len(a3_ex))
# ---- P5 mechanism gate (A3, label-free) ----
a3 = [r for r in recs if r["group"] == "A3"]
gate = {"img_range_ok": all(r["img_min"] >= 0 and r["img_max"] <= 1 for r in a3),
        "white_median": float(np.median([r["white_median"] for r in a3])),
        "E_median": float(np.median([r["E_median"] for r in a3])),
        "notall_share": float(np.mean([r["notall_mean"] for r in a3])),
        "E_share240": float(np.mean([r["E_share240"] for r in a3])),
        "mean_abs_fg_off": float(np.mean([r["mean_abs_fg_off"] for r in a3]))}
gate["pass"] = bool(gate["img_range_ok"] and gate["white_median"] >= 0.5 and gate["E_median"] <= 200 and gate["notall_share"] >= 0.10)
summary.update(gate=gate, series=recs)
(OUT / "l0_summary.json").write_text(json.dumps(summary, indent=1, default=float))
outman["l0_summary.json"] = sha(OUT / "l0_summary.json")
(OUT / "l0_manifest.json").write_text(json.dumps(outman, indent=1, sort_keys=True))
say("GATE", json.dumps(gate)); say("L0_MANIFEST_SHA256", sha(OUT / "l0_manifest.json"))
if not gate["pass"]: stop(13, "TECH_BLOCKED_MECHANISM", gate=gate)
import resource; say("PEAK_RSS_MB", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)); say("L0_DONE")
