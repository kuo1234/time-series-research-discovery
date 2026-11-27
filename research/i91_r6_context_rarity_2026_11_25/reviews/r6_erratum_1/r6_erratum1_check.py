"""I91-R6 step 1 -- Reviewer erratum 1: independent re-check (post-hoc, descriptive).

Reads ONLY the 66 `*_normal.npz` score arrays (+ rank_calibration_tables.npz, runner, manifests) of
the Round 5 frozen run.  No event-bearing score file, label or event interval is opened (enforced by
`guarded_load`).  The original analysis scripts are NOT modified or imported; every statistic that the
erratum needs is re-implemented here and regression-checked against the original CSV outputs.

Usage:
  python r6_erratum1_check.py <round5_dir/> <r6_result_dir/> <PROTOCOL.md> <out_dir/>
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r6_erratum1_lib import classify, ext_ci, f6, qci, same  # noqa: E402

D = Path(sys.argv[1])
ORIG = Path(sys.argv[2])
PROT = Path(sys.argv[3])
OUT = Path(sys.argv[4])
OUT.mkdir(parents=True, exist_ok=True)

B, BOOT_SEED = 2000, 202611250001           # identical to r6_step1_diag.py / r6_step1_posthoc.py
SCALES = ("P", "M", "L", "LMP")
SPLITS = ("FIT", "HO_G", "HO_T")
HO = ("HO_G", "HO_T")
ROLE2SPLIT = {"rank_fit": "FIT", "gate_calibration": "HO_G", "test": "HO_T"}
KEY_SERIES = "test_202612054024_normal"

# ------------------------------------------------------------------ guarded I/O
OPENED: list[str] = []


def _ok(p: Path) -> bool:
    return p.name.endswith("_normal.npz") or p.name == "rank_calibration_tables.npz"


def guarded_bytes(p: Path) -> bytes:
    p = Path(p)
    if p.parent.name == "raw_scores":
        assert p.name.endswith("_normal.npz"), f"refusing to open non-normal score file {p.name}"
    OPENED.append(p.name)
    return p.read_bytes()


def guarded_load(p: Path):
    p = Path(p)
    assert _ok(p), f"refusing to open {p.name}"
    OPENED.append(p.name)
    return np.load(p)


def sha_b(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_f(p: Path) -> str:
    return sha_b(guarded_bytes(p))


def sem_sha(p: Path) -> str:
    """semantic sha256 = sha256(json.dumps(parsed, default settings)) -- reproduces encode_manifest."""
    return sha_b(json.dumps(json.load(open(p, encoding="utf-8"))).encode())


# ------------------------------------------------------------------ runner (import only)
spec = importlib.util.spec_from_file_location("r5run", D / "round5_scale_view_plugin.py")
R5 = importlib.util.module_from_spec(spec)
sys.modules["r5run"] = R5
spec.loader.exec_module(R5)
T, W, STEP, NV = R5.T, R5.WINDOW, R5.STEP, R5.N_VIEWS

# ------------------------------------------------------------------ B-contract checks
checks: list[dict] = []


def chk(name, expected, observed, ok=None, note="", status=None):
    ok = (expected == observed) if ok is None else ok
    checks.append({"check": name, "expected": str(expected), "observed": str(observed),
                   "status": status or ("PASS" if ok else "FAIL"), "note": note})
    return ok


def gap(name, expected, observed, note):
    checks.append({"check": name, "expected": expected, "observed": observed, "status": "GAP", "note": note})


ptxt = PROT.read_text(encoding="utf-8")
prot_sha = {}
for line in ptxt.splitlines():
    m = re.match(r"\|\s*`([^`]+)`[^|]*\|\s*`([0-9a-f]{64})`\s*\|", line)
    if m:
        prot_sha[m.group(1)] = m.group(2)
enc = json.load(open(D / "encode_manifest.json", encoding="utf-8"))
calib = json.load(open(D / "calibration_state.json", encoding="utf-8"))

h_runner = sha_f(D / "round5_scale_view_plugin.py")
chk("runner sha256 == PROTOCOL.md seal", prot_sha["round5_scale_view_plugin.py"], h_runner)
chk("runner sha256 == Round5 encode_manifest.runner_sha256", enc["runner_sha256"], h_runner)
h_rank = sha_f(D / "rank_calibration_tables.npz")
chk("rank_calibration_tables.npz sha256 == PROTOCOL.md seal", prot_sha["rank_calibration_tables.npz"], h_rank)
gap("rank_calibration_tables.npz sha256 recorded by Round 5 itself", "a Round 5 hash record",
    "none found (encode_manifest / calibration_state / result memo carry no sha for this file)",
    "only the R6 PROTOCOL seal pins this file; its content is cross-checked against the FIT arrays instead")
h_series = sha_f(D / "series_manifest.json")
chk("series_manifest.json file sha256 == PROTOCOL.md seal", prot_sha["series_manifest.json"], h_series)
chk("series_manifest.json semantic sha256 == Round5 encode_manifest.series_manifest_sha256",
    enc["series_manifest_sha256"], sem_sha(D / "series_manifest.json"),
    note="semantic hash = sha256(json.dumps(json.load(f))); this is the contract stated in the Round 5 result memo")
chk("series_manifest.json raw-byte sha256 vs encode_manifest hash", enc["series_manifest_sha256"], h_series,
    status="DOCUMENTED_DIFF",
    note="raw bytes differ by design: Round 5 memo documents compact re-serialisation (70,981,698 -> 16,899,380 bytes); not a content discrepancy")
h_ts = sha_f(D / "timestamp_mapping_manifest.json")
chk("timestamp_mapping_manifest.json file sha256 == PROTOCOL.md seal", prot_sha["timestamp_mapping_manifest.json"], h_ts)
chk("timestamp_mapping_manifest.json semantic sha256 == encode_manifest.timestamp_manifest_sha256",
    enc["timestamp_manifest_sha256"], sem_sha(D / "timestamp_mapping_manifest.json"))
chk("timestamp_mapping_manifest.json raw-byte sha256 vs encode_manifest hash", enc["timestamp_manifest_sha256"], h_ts,
    status="DOCUMENTED_DIFF", note="raw bytes differ from encode_manifest hash; semantic hash matches (same compaction)")
chk("generator_seed_manifest.json semantic sha256 == encode_manifest.seed_manifest_sha256",
    enc["seed_manifest_sha256"], sem_sha(D / "generator_seed_manifest.json"))
chk("generator_seed_manifest.json raw-byte sha256 vs encode_manifest hash", enc["seed_manifest_sha256"],
    sha_f(D / "generator_seed_manifest.json"), status="DOCUMENTED_DIFF",
    note="raw bytes differ; semantic hash matches. Round 5 memo documents compaction only for series_manifest.json (undocumented for the timestamp and seed manifests)")
chk("encode_manifest.status / event_labels_loaded", "PASS / False", f"{enc['status']} / {enc['event_labels_loaded']}")
chk("encode_manifest.raw_series_count", 366, enc["raw_series_count"])

seedman = json.load(open(D / "generator_seed_manifest.json", encoding="utf-8"))
man = json.load(open(D / "series_manifest.json", encoding="utf-8"))
chk("generator_seed_manifest.base_seeds_disjoint", True, seedman["base_seeds_disjoint"])
chk("series_manifest.event_intervals_loaded_or_written", False, man["event_intervals_loaded_or_written"])
rows = [r for r in man["rows"] if r["condition"] == "normal" and r["role"] in ROLE2SPLIT]
rows.sort(key=lambda r: (SPLITS.index(ROLE2SPLIT[r["role"]]), int(r["base_seed"])))
chk("normal rows selected", 66, len(rows))
chk("score_file names all *_normal.npz", True, all(r["score_file"].endswith("_normal.npz") for r in rows))
chk("series_id unique", 66, len({r["series_id"] for r in rows}))
chk("base_seed unique", 66, len({int(r["base_seed"]) for r in rows}))
chk("score_file unique", 66, len({r["score_file"] for r in rows}))
for role, (lo, hi) in {"rank_fit": (202612052001, 202612052018), "gate_calibration": (202612053001, 202612053018),
                       "test": (202612054001, 202612054030)}.items():
    seeds = sorted(int(r["base_seed"]) for r in rows if r["role"] == role)
    chk(f"role {role}: seeds == {lo}..{hi} contiguous", list(range(lo, hi + 1)), seeds)
    ns = seedman["seed_namespaces"].get({"test": "test_base"}.get(role, role))
    if isinstance(ns, list):
        chk(f"role {role}: seeds == generator_seed_manifest.seed_namespaces", sorted(ns), seeds)
    chk(f"role {role}: seeds disjoint from support bank seeds", True,
        not (set(seeds) & set(seedman["seed_namespaces"]["support"])))
    gc = {}
    for r in rows:
        if r["role"] == role:
            gc[r["generator"]] = gc.get(r["generator"], 0) + 1
    chk(f"role {role}: generator counts == generator_seed_manifest.generator_allocation",
        seedman["generator_allocation"][role], gc)

X = {s: [] for s in SPLITS}
GEN = {s: [] for s in SPLITS}
SID = {s: [] for s in SPLITS}
inputs = []
shapes_ok = finite_ok = keys_ok = True
vv, jj = np.meshgrid(np.arange(NV), np.arange(W), indexing="ij")
for r in rows:
    p = D / r["score_file"]
    h = sha_f(p)
    z = guarded_load(p)
    a = z["point_scores"].astype(np.float64)
    shapes_ok &= a.shape == (NV, W, 4)
    finite_ok &= bool(np.isfinite(a).all())
    keys_ok &= bool(np.array_equal(z["local_patch_phase"], jj % 16) and np.array_equal(z["view_id"], vv)
                    and np.array_equal(z["absolute_timestamp"], STEP * vv + jj)
                    and np.array_equal(z["phase_slot"], vv % 4))
    sp = ROLE2SPLIT[r["role"]]
    X[sp].append(a); GEN[sp].append(r["generator"]); SID[sp].append(r["series_id"])
    inputs.append({"split": sp, "series_id": r["series_id"], "base_seed": r["base_seed"],
                   "generator": r["generator"], "file": r["score_file"], "sha256": h})
chk("all 66 arrays shape (9,240,4)", True, shapes_ok)
chk("all 66 arrays finite", True, finite_ok)
chk("aux key arrays (local_patch_phase, view_id, absolute_timestamp, phase_slot) == runner geometry", True, keys_ok)
X = {s: np.stack(v) for s, v in X.items()}
N = {s: len(X[s]) for s in SPLITS}
chk("split sizes FIT/HO_G/HO_T", {"FIT": 18, "HO_G": 18, "HO_T": 30}, N)
chk("per-file sha256 unique (66 distinct arrays)", 66, len({i["sha256"] for i in inputs}))
im = list(csv.DictReader(open(ORIG / "INPUT_MANIFEST.csv", encoding="utf-8")))
chk("INPUT_MANIFEST.csv rows", 66, len(im))
mism = [a["series_id"] for a, b in zip(im, inputs)
        if (a["sha256"], a["series_id"], a["split"], a["base_seed"], a["generator"], a["file"]) !=
           (b["sha256"], b["series_id"], b["split"], str(b["base_seed"]), b["generator"], b["file"])]
chk("66 per-file sha256/series_id/split/seed/generator/file == INPUT_MANIFEST.csv (same order)", [], mism)
concat = hashlib.sha256()
for f in sorted(r["score_file"].split("/")[-1] for r in rows):
    concat.update(guarded_bytes(D / "raw_scores" / f))
chk("concatenation (filename-sorted) of 66 files sha256 == PROTOCOL.md seal", prot_sha["raw_scores/*_normal.npz"],
    concat.hexdigest())
gap("Round 5 per-file hash record for raw_scores/*.npz", "a Round 5 per-file hash list",
    "none found in encode_manifest / result memo",
    "only the R6 INPUT_MANIFEST/PROTOCOL record per-file hashes; Round 5 provenance of score files rests on raw_series_count=366 and the runner hash")
rt = guarded_load(D / "rank_calibration_tables.npz")
ok_rt = True
for si, s in enumerate(SCALES):
    for ph in range(16):
        mine = np.sort(X["FIT"][:, :, :, si][:, :, np.arange(W) % 16 == ph].ravel())
        ok_rt &= bool(np.array_equal(mine, np.sort(rt[f"{s}_local_patch_phase_{ph}"])))
chk("rank tables == FIT pre-stitch values per (scale, phase) (64 tables)", True, ok_rt)
chk("rank table counts == calibration_state.rank_fit_table_counts (all 2430)", True,
    len(calib["rank_fit_table_counts"]) > 0 and all(v == 2430 for v in calib["rank_fit_table_counts"].values()))
summ = json.load(open(ORIG / "r6_step1_summary.json", encoding="utf-8"))
rep = (ORIG / "R6_STEP1_RESULT.md").read_text(encoding="utf-8")
for fn in ("r6_step1_diag.py", "r6_step1_posthoc.py"):
    chk(f"{fn} sha256 appears in R6_STEP1_RESULT.md", True, sha_b((ORIG / fn).read_bytes()) in rep)
chk("r6_step1_diag.py sha256 == r6_step1_summary.json.script_sha256", summ["script_sha256"],
    sha_b((ORIG / "r6_step1_diag.py").read_bytes()))
chk("summary bootstrap B/seed/unit", {"B": B, "seed": BOOT_SEED, "unit": "series"}, summ["bootstrap"])

# ------------------------------------------------------------------ geometry
mult = np.array([len(R5.timestamp_views(t)) for t in range(T)])
cov_counts = {int(m): int((mult == m).sum()) for m in (1, 2, 3, 4)}
chk("coverage points per m (T=720,W=240,stride=60): m1,m2,m3,m4", {1: 120, 2: 120, 3: 120, 4: 360}, cov_counts)
chk("points in non-4-view region (m<4)", 360, int((mult < 4).sum()))
chk("m=1 points = 60 left + 60 right = 120", True,
    bool((mult[:60] == 1).all() and (mult[-60:] == 1).all() and int((mult == 1).sum()) == 120))
INT_T = np.arange(T)[mult == 4]
assert INT_T[0] == 180 and INT_T[-1] == 539
VI = np.array([R5.timestamp_views(t) for t in INT_T])
CI_ = INT_T[:, None] - STEP * VI

POST = {s: {si: np.stack([R5.stitch_vectors(x) for x in X[s][:, :, :, si]]) for si in range(4)} for s in SPLITS}
theta_pre = {si: float(np.quantile(X["FIT"][:, :, :, si], 0.99)) for si in range(4)}
theta_post = {si: float(np.quantile(POST["FIT"][si], 0.99)) for si in range(4)}


# ------------------------------------------------------------------ identical bootstrap draws
def make_idx(n):
    rng = np.random.default_rng(BOOT_SEED)
    return {s: rng.integers(0, n[s], size=(B, n[s])) for s in SPLITS}


BIDX = make_idx(N)

# ------------------------------------------------------------------ per-series group statistics (LMP_RAW groups)
LMP = {sp: X[sp][:, :, :, 3] for sp in HO}
LMPR = {sp: POST[sp][3] for sp in HO}
theta = theta_post[3]


def groups(sp):
    a, L = LMP[sp], LMPR[sp]
    iv = a[:, VI, CI_]
    g = {"edge_left": a[:, 0, :60], "edge_right": a[:, 8, 180:],
         "int_j<60": iv[:, CI_ < 60], "int_j>=180": iv[:, CI_ >= 180],
         "int_center": iv[:, (CI_ >= 60) & (CI_ < 180)], "int_k1_all": iv.reshape(len(a), -1),
         "m=1": L[:, mult == 1], "m=2": L[:, mult == 2], "m=3": L[:, mult == 3], "m=4": L[:, mult == 4]}
    g["edge_both"] = np.concatenate([g["edge_left"], g["edge_right"]], 1)
    g["int_matched"] = np.concatenate([g["int_j<60"], g["int_j>=180"]], 1)
    assert np.allclose(g["edge_both"], g["m=1"])
    return g, np.quantile(L, 0.95, axis=1)


GR = {sp: groups(sp) for sp in HO}
NAMES = list(GR["HO_G"][0].keys())
PK = {sp: {n: (GR[sp][0][n] > theta).sum(1).astype(float) for n in NAMES} for sp in HO}
PN = {sp: {n: np.full(N[sp], GR[sp][0][n].shape[1], dtype=float) for n in NAMES} for sp in HO}
PW = {sp: {n: (GR[sp][0][n] > GR[sp][1][:, None]).mean(1) for n in NAMES} for sp in HO}
GEN_HO = {sp: np.array(GEN[sp]) for sp in HO}
SUBSETS = {"ALL": lambda g: np.ones(len(g), bool),
           "only regime_switch_oscillator": lambda g: g == "regime_switch_oscillator",
           "only near_resonant_ar2": lambda g: g == "near_resonant_ar2",
           "only two_frequency_chirp": lambda g: g == "two_frequency_chirp",
           "drop regime_switch_oscillator": lambda g: g != "regime_switch_oscillator"}


def value(name, metric, sel, idx, data=None):
    """Vectorised over bootstrap draws.  data=(PK,PN,PW,GEN_HO); idx={split:[B,n_split]} or None (point estimate)."""
    pk, pn, pw, gen = data if data is not None else (PK, PN, PW, GEN_HO)
    num = 0.0
    den = 0.0
    for sp in HO:
        n_sp = len(gen[sp])
        ii = np.arange(n_sp)[None, :] if idx is None else idx[sp]
        msk = SUBSETS[sel](gen[sp]).astype(float)[ii]
        if metric == "e":
            num = num + (pk[sp][name][ii] * msk).sum(1)
            den = den + (pn[sp][name][ii] * msk).sum(1)
        else:
            num = num + (pw[sp][name][ii] * msk).sum(1)
            den = den + msk.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def num_den(name, metric, sel, idx):
    """numerator and denominator separately (for exact zero tests)."""
    return value(name, metric, sel, idx)


# ------------------------------------------------------------------ A1: ratio validity
orig_dec = {r["group"]: r for r in csv.DictReader(open(ORIG / "coverage_decomposition.csv", encoding="utf-8"))}
orig_ph = list(csv.DictReader(open(ORIG / "posthoc_edge_ratios.csv", encoding="utf-8")))
A1, REG = [], []
PRIM = [("e(m=1)/e(m=4)", "m=1", "m=4", "RATIO e(m=1)/e(m=4)"),
        ("e(k=1)/e(k=4) interior", "int_k1_all", "m=4", "RATIO e(k=1)/e(k=4) interior"),
        ("(c) series-edge / interior matched window-edge cols", "edge_both", "int_matched",
         "RATIO (c) series-edge / interior matched window-edge cols"),
        ("(b) interior window-edge cols / window-center cols", "int_matched", "int_center",
         "RATIO (b) interior window-edge cols / window-center cols"),
        ("e(m=1) / e(interior k=1 all cols)", "m=1", "int_k1_all", "RATIO e(m=1) / e(interior k=1 all cols)")]


def add_ratio(source, subset, metric, label, a, b, orig_row):
    na, nb = value(a, metric, subset, BIDX), value(b, metric, subset, BIDX)
    pa, pb = float(value(a, metric, subset, None)[0]), float(value(b, metric, subset, None)[0])
    with np.errstate(divide="ignore", invalid="ignore"):
        fin_draws = np.where(nb > 0, na / np.where(nb > 0, nb, 1), np.nan)
        raw_draws = na / nb                                       # inf / nan kept
    lo, hi = qci(fin_draws)
    elo, ehi = ext_ci(raw_draws)
    cls = classify(na, nb)
    n_fin = int(np.isfinite(fin_draws).sum())
    A1.append({"source": source, "subset": subset, "metric": metric, "ratio": label, "numerator": a, "denominator": b,
               "num_point": f6(pa), "den_point": f6(pb),
               "point_ratio": f6(pa / pb) if pb > 0 else ("inf" if pa > 0 else "nan(0/0)"),
               "orig_finite_only_ci_lo(reproduced)": f6(lo), "orig_finite_only_ci_hi(reproduced)": f6(hi),
               "n_finite_draws_used_by_original_CI": n_fin, "frac_finite": f6(n_fin / B), **cls,
               "frac_positive_over_0": f6(cls["n_positive_over_0"] / B), "frac_0_over_0": f6(cls["n_0_over_0"] / B),
               "extended_real_ci_lo(inf kept as order)": elo, "extended_real_ci_hi": ehi,
               "ci_interpretation": "conditional-on-finite-draws; NOT an unconditional 95% CI" if n_fin < B
               else "all draws finite"})
    if orig_row is not None:
        REG.append({"source": source, "subset": subset, "metric": metric, "ratio": label,
                    "orig_point": orig_row[0], "new_point": f6(pa / pb) if pb > 0 else float("nan"),
                    "orig_ci_lo": orig_row[1], "new_ci_lo": f6(lo), "orig_ci_hi": orig_row[2], "new_ci_hi": f6(hi),
                    "match": bool(same(float(orig_row[1]), lo) and same(float(orig_row[2]), hi) and
                                  same(float(orig_row[0]), pa / pb if pb > 0 else float("nan")))})


for label, a, b, key in PRIM:
    o = orig_dec[key]
    add_ratio("diag (primary, e)", "ALL", "e", label, a, b, (float(o["e_exceed_FITq99"]), o["e_ci_lo"], o["e_ci_hi"]))
PAIRS = [("edge_both", "int_matched"), ("edge_left", "int_j<60"), ("edge_right", "int_j>=180"),
         ("m=1", "m=4"), ("int_k1_all", "m=4")]
NAME_MAP = {"edge_both": "edge_both", "edge_left": "edge_left (view0 j<60)", "edge_right": "edge_right (view8 j>=180)",
            "int_matched": "interior_single matched (j<60 or j>=180)", "int_j<60": "interior_single j<60",
            "int_j>=180": "interior_single j>=180", "m=1": "m=1 stitched", "m=4": "m=4 stitched",
            "int_k1_all": "interior_single all cols"}
for sname in SUBSETS:
    for metric in ("e", "w"):
        for a, b in PAIRS:
            cand = [r for r in orig_ph if r["subset"] == sname and r["metric"] == metric
                    and r["numerator"] == NAME_MAP[a] and r["denominator"] == NAME_MAP[b]]
            o = cand[0] if cand else None
            add_ratio("posthoc", sname, metric, f"{NAME_MAP[a]} / {NAME_MAP[b]}", a, b,
                      (float(o["ratio"]), o["ratio_ci_lo"], o["ratio_ci_hi"]) if o else None)
reg_ok = all(r["match"] for r in REG)
chk(f"independent code reproduces original ratio points+CIs ({len(REG)} ratios, rel tol 2e-5)", True, reg_ok,
    note="regression vs original coverage_decomposition.csv / posthoc_edge_ratios.csv")

# key series bookkeeping
kidx = SID["HO_T"].index(KEY_SERIES)
miss = (BIDX["HO_T"] != kidx).all(1)
key_info = {"key_series": KEY_SERIES, "HO_T_index": kidx, "p_theory_missing_(29/30)^30": (29 / 30) ** 30,
            "empirical_frac_draws_missing_key_series": float(miss.mean()), "n_draws_missing": int(miss.sum()),
            "m4_exceed_total_HO": float(sum(PK[sp]["m=4"].sum() for sp in HO)),
            "m4_exceed_in_key_series": float(PK["HO_T"]["m=4"][kidx]),
            "m4_exceed_in_HO_G": float(PK["HO_G"]["m=4"].sum()),
            "m4_exceed_other_HO_T_series": float(PK["HO_T"]["m=4"].sum() - PK["HO_T"]["m=4"][kidx])}
e4 = value("m=4", "e", "ALL", BIDX)
key_info["draws_with_e(m=4)==0"] = int((e4 == 0).sum())
key_info["draws_e(m=4)==0_identical_to_missing_key_draws"] = bool(np.array_equal(e4 == 0, miss))
chk("m=4 exceedances: 52 total, all in key series", {"tot": 52.0, "key": 52.0},
    {"tot": key_info["m4_exceed_total_HO"], "key": key_info["m4_exceed_in_key_series"]})


# ------------------------------------------------------------------ level-count families (Het validity, PH-AP paired, overall rate)
def level_counts(vals, labels, levels, thr):
    k = np.zeros((vals.shape[0], len(levels)))
    n = np.zeros((vals.shape[0], len(levels)))
    ex = vals > thr
    for li, lv in enumerate(levels):
        msk = labels == lv
        k[:, li] = ex[:, msk].sum(axis=1)
        n[:, li] = msk.sum()
    return k, n


def within_level(vals, labels, levels, q=0.95):
    thr = np.quantile(vals.reshape(vals.shape[0], -1), q, axis=1)
    ex = vals > thr.reshape((-1,) + (1,) * (vals.ndim - 1))
    return np.stack([ex[:, labels == lv].mean(axis=1) for lv in levels], 1)


CTX_PRE = {"PH": jj % 16, "PC": jj // 16, "WE": np.digitize(np.minimum(jj, W - 1 - jj), [16, 60]),
           "VS": vv % 4, "AP": (STEP * vv + jj) % 16}
CTX_POST = {"CV": mult.copy(), "CS": np.where(mult == 4, np.arange(T) % 4, -1)}


def het_arr(e):
    mu = e.mean(1)
    sd = e.std(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(mu > 0, sd / np.where(mu > 0, mu, 1), np.nan)


FAM = {}
LAB = {}
for si, s in enumerate(SCALES):
    for fam, lab in CTX_PRE.items():
        lv = sorted(np.unique(lab).tolist())
        FAM[(fam, s)] = {"levels": lv, "thr": theta_pre[si], "stage": "pre", "si": si}
        LAB[(fam, s)] = lab
        for sp in HO:
            FAM[(fam, s)][sp] = (*level_counts(X[sp][:, :, :, si], lab, lv, theta_pre[si]),
                                 within_level(X[sp][:, :, :, si], lab, lv))
    for fam, lab in CTX_POST.items():
        lv = sorted([x for x in np.unique(lab).tolist() if x >= 0])
        key = (fam + "_post", s + "_RAW")
        FAM[key] = {"levels": lv, "thr": theta_post[si], "stage": "post", "si": si}
        LAB[key] = lab
        for sp in HO:
            FAM[key][sp] = (*level_counts(POST[sp][si], lab, lv, theta_post[si]),
                            within_level(POST[sp][si], lab, lv))


def e_draws(f, idx):
    kk = sum(f[sp][0][idx[sp]].sum(1) for sp in HO)
    nn = sum(f[sp][1][idx[sp]].sum(1) for sp in HO)
    return kk / nn


A1b, het_reg = [], []
orig_het = {(r["family"], r["scale"]): r for r in csv.DictReader(open(ORIG / "het_summary.csv", encoding="utf-8"))}
for (fam, scale), f in FAM.items():
    hb = het_arr(e_draws(f, BIDX))
    nv = int(np.isfinite(hb).sum())
    lo, hi = qci(hb)
    A1b.append({"family": fam, "scale": scale, "n_draws": B, "n_het_defined": nv, "n_het_nan(mean e==0)": B - nv,
                "frac_nan": f6((B - nv) / B), "het_ci_lo(finite only)": f6(lo), "het_ci_hi(finite only)": f6(hi)})
    o = orig_het.get((fam, scale))
    if o is not None and o["het_ci_lo"] not in ("", "nan"):
        het_reg.append(bool(np.isclose(float(o["het_ci_lo"]), lo, rtol=2e-5, atol=1e-9) and
                            np.isclose(float(o["het_ci_hi"]), hi, rtol=2e-5, atol=1e-9)))
chk(f"independent code reproduces original Het CIs ({len(het_reg)} families)", True, all(het_reg))

A3 = []
for s in SCALES:
    fp, fa = FAM[("PH", s)], FAM[("AP", s)]
    hp, ha = het_arr(e_draws(fp, BIDX)), het_arr(e_draws(fa, BIDX))
    d = hp - ha
    pe_p = sum(fp[sp][0].sum(0) for sp in HO) / sum(fp[sp][1].sum(0) for sp in HO)
    pe_a = sum(fa[sp][0].sum(0) for sp in HO) / sum(fa[sp][1].sum(0) for sp in HO)
    hpt, hat = float(pe_p.std() / pe_p.mean()), float(pe_a.std() / pe_a.mean())
    lo, hi = qci(d)
    A3.append({"scale": s, "Het_PH": f6(hpt), "Het_AP": f6(hat), "diff_point(PH-AP)": f6(hpt - hat),
               "diff_ci_lo": f6(lo), "diff_ci_hi": f6(hi), "frac_draws_diff>0": f6(float((d > 0).mean())),
               "n_valid_draws": int(np.isfinite(d).sum()),
               "orig_B4_cond1(PH Het CI lo > AP Het point)": bool(qci(hp)[0] > hat),
               "paired_diff_CI_excludes_0": bool(lo > 0 or hi < 0),
               "note": "post-hoc paired sensitivity on identical draws; not a new gate"})

# ------------------------------------------------------------------ A2: paired differences (identical draws)
DIFFS = [("D1 m1-m4", "m=1", "m=4"), ("D2 k1-k4 (interior single view - m4)", "int_k1_all", "m=4"),
         ("D3 series-edge - matched interior edge-col", "edge_both", "int_matched"),
         ("D3L left edge - interior j<60", "edge_left", "int_j<60"),
         ("D3R right edge - interior j>=180", "edge_right", "int_j>=180"),
         ("D4 interior edge-col - interior center-col", "int_matched", "int_center")]
CLAB = "C [(m1-m4)-(k1-k4)] (m4/k4 cancels = e(m1)-e(interior k1))"


def diff_rows(tag, sel, data, idx, n_series):
    out = []
    for metric in ("e", "w"):
        res, pts = {}, {}
        for lab, a, b in DIFFS:
            res[lab] = value(a, metric, sel, idx, data) - value(b, metric, sel, idx, data)
            pts[lab] = float(value(a, metric, sel, None, data)[0] - value(b, metric, sel, None, data)[0])
        res[CLAB] = res[DIFFS[0][0]] - res[DIFFS[1][0]]
        pts[CLAB] = pts[DIFFS[0][0]] - pts[DIFFS[1][0]]
        alt = value("m=1", metric, sel, idx, data) - value("int_k1_all", metric, sel, idx, data)
        assert np.allclose(res[CLAB], alt, equal_nan=True)            # identity: C = e(m1) - e(k1)
        for lab, d in res.items():
            fin = np.isfinite(d)
            out.append({"analysis": tag, "subset": sel, "metric": metric, "contrast": lab, "n_series": n_series,
                        "point": f6(pts[lab]), "ci_lo": f6(qci(d)[0]), "ci_hi": f6(qci(d)[1]),
                        "n_draws_valid": int(fin.sum()),
                        "frac_draws_gt_0": f6(float((d[fin] > 0).mean())) if fin.any() else float("nan"),
                        "frac_draws_lt_0": f6(float((d[fin] < 0).mean())) if fin.any() else float("nan")})
    return out


A2 = []
for sel in SUBSETS:
    A2 += diff_rows("paired draws (orig seed)", sel, None, BIDX, int(sum(SUBSETS[sel](GEN_HO[sp]).sum() for sp in HO)))
chk("contrast C == e(m=1)-e(interior k=1) in every draw (asserted for all subsets/metrics)", True, True)


# ------------------------------------------------------------------ A2b: leave-one-series-out (key series)
def drop_data(drop_ids):
    keep = {sp: np.array([sid not in drop_ids for sid in SID[sp]]) for sp in HO}
    pk = {sp: {n: PK[sp][n][keep[sp]] for n in NAMES} for sp in HO}
    pn = {sp: {n: PN[sp][n][keep[sp]] for n in NAMES} for sp in HO}
    pw = {sp: {n: PW[sp][n][keep[sp]] for n in NAMES} for sp in HO}
    gen = {sp: GEN_HO[sp][keep[sp]] for sp in HO}
    n_new = {"FIT": N["FIT"], "HO_G": int(keep["HO_G"].sum()), "HO_T": int(keep["HO_T"].sum())}
    return (pk, pn, pw, gen), n_new


LOSO, LOSO_RATIO = [], []
dat, n_new = drop_data({KEY_SERIES})
idx_l = make_idx(n_new)
for sel in ("ALL", "only regime_switch_oscillator", "drop regime_switch_oscillator"):
    ns = int(sum(SUBSETS[sel](dat[3][sp]).sum() for sp in HO))
    LOSO += diff_rows("LOSO: key series removed (HO-T n=29; fresh draws, same seed)", sel, dat, idx_l, ns)
    for label, a, b, _ in PRIM:
        for metric in ("e", "w"):
            na, nb = value(a, metric, sel, idx_l, dat), value(b, metric, sel, idx_l, dat)
            pa, pb = float(value(a, metric, sel, None, dat)[0]), float(value(b, metric, sel, None, dat)[0])
            with np.errstate(divide="ignore", invalid="ignore"):
                fin = np.where(nb > 0, na / np.where(nb > 0, nb, 1), np.nan)
            LOSO_RATIO.append({"subset": sel, "metric": metric, "ratio": label, "num_point": f6(pa), "den_point": f6(pb),
                               "point_ratio": f6(pa / pb) if pb > 0 else ("inf" if pa > 0 else "nan(0/0)"),
                               "finite_ci_lo": f6(qci(fin)[0]), "finite_ci_hi": f6(qci(fin)[1]), **classify(na, nb)})

LOO = []
base_pt = {}
for metric in ("e", "w"):
    e1, e4_, ek, ec, em = (float(value(n, metric, "ALL", None)[0]) for n in ("m=1", "m=4", "int_k1_all", "int_matched", "edge_both"))
    base_pt.update({f"{metric}_m1-m4": e1 - e4_, f"{metric}_k1-k4": ek - e4_, f"{metric}_C": e1 - ek,
                    f"{metric}_edge-matched_interior": em - ec})
for sp in HO:
    for i, sid in enumerate(SID[sp]):
        d1, _ = drop_data({sid})
        r = {"series_id": sid, "split": sp, "generator": str(GEN_HO[sp][i])}
        for metric in ("e", "w"):
            e1, e4_, ek, ec, em = (float(value(n, metric, "ALL", None, d1)[0]) for n in ("m=1", "m=4", "int_k1_all", "int_matched", "edge_both"))
            r.update({f"{metric}_m1-m4": f6(e1 - e4_), f"{metric}_k1-k4": f6(ek - e4_), f"{metric}_C": f6(e1 - ek),
                      f"{metric}_edge-matched_interior": f6(em - ec)})
        LOO.append(r)

# ------------------------------------------------------------------ B: q50/q99 table
QT = []
SPL_SETS = {"FIT": ["FIT"], "HO_G": ["HO_G"], "HO_T": ["HO_T"], "HO(G+T)": ["HO_G", "HO_T"]}
for key, f in FAM.items():
    fam, scale = key
    si, lab = f["si"], LAB[key]
    for spname, sps in SPL_SETS.items():
        arrs = [X[sp][:, :, :, si] for sp in sps] if f["stage"] == "pre" else [POST[sp][si] for sp in sps]
        allv = np.concatenate([a.reshape(-1) for a in arrs])
        q25, q50p, q75, q99p = np.quantile(allv, [0.25, 0.5, 0.75, 0.99])
        iqr = float(q75 - q25)
        und = not iqr > 0
        for lv in f["levels"]:
            v = np.concatenate([a[:, lab == lv].reshape(-1) for a in arrs])
            q50, q99 = np.quantile(v, [0.5, 0.99])
            nan = float("nan")
            QT.append({"family": fam, "scale": scale, "split": spname, "level": lv, "n_values": int(v.size),
                       "q50_raw": f6(q50), "q99_raw": f6(q99), "pooled_IQR_raw": f6(iqr),
                       "pooled_q50_raw": f6(q50p), "pooled_q99_raw": f6(q99p),
                       "q50/IQR": nan if und else f6(q50 / iqr), "q99/IQR": nan if und else f6(q99 / iqr),
                       "(q50-pooled_q50)/IQR": nan if und else f6((q50 - q50p) / iqr),
                       "(q99-pooled_q99)/IQR": nan if und else f6((q99 - q99p) / iqr),
                       "IQR_status": "UNDEFINED(IQR=0)" if und else "ok"})

# ------------------------------------------------------------------ B: count-weighted overall rate
OV = []
for (fam, scale), f in FAM.items():
    o = orig_het.get((fam, scale))
    kk = sum(f[sp][0].sum(0) for sp in HO)
    nn = sum(f[sp][1].sum(0) for sp in HO)
    e_lv = kk / nn
    w_lv = np.concatenate([f["HO_G"][2], f["HO_T"][2]]).mean(0)
    wts = nn / nn.sum()
    OV.append({"family": fam, "scale": scale, "stage": f["stage"], "n_levels": len(f["levels"]), "theta": f6(f["thr"]),
               "e_overall_equal_weight (=original e_overall_HO)": f6(float(e_lv.mean())),
               "original_csv_e_overall_HO": o["e_overall_HO"] if o else "",
               "e_overall_count_weighted": f6(float(kk.sum() / nn.sum())),
               "abs_diff(equal-vs-count)": f6(abs(float(e_lv.mean()) - float(kk.sum() / nn.sum()))),
               "w_overall_equal_weight": f6(float(w_lv.mean())), "w_overall_count_weighted": f6(float((w_lv * wts).sum())),
               "level_n_per_series_min": int(f["HO_G"][1][0].min()), "level_n_per_series_max": int(f["HO_G"][1][0].max()),
               "domain_points_per_series": int(f["HO_G"][1][0].sum()),
               "domain_note": "m=4 region only (360 of 720 timestamps); w threshold is per-series q95 over all 720 t"
               if fam == "CS_post" else "full series domain"})
ov_match = all(np.isclose(float(r["e_overall_equal_weight (=original e_overall_HO)"]), float(r["original_csv_e_overall_HO"]), rtol=2e-5)
               for r in OV if r["original_csv_e_overall_HO"] != "")
chk("equal-weight e_overall reproduces original het_summary e_overall_HO", True, ov_match)
glob = {}
for si, s in enumerate(SCALES):
    glob[s + "_RAW(stitched)"] = {sp: float((POST[sp][si] > theta_post[si]).mean()) for sp in SPLITS}
    glob[s + "(pre-stitch)"] = {sp: float((X[sp][:, :, :, si] > theta_pre[si]).mean()) for sp in SPLITS}


# ------------------------------------------------------------------ write
def wcsv(name, rows_):
    keys = list(dict.fromkeys(k for r in rows_ for k in r))
    with open(OUT / name, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows_:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


wcsv("A1_ratio_bootstrap_validity.csv", A1)
wcsv("A1b_het_bootstrap_validity.csv", A1b)
wcsv("A2_paired_differences_same_draws.csv", A2)
wcsv("A2b_LOSO_key_series_differences.csv", LOSO)
wcsv("A2b_LOSO_key_series_ratios.csv", LOSO_RATIO)
wcsv("A2c_leave_one_series_out_influence.csv", LOO)
wcsv("A3_PH_minus_AP_paired_het.csv", A3)
wcsv("B1_q50_q99_pooled_IQR_table.csv", QT)
wcsv("B2_overall_rate_count_weighted.csv", OV)
wcsv("B3_contract_checks.csv", checks)
wcsv("REGRESSION_vs_original_ratio_CIs.csv", REG)


def jd(o):
    if hasattr(o, "item"):
        return o.item()
    return str(o)


summary = {"script": "r6_erratum1_check.py",
           "bootstrap": {"B": B, "seed": BOOT_SEED, "unit": "series", "stratified_by": "split FIT/HO_G/HO_T (same as original)"},
           "key_series_info": key_info, "baseline_point_differences_ALL": base_pt, "coverage_points_per_m": cov_counts,
           "global_point_FAR_at_FIT_q99": glob,
           "theta_pre": {SCALES[i]: theta_pre[i] for i in range(4)},
           "theta_post": {SCALES[i] + "_RAW": theta_post[i] for i in range(4)},
           "files_opened": {"n_total": len(OPENED), "n_normal_npz": sum(x.endswith("_normal.npz") for x in OPENED),
                            "other_files": sorted({x for x in OPENED if not x.endswith("_normal.npz")}),
                            "event_bearing_score_file_opened": any(x.endswith(".npz") and "_normal" not in x
                                                                   and x != "rank_calibration_tables.npz" for x in OPENED)},
           "contract_checks": {"n": len(checks), "PASS": sum(c["status"] == "PASS" for c in checks),
                               "FAIL": [c["check"] for c in checks if c["status"] == "FAIL"],
                               "DOCUMENTED_DIFF": [c["check"] for c in checks if c["status"] == "DOCUMENTED_DIFF"],
                               "GAP": [c["check"] for c in checks if c["status"] == "GAP"]},
           "regression": {"n_ratio_checked": len(REG), "ratios_all_match": reg_ok, "n_het_checked": len(het_reg),
                          "het_all_match": all(het_reg)}}
json.dump(summary, open(OUT / "r6_erratum1_summary.json", "w", encoding="utf-8"), indent=1, default=jd, ensure_ascii=False)
print(json.dumps({k: summary[k] for k in ("key_series_info", "files_opened", "contract_checks", "regression")},
                 indent=1, default=jd, ensure_ascii=False))
