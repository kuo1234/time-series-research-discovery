#!/usr/bin/env python3
"""Replay #103 I1 fixed-renderer intervention through frozen #99 adapter checkpoints.

This script is intended to run on `kuo`, where the sealed token/checkpoint caches live.
It performs inference and CPU rescoring only: no CLIP encode, training, or CONFIRM access.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HOME = Path.home()
DEP_CODE = Path(__file__).resolve().parent / "deps"
I96 = HOME / "i96_r1" / "code_v5"
PILOT_CODE = HOME / "i98_adapter" / "pilot" / "code"
P2_CODE = HOME / "i98_adapter" / "p2" / "code"
P3_CODE = HOME / "i98_adapter" / "p3" / "code"
for _p in (str(PILOT_CODE), str(P2_CODE), str(P3_CODE), str(I96), str(I96 / "vendor_i94")):
    sys.path.append(_p)
sys.path.insert(0, str(DEP_CODE))

os.environ.setdefault("I98_CORE_DIR", str(I96))
os.environ.setdefault("TEA_I96_CODE", str(I96))
os.environ.setdefault("TEA_VLM4TS_SRC", str(HOME / "vlm4ts_phase_r" / "VLM4TS" / "src"))
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")
torch.set_num_threads(6)

import adapter as ad  # noqa: E402
import guides as G  # noqa: E402
import i94_fixture as fx  # noqa: E402
import p2_heldout as p2h  # noqa: E402
import p2_lib as p2lib  # noqa: E402
import lmp_torch as LT  # noqa: E402
import tea_core as tc  # noqa: E402
from i96_core import pl  # noqa: E402


T = 1440
STARTS = np.arange(0, 1201, 60)
WIN = 240
REGIONS = (("H1", 8, 60), ("H2", 60, 120), ("H3", 120, 240), ("FAR", 240, 10**9))
STRONGS = ("SPIKE4_a5", "BUMP64_a3", "SHIFT128_a3")
POS = ("SAME", "NEAR", "FAR")
FAR_ALPHA = 0.01
BOOT = 10_000
BOOT_SEED = 202612021001
DEV = "cuda"


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def raw_sha(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f8").view(np.uint8)).hexdigest()


def stitch(v: np.ndarray) -> np.ndarray:
    return tc.stitch(np.asarray(v, dtype=np.float64))


def partner(cond: str) -> str:
    p = cond.split("|")
    return "N0" if p[0] == "S" else f"W|{p[1]}"


def strong_partner(cond: str) -> str:
    p = cond.split("|")
    return f"S|{p[-2]}|{p[-1]}"


def labels_spans(labels: dict, cls: str) -> list[tuple[int, int]]:
    return [(int(e["start"]), int(e["end"])) for e in labels["events"] if e["cls"] == cls]


def region_masks(labels: dict) -> tuple[dict[str, np.ndarray], np.ndarray]:
    strong = labels_spans(labels, "strong")[0]
    t = np.arange(T)
    a, b = strong
    dist = np.maximum(np.maximum(a - t, t - (b - 1)), 0)
    exclude_weak = np.zeros(T, dtype=bool)
    for wa, wb in labels_spans(labels, "weak"):
        exclude_weak[max(0, wa - 8):min(T, wb + 8)] = True
    masks = {name: (dist > lo) & (dist <= hi) & ~exclude_weak for name, lo, hi in REGIONS}
    masks["HALO"] = masks["H1"] | masks["H2"] | masks["H3"]
    return masks, dist


def held_view_mask(span: tuple[int, int]) -> np.ndarray:
    a, b = span
    return np.asarray([(a < s + WIN) and (b > s) for s in STARTS], dtype=bool)


def point_views(v: np.ndarray) -> np.ndarray:
    out = np.full((len(STARTS), T), np.nan, dtype=np.float64)
    for i, s in enumerate(STARTS):
        out[i, s:s + WIN] = v[i]
    return out


def normalised_z(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)))


def bootstrap_mean(values: np.ndarray, seed: int) -> tuple[float, float]:
    x = np.asarray(values, dtype=float)
    if len(x) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = rng.choice(x, size=(BOOT, len(x)), replace=True).mean(axis=1)
    return tuple(float(v) for v in np.quantile(draws, [0.025, 0.975]))


def stable_offset(*parts) -> int:
    text = "\x1f".join(map(str, parts)).encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:4], "big") % 100_000


def put_region(rows: list, ident: dict, arr: np.ndarray, masks: dict, scale: float,
               scale_basis: str, analysis: str, quantity: str, extra: dict | None = None) -> None:
    extra = extra or {}
    for region, mask in masks.items():
        if mask.any():
            rows.append(dict(**ident, analysis=analysis, quantity=quantity, region=region,
                             scale_basis=scale_basis, value=float(np.asarray(arr)[mask].mean()), **extra))


def load_adapter(arm: str, seed: int, alpha: float, checkpoint: Path, use_guide: bool,
                 centre: bool) -> tuple[torch.nn.Module, dict]:
    model = ad.Adapter(din=64, hid=128, use_tok=True, zero_init=True).to(DEV)
    model.load_state_dict(torch.load(checkpoint, map_location=DEV))
    model.eval()
    return model, dict(arm=arm, seed=seed, alpha=alpha, use_guide=use_guide, centre=centre, checkpoint=checkpoint)


def adapt_tokens(model: torch.nn.Module, p: np.ndarray, z: np.ndarray | None,
                 alpha: float, use_guide: bool, centre: bool) -> tuple[np.ndarray, np.ndarray]:
    x = torch.as_tensor(np.asarray(p), dtype=torch.float32, device=DEV).reshape(21, 225, 896)
    if use_guide:
        assert z is not None
        g = torch.as_tensor(G.series_guide(z, "MORLET"), dtype=torch.float32, device=DEV)
    else:
        g = torch.zeros((21, 15, 64), dtype=torch.float32, device=DEV)
    gt = ad.tok_guide(g)
    with torch.no_grad():
        delta = model.delta(x, gt)
        used_delta = p2lib.centre_views(delta) if centre else delta
        applied_delta = float(alpha) * used_delta
        adapted = x + applied_delta
    return adapted.detach().cpu().numpy(), applied_delta.detach().cpu().numpy()


def score_cross(q: np.ndarray, r: np.ndarray) -> np.ndarray:
    return stitch(score_cross_window(q, r))


def score_cross_window(q: np.ndarray, r: np.ndarray) -> np.ndarray:
    q_t = torch.as_tensor(q, dtype=torch.float32).reshape(21, 225, 896)
    r_t = torch.as_tensor(r, dtype=torch.float32).reshape(21, 225, 896)
    return tc.lmp_vectors(q_t, r_t, "OEWK", "OEWK")


def own_canvas(x: np.ndarray) -> tuple[np.ndarray, object, object]:
    own = pl.Own()
    fit = own.fit(np.asarray(x, dtype=float))
    z = own.apply(np.asarray(x, dtype=float), fit)
    return np.asarray(z, dtype=float), own, fit


def parse_cache(run: Path) -> tuple[dict, dict]:
    plan = json.loads((run / "plan.json").read_text())
    manifest = json.loads((run / "cache_manifest.json").read_text())
    cases = {f"{c['base']}|{c['cond']}": c for c in plan["cases"]}
    entries = {f"{e['base']}|{e['cond']}": e for e in manifest["entries"]}
    assert cases.keys() == entries.keys()
    return cases, entries


def get_raw_fixture() -> dict[tuple[str, str], dict]:
    out = {}
    for base in fx.bases("DEV", n_per_gen=2):
        conditions = fx.conditions(base, fx.WEAK_CORE, STRONGS, fx.POS_CORE)
        for cond, item in conditions.items():
            out[(base.name, cond)] = item
    return out


def load_p1_token(run: Path, key: str, entries: dict, token_hash_rows: list) -> np.ndarray:
    entry = entries[key]
    path = run / entry["cache_path"]
    actual = sha_file(path)
    assert actual == entry["cache_sha256"], (key, actual, entry["cache_sha256"])
    token_hash_rows.append(dict(kind="P1_cache", key=key, path=str(path), sha256=actual, verified=True))
    with np.load(path) as z:
        return np.asarray(z["global"], dtype=np.float32)


def load_tilde_token(i1_dir: Path, base: str, cond: str, ledger: dict, token_hash_rows: list) -> np.ndarray:
    key = f"{base}|{cond}"
    path = i1_dir / "tokens" / f"{base}__{cond.replace('|', '~')}.npz"
    expected = ledger[key]["file_sha256"]
    actual = sha_file(path)
    assert actual == expected, (key, actual, expected)
    token_hash_rows.append(dict(kind="I1_ctilde", key=key, path=str(path), sha256=actual, verified=True))
    with np.load(path) as z:
        return np.asarray(z["global_"], dtype=np.float32)


def saved_vector(factorial: dict, tag: str, arm: str, cond: str) -> np.ndarray:
    return stitch(factorial[f"{tag}|OEWK|{arm}|{cond}"].astype(np.float64))


def weak_measure(s: np.ndarray, labels: dict) -> tuple[float, float, float]:
    (a, b), = labels_spans(labels, "weak")
    peak = float(s[max(0, a - 8):min(T, b + 8)].max())
    ring = np.zeros(T, dtype=bool)
    ring[max(0, a - 64):max(0, a - 16)] = True
    ring[min(T, b + 16):min(T, b + 64)] = True
    return peak, float(np.median(s[ring])), peak - float(np.median(s[ring]))


def load_models(ckpts: dict) -> dict:
    models = {}
    for arm, specs in ckpts.items():
        for seed, spec in enumerate(specs):
            model, cfg = load_adapter(arm, seed, spec["alpha"], spec["path"],
                                      spec["use_guide"], spec["centre"])
            models[(arm, seed)] = (model, cfg)
    return models


def run_heldout_parity(models: dict, p2_dir: Path, p3_dir: Path) -> list[dict]:
    """Check replayed adapter inference against existing #99 H1/H3 score archives."""
    out = []
    h1_cases = p2h.h1_cases()
    ws1 = next(c for c in h1_cases if c["cond"].startswith("WS|"))
    h1_plan = json.loads((p2_dir / "heldout" / "plan.json").read_text())["cases"]
    plan1 = next(p for p in h1_plan if (p["base"], p["cond"]) == (ws1["base"], ws1["cond"]))
    key1 = f"H1|{ws1['base']}|{ws1['cond']}"
    tok1 = np.load(p2_dir / "heldout" / plan1["token_file"]).astype(np.float32)
    z1 = pl.Own()(ws1["x"])
    archive_p1 = np.load(p2_dir / "scores" / "P1MOR_s0.npz")
    archive_a4 = np.load(p2_dir / "scores" / "A4_s0.npz")
    for arm, seed, archive, guide, centre, alpha in (
        ("P1_MOR", 0, archive_p1, True, False, 1.0),
        ("P2_A4_a1", 0, archive_a4, False, True, 1.0),
    ):
        model = models[(arm, seed)][0]
        z = z1 if guide else None
        xp, _ = adapt_tokens(model, tok1, z, alpha, guide, centre)
        score = score_cross(xp, xp)
        expected = np.asarray(archive[key1 + "::LMP"], dtype=float)
        rec = dict(check=f"heldout_{arm}_seed{seed}", key=key1,
                   max_abs=float(np.max(np.abs(score - expected))),
                   mean_abs=float(np.mean(np.abs(score - expected))), n=len(score))
        assert rec["max_abs"] <= 1e-5, rec
        out.append(rec)

    h3_plan = json.loads((p3_dir / "h3" / "plan.json").read_text())["cases"]
    plan3 = next(p for p in h3_plan if p["set"] == "H3D" and p["cond"].startswith("WS|"))
    key3 = f"H3D|{plan3['base']}|{plan3['cond']}"
    tok3 = np.load(p3_dir / "h3" / plan3["token_file"]).astype(np.float32)
    zero = ad.tok_guide(torch.zeros((21, 15, 64), device=DEV))
    x = torch.as_tensor(tok3, dtype=torch.float32, device=DEV).reshape(21, 225, 896)
    for arm, seed, alpha, score_file in (
        ("P3_R4_a1", 0, 1.0, "R4F_s0.npz"),
        ("P3_C1_a075", 0, 0.75, "C1_s0.npz"),
    ):
        model = models[(arm, seed)][0]
        with torch.no_grad():
            d = p2lib.centre_views(model.delta(x, zero))
            xp = (x + alpha * d).double()
            score = LT.readout(xp).cpu().numpy()
        archive = np.load(p3_dir / "h3score" / "scores" / score_file)
        expected = np.asarray(archive[key3 + "::LMP"], dtype=float)
        rec = dict(check=f"heldout_{arm}_seed{seed}", key=key3,
                   max_abs=float(np.max(np.abs(score - expected))),
                   mean_abs=float(np.mean(np.abs(score - expected))), n=len(score))
        assert rec["max_abs"] <= 1e-5, rec
        out.append(rec)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--factorial", type=Path, required=True,
                    help="copy of #103 results/i1/factorial")
    ap.add_argument("--phase1", type=Path, required=True,
                    help="copy of #103 results/factorial")
    ap.add_argument("--preflight", action="store_true",
                    help="run BASE parity, raw fixture checks, and sampled #99 held-out parity only")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tc.light(nthreads=6)

    run = HOME / "i96_r1" / "p1" / "run"
    meta_dir = HOME / "i96_r1" / "p1" / "scoring_final" / "meta"
    i1_dir = HOME / "i102" / "out" / "i1"
    pilot_runs = HOME / "i98_adapter" / "pilot" / "runs"
    p2_runs = HOME / "i98_adapter" / "p2" / "runs"
    p3_runs = HOME / "i98_adapter" / "p3" / "runs"
    p2_dir = HOME / "i98_adapter" / "p2"
    p3_dir = HOME / "i98_adapter" / "p3"

    ckpts = {
        "P1_MOR": [dict(path=pilot_runs / f"MOR_s{s}.pt", alpha=1.0, use_guide=True, centre=False) for s in range(3)],
        "P2_A4_a1": [dict(path=p2_runs / f"A4_s{s}.pt", alpha=1.0, use_guide=False, centre=True) for s in range(3)],
        "P2_A4_a075": [dict(path=p2_runs / f"A4_s{s}.pt", alpha=0.75, use_guide=False, centre=True) for s in range(3)],
        "P3_R4_a1": [dict(path=p3_runs / f"R4_s{s}.pt", alpha=1.0, use_guide=False, centre=True) for s in range(3)],
        "P3_C1_a075": [dict(path=p3_runs / f"R4_s{s}.pt", alpha=0.75, use_guide=False, centre=True) for s in range(3)],
    }
    models = load_models(ckpts)
    plan, entries = parse_cache(run)
    names = sorted({c["base"] for c in plan.values()})
    raw = get_raw_fixture()
    i1_ledger_rows = [json.loads(line) for line in (i1_dir / "ledger.jsonl").read_text().splitlines()]
    i1_ledger = {r["key"]: r for r in i1_ledger_rows}
    i1_factorial_files = {p.stem: np.load(p) for p in sorted(args.factorial.glob("*.npz"))}
    factorial_files = {p.stem: np.load(p) for p in sorted(args.phase1.glob("*.npz"))}
    metas = {b: json.loads((meta_dir / f"{b}.json").read_text()) for b in names}

    # Source/asset hashes and exact base-token parity against sealed #103 I1 vectors.
    input_hashes = []
    source_paths = [
        DEP_CODE / "adapter.py", DEP_CODE / "guides.py",
        DEP_CODE / "p2_lib.py", DEP_CODE / "p2_heldout.py", DEP_CODE / "lmp_torch.py",
        I96 / "i96_core.py", I96 / "vendor_i94" / "i94_pipeline.py",
        I96 / "vendor_i94" / "i94_fixture.py",
        run / "plan.json", run / "cache_manifest.json",
    ]
    # Add metadata and the copied #103 scorer source hashes.
    source_paths.extend(meta_dir / f"{b}.json" for b in names)
    source_paths.extend([Path(__file__), Path(__file__).with_name("tea_core.py"),
                         i1_dir / "ledger.jsonl", p3_dir / "selection.json"])
    source_paths.extend(sorted(args.factorial.glob("*.npz")))
    source_paths.extend(sorted(args.phase1.glob("*.npz")))
    for p in source_paths:
        if p.exists():
            input_hashes.append(dict(path=str(p), sha256=sha_file(p), category="source_or_manifest"))
    for arm, specs in ckpts.items():
        for seed, spec in enumerate(specs):
            input_hashes.append(dict(path=str(spec["path"]), sha256=sha_file(spec["path"]),
                                     category="checkpoint", arm=arm, seed=seed))

    parity = []
    token_hash_rows = []
    # Verify all 144 original P1 cached conditions against the #103 sealed pre-stitch vectors.
    t_parity = time.time()
    parity_skipped = []
    for key, c in sorted(plan.items()):
        base, cond = key.split("|", 1)
        expected_key = f"self|OEWK|LMP_OEWK|{cond}"
        if expected_key not in factorial_files[base].files:
            parity_skipped.append(dict(key=key, reason="no #103 Phase-1 vector"))
            continue
        p = load_p1_token(run, key, entries, token_hash_rows)
        actual = tc.lmp_vectors(torch.from_numpy(p).reshape(21, 225, 896),
                                torch.from_numpy(p).reshape(21, 225, 896), "OEWK", "OEWK")
        expected = factorial_files[base][expected_key].astype(np.float64)
        d = np.abs(actual - expected)
        parity.append(dict(check="BASE_P1_all_self", key=key, n=int(d.size),
                           max_abs=float(d.max()), mean_abs=float(d.mean())))
        assert float(d.max()) <= 1e-5, (key, float(d.max()))
    assert len(parity) == len(plan) == 144, (len(parity), len(plan))
    parity_record = dict(n_conditions=len(parity), n_skipped=len(parity_skipped),
                         max_abs=max(r["max_abs"] for r in parity),
                         mean_abs=float(np.mean([r["mean_abs"] for r in parity])),
                         seconds=float(time.time() - t_parity))

    # Rebuild raw DEV fixture and assert the exact inputs underlying every planned token.
    raw_check = []
    for key, c in sorted(plan.items()):
        base, cond = key.split("|", 1)
        item = raw[(base, cond)]
        actual = raw_sha(item["x"])
        assert actual == c["raw_sha256"], (key, actual, c["raw_sha256"])
        raw_check.append(dict(key=key, raw_sha256=actual, verified=True))
    assert len(raw_check) == 144

    if args.preflight:
        parity_extra = run_heldout_parity(models, p2_dir, p3_dir)
        pd.DataFrame(parity).to_csv(out / "BASE_P1_parity_by_condition.csv", index=False)
        pd.DataFrame(parity_skipped).to_csv(out / "BASE_P1_parity_skipped.csv", index=False)
        pd.DataFrame(parity_extra).to_csv(out / "adapter_heldout_parity.csv", index=False)
        pd.DataFrame(raw_check).to_csv(out / "verified_raw_inputs.csv", index=False)
        parity_record["adapter_heldout"] = parity_extra
        parity_record["max_abs_all_p1_conditions"] = float(max(r["max_abs"] for r in parity))
        parity_record["total_seconds"] = float(time.time() - t_parity)
        (out / "parity.json").write_text(json.dumps(parity_record, indent=2))
        print(json.dumps(parity_record, indent=2), flush=True)
        return

    # Build renderer-held guide audit; actual adapter guides follow the #99 OWN canvas contract.
    guide_audit = []
    z_own: dict[tuple[str, str], np.ndarray] = {}
    for base in names:
        for cond in metas[base]:
            if cond == "N0" or cond == "N1" or cond.startswith("W|"):
                z_own[(base, cond)] = own_canvas(raw[(base, cond)]["x"])[0]
        for cond in metas[base]:
            if cond.split("|", 1)[0] not in ("S", "WS"):
                continue
            pcond = partner(cond)
            xc = raw[(base, cond)]["x"]
            xm = raw[(base, pcond)]["x"]
            zc, own, fit = own_canvas(xc)
            zm = z_own.get((base, pcond))
            if zm is None:
                zm = own_canvas(xm)[0]
                z_own[(base, pcond)] = zm
            zt = np.asarray(own.apply(np.asarray(xm, dtype=float), fit), dtype=float)
            gc = G.series_guide(zc, "MORLET")
            gm = G.series_guide(zm, "MORLET")
            gt = G.series_guide(zt, "MORLET")
            gd = gt.astype(float) - gm.astype(float)
            guide_audit.append(dict(base=base, cond=cond, partner=pcond,
                                    guide_cminus_tilde_rms=normalised_z(gd),
                                    guide_cminus_rms=normalised_z(gm),
                                    guide_tilde_vs_partner_rel_rms=normalised_z(gd) / max(normalised_z(gm), 1e-12),
                                    guide_tilde_partner_max_abs=float(np.max(np.abs(gd))),
                                    guide_c_vs_tilde_rel_rms=normalised_z(gc.astype(float) - gt.astype(float)) /
                                    max(normalised_z(gc), 1e-12)))

    # Per-model per-seed score caches for all selected cases and the LOBO normal conditions.
    self_scores: dict[tuple[str, int, str, str], np.ndarray] = {}
    decomposition_rows, b2_rows, weak_rows, interaction_rows = [], [], [], []
    delta_rows = []
    base_iqrs = {}
    t_all = time.time()

    # BASE uses the sealed #103 factorial arrays; adapters are replayed on cached tokens.
    model_items = [("BASE", -1, None, 1.0, False, False)]
    for arm, specs in ckpts.items():
        model_items.extend((arm, s, models[(arm, s)][0], specs[s]["alpha"],
                            specs[s]["use_guide"], specs[s]["centre"]) for s in range(3))

    for base in names:
        factorial = factorial_files[base]
        i1fact = i1_factorial_files[base]
        base_n0 = saved_vector(factorial, "self", "LMP_OEWK", "N0")
        base_iqrs[base] = float(np.quantile(base_n0, .75) - np.quantile(base_n0, .25))
        assert base_iqrs[base] > 0
        event_conds = sorted(c for c in metas[base] if c.split("|", 1)[0] in ("S", "WS"))
        needed = set(event_conds) | {partner(c) for c in event_conds} | {"N0", "N1"}
        # Cache only one base at a time: avoid repeatedly reading/hashing the large sealed NPZs
        # for every adapter seed, while keeping memory bounded on the shared compute node.
        token_cache = {
            cond: load_p1_token(run, f"{base}|{cond}", entries, token_hash_rows)
            for cond in sorted(needed)
        }
        tilde_cache = {
            cond: load_tilde_token(i1_dir, base, cond, i1_ledger, token_hash_rows)
            for cond in event_conds
        }
        self_windows: dict[tuple[str, int, str], np.ndarray] = {}

        for arm, seed, model, alpha, use_guide, centre in model_items:
            # Self scores for event/partner/N0/N1, produced by the same inference rule for each side.
            adapted = {}
            deltas = {}
            if arm == "BASE":
                for cond in needed:
                    v = saved_vector(factorial, "self", "LMP_OEWK", cond)
                    self_scores[(arm, seed, base, cond)] = v
                    self_windows[(arm, seed, cond)] = factorial[
                        f"self|OEWK|LMP_OEWK|{cond}"].astype(np.float64)
            else:
                for cond in sorted(needed):
                    p = token_cache[cond]
                    z = z_own.get((base, cond))
                    if use_guide and z is None:
                        z = own_canvas(raw[(base, cond)]["x"])[0]
                        z_own[(base, cond)] = z
                    ap_tok, delta = adapt_tokens(model, p, z, alpha, use_guide, centre)
                    adapted[cond] = ap_tok
                    deltas[cond] = delta
                    v = score_cross_window(ap_tok, ap_tok)
                    self_scores[(arm, seed, base, cond)] = stitch(v)
                    self_windows[(arm, seed, cond)] = v

            for cond in event_conds:
                pcond = partner(cond)
                label = metas[base][cond]["labels"]
                masks, _ = region_masks(label)
                if arm == "BASE":
                    tag = cond.replace("|", "~")
                    # I1 factorial uses the same contract and pre-stitch float vectors.
                    scc = saved_vector(factorial, "self", "LMP_OEWK", cond)
                    spp = saved_vector(factorial, "self", "LMP_OEWK", pcond)
                    vtt = i1fact[f"i1self|LMP_OEWK|{cond}"].astype(np.float64)
                    stt = stitch(vtt)
                    sct = stitch(i1fact[f"i1xq|LMP_OEWK|{cond}"])
                    stc = stitch(i1fact[f"i1xr|LMP_OEWK|{cond}"])
                else:
                    p_c = adapted[cond]
                    # c~ is rendered with c's Own.fit applied to the c- raw series; its guide
                    # is derived from that exact held-renderer coordinate series.
                    c_raw = raw[(base, cond)]["x"]
                    minus_raw = raw[(base, pcond)]["x"]
                    _, own, fit = own_canvas(c_raw)
                    z_tilde = np.asarray(own.apply(np.asarray(minus_raw, dtype=float), fit), dtype=float)
                    p_tilde = tilde_cache[cond]
                    q_tilde, d_tilde = adapt_tokens(model, p_tilde, z_tilde if use_guide else None,
                                                    alpha, use_guide, centre)
                    # Retain raw and counterfactual adapter deltas for the context-response audit.
                    d_c = deltas[cond]
                    token_rms = .5 * (normalised_z(p_c) + normalised_z(q_tilde))
                    d_diff = d_c.astype(np.float64) - d_tilde.astype(np.float64)
                    delta_rows.append(dict(model=arm, seed=seed, base=base, cond=cond, alpha=alpha,
                                           delta_c_rms=normalised_z(d_c),
                                           delta_tilde_rms=normalised_z(d_tilde),
                                           delta_c_minus_tilde_rms=normalised_z(d_diff),
                                           delta_diff_over_input_rms=normalised_z(d_diff) / max(token_rms, 1e-12),
                                           delta_diff_over_delta_c_rms=normalised_z(d_diff) /
                                           max(normalised_z(d_c), 1e-12)))
                    scc = self_scores[(arm, seed, base, cond)]
                    spp = self_scores[(arm, seed, base, pcond)]
                    vtt = score_cross_window(q_tilde, q_tilde)
                    stt = stitch(vtt)
                    sct = score_cross(p_c, q_tilde)
                    stc = score_cross(q_tilde, p_c)

                comp = dict(orig=scc - spp, REND=stt - spp, Q=sct - stt,
                            R=stc - stt)
                comp["I"] = comp["orig"] - comp["REND"] - comp["Q"] - comp["R"]
                for basis, scale in (("base_N0_IQR", base_iqrs[base]),
                                     ("arm_N0_IQR", float(np.quantile(
                                         self_scores[(arm, seed, base, "N0")], .75) -
                                         np.quantile(self_scores[(arm, seed, base, "N0")], .25)))):
                    ident = dict(model=arm, seed=seed, base=base, cond=cond,
                                 kind=cond.split("|", 1)[0], strong=cond.split("|")[-2],
                                 pos=cond.split("|")[-1], alpha=alpha)
                    for quantity, values in comp.items():
                        put_region(decomposition_rows, ident, values / scale, masks, scale, basis,
                                   "I1", quantity)

                # B2' fixed-renderer per-view DiD (same-view, event-view vs no-event-view).
                if arm == "BASE":
                    vc = factorial[f"self|OEWK|LMP_OEWK|{cond}"].astype(float)
                    vt = vtt
                else:
                    vc = self_windows[(arm, seed, cond)]
                    vt = vtt
                strong_span = labels_spans(label, "strong")[0]
                eviews = held_view_mask(strong_span)
                cv, tv = point_views(vc), point_views(vt)
                with np.errstate(all="ignore"):
                    c_e = np.nanmean(np.where(eviews[:, None], cv, np.nan), axis=0)
                    c_n = np.nanmean(np.where(~eviews[:, None], cv, np.nan), axis=0)
                    t_e = np.nanmean(np.where(eviews[:, None], tv, np.nan), axis=0)
                    t_n = np.nanmean(np.where(~eviews[:, None], tv, np.nan), axis=0)
                for basis, scale in (("base_N0_IQR", base_iqrs[base]),
                                     ("arm_N0_IQR", float(np.quantile(
                                         self_scores[(arm, seed, base, "N0")], .75) -
                                         np.quantile(self_scores[(arm, seed, base, "N0")], .25)))):
                    did = ((c_e - c_n) - (t_e - t_n)) / scale
                    for region in ("H1", "H2", "H3", "HALO", "FAR"):
                        mask = masks[region] & np.isfinite(did)
                        if mask.any():
                            b2_rows.append(dict(model=arm, seed=seed, base=base, cond=cond,
                                                region=region, scale_basis=basis, value=float(did[mask].mean())))

                # Weak-event local peak/contrast for c,c- and all fixed-renderer 2x2 cells.
                if cond.startswith("WS|"):
                    for tag, scores in (("cc", scc), ("pp", spp), ("tt", stt), ("ct", sct), ("tc", stc)):
                        peak, ring_med, contrast = weak_measure(scores, label)
                        for basis, scale in (("base_N0_IQR", base_iqrs[base]),
                                             ("arm_N0_IQR", float(np.quantile(
                                                 self_scores[(arm, seed, base, "N0")], .75) -
                                                 np.quantile(self_scores[(arm, seed, base, "N0")], .25)))):
                            weak_rows.append(dict(model=arm, seed=seed, base=base, cond=cond,
                                                  pos=cond.split("|")[-1], seed_tag=seed,
                                                  cell=tag, metric="peak", scale_basis=basis, value=peak / scale))
                            weak_rows.append(dict(model=arm, seed=seed, base=base, cond=cond,
                                                  pos=cond.split("|")[-1], seed_tag=seed,
                                                  cell=tag, metric="ring_median", scale_basis=basis,
                                                  value=ring_med / scale))
                            weak_rows.append(dict(model=arm, seed=seed, base=base, cond=cond,
                                                  pos=cond.split("|")[-1], seed_tag=seed,
                                                  cell=tag, metric="local_contrast", scale_basis=basis,
                                                  value=contrast / scale))

                    # Interaction = (WS-S) - (W-N0), reported in weak event and its neighbourhood.
                    s_score = self_scores[(arm, seed, base, strong_partner(cond))]
                    w_score = self_scores[(arm, seed, base, pcond)]
                    n_score = self_scores[(arm, seed, base, "N0")]
                    inter = (scc - s_score) - (w_score - n_score)
                    (wa, wb), = labels_spans(label, "weak")
                    masks_i = {
                        "weak_event": np.arange(T) >= wa,
                        "weak_neighborhood_pm64": np.zeros(T, dtype=bool),
                        "weak_ring_16_64": np.zeros(T, dtype=bool),
                        "weak_peak_zone_pm8": np.zeros(T, dtype=bool),
                    }
                    masks_i["weak_event"][:] = False
                    masks_i["weak_event"][wa:wb] = True
                    masks_i["weak_neighborhood_pm64"][max(0, wa - 64):min(T, wb + 64)] = True
                    masks_i["weak_ring_16_64"][max(0, wa - 64):max(0, wa - 16)] = True
                    masks_i["weak_ring_16_64"][min(T, wb + 16):min(T, wb + 64)] = True
                    masks_i["weak_peak_zone_pm8"][max(0, wa - 8):min(T, wb + 8)] = True
                    for basis, scale in (("base_N0_IQR", base_iqrs[base]),
                                         ("arm_N0_IQR", float(np.quantile(
                                             self_scores[(arm, seed, base, "N0")], .75) -
                                             np.quantile(self_scores[(arm, seed, base, "N0")], .25)))):
                        for name, mask in masks_i.items():
                            if mask.any():
                                interaction_rows.append(dict(model=arm, seed=seed, base=base,
                                                             cond=cond, pos=cond.split("|")[-1],
                                                             scale_basis=basis, region=name,
                                                             statistic="mean", value=float(inter[mask].mean() / scale)))
                                if name in ("weak_event", "weak_peak_zone_pm8"):
                                    interaction_rows.append(dict(model=arm, seed=seed, base=base,
                                                                 cond=cond, pos=cond.split("|")[-1],
                                                                 scale_basis=basis, region=name,
                                                                 statistic="max", value=float(inter[mask].max() / scale)))

    # Per-arm LOBO thresholds and halo exceedance rates, matching tea_attr.lobo_tau (strict >).
    halo_rows = []
    all_models = sorted({m for m, _, _, _, _, _ in model_items})
    for arm in all_models:
        seeds = [-1] if arm == "BASE" else list(range(3))
        for seed in seeds:
            for held in names:
                bg = np.concatenate([
                    self_scores[(arm, seed, b, cond)]
                    for b in names if b != held for cond in ("N0", "N1")
                ])
                tau = float(np.sort(bg)[::-1][int(math.floor(FAR_ALPHA * len(bg)))])
                for cond in sorted(c for c in metas[held] if c.startswith(("S|", "WS|"))):
                    mask_map, _ = region_masks(metas[held][cond]["labels"])
                    pcond = partner(cond)
                    for state, sc in (("c_self", self_scores[(arm, seed, held, cond)]),
                                      ("partner_self", self_scores[(arm, seed, held, pcond)])):
                        for region in ("H1", "H2", "H3", "HALO"):
                            m = mask_map[region]
                            halo_rows.append(dict(model=arm, seed=seed, base=held, cond=cond,
                                                  partner=pcond, state=state, region=region, tau=tau,
                                                  n=int(m.sum()), exceed=float((sc[m] > tau).mean())))

    # Base-level summaries; bootstrap bases only, never points/windows.
    decomp = pd.DataFrame(decomposition_rows)
    base_level = (decomp.groupby(["model", "seed", "base", "analysis", "quantity", "region", "scale_basis"],
                                 dropna=False)["value"].mean().reset_index())
    summary_rows = []
    for keys, g in base_level.groupby(["model", "seed", "analysis", "quantity", "region", "scale_basis"],
                                      dropna=False):
        seed_key = int(keys[1]) if keys[1] != "mean_seed" else 555
        lo, hi = bootstrap_mean(g["value"].to_numpy(), BOOT_SEED + stable_offset(*keys))
        summary_rows.append(dict(zip(["model", "seed", "analysis", "quantity", "region", "scale_basis"], keys),
                                mean=float(g.value.mean()), lo=lo, hi=hi,
                                n_pos=int((g.value > 0).sum()), n_neg=int((g.value < 0).sum()),
                                n_base=int(g.base.nunique())))

    # Equal weight each seed within a base, then perform base-wise bootstrap.
    seedavg = (base_level.groupby(["model", "base", "analysis", "quantity", "region", "scale_basis"],
                                  dropna=False)["value"].mean().reset_index())
    for keys, g in seedavg.groupby(["model", "analysis", "quantity", "region", "scale_basis"], dropna=False):
        lo, hi = bootstrap_mean(g["value"].to_numpy(), BOOT_SEED + 810_000 + stable_offset(*keys))
        summary_rows.append(dict(model=keys[0], seed="mean_seed", analysis=keys[1], quantity=keys[2],
                                region=keys[3], scale_basis=keys[4], mean=float(g.value.mean()),
                                lo=lo, hi=hi, n_pos=int((g.value > 0).sum()),
                                n_neg=int((g.value < 0).sum()), n_base=int(g.base.nunique())))

    # Adapter-minus-BASE paired bootstrap in common base-N0 units.
    delta_rows_summary = []
    base_decomp = base_level[base_level.scale_basis == "base_N0_IQR"]
    for arm in all_models:
        if arm == "BASE":
            continue
        arm_seeds = sorted(base_decomp[(base_decomp.model == arm)].seed.unique())
        for seed in [*arm_seeds, "mean_seed"]:
            if seed == "mean_seed":
                a = base_decomp[base_decomp.model == arm].groupby(
                    ["base", "quantity", "region"], dropna=False).value.mean().reset_index()
                b = base_decomp[base_decomp.model == "BASE"].groupby(
                    ["base", "quantity", "region"], dropna=False).value.mean().reset_index()
            else:
                a = base_decomp[(base_decomp.model == arm) & (base_decomp.seed == seed)][
                    ["base", "quantity", "region", "value"]]
                b = base_decomp[(base_decomp.model == "BASE") & (base_decomp.seed == -1)][
                    ["base", "quantity", "region", "value"]]
            merged = a.merge(b, on=["base", "quantity", "region"], suffixes=("_arm", "_base"))
            for (quantity, region), g in merged.groupby(["quantity", "region"], dropna=False):
                d = (g.value_arm - g.value_base).to_numpy()
                lo, hi = bootstrap_mean(d, BOOT_SEED + 1_500_000 +
                                        stable_offset(arm, seed, quantity, region))
                delta_rows_summary.append(dict(model=arm, seed=seed, quantity=quantity, region=region,
                                               scale_basis="base_N0_IQR", mean=float(d.mean()), lo=lo, hi=hi,
                                               n_pos=int((d > 0).sum()), n_neg=int((d < 0).sum()),
                                               n_base=len(d)))

    weak_df = pd.DataFrame(weak_rows)
    weak_base = (weak_df.groupby(["model", "seed", "base", "pos", "cell", "metric", "scale_basis"],
                                 dropna=False).value.mean().reset_index())
    weak_summary_rows = []
    for keys, g in weak_base.groupby(["model", "seed", "pos", "cell", "metric", "scale_basis"], dropna=False):
        lo, hi = bootstrap_mean(g.value.to_numpy(), BOOT_SEED + 2_000_000 + stable_offset(*keys))
        weak_summary_rows.append(dict(model=keys[0], seed=keys[1], pos=keys[2], cell=keys[3],
                                      metric=keys[4], scale_basis=keys[5], mean=float(g.value.mean()),
                                      lo=lo, hi=hi, n_pos=int((g.value > 0).sum()),
                                      n_neg=int((g.value < 0).sum()), n_base=int(g.base.nunique())))
    weak_seedavg = weak_base.groupby(["model", "base", "pos", "cell", "metric", "scale_basis"],
                                     dropna=False).value.mean().reset_index()
    for keys, g in weak_seedavg.groupby(["model", "pos", "cell", "metric", "scale_basis"], dropna=False):
        lo, hi = bootstrap_mean(g.value.to_numpy(), BOOT_SEED + 2_800_000 + stable_offset(*keys))
        weak_summary_rows.append(dict(model=keys[0], seed="mean_seed", pos=keys[1], cell=keys[2],
                                      metric=keys[3], scale_basis=keys[4], mean=float(g.value.mean()),
                                      lo=lo, hi=hi, n_pos=int((g.value > 0).sum()),
                                      n_neg=int((g.value < 0).sum()), n_base=int(g.base.nunique())))

    # Paired adapter-vs-BASE weak local contrast, standardised by the same BASE N0 scale.
    weak_delta_summary = []
    weak_base_only = weak_base[weak_base.scale_basis == "base_N0_IQR"]
    for arm in all_models:
        if arm == "BASE":
            continue
        for cell in ("cc", "ct", "tc", "tt"):
            for pos in POS:
                a = weak_base_only[(weak_base_only.model == arm) & (weak_base_only.cell == cell) &
                                   (weak_base_only.metric == "local_contrast") &
                                   (weak_base_only.pos == pos)]
                b = weak_base_only[(weak_base_only.model == "BASE") & (weak_base_only.seed == -1) &
                                   (weak_base_only.cell == cell) & (weak_base_only.metric == "local_contrast") &
                                   (weak_base_only.pos == pos)]
                # Seed-averaged within base for arm; BASE has one deterministic row.
                av = a.groupby("base").value.mean().rename("v_arm").reset_index()
                bv = b.groupby("base").value.mean().rename("v_base").reset_index()
                g = av.merge(bv, on="base")
                if len(g) == 0:
                    continue
                d = (g.v_arm - g.v_base).to_numpy()
                lo, hi = bootstrap_mean(d, BOOT_SEED + 3_400_000 + stable_offset(arm, cell, pos))
                weak_delta_summary.append(dict(model=arm, seed="mean_seed", cell=cell, pos=pos,
                                               metric="local_contrast_delta_vs_BASE", scale_basis="base_N0_IQR",
                                               mean=float(d.mean()), lo=lo, hi=hi, n_pos=int((d > 0).sum()),
                                               n_neg=int((d < 0).sum()), n_base=len(d)))

    # Save compact tables plus complete case-level records.
    pd.DataFrame(decomposition_rows).to_csv(out / "decomposition_rows.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(out / "decomposition_summary.csv", index=False)
    pd.DataFrame(delta_rows_summary).to_csv(out / "delta_vs_BASE.csv", index=False)
    pd.DataFrame(b2_rows).to_csv(out / "B2_renderer_held_DiD_rows.csv", index=False)
    pd.DataFrame(weak_rows).to_csv(out / "weak_local_rows.csv", index=False)
    pd.DataFrame(weak_summary_rows).to_csv(out / "weak_local_summary.csv", index=False)
    pd.DataFrame(weak_delta_summary).to_csv(out / "weak_delta_vs_BASE.csv", index=False)
    pd.DataFrame(interaction_rows).to_csv(out / "weak_interaction_rows.csv", index=False)
    pd.DataFrame(delta_rows).to_csv(out / "adapter_delta_response.csv", index=False)
    pd.DataFrame(guide_audit).to_csv(out / "guide_renderer_audit.csv", index=False)
    pd.DataFrame(halo_rows).to_csv(out / "LOBO_halo_exceedance_rows.csv", index=False)
    # Base-level halo averages by model/seed/state/region and all-seed average.
    halo = pd.DataFrame(halo_rows)
    halo_base = halo.groupby(["model", "seed", "base", "state", "region"], dropna=False).exceed.mean().reset_index()
    halo_sum = []
    for keys, g in halo_base.groupby(["model", "seed", "state", "region"], dropna=False):
        lo, hi = bootstrap_mean(g.exceed.to_numpy(), BOOT_SEED + 4_000_000 + stable_offset(*keys))
        halo_sum.append(dict(model=keys[0], seed=keys[1], state=keys[2], region=keys[3],
                             mean=float(g.exceed.mean()), lo=lo, hi=hi,
                             n_base_over1pct=int((g.exceed > .01).sum()), n_base=int(g.base.nunique())))
    halo_seedavg = halo_base.groupby(["model", "base", "state", "region"], dropna=False).exceed.mean().reset_index()
    for keys, g in halo_seedavg.groupby(["model", "state", "region"], dropna=False):
        lo, hi = bootstrap_mean(g.exceed.to_numpy(), BOOT_SEED + 4_800_000 + stable_offset(*keys))
        halo_sum.append(dict(model=keys[0], seed="mean_seed", state=keys[1], region=keys[2],
                             mean=float(g.exceed.mean()), lo=lo, hi=hi,
                             n_base_over1pct=int((g.exceed > .01).sum()), n_base=int(g.base.nunique())))
    pd.DataFrame(halo_sum).to_csv(out / "LOBO_halo_exceedance_summary.csv", index=False)
    pd.DataFrame(token_hash_rows).drop_duplicates("path").to_csv(out / "verified_token_hashes.csv", index=False)
    pd.DataFrame(raw_check).to_csv(out / "verified_raw_inputs.csv", index=False)
    pd.DataFrame(input_hashes).drop_duplicates("path").to_csv(out / "input_hashes.csv", index=False)

    # B2' and weak-interaction summaries preserve the base as the inferential unit.
    b2 = pd.DataFrame(b2_rows)
    b2_base = (b2[b2.scale_basis == "base_N0_IQR"]
               .groupby(["model", "seed", "base", "region"], dropna=False).value.mean().reset_index())
    b2_summary = []
    for keys, g in b2_base.groupby(["model", "seed", "region"], dropna=False):
        lo, hi = bootstrap_mean(g.value.to_numpy(), BOOT_SEED + 5_200_000 + stable_offset(*keys))
        b2_summary.append(dict(model=keys[0], seed=keys[1], region=keys[2],
                               mean=float(g.value.mean()), lo=lo, hi=hi,
                               n_pos=int((g.value > 0).sum()), n_neg=int((g.value < 0).sum()),
                               n_base=int(g.base.nunique())))
    b2_seedavg = b2_base.groupby(["model", "base", "region"], dropna=False).value.mean().reset_index()
    for keys, g in b2_seedavg.groupby(["model", "region"], dropna=False):
        lo, hi = bootstrap_mean(g.value.to_numpy(), BOOT_SEED + 5_800_000 + stable_offset(*keys))
        b2_summary.append(dict(model=keys[0], seed="mean_seed", region=keys[1],
                               mean=float(g.value.mean()), lo=lo, hi=hi,
                               n_pos=int((g.value > 0).sum()), n_neg=int((g.value < 0).sum()),
                               n_base=int(g.base.nunique())))
    pd.DataFrame(b2_summary).to_csv(out / "B2_renderer_held_DiD_summary.csv", index=False)

    b2_delta = []
    for arm in all_models:
        if arm == "BASE":
            continue
        arm_seeds = sorted(b2_base[b2_base.model == arm].seed.unique())
        for seed in [*arm_seeds, "mean_seed"]:
            if seed == "mean_seed":
                aa = b2_base[b2_base.model == arm].groupby(["base", "region"], dropna=False).value.mean().reset_index()
                bb = b2_base[b2_base.model == "BASE"].groupby(["base", "region"], dropna=False).value.mean().reset_index()
            else:
                aa = b2_base[(b2_base.model == arm) & (b2_base.seed == seed)][["base", "region", "value"]]
                bb = b2_base[(b2_base.model == "BASE") & (b2_base.seed == -1)][["base", "region", "value"]]
            merged = aa.merge(bb, on=["base", "region"], suffixes=("_arm", "_base"))
            for (region,), g in merged.groupby(["region"], dropna=False):
                diff = (g.value_arm - g.value_base).to_numpy()
                lo, hi = bootstrap_mean(diff, BOOT_SEED + 6_400_000 +
                                        stable_offset(arm, seed, region))
                b2_delta.append(dict(model=arm, seed=seed, region=region, scale_basis="base_N0_IQR",
                                     mean=float(diff.mean()), lo=lo, hi=hi,
                                     n_pos=int((diff > 0).sum()), n_neg=int((diff < 0).sum()),
                                     n_base=len(diff)))
    pd.DataFrame(b2_delta).to_csv(out / "B2_delta_vs_BASE.csv", index=False)

    interaction = pd.DataFrame(interaction_rows)
    interaction_base = (interaction[interaction.scale_basis == "base_N0_IQR"]
                        .groupby(["model", "seed", "base", "pos", "region", "statistic"],
                                 dropna=False).value.mean().reset_index())
    interaction_summary = []
    for keys, g in interaction_base.groupby(["model", "seed", "pos", "region", "statistic"], dropna=False):
        lo, hi = bootstrap_mean(g.value.to_numpy(), BOOT_SEED + 7_000_000 + stable_offset(*keys))
        interaction_summary.append(dict(model=keys[0], seed=keys[1], pos=keys[2], region=keys[3],
                                        statistic=keys[4], scale_basis="base_N0_IQR",
                                        mean=float(g.value.mean()), lo=lo, hi=hi,
                                        n_pos=int((g.value > 0).sum()), n_neg=int((g.value < 0).sum()),
                                        n_base=int(g.base.nunique())))
    interaction_seedavg = interaction_base.groupby(
        ["model", "base", "pos", "region", "statistic"], dropna=False).value.mean().reset_index()
    for keys, g in interaction_seedavg.groupby(["model", "pos", "region", "statistic"], dropna=False):
        lo, hi = bootstrap_mean(g.value.to_numpy(), BOOT_SEED + 7_600_000 + stable_offset(*keys))
        interaction_summary.append(dict(model=keys[0], seed="mean_seed", pos=keys[1], region=keys[2],
                                        statistic=keys[3], scale_basis="base_N0_IQR",
                                        mean=float(g.value.mean()), lo=lo, hi=hi,
                                        n_pos=int((g.value > 0).sum()), n_neg=int((g.value < 0).sum()),
                                        n_base=int(g.base.nunique())))
    pd.DataFrame(interaction_summary).to_csv(out / "weak_interaction_summary.csv", index=False)

    delta_df = pd.DataFrame(delta_rows)
    delta_base = (delta_df.groupby(["model", "seed", "base"], dropna=False)
                  [["delta_c_rms", "delta_tilde_rms", "delta_c_minus_tilde_rms",
                    "delta_diff_over_input_rms", "delta_diff_over_delta_c_rms"]]
                  .mean().reset_index())
    delta_summary = []
    delta_columns = ["delta_c_rms", "delta_tilde_rms", "delta_c_minus_tilde_rms",
                     "delta_diff_over_input_rms", "delta_diff_over_delta_c_rms"]
    for keys, g in delta_base.groupby(["model", "seed"], dropna=False):
        for metric in delta_columns:
            lo, hi = bootstrap_mean(g[metric].to_numpy(),
                                    BOOT_SEED + 8_200_000 + stable_offset(*keys, metric))
            delta_summary.append(dict(model=keys[0], seed=keys[1], metric=metric,
                                      mean=float(g[metric].mean()), lo=lo, hi=hi,
                                      n_base=int(g.base.nunique())))
    delta_seedavg = delta_base.groupby(["model", "base"], dropna=False)[delta_columns].mean().reset_index()
    for (arm,), g in delta_seedavg.groupby(["model"], dropna=False):
        for metric in delta_columns:
            lo, hi = bootstrap_mean(g[metric].to_numpy(),
                                    BOOT_SEED + 8_800_000 + stable_offset(arm, metric))
            delta_summary.append(dict(model=arm, seed="mean_seed", metric=metric,
                                      mean=float(g[metric].mean()), lo=lo, hi=hi,
                                      n_base=int(g.base.nunique())))
    pd.DataFrame(delta_summary).to_csv(out / "adapter_delta_response_summary.csv", index=False)

    parity_extra = run_heldout_parity(models, p2_dir, p3_dir)
    pd.DataFrame(parity).to_csv(out / "BASE_P1_parity_by_condition.csv", index=False)
    pd.DataFrame(parity_skipped).to_csv(out / "BASE_P1_parity_skipped.csv", index=False)
    pd.DataFrame(parity_extra).to_csv(out / "adapter_heldout_parity.csv", index=False)
    parity_record["adapter_heldout"] = parity_extra
    parity_record["max_abs_all_p1_conditions"] = float(max(r["max_abs"] for r in parity))
    parity_record["total_seconds"] = float(time.time() - t_all)
    (out / "parity.json").write_text(json.dumps(parity_record, indent=2))
    print(json.dumps(dict(parity=parity_record, n_decomposition_rows=len(decomposition_rows),
                          n_delta_rows=len(delta_rows), n_halo_rows=len(halo_rows),
                          wall_seconds=time.time() - t_all), indent=2), flush=True)


if __name__ == "__main__":
    main()
