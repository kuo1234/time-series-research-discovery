#!/usr/bin/env python3
"""S6_GEO pre-flight (PREREG_GEO §6).  Tolerances are fixed here BEFORE any GEO number exists.

  prepare : choose 3 parity series (one per stratum), render, hash the images -> kuo cache file names.
  check   : (1) G0 token + grid + VUS parity vs kuo's lab.py artifacts, (2) b bit-equality with e1_variants (b)
            and with an independent re-derivation of the last block, (3) a-path equality with lab.enc().tokens.
Rank-fusion unit tests live in test_geo.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import geo_run as gr  # noqa: E402  (sets sys.path for rr_features / e1_variants / lab)

# ---- tolerances (declared up front)
TOKEN_REL_L2_MAX = 5e-3      # per-window ||mine - kuo|| / ||kuo|| (both fp16-rounded, different GPU/arch)
TOKEN_MIN_COSINE = 0.999     # per token
GRID_PATCH_ABS_MAX = 2e-3    # the P5 C1 parity tolerance for E21 float16 grids
GRID_SPEARMAN_MIN = 0.999    # P5 C1 point-score Spearman
VUS_ABS_MAX_VS_P5 = 0.02     # official VUS-PR, mine G0_x30 vs kuo's stored PCW_x30 point scores
N_PARITY = 3


def choose(pool: pd.DataFrame, bench: pd.DataFrame) -> list[str]:
    ok = bench[(bench.method == "PCW_x30") & (bench["VUS-PR_status"] == "defined")]
    ok_names = {i.split("::", 1)[1] for i in ok.id}
    chosen = []
    for stratum in ("UCR", "MULTI", "NONUCR"):
        sub = pool[(pool.stratum == stratum) & (~pool.crop.astype(bool)) & pool.n_windows.between(64, 130)
                   & pool.series.isin(ok_names)].sort_values("series")
        if sub.empty:
            raise RuntimeError(f"no parity candidate in stratum {stratum}")
        chosen.append(str(sub.iloc[0].series))
    return chosen


def prepare(args) -> int:
    import lab

    pool = gr.load_pool()
    bench = pd.read_csv(gr.GEO_ROOT / "S7/inputs/S4_BENCH_DEV_per_series_metrics.csv", usecols=["id", "method", "VUS-PR_status", "VUS-PR"])
    names = choose(pool, bench)
    manifest = []
    for name in names:
        row = pool[pool.series == name].iloc[0]
        values = gr.series_values(lab, name, bool(row.crop))
        starts, images = gr.render_windows(lab, values)
        sha = hashlib.sha256(np.ascontiguousarray(images).view(np.uint8)).hexdigest()[:24]
        manifest.append({"series": name, "stratum": str(row.stratum), "n_windows": int(len(starts)), "image_sha24": sha,
                         "cache_file": f"tok_{sha}_12.npz"})
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "parity_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    return 0


def manual_b(visual, images: np.ndarray, device: str, batch_size: int):
    """Independent re-derivation of E1 variant (b): shared 11 blocks, then a + FFN(LN2(a)) (no block-input skip)."""
    import torch
    from e1_variants import _embed

    out = []
    with torch.inference_mode():
        for begin in range(0, len(images), batch_size):
            x = _embed(visual, images[begin:begin + batch_size], device)
            for block in visual.transformer.resblocks[:-1]:
                x = block(x)
            last = visual.transformer.resblocks[-1]
            normalized = last.ln_1(x)
            attn_out = last.attn(normalized, normalized, normalized, need_weights=False)[0]
            y = attn_out + last.mlp(last.ln_2(attn_out))
            out.append(visual.ln_post(y)[:, 1:].reshape(len(x), 15, 15, -1).cpu())
    return torch.cat(out)


def check(args) -> int:
    import torch

    import lab
    import geo_core
    import rr_features as rr
    from e1_variants import encode_variants

    sys.path.insert(0, str(gr.RESEARCH / "stage4/harness"))
    sys.path.insert(0, str(Path.home() / "geo_pilot/pylib"))
    import s4_metrics

    torch.cuda.set_per_process_memory_fraction(gr.GPU_FRACTION)
    manifest = json.loads((args.out / "parity_manifest.json").read_text())
    pool = gr.load_pool()
    bench = pd.read_csv(gr.GEO_ROOT / "S7/inputs/S4_BENCH_DEV_per_series_metrics.csv")
    meta = pd.read_csv(gr.GEO_ROOT / "S4_BENCH/data/dev_series_v1.csv").set_index("id")
    visual = lab.enc().visual
    report: dict = {"tolerances": {"token_rel_l2_max": TOKEN_REL_L2_MAX, "token_min_cosine": TOKEN_MIN_COSINE,
                                   "grid_patch_abs_max": GRID_PATCH_ABS_MAX, "grid_spearman_min": GRID_SPEARMAN_MIN,
                                   "vus_abs_max_vs_p5_baseline": VUS_ABS_MAX_VS_P5},
                    "series": [], "device": torch.cuda.get_device_name(0), "torch": torch.__version__}
    passed = True
    for item in manifest:
        name = item["series"]
        row = pool[pool.series == name].iloc[0]
        values = gr.series_values(lab, name, bool(row.crop))
        starts, images = gr.render_windows(lab, values)
        tok_a, tok_b = gr.encode_ab(visual, images, device="cuda")
        mine = geo_core.round_tokens_fp16(tok_a)
        cache = Path(args.parity_dir) / item["cache_file"]
        with np.load(cache, allow_pickle=False) as z:
            theirs = z["L12"].astype(np.float32)
        diff = mine - theirs
        rel_l2 = np.linalg.norm(diff.reshape(len(diff), -1), axis=1) / np.linalg.norm(theirs.reshape(len(diff), -1), axis=1)
        cos = (mine * theirs).sum(-1) / (np.linalg.norm(mine, axis=-1) * np.linalg.norm(theirs, axis=-1))
        rec = {"series": name, "stratum": item["stratum"], "n_windows": item["n_windows"],
               "token_max_abs_diff": float(np.abs(diff).max()), "token_rel_l2_max": float(rel_l2.max()),
               "token_min_cosine": float(cos.min()), "token_parity_pass": bool(rel_l2.max() <= TOKEN_REL_L2_MAX and cos.min() >= TOKEN_MIN_COSINE)}
        # ---- grid + readout parity of G0 (PCW_x30 / PCW_k3) vs the stored E21 float16 grids
        grids, _ = geo_core.compute_arm_grids(mine, geo_core.round_tokens_fp16(tok_b), starts, device="cuda", rr=rr)
        with np.load(Path(args.parity_dir) / f"{name}.grids.npz", allow_pickle=False) as z:
            ref = {"x30": z["PCW_x30"].astype(np.float32), "k3": z["PCW_k3"].astype(np.float32)}
        for stat in ("x30", "k3"):
            new = grids["G0"][stat]
            fin = np.isfinite(ref[stat])
            assert np.array_equal(fin, np.isfinite(new)), "finite mask differs"
            patch_max = float(np.abs(new[fin] - ref[stat][fin]).max())
            rho = float(spearmanr(lab.readout(new, starts, len(values), 240), lab.readout(ref[stat], starts, len(values), 240)).statistic)
            rec[f"grid_{stat}_patch_max_abs"] = patch_max
            rec[f"readout_{stat}_spearman"] = rho
            rec[f"grid_{stat}_pass"] = bool(patch_max <= GRID_PATCH_ABS_MAX and rho >= GRID_SPEARMAN_MIN)
        # ---- official VUS-PR: mine (G0_x30 from the smoke/full run) vs kuo's stored PCW_x30 vs S4_BENCH PCW_x30
        label = np.load(gr.GEO_ROOT / f"S5_P4/store/labels/{name}.npy").astype(np.uint8)
        sid = f"TSBADU::{name}"
        r = meta.loc[sid]
        meta_row = SimpleNamespace(id=sid, dataset=str(r.dataset), family=str(r.family), train_end=int(r.train_end))
        with np.load(args.scores / "scores" / f"{name}.npz", allow_pickle=False) as z:
            mine_score = np.asarray(z["G0_x30"], dtype=np.float64)
        p5_score = np.load(Path(args.parity_dir) / f"{name}.baseline.npy")[:, 3].astype(np.float64)  # ARMS[3] == PCW_x30
        vus = {}
        for tag, s in (("mine_G0_x30", mine_score), ("p5_PCW_x30", p5_score)):
            rows = s4_metrics.evaluate_one(meta_row, label, values, {tag: s})
            vus[tag] = next(x["value"] for x in rows if x["metric"] == "VUS-PR" and x["scope"] == "whole_series")
        bench_row = bench[(bench.id == sid) & (bench.method == "PCW_x30")].iloc[0]
        rec.update({"vus_mine_G0_x30": float(vus["mine_G0_x30"]), "vus_p5_PCW_x30_kuo": float(vus["p5_PCW_x30"]),
                    "vus_S4_BENCH_PCW_x30": float(bench_row["VUS-PR"]),
                    "vus_abs_diff_vs_p5": abs(float(vus["mine_G0_x30"]) - float(vus["p5_PCW_x30"])),
                    "vus_abs_diff_vs_S4_BENCH": abs(float(vus["mine_G0_x30"]) - float(bench_row["VUS-PR"]))})
        rec["vus_pass_vs_p5"] = bool(rec["vus_abs_diff_vs_p5"] <= VUS_ABS_MAX_VS_P5)
        report["series"].append(rec)
        passed &= rec["token_parity_pass"] and rec["grid_x30_pass"] and rec["vus_pass_vs_p5"]
        if name == manifest[0]["series"]:
            # ---- b bit-equality (same host): runner path vs e1_variants (b) alone vs manual re-derivation
            sub = images[:64]
            checks = {}
            for bs in (64, 8):
                ab = encode_variants(visual, sub, ["a", "b"], device="cuda", batch_size=bs)
                only_b = encode_variants(visual, sub, ["b"], device="cuda", batch_size=bs)["b"]
                only_a = encode_variants(visual, sub, ["a"], device="cuda", batch_size=bs)["a"]
                manual = manual_b(visual, sub, "cuda", bs)
                checks[f"bs{bs}"] = {
                    "runner_b_equals_e1_b_alone": bool(torch.equal(ab["b"], only_b)),
                    "runner_a_equals_e1_a_alone": bool(torch.equal(ab["a"], only_a)),
                    "e1_b_equals_manual_rederivation": bool(torch.equal(only_b, manual)),
                    "b_vs_manual_max_abs": float((only_b - manual).abs().max()),
                }
            legacy = lab.enc().tokens(sub, layers=(12,))[12].float().cpu()
            via_e1 = encode_variants(visual, sub, ["a"], device="cuda", batch_size=64)["a"]
            checks["a_equals_lab_enc_tokens_bs64"] = bool(torch.equal(legacy, via_e1))
            checks["a_vs_lab_enc_max_abs"] = float((legacy - via_e1).abs().max())
            checks["a_vs_b_max_abs_difference_sanity"] = float((via_e1 - encode_variants(visual, sub, ["b"], device="cuda", batch_size=64)["b"]).abs().max())
            report["b_bitwise_checks"] = checks
            passed &= all(v for k, v in checks["bs64"].items() if isinstance(v, bool)) and all(
                v for k, v in checks["bs8"].items() if isinstance(v, bool))
    report["overall_pass"] = bool(passed)
    (args.out / "preflight_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("prepare", "check"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parity-dir", type=Path, default=Path.home() / "geo_pilot/parity")
    parser.add_argument("--scores", type=Path, default=None, help="run output dir holding scores/<series>.npz (check)")
    args = parser.parse_args()
    return prepare(args) if args.mode == "prepare" else check(args)


if __name__ == "__main__":
    sys.exit(main())
