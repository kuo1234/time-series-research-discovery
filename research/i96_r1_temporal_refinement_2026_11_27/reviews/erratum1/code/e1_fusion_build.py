"""Erratum 1 / P0-A: fixed equal-weight score-level fusion controls from the SEALED score stores (0 encode, 0 training).

All fusions use the original i96_core.robust_z (median/MAD of the whole stitched series of that condition) and weight 1/2:
    ZFUSE_LMP   = (rz(BASE_LMP) + rz(TILE_P)) / 2          == original ZFUSE (recomputed; parity asserted, not overwritten)
    ZFUSE_P     = (rz(BASE_P)   + rz(TILE_P)) / 2
    ZFUSE_TINT  = (rz(TINT_P)   + rz(TILE_P)) / 2          (JOINT_P's global half is the interpolated P-only token = TINT)
    LF_P_SG     = (rz(BASE_P)   + rz(STU_GUIDE_AUG_P)) / 2  (decoder late fusion; compare with JSTU_GUIDE_AUG_P)
    LF_TINT_SG  = (rz(TINT_P)   + rz(STU_GUIDE_AUG_P)) / 2
    LF_LMP_SG   = (rz(BASE_LMP) + rz(STU_GUIDE_AUG_P)) / 2  (long-event / LMP-path reference)
No weight is chosen from labels.  Output = new score stores (scores/*.npz + meta) holding the fused arms together with
verbatim copies of the reference arms, so that eval_scores.py / eval_real.py calibrate and evaluate every arm identically.

usage (kuo, code_v5 on sys.path):
    python e1_fusion_build.py dev  ~/i96_r1 ~/i96_r1/erratum1/out/fuse_dev
    python e1_fusion_build.py real ~/i96_r1 ~/i96_r1/erratum1/out/fuse_real"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from e1_jbu_fix import CODE

sys.path.insert(0, str(CODE))
from i96_core import robust_z  # noqa: E402

FUSIONS = {
    "ZFUSE_LMP": ("BASE_LMP", "TILE_P"),
    "ZFUSE_P": ("BASE_P", "TILE_P"),
    "ZFUSE_TINT": ("TINT_P", "TILE_P"),
    "LF_P_SG": ("BASE_P", "STU_GUIDE_AUG_P"),
    "LF_TINT_SG": ("TINT_P", "STU_GUIDE_AUG_P"),
    "LF_LMP_SG": ("BASE_LMP", "STU_GUIDE_AUG_P"),
}
COPY_A = ("BASE_LMP", "BASE_P", "TINT_P", "TILE_P", "JOINT_P", "ZFUSE")
COPY_BAUG = ("STU_GUIDE_AUG_P", "JSTU_GUIDE_AUG_P", "STU_FULL_AUG_P", "JSTU_FULL_AUG_P", "STU_COARSE_AUG_P",
             "JSTU_COARSE_AUG_P")
COPY_REAL = COPY_A[:-1] + COPY_BAUG


def fuse(S):
    out = {}
    for name, (a, b) in FUSIONS.items():
        if a in S and b in S:
            out[name] = 0.5 * (robust_z(S[a]) + robust_z(S[b]))
    return out


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build_dev(root, out):
    (out / "scores").mkdir(parents=True, exist_ok=True)
    (out / "meta").mkdir(exist_ok=True)
    rep = {"sources": {}, "zfuse_parity_max_abs": 0.0, "n_keys": 0, "fusions": FUSIONS}
    for p in sorted((root / "stageA" / "scores").glob("*.npz")):
        if p.stem.endswith(".pending"):
            continue
        A, Bq = np.load(p), np.load(root / "stageB_aug" / "scores" / p.name)
        ma = json.loads((root / "stageA" / "meta" / f"{p.stem}.json").read_text())
        mb = json.loads((root / "stageB_aug" / "meta" / f"{p.stem}.json").read_text())
        assert ma == mb, f"meta mismatch {p.stem}"
        conds = sorted({k.split("|", 1)[1] for k in A.files})
        assert set(conds) == set(ma) and {"N0", "N1"} <= set(conds), p
        res = {}
        for c in conds:
            S = {arm: A[f"{arm}|{c}"] for arm in COPY_A}
            S.update({arm: Bq[f"{arm}|{c}"] for arm in COPY_BAUG})
            F = fuse(S)
            rep["zfuse_parity_max_abs"] = max(rep["zfuse_parity_max_abs"], float(np.abs(F["ZFUSE_LMP"] - S["ZFUSE"]).max()))
            for arm, v in {**S, **F}.items():
                assert v.shape == (1440,) and np.isfinite(v).all(), (p.stem, c, arm)
                res[f"{arm}|{c}"] = v
        np.savez_compressed(out / "scores" / p.name, **res)
        shutil.copyfile(root / "stageA" / "meta" / f"{p.stem}.json", out / "meta" / f"{p.stem}.json")
        rep["sources"][p.stem] = {"stageA_sha256": sha(p), "stageB_aug_sha256": sha(root / "stageB_aug" / "scores" / p.name),
                                  "out_sha256": sha(out / "scores" / p.name), "n_cond": len(conds)}
        rep["n_keys"] += len(res)
    assert rep["zfuse_parity_max_abs"] == 0.0
    return rep


def build_real(root, out):
    (out / "scores").mkdir(parents=True, exist_ok=True)
    run = json.loads((root / "stageC" / "run_summary.json").read_text())
    rep = {"sources": {}, "fusions": FUSIONS}
    for s, info in run["series"].items():
        p = root / "stageC" / "scores" / f"{s}.npz"
        C = np.load(p)
        S = {arm: C[arm] for arm in COPY_REAL}
        F = fuse(S)
        for arm, v in {**S, **F}.items():
            assert v.shape == (info["Tc"],) and np.isfinite(v).all(), (s, arm)
        np.savez_compressed(out / "scores" / f"{s}.npz", **S, **F)
        rep["sources"][s] = {"stageC_sha256": sha(p), "stageC_manifest_sha256": info["scores_sha256"],
                             "out_sha256": sha(out / "scores" / f"{s}.npz")}
    (out / "run_summary.json").write_text(json.dumps({"series": run["series"], "derived_from": "stageC"}, indent=2))
    rep["n_series"] = len(rep["sources"])
    rep["manifest_mismatch"] = [s for s, r in rep["sources"].items() if r["stageC_sha256"] != r["stageC_manifest_sha256"]]
    return rep


def main():
    ap = ArgumentParser()
    ap.add_argument("kind", choices=["dev", "real"])
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    if a.out.resolve() in {a.root.resolve(), *(p.resolve() for p in a.root.iterdir() if p.is_dir())}:
        ap.error("use a dedicated derived-output directory")
    rep = build_dev(a.root, a.out) if a.kind == "dev" else build_real(a.root, a.out)
    rep["code_sha256"] = sha(__file__)
    (a.out / "build_report.json").write_text(json.dumps(rep, indent=2))
    assert not rep.get("manifest_mismatch"), rep.get("manifest_mismatch")
    print({k: v for k, v in rep.items() if k != "sources"})


if __name__ == "__main__":
    main()
