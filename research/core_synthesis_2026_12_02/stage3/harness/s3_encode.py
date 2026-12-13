#!/usr/bin/env python3
"""Stage 3 encoder/scorer with full diagnostic storage.

Modes
-----
conf2   : re-encode the already-exposed CONF2 split (fixture v2, frozen manifest from Stage 2) for failure diagnosis.
          Every case is checked bit-exactly against the Stage 2 render gate (raw/pixel sha256) and, after the
          forward, against the float32 layer-12 token sha256 logged by the Stage 2 CONF2 run.
cases   : encode an arbitrary case file (npz with x[n,T], names, labels json) produced by a frozen Stage 3 data
          builder (used for new confirmation data).

Saved per case (remote, ~/core2612/S3_MAIN/<split>/<base>/<case>.npz):
  x (raw float64), z (Own canvas), imgs (uint8 21x240x240), tok12 (float32 21x15x15x896),
  tok3/tok6/tok9 (float16), grid_P/grid_L/grid_M (float32 21x15x15 OEWK distance grids, k=3, window-disjoint refs),
  lmp_views / p_views (float64 21x240, i96_core readout), labels_json, meta_json.
Ledger: one JSON row per 21-view batch -> ~/core2612/S3_LEDGER/stage3_ledger.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import uuid
from pathlib import Path

import numpy as np

HOME = Path.home()
S2H = HOME / "core2612/S2_S2H_confirm"
I96 = HOME / "i96_r1/code_v5"
UPSTREAM = HOME / "vlm4ts_repo/src"
S2C = S2H / "deps/s2c"
WEIGHTS = HOME / ".claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
OUT = HOME / "core2612/S3_MAIN"
LEDGER = HOME / "core2612/S3_LEDGER/stage3_ledger.jsonl"
LAYERS = (3, 6, 9, 12)

for p in (str(S2H), str(I96 / "vendor_i94"), str(I96), str(S2C), str(UPSTREAM)):
    if p not in sys.path:
        sys.path.insert(0, p)


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def array_sha(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def code_sha() -> str:
    me = Path(__file__).resolve()
    parts = {"s3_encode.py": sha_file(me)}
    for name, p in (("s2_fixture_v2.py", S2H / "s2_fixture_v2.py"), ("i96_core.py", I96 / "i96_core.py"),
                    ("i94_pipeline.py", I96 / "vendor_i94/i94_pipeline.py"),
                    ("s2_fork_encoder.py", S2C / "s2_fork_encoder.py")):
        parts[name] = sha_file(p)
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def ledger_append(row: dict):
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


def ledger_total() -> int:
    if not LEDGER.exists():
        return 0
    n = 0
    for line in LEDGER.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("status", "ok") in ("ok", "failed"):
                n += int(r.get("n_forward", 0))
    return n


class Scorer:
    def __init__(self):
        import torch
        import i96_core as core
        from models.clip_vision import multi_scale_aggregation
        from models.model_utils import patch_scale
        self.torch, self.core = torch, core
        self.msa = multi_scale_aggregation
        self.mask = patch_scale(image_size=(240, 240))
        starts = np.arange(0, 1201, 60)
        self.allowed = core.disjoint_sets(starts, win=240)

    @staticmethod
    def _member(mask_grid, torch):
        m = mask_grid.T.long()
        out = torch.zeros(225, m.shape[0], dtype=torch.bool)
        for row in range(m.shape[0]):
            out[m[row], row] = True
        return out

    @staticmethod
    def _harmonic(sim, membership, torch):
        inv = 1.0 / sim.double()
        n_members = membership.sum(1).double()
        denom = torch.where(membership.unsqueeze(0), inv.unsqueeze(1), torch.zeros((), dtype=torch.float64)).sum(-1)
        return n_members / denom

    def views(self, tok):
        """tok float32 [21,15,15,896] (numpy) -> dict of grids and per-view vectors (identical to S2H _token_score_views)."""
        torch, core = self.torch, self.core
        token = torch.from_numpy(np.asarray(tok, dtype=np.float32)).reshape(21, 225, -1)
        L, M, Lm, Mm = self.msa(token, 16, self.mask)
        p_score = core.oewk(token, self.allowed, k=3)
        l_score = core.oewk(L, self.allowed, k=3)
        m_score = core.oewk(M, self.allowed, k=3)
        l_grid = self._harmonic(l_score, self._member(Lm, torch), torch).reshape(-1, 15, 15)
        m_grid = self._harmonic(m_score, self._member(Mm, torch), torch).reshape(-1, 15, 15)
        p_grid = p_score.reshape(-1, 15, 15)
        lmp_grid = torch.nan_to_num((l_grid + m_grid + p_grid.double()) / 3.0, nan=0.0, posinf=0.0, neginf=0.0)
        lmp_views = core.grid_to_window_vectors(lmp_grid, core.coarse_centres()).cpu().numpy()
        p_views = core.grid_to_window_vectors(p_grid, core.coarse_centres()).cpu().numpy()
        return {
            "grid_P": p_grid.float().cpu().numpy().astype(np.float32),
            "grid_L": l_grid.float().cpu().numpy().astype(np.float32),
            "grid_M": m_grid.float().cpu().numpy().astype(np.float32),
            "lmp_views": np.asarray(lmp_views, dtype=np.float64),
            "p_views": np.asarray(p_views, dtype=np.float64),
        }


def load_encoder():
    import s2_fork_encoder as fe
    import i94_pipeline as pl
    assert sha_file(WEIGHTS) == pl.WEIGHTS_SHA
    return fe.ForkEncoder(WEIGHTS, device="cuda", bs=64), pl


def safe(name: str) -> str:
    return name.replace("|", "__").replace(".", "p")


def run_conf2(args):
    import s2_fixture_v2 as fx
    import i94_pipeline as pl
    import torch
    stage2_dir = Path(args.stage2_dir)
    freeze = json.loads((stage2_dir / "confirm_freeze.json").read_text())
    gate = json.loads((stage2_dir / "confirm_render_gate.json").read_text())
    res = json.loads((stage2_dir / "CONFIRM_RESULTS.json").read_text())
    gate_rows = {(r["base"], r["condition"]): r for r in gate["conditions"]}
    tok_sha = {(r["base"], r["condition"]): r["token_sha256"] for r in res["encode_stats"]["ledger_rows"]}
    base_ids = freeze["base_ids"]
    if isinstance(base_ids, str):
        import ast
        base_ids = ast.literal_eval(base_ids)
        freeze["base_ids"] = base_ids
    cases = []
    for b in fx.bases("CONF2", authorization=freeze):
        if args.bases and b.name not in args.bases:
            continue
        for cond, case in fx.conditions(b).items():
            cases.append((b.name, cond, case))
    planned = 21 * len(cases)
    print(f"cases={len(cases)} planned_forward={planned} ledger_before={ledger_total()} cap={args.cap}", flush=True)
    if ledger_total() + planned > args.cap:
        raise SystemExit("would exceed Stage 3 encode cap")
    if args.dry:
        return
    enc, _ = load_encoder()
    scorer = Scorer()
    csha = code_sha()
    outdir = OUT / "conf2"
    summary = []
    for base, cond, case in cases:
        g = gate_rows[(base, cond)]
        x = np.asarray(case["x"], dtype=np.float64)
        if fx.raw_sha(x) != g["raw_sha256"]:
            raise RuntimeError(f"raw sha mismatch {base}|{cond}")
        own = pl.Own()
        z = own(x)
        imgs = np.ascontiguousarray(np.stack(pl.render_series(x, own, pl.draw)), dtype=np.uint8)
        if fx.array_sha(imgs) != g["pixel_sha256"]:
            raise RuntimeError(f"pixel sha mismatch {base}|{cond}")
        dest = outdir / base / f"{safe(cond)}.npz"
        if dest.exists() and not args.overwrite:
            print("skip existing", dest, flush=True)
            continue
        batch = f"S3-CONF2-{uuid.uuid4().hex[:12]}"
        t0 = time.perf_counter()
        torch.cuda.synchronize()
        toks = enc.tokens(imgs, layers=LAYERS)
        torch.cuda.synchronize()
        sec = time.perf_counter() - t0
        t12 = toks[12].detach().float().cpu().numpy()
        ok_tok = fx.array_sha(t12) == tok_sha[(base, cond)]
        ledger_append({"agent": "S3_MAIN", "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                       "purpose": f"CONF2-reencode-diagnostic:{base}:{cond}", "phase": "conf2_reencode",
                       "batch_id": batch, "n_forward": int(len(imgs)), "gpu_seconds": sec,
                       "code_sha256": csha, "inputs_sha256": g["pixel_sha256"], "status": "ok",
                       "token12_sha256": fx.array_sha(t12), "token12_parity_with_stage2": bool(ok_tok)})
        if not ok_tok:
            print(f"WARNING token parity mismatch {base}|{cond}", flush=True)
        sc = scorer.views(t12)
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            dest, x=x, z=np.asarray(z, float), imgs=imgs, tok12=t12,
            **{f"tok{l}": toks[l].detach().cpu().numpy().astype(np.float16) for l in LAYERS if l != 12},
            **sc,
            labels_json=np.array(json.dumps(case["labels"])), meta_json=np.array(json.dumps(case["meta"], default=float)),
        )
        summary.append({"base": base, "condition": cond, "file": str(dest), "token12_parity": bool(ok_tok),
                        "lmp_views_sha256": array_sha(sc["lmp_views"]), "gpu_seconds": sec})
        print(f"{base}|{cond} parity={ok_tok} {sec:.2f}s", flush=True)
    (outdir / f"encode_summary_{time.strftime('%Y%m%dT%H%M%S')}.json").write_text(json.dumps(summary, indent=1))
    print("done; ledger_total", ledger_total(), "parity_ok", sum(r["token12_parity"] for r in summary), "/", len(summary))


def run_cases(args):
    """Encode a sealed Stage 3 confirmation split.  Refuses to run unless a FROZEN preregistration manifest is given
    whose sha256 matches --prereg-sha (the candidate set and decision rules must be frozen before any encode)."""
    import i94_pipeline as pl
    import torch
    freeze = json.loads(Path(args.freeze).read_text())
    if freeze.get("status") != "FROZEN":
        raise SystemExit("confirmation encode requires a FROZEN Stage 3 manifest")
    prereg = Path(freeze["prereg_path"])
    if sha_file(prereg) != freeze["prereg_sha256"]:
        raise SystemExit("prereg sha mismatch")
    src = Path(args.cases)
    z = np.load(src, allow_pickle=False)
    keys = json.loads(str(z["keys_json"]))
    labels = json.loads(str(z["labels_json"])) if z["labels_json"].ndim == 0 else [json.loads(str(s)) for s in z["labels_json"]]
    metas = json.loads(str(z["meta_json"])) if z["meta_json"].ndim == 0 else [json.loads(str(s)) for s in z["meta_json"]]
    manifest = json.loads(Path(args.manifest).read_text())
    mrows = {(r["base"], r["condition"]): r for r in manifest.get("cases", manifest.get("conditions", []))}
    planned = 21 * len(keys)
    print(f"split={args.split} cases={len(keys)} planned_forward={planned} ledger_before={ledger_total()} cap={args.cap}",
          flush=True)
    if ledger_total() + planned > args.cap:
        raise SystemExit("would exceed Stage 3 encode cap")
    if args.dry:
        return
    enc, _ = load_encoder()
    scorer = Scorer()
    csha = code_sha()
    outdir = OUT / args.split
    summary = []
    for i, (base, cond) in enumerate(keys):
        x = np.asarray(z["x"][i], dtype=np.float64)
        g = mrows[(base, cond)]
        if hashlib.sha256(np.ascontiguousarray(x, dtype="<f8").view(np.uint8)).hexdigest() != g["raw_sha256"]:
            raise RuntimeError(f"raw sha mismatch {base}|{cond}")
        own = pl.Own()
        zc = own(x)
        imgs = np.ascontiguousarray(np.stack(pl.render_series(x, own, pl.draw)), dtype=np.uint8)
        vsha = [hashlib.sha256(np.ascontiguousarray(im).tobytes()).hexdigest() for im in imgs]
        if "view_pixel_sha256" in g:
            if vsha != list(g["view_pixel_sha256"]):
                raise RuntimeError(f"per-view pixel sha mismatch {base}|{cond}")
        elif array_sha(imgs) != g["pixel_sha256"]:
            raise RuntimeError(f"pixel sha mismatch {base}|{cond}")
        g = {**g, "pixel_sha256": array_sha(imgs)}
        dest = outdir / base / f"{safe(cond)}.npz"
        if dest.exists() and not args.overwrite:
            print("skip existing", dest, flush=True)
            continue
        batch = f"S3-{args.split}-{uuid.uuid4().hex[:12]}"
        t0 = time.perf_counter()
        torch.cuda.synchronize()
        toks = enc.tokens(imgs, layers=LAYERS)
        torch.cuda.synchronize()
        sec = time.perf_counter() - t0
        t12 = toks[12].detach().float().cpu().numpy()
        ledger_append({"agent": "S3_MAIN", "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                       "purpose": f"{args.split}-confirmation:{base}:{cond}", "phase": f"confirm_{args.split}",
                       "batch_id": batch, "n_forward": int(len(imgs)), "gpu_seconds": sec, "code_sha256": csha,
                       "inputs_sha256": g["pixel_sha256"], "status": "ok", "token12_sha256": array_sha(t12),
                       "freeze_prereg_sha256": freeze["prereg_sha256"]})
        sc = scorer.views(t12)
        dest.parent.mkdir(parents=True, exist_ok=True)
        lab = labels[i]
        np.savez_compressed(
            dest, x=x, z=np.asarray(zc, float), imgs=imgs, tok12=t12,
            **{f"tok{l}": toks[l].detach().cpu().numpy().astype(np.float16) for l in LAYERS if l != 12},
            **sc, labels_json=np.array(json.dumps(lab)),
            meta_json=np.array(json.dumps({**(metas[i] if isinstance(metas, list) else {}), "base": base,
                                           "condition": cond}, default=float)),
        )
        summary.append({"base": base, "condition": cond, "file": str(dest),
                        "lmp_views_sha256": array_sha(sc["lmp_views"]), "gpu_seconds": sec})
        print(f"{base}|{cond} {sec:.2f}s", flush=True)
    (outdir / f"encode_summary_{time.strftime('%Y%m%dT%H%M%S')}.json").write_text(json.dumps(summary, indent=1))
    print("done; ledger_total", ledger_total(), "encoded", len(summary))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["conf2", "cases"])
    ap.add_argument("--split")
    ap.add_argument("--cases")
    ap.add_argument("--manifest")
    ap.add_argument("--freeze")
    ap.add_argument("--stage2-dir", default=str(HOME / "core2612/S3_MAIN/stage2_conf2_inputs"))
    ap.add_argument("--bases", nargs="*")
    ap.add_argument("--cap", type=int, default=12000)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.mode == "conf2":
        run_conf2(args)
    elif args.mode == "cases":
        run_cases(args)


if __name__ == "__main__":
    main()
