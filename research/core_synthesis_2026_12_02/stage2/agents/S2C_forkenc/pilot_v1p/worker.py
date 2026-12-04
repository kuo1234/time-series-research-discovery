#!/usr/bin/env python3
"""Bundle-bound GPU worker for smoke, Block M token export, and Block D scores.

This is the only pilot module that imports CUDA/model dependencies. It is
invoked only by dispatcher.py after the canonical runner reserves a batch.
The historical gpu_pilot.py entry point is not part of this pilot.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from gate import repository_root

class WorkerError(RuntimeError):
    pass


def require(condition: object, message: str) -> None:
    if not condition:
        raise WorkerError(message)


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array_sha(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def canonical_sha(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _result_manifest_json(result: dict) -> str:
    """Serialize metadata only; token arrays are already SHA-bound in the NPZ."""
    payload = dict(result)
    token_outputs = payload.get("token_outputs")
    if isinstance(token_outputs, list):
        payload["token_outputs"] = [
            {key: value for key, value in row.items() if key != "tokens"}
            if isinstance(row, dict) else row
            for row in token_outputs
        ]
    return json.dumps(
        payload, indent=2, sort_keys=True, allow_nan=False, default=_json_default
    )


def load_json(path: Path) -> dict:
    value = json.loads(path.read_text())
    require(isinstance(value, dict), f"expected JSON object in {path}")
    return value


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]


class Inputs:
    def __init__(self, repo: Path, artifacts: Path):
        self.repo = repo
        self.stage2 = repo / "research/core_synthesis_2026_12_02/stage2"
        self.s2c = self.stage2 / "agents/S2C_forkenc"
        self.artifacts = artifacts
        self.home = Path.home()
        self.i96_code = Path(os.environ.get("S2_I96_CODE", self.home / "i96_r1/code_v5"))
        self.p1_run = Path(os.environ.get("S2_P1_RUN", self.home / "i96_r1/p1/run"))
        self.i1_dir = Path(os.environ.get("S2_I1_DIR", self.home / "i102/out/i1"))
        self.raw_csv = Path(os.environ.get(
            "S2_VERIFIED_RAW",
            self.home / "core2612/S2_S2C_forkenc/verified_raw_inputs.csv",
        ))
        self.factorial = Path(os.environ.get(
            "S2_FACTORIAL_DIR", self.home / "core2612/H1_replay/phase1"
        ))
        self.vlm_src = Path(os.environ.get(
            "S2_VLM_SRC", self.home / "vlm4ts_phase_r/VLM4TS/src"
        ))
        sys.path[:0] = [
            str(self.s2c),
            str(self.i96_code),
            str(self.i96_code / "vendor_i94"),
        ]
        import i96_core as core
        import i94_fixture as fx
        import i94_pipeline as pl
        from stageA_run import STRONG
        from s2_fork_encoder import (
            ForkEncoder,
            Intervention,
            raster_diff_footprint,
            repair_render,
        )
        self.core, self.fx, self.pl, self.strong = core, fx, pl, STRONG
        self.ForkEncoder = ForkEncoder
        self.Intervention = Intervention
        self.raster_diff_footprint = raster_diff_footprint
        self.repair_render = repair_render
        self.fixtures = {
            base.name: base for base in fx.bases("DEV", n_per_gen=2)
        }
        self.raw_expected = {}
        with self.raw_csv.open(newline="") as handle:
            for row in csv.DictReader(handle):
                self.raw_expected[row["key"]] = row["raw_sha256"]
        self.plan = load_json(self.p1_run / "plan.json")
        self.p1_manifest = load_json(self.p1_run / "cache_manifest.json")
        self.p1_cases = {(row["base"], row["cond"]): row for row in self.plan["cases"]}
        self.p1_entries = {
            (row["base"], row["cond"]): row for row in self.p1_manifest["entries"]
        }
        self.i1_rows = load_jsonl(self.i1_dir / "ledger.jsonl")
        self.i1_entries = {row["key"]: row for row in self.i1_rows if row.get("key") != "smoke"}
        self.condition_cache: dict[tuple[str, str], dict] = {}

    def condition(self, base: str, cond: str) -> dict:
        key = (base, cond)
        if key in self.condition_cache:
            return self.condition_cache[key]
        require(base in self.fixtures, f"unknown DEV base {base}")
        cases = self.fx.conditions(
            self.fixtures[base], self.fx.WEAK_CORE, self.strong, self.fx.POS_CORE
        )
        require(cond in cases, f"missing fixture condition {base}|{cond}")
        item = cases[cond]
        raw = np.asarray(item["x"], dtype=np.float64)
        digest = hashlib.sha256(
            np.ascontiguousarray(raw, dtype="<f8").view(np.uint8)
        ).hexdigest()
        require(
            digest == self.raw_expected.get(f"{base}|{cond}")
            == self.p1_cases[key]["raw_sha256"]
            == self.p1_entries[key]["raw_sha256"],
            f"raw input SHA mismatch for {base}|{cond}",
        )
        own = self.pl.Own()
        fit = own.fit(raw)
        normalized = own.apply(raw, fit)
        images = np.stack([
            self.pl.draw(
                normalized[int(start):int(start) + self.core.WIN], int(start)
            )
            for start in self.core.STARTS60
        ])
        require(
            array_sha(images) == self.p1_entries[key]["global_render_sha256"],
            f"original render SHA mismatch for {base}|{cond}",
        )
        result = {"item": item, "raw": raw, "own": own, "fit": fit, "images": images}
        if cond.startswith("S|"):
            partner = np.asarray(cases["N0"]["x"], dtype=np.float64)
            ctilde_raw = own.apply(partner, fit)
            ctilde = np.stack([
                self.pl.draw(
                    ctilde_raw[int(start):int(start) + self.core.WIN], int(start)
                )
                for start in self.core.STARTS60
            ])
            i1 = self.i1_entries[key[0] + "|" + cond]
            require(
                array_sha(ctilde) == i1["render_sha256"],
                f"c-tilde render SHA mismatch for {base}|{cond}",
            )
            result.update({"ctilde_raw": partner, "ctilde_images": ctilde})
        self.condition_cache[key] = result
        return result

    def final_tokens(self, base: str, cond: str) -> np.ndarray:
        entry = self.p1_entries[(base, cond)]
        path = self.p1_run / entry["cache_path"]
        require(file_sha(path) == entry["cache_sha256"], f"P1 cache SHA mismatch: {path}")
        with np.load(path, allow_pickle=False) as archive:
            tokens = np.asarray(archive["global"], dtype=np.float32)
        require(tokens.shape[:3] == (21, 15, 15), f"bad FINAL token pack {path}")
        return tokens.reshape(21, 225, tokens.shape[-1])

    def final_lmp_views(self, base: str, cond: str) -> np.ndarray:
        path = self.factorial / f"{base}.npz"
        key = f"self|OEWK|LMP_OEWK|{cond}"
        require(path.is_file(), f"P1 factorial archive missing: {path}")
        with np.load(path, allow_pickle=False) as archive:
            require(key in archive.files, f"P1 factorial archive missing {key}")
            values = np.asarray(archive[key], dtype=np.float64)
        require(values.shape == (21, 240) and np.isfinite(values).all(),
                f"bad original LMP view-score cache for {base}|{cond}")
        return values


def _intervention_for(Inputs, mode: str, layers: list[int],
                      cls_mode: str, keys: list[list[int]],
                      include_cls: bool = False):
    if mode == "none":
        return None
    if mode == "identity":
        return Inputs.Intervention(
            mode="identity", layers=tuple(layers), include_cls=include_cls
        )
    return Inputs.Intervention(
        mode="key_block", layers=tuple(layers), cls_mode=cls_mode,
        key_tokens=keys,
    )


def _encode_unique(inputs: Inputs, enc, items: list[dict]) -> tuple[dict, int]:
    """Forward unique image/intervention pairs once; return named token rows."""
    unique: dict[tuple[str, str], dict] = {}
    aliases: dict[str, tuple[str, str]] = {}
    for item in items:
        image = np.ascontiguousarray(item["image"])
        pixel_sha = array_sha(image)
        intervention_payload = item.get("intervention_payload")
        identity = (pixel_sha, canonical_sha(intervention_payload))
        unique.setdefault(identity, {**item, "image": image})
        aliases[item["key"]] = identity
    groups: dict[str, list[tuple[tuple[str, str], dict]]] = {}
    for identity, item in unique.items():
        payload = item.get("intervention_payload") or {"mode": "none"}
        groups.setdefault(canonical_sha({
            key: payload.get(key)
            for key in ("mode", "layers", "cls_mode", "include_cls")
        }), []).append((identity, item))
    token_by_identity = {}
    for grouped in groups.values():
        sample = grouped[0][1].get("intervention_payload")
        images = np.stack([item["image"] for _, item in grouped])
        if sample is None or sample["mode"] == "none":
            intervention = None
        elif sample["mode"] == "identity":
            intervention = inputs.Intervention(
                mode="identity", layers=tuple(sample["layers"]),
                include_cls=bool(sample.get("include_cls", False)),
            )
        else:
            intervention = inputs.Intervention(
                mode="key_block", layers=tuple(sample["layers"]),
                cls_mode=sample["cls_mode"],
                key_tokens=[item["intervention_payload"]["key_tokens"]
                            for _, item in grouped],
            )
        encoded = enc.tokens(images, layers=(12,), intervention=intervention)[12]
        encoded = encoded.detach().float().cpu().numpy().reshape(
            len(grouped), 225, -1
        )
        for (identity, _item), tokens in zip(grouped, encoded):
            token_by_identity[identity] = tokens
    return {key: token_by_identity[identity] for key, identity in aliases.items()}, len(unique)


def _cosine_change(a: np.ndarray, b: np.ndarray, ids: list[int]) -> bool:
    left = np.asarray(a, dtype=np.float32).reshape(-1, a.shape[-1])
    right = np.asarray(b, dtype=np.float32).reshape(-1, b.shape[-1])
    selected = np.asarray(ids, dtype=np.int64)
    x, y = left[selected], right[selected]
    cosine32 = np.sum(x * y, axis=-1, dtype=np.float32) / np.maximum(
        np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1), 1e-12
    )
    distance64 = 1.0 - np.asarray(np.clip(cosine32, -1.0, 1.0), dtype=np.float64)
    return bool(np.any(distance64 > 1e-6))


def _write_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def execute(args) -> dict:
    repo = repository_root(args.bundle)
    bundle = load_json(args.bundle)
    bundle_sha = file_sha(args.bundle)
    require(bundle_sha == args.bundle_sha256, "dispatcher bundle SHA changed")
    inputs = Inputs(repo, args.artifacts)
    import torch
    require(torch.cuda.is_available(), "GPU worker requires CUDA; CPU dry-run uses mocks")
    torch.set_num_threads(6)
    weights = Path(os.environ.get(
        "S2_VIT_WEIGHTS",
        Path.home() / ".claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt",
    ))
    enc = inputs.ForkEncoder(weights, device="cuda", bs=64)
    start_time = time.monotonic()
    out_dir = args.result_root / f"{args.phase}_{args.arm}_{args.batch_id}"
    require(not out_dir.exists(), f"refusing to overwrite result directory {out_dir}")
    out_dir.mkdir(parents=True)
    token_provenance: list[dict] = []
    score_provenance: list[dict] = []
    checks = None
    n_forwards = 0
    if args.phase == "smoke":
        checks, n_forwards, token_provenance = _run_smoke(inputs, enc, args.artifacts)
        _write_npz(out_dir / "smoke_tokens.npz", {
            f"{row['base']}|{row['condition']}|{row['view']}|{row['arm']}": row["tokens"]
            for row in token_provenance
        })
    elif args.phase == "M":
        token_arrays, token_provenance, n_forwards = _run_m(
            inputs, enc, args.arm, args.artifacts
        )
        _write_npz(out_dir / f"{args.arm}.npz", token_arrays)
    elif args.phase in {"D_main", "D_sham"}:
        score_arrays, score_provenance, n_forwards = _run_d(
            inputs, enc, args.phase, args.arm, args.artifacts
        )
        _write_npz(out_dir / "repair_view_scores.npz", score_arrays)
    else:
        raise WorkerError(f"unsupported worker phase {args.phase}")
    require(n_forwards == args.n_forward,
            f"worker exact forward count {n_forwards}!={args.n_forward}")
    hours = (time.monotonic() - start_time) * torch.cuda.device_count() / 3600.0
    result = {
        "format_version": 1,
        "status": "ok",
        "phase": args.phase,
        "arm": args.arm,
        "batch_id": args.batch_id,
        "bundle_sha256": bundle_sha,
        "inputs_sha256": args.inputs_sha256,
        "n_forward": n_forwards,
        "runtime": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(),
            "weights_sha256": file_sha(weights),
        },
        "checks": checks,
        "token_outputs": token_provenance,
        "score_outputs": score_provenance,
        "output_sha256": {
            path.name: file_sha(path)
            for path in sorted(out_dir.iterdir()) if path.is_file()
        },
    }
    result_path = out_dir / "result_manifest.json"
    result_path.write_text(_result_manifest_json(result) + "\n")
    return {
        "status": "ok",
        "n_forward": n_forwards,
        "gpu_device_hours_actual": hours,
        "bundle_sha256": bundle_sha,
        "result_dir": str(out_dir.resolve()),
        "result_manifest": str(result_path.resolve()),
        "result_sha256": file_sha(result_path),
        "repair_result_manifest": str(result_path.resolve()),
        "repair_result_sha256": file_sha(result_path),
        "checks": checks,
    }


def _run_smoke(inputs: Inputs, enc, artifacts: Path):
    smoke = load_json(artifacts / "m_smoke_manifest.json")
    steps = smoke["steps"]
    case_key = next(step for step in steps if step["name"] == "no_intervention_parity")
    base, cond = smoke["condition"].split("|", 1)
    data = inputs.condition(base, cond)
    final = inputs.final_tokens(base, cond)
    all_views = list(range(21))
    rows = []
    counts = 0
    for mode in ("none", "allow_all"):
        images = data["images"]
        intervention = None
        if mode == "allow_all":
            intervention = inputs.Intervention(
                mode="key_block", layers=tuple(range(1, 13)),
                cls_mode="none", key_tokens=[[] for _ in all_views],
            )
        tokens = enc.tokens(images, layers=(12,), intervention=intervention)[12]
        tokens = tokens.detach().float().cpu().numpy().reshape(21, 225, -1)
        counts += 21
        diff = np.abs(tokens - final)
        require(float(np.max(diff)) <= 1e-4, f"{mode} P1 parity max error exceeds 1e-4")
        cosine = np.sum(tokens * final, axis=-1) / np.maximum(
            np.linalg.norm(tokens, axis=-1) * np.linalg.norm(final, axis=-1), 1e-12
        )
        require(float(np.min(cosine)) >= 0.9999, f"{mode} P1 parity cosine below 0.9999")
        rows.extend([
            {"base": base, "condition": cond, "view": view, "arm": mode,
             "tokens": tokens[view]}
            for view in all_views
        ])
    view_rows = load_jsonl(artifacts / "m_view_manifest.jsonl")
    selected_rows = [
        row for row in view_rows
        if row["base"] == base and row["condition"] == cond
        and row["K_patch_columns"]
    ]
    checks = {
        "no_intervention_p1_parity": True,
        "full_allow_noop_parity": True,
    }
    for arm, mode, layers, cls_mode in (
        ("KB_ALL", "key_block", list(range(1, 13)), "both"),
        ("ID3", "identity", list(range(10, 13)), "none"),
    ):
        keys = [row["K_token_ids_row_major_ex_cls"] for row in selected_rows]
        images = np.stack([data["images"][int(row["view"])] for row in selected_rows])
        intervention = (
            inputs.Intervention(
                mode="identity", layers=tuple(layers), include_cls=True
            )
            if mode == "identity"
            else inputs.Intervention(
                mode="key_block", layers=tuple(layers), cls_mode=cls_mode,
                key_tokens=keys,
            )
        )
        encoded = enc.tokens(images, layers=(12,), intervention=intervention)[12]
        encoded = encoded.detach().float().cpu().numpy().reshape(
            len(selected_rows), 225, -1
        )
        counts += len(selected_rows)
        changed = any(
            _cosine_change(encoded[i], final[int(row["view"])],
                           row["O_patch_ids_bitwise_equal"])
            for i, row in enumerate(selected_rows)
        )
        checks[f"{arm}_finite_and_O_changed"] = bool(
            np.isfinite(encoded).all() and changed
        )
        require(checks[f"{arm}_finite_and_O_changed"],
                f"§8.3 smoke failed for {arm}: non-finite or no O-token change")
        rows.extend([
            {"base": base, "condition": cond, "view": int(row["view"]),
             "arm": arm, "tokens": encoded[i]}
            for i, row in enumerate(selected_rows)
        ])
    provenance = [
        {"base": row["base"], "condition": row["condition"], "view": row["view"],
         "arm": row["arm"], "token_sha256": array_sha(row["tokens"])}
        for row in rows
    ]
    return checks, counts, [dict(p, tokens=r["tokens"]) for p, r in zip(provenance, rows)]


def _run_m(inputs: Inputs, enc, arm: str, artifacts: Path):
    manifest_rows = load_jsonl(artifacts / "m_view_manifest.jsonl")
    interp_rows = load_jsonl(artifacts / "m_interp_view_manifest.jsonl")
    items = []
    row_meta = {}
    if arm == "INTERP":
        with np.load(artifacts / "m_interp_sequences.npz", allow_pickle=False) as archive:
            conditions = [str(x) for x in archive["conditions"]]
            c_raw = archive["c_interp_raw"]
            ct_raw = archive["ctilde_interp_raw"]
            interp_raw = {
                key: (c_raw[index], ct_raw[index])
                for index, key in enumerate(conditions)
            }
        for row in interp_rows:
            if not row["raster_nonempty"]:
                continue
            base, cond, view_s = row["base"], row["condition"], str(row["view"])
            composite = f"{base}|{cond}|{view_s}"
            key = f"{base}|{cond}"
            data = inputs.condition(base, cond)
            raw_a, raw_b = interp_raw[key]
            image_a = np.stack([
                inputs.pl.draw(
                    inputs.pl.Own().apply(raw_a, data["fit"])[
                        int(start):int(start) + inputs.core.WIN
                    ], int(start)
                )
                for start in inputs.core.STARTS60
            ])[int(view_s)]
            image_b = np.stack([
                inputs.pl.draw(
                    inputs.pl.Own().apply(raw_b, data["fit"])[
                        int(start):int(start) + inputs.core.WIN
                    ], int(start)
                )
                for start in inputs.core.STARTS60
            ])[int(view_s)]
            expected_c = row["c_interp_image_sha256"]
            expected_ct = row["ctilde_interp_image_sha256"]
            require(array_sha(image_a) == expected_c and array_sha(image_b) == expected_ct,
                    f"INTERP rendered pixel SHA mismatch {composite}")
            for side, image in (("c_interp", image_a), ("ctilde_interp", image_b)):
                name = f"{base}|{cond}|{view_s}|{side}"
                items.append({"key": name, "image": image,
                              "intervention_payload": None})
                row_meta[name] = (row, side)
    else:
        for row in manifest_rows:
            base, cond, view = row["base"], row["condition"], int(row["view"])
            if not row["K_patch_columns"]:
                continue
            data = inputs.condition(base, cond)
            if arm not in {"KB_ALL", "KB_CLSOPEN", "KB_EARLY", "KB_LATE", "DISP", "ID3"}:
                raise WorkerError(f"unknown M arm {arm}")
            if arm == "DISP":
                if row["DISP_status"] != "placed":
                    continue
                keys = row["DISP_token_ids_row_major_ex_cls"]
                layers, cls_mode, mode, include_cls = list(range(1, 13)), "both", "key_block", False
            elif arm == "ID3":
                if not cond.startswith("S|SHIFT128_a3|"):
                    continue
                keys = row["K_token_ids_row_major_ex_cls"]
                layers, cls_mode, mode, include_cls = list(range(10, 13)), "none", "identity", True
            else:
                keys = row["K_token_ids_row_major_ex_cls"]
                layers = {
                    "KB_ALL": list(range(1, 13)),
                    "KB_CLSOPEN": list(range(1, 13)),
                    "KB_EARLY": list(range(1, 7)),
                    "KB_LATE": list(range(7, 13)),
                }[arm]
                cls_mode, mode, include_cls = (
                    "none" if arm == "KB_CLSOPEN" else "both",
                    "key_block", False,
                )
            for side, image in (("c", data["images"][view]),
                                ("ctilde", data["ctilde_images"][view])):
                name = f"{base}|{cond}|{view}|{side}"
                payload = {
                    "mode": mode, "layers": layers, "cls_mode": cls_mode,
                    "include_cls": include_cls, "key_tokens": keys,
                }
                items.append({"key": name, "image": image,
                              "intervention_payload": payload})
                row_meta[name] = (row, side)
    tokens_by_key, n_forwards = _encode_unique(inputs, enc, items)
    arrays, provenance = {}, []
    for key, tokens in tokens_by_key.items():
        arrays[key] = tokens
        row, side = row_meta[key]
        provenance.append({
            "base": row["base"], "condition": row["condition"],
            "view": int(row["view"]), "side": side, "arm": arm,
            "original_pixel_sha256": (
                row.get("c_original_image_sha256") if side == "c_interp"
                else row.get("ctilde_original_image_sha256")
                if arm == "INTERP"
                else row["c_render_sha256"] if side == "c"
                else row["ctilde_render_sha256"]
            ),
            "repair_recipe_sha256": (
                row.get("recipe_sha256", row.get("INTERP_recipe_sha256"))
            ),
            "token_sha256": array_sha(tokens),
        })
    return arrays, provenance, n_forwards


def _run_d(inputs: Inputs, enc, phase: str, arm: str, artifacts: Path):
    if phase == "D_main":
        is_sham = False
        method = arm
        rows = list(csv.DictReader((artifacts / "d_fold_views.csv").open()))
    else:
        is_sham = True
        method = arm.removeprefix("D_SHAM_")
        rows = list(csv.DictReader((artifacts / "d_sham_views.csv").open()))
    selected = [
        row for row in rows
        if (is_sham or row["used_for_outer_score_or_tau"] == "True")
    ]
    require(selected, f"no dispatched D view rows for {phase}/{arm}")
    mask_path = artifacts / ("d_sham_masks.npz" if is_sham else "d_fold_masks.npz")
    with np.load(mask_path, allow_pickle=False) as masks_archive:
        if is_sham:
            mask_keys = [str(x) for x in masks_archive["keys"]]
            mask_arrays = masks_archive["masks"]
        else:
            folds = [str(x) for x in masks_archive["folds"]]
            bases = [str(x) for x in masks_archive["bases"]]
            conditions = [str(x) for x in masks_archive["conditions"]]
            mask_arrays = masks_archive["masks"]
    d_rows = []
    item_to_row = {}
    for row in selected:
        base, cond, view = row["base"], row["condition"], int(row["view"])
        data = inputs.condition(base, cond)
        if is_sham:
            composite = f"{row['held_base']}|{base}|{cond}"
            fold = row["held_base"]
            index = mask_keys.index(composite)
            mask = np.asarray(mask_arrays[index], dtype=bool)
            require(
                int(row["chosen_shift"]) != 0
                and array_sha(mask) == row["chosen_mask_sha256"],
                f"sham shifted mask SHA mismatch for {composite}",
            )
            image = data["images"][view]
            token_ids = json.loads(row["D_SHAM_KB_key_token_ids_row_major_ex_cls"])
            recipe_sha = row["repair_recipe_sha256"]
            original_sha = row["original_image_bytes_sha256"]
            if method == "INTERP":
                repair = inputs.repair_render(
                    data["raw"], data["fit"], mask, "linear_interp",
                    seed=20261204, own=inputs.pl.Own(),
                    starts=inputs.core.STARTS60, spill_px=1,
                )
                image = repair.images_by_view[view]
                require(
                    array_sha(image) == row["repair_image_bytes_sha256"],
                    f"sham repair pixel SHA mismatch {composite}/view={view}",
                )
            intervention = (
                {
                    "mode": "key_block", "layers": list(range(1, 13)),
                    "cls_mode": "both", "include_cls": False,
                    "key_tokens": token_ids,
                }
                if method == "KB" else None
            )
            result_method = "D_KB_SHAM" if method == "KB" else "D_INTERP_SHAM"
        else:
            fold = row["held_base"]
            fidx = folds.index(fold)
            cidx = list(zip(bases, conditions)).index((base, cond))
            mask = np.asarray(mask_arrays[fidx, cidx], dtype=bool)
            require(
                row["mask_sha256"] == hashlib.sha256(
                    np.packbits(mask, bitorder="little").tobytes()
                ).hexdigest(),
                f"D fold mask SHA mismatch {fold}/{base}/{cond}",
            )
            original_sha = row["original_image_bytes_sha256"]
            recipe_sha = row["repair_recipe_sha256"]
            if method == "D_KB":
                image = data["images"][view]
                token_ids = json.loads(
                    row["D_KB_key_token_ids_row_major_ex_cls"]
                )
                intervention = {
                    "mode": "key_block", "layers": list(range(1, 13)),
                    "cls_mode": "both", "include_cls": False,
                    "key_tokens": token_ids,
                }
            elif method == "D_INTERP":
                repair = inputs.repair_render(
                    data["raw"], data["fit"], mask, "linear_interp",
                    own=inputs.pl.Own(), starts=inputs.core.STARTS60, spill_px=1,
                )
                image = repair.images_by_view[view]
                intervention = None
                require(
                    array_sha(image) == row["repair_image_bytes_sha256"],
                    f"D repair pixel SHA mismatch {fold}/{base}/{cond}/view={view}",
                )
            else:
                raise WorkerError(f"unknown D arm {method}")
            result_method = method
        require(
            array_sha(image) == row["repair_image_bytes_sha256"]
            if (method in {"INTERP"} or (is_sham and method == "INTERP"))
            else array_sha(data["images"][view]) == original_sha,
            f"D source pixel SHA mismatch {base}|{cond}/view={view}",
        )
        view_key = f"{row['held_base']}|{base}|{cond}|{view}"
        payload = None if intervention is None else intervention
        item = {
            "key": view_key, "image": image,
            "intervention_payload": payload,
        }
        d_rows.append(item)
        item_to_row[view_key] = (
            row, result_method, recipe_sha, original_sha, array_sha(image), fold
        )
    token_by_key, n_forwards = _encode_unique(inputs, enc, d_rows)

    from analyze_block_m import TokenScorer
    scorer = TokenScorer(inputs.i96_code, inputs.vlm_src)
    outputs = {}
    provenance = []
    for key, tokens in token_by_key.items():
        row, result_method, recipe_sha, original_sha, pixel_sha, fold = item_to_row[key]
        base, cond, view = row["base"], row["condition"], int(row["view"])
        final = inputs.final_tokens(base, cond)
        query = final.copy()
        query[view] = tokens
        score_windows = scorer.score_lmp_windows(query, final)
        cache_key = f"{result_method}|{fold}|{base}|{cond}"
        if cache_key not in outputs:
            outputs[cache_key] = inputs.final_lmp_views(base, cond).copy()
        outputs[cache_key][view] = score_windows[view]
        provenance.append({
            "fold": fold, "arm": arm, "view": view,
            "ref": "original_c_FINAL", "base": base, "condition": cond,
            "original_pixel_sha256": original_sha,
            "pixel_sha256": pixel_sha,
            "repair_recipe_sha256": recipe_sha,
            "score_sha256": hashlib.sha256(
                np.ascontiguousarray(score_windows[view].astype("<f8")).view(np.uint8)
            ).hexdigest(),
            "repair_view_score_cache_key": cache_key,
        })
    require(len(outputs) == len({row[0]["held_base"] + "|" + row[0]["base"] + "|" +
                                 row[0]["condition"] for row in item_to_row.values()}),
            "D per-condition score cache cardinality mismatch")
    cache_sha = {
        key: hashlib.sha256(
            np.ascontiguousarray(value.astype("<f8")).view(np.uint8)
        ).hexdigest()
        for key, value in outputs.items()
    }
    for row in provenance:
        row["repair_view_score_cache_sha256"] = cache_sha[
            row["repair_view_score_cache_key"]
        ]
    return outputs, provenance, n_forwards


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--bundle-sha256", required=True)
    parser.add_argument("--phase", choices=("smoke", "M", "D_main", "D_sham"), required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--n-forward", type=int, required=True)
    parser.add_argument("--inputs-sha256", required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--result-root", type=Path, required=True)
    args = parser.parse_args()
    result = execute(args)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (WorkerError, OSError, KeyError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, sort_keys=True), file=sys.stderr)
        raise SystemExit(2)
