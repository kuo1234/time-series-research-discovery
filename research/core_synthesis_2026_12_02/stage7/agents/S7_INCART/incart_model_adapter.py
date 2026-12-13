#!/usr/bin/env python3
"""INCART-only modelling adapter for the S7 guard (EDB-A8 §3, EDB-A9).

Modelling side only: given the label-free INCART inputs
(``prepare_incart_s7_inputs.py``) and one Stage-7 system's full-pool final
model (three seeds + full-pool context scaler), rebuild the system's inputs,
predict point probabilities per seed with the full-sequence hidden mean, average
the three seeds, and freeze the scores with a receipt.  No label is opened or
accepted here; custody roots are named only so that ``install_label_guard`` can
abort on any open() under them.  Metrics are computed only by
``incart_custodian_eval.py``.

Systems: ``P2``, ``P3-RANK``, ``P3-PATH``, ``P4-ROUTE`` (guarded) and
``P4-ROUTE+PT`` (diagnostic).  Fixed references: ``B0`` and ``P1`` (the P2
full-pool Phase-1 selection; B0 in the formal Phase-1 result).
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import incart_contract as c  # noqa: E402

HOME = Path.home()
DEFAULT_CUSTODY_ROOTS = (
    HOME / "core2612/S4_DATA/confirm_incart_v1/raw",
    HOME / "core2612/S4_DATA/confirm_incart_v1/sealed",
    HOME / "core2612/S4_DATA/confirm_incart_v1/unsealed",
    HOME / "core2612/S4_DATA/confirm_incart_v1/unsealed_s5",
    HOME / "core2612/S5_P5/results/development_evaluation",
    HOME / "core2612/S5_P5/results/d_b_evaluation.json",
)
MODEL_SYSTEMS = (*c.GUARDED_SYSTEMS, *c.DIAGNOSTIC_SYSTEMS)


# --------------------------------------------------------------------------- guard
def install_label_guard(custody_roots: Sequence[Path]) -> None:
    """Abort the process on any open() of a path inside a custody root.

    Canonical (symlink-resolved) comparison; cannot be uninstalled.  The
    modelling CLI installs it before loading any input or weight.
    """
    roots = tuple(os.path.realpath(str(p)) for p in custody_roots)

    def hook(event, args):
        if event != "open" or not args:
            return
        target = args[0]
        if isinstance(target, int):
            return
        if isinstance(target, bytes):
            target = os.fsdecode(target)
        path = os.path.realpath(str(target))
        for root in roots:
            if path == root or path.startswith(root.rstrip(os.sep) + os.sep):
                raise PermissionError(f"INCART modelling side may not open custody path {path}")

    sys.addaudithook(hook)


def _import_stage7(*names: str):
    for sub in ("S7_P1", "S7_A4", "S7_P2", "S7_P3", "S7_P4"):
        path = str(c.AGENTS / sub)
        if path not in sys.path:
            sys.path.insert(0, path)
    import importlib

    return [importlib.import_module(name) for name in names]


# --------------------------------------------------------------------------- inputs
def load_inputs(input_dir: Path, *, formal: bool = True) -> tuple[dict, dict[str, dict]]:
    """Validate the label-free INCART input set and return arrays per record."""
    input_dir = Path(input_dir)
    manifest_path = input_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"INCART S7 inputs are not prepared: {manifest_path}")
    manifest = c.read_json(manifest_path)
    c.require(manifest.get("schema") == c.INPUT_SCHEMA
              and manifest.get("status") == "PASS_LABEL_FREE_INPUTS"
              and manifest.get("labels_read") is False
              and manifest.get("metrics_computed") is False, "INCART input manifest contract")
    c.require(manifest.get("score_names") == list(c.INPUT_SCORES), "score name order")
    if formal:
        c.require(manifest.get("synthetic") is False and manifest.get("crop_points") == c.CROP_POINTS,
                  "formal guard requires the real 40,000-point S7 inputs")
    records = manifest["records"]
    ids = [str(r["record_id"]) for r in records]
    c.require(len(set(ids)) == len(ids) and c.id_list_sha256(ids) == manifest["record_ids_sha256"],
              "INCART input record set")
    if formal:
        c.require(len(ids) == c.N_RECORDS, "formal guard requires all 75 INCART records")
    out = {}
    for row in records:
        rid = str(row["record_id"])
        token_path = input_dir / row["token_file"]
        score_path = input_dir / row["score_file"]
        c.require(c.file_sha256(token_path) == row["token_file_sha256"], f"{rid}: token file hash")
        c.require(c.file_sha256(score_path) == row["score_file_sha256"], f"{rid}: score file hash")
        tokens = np.load(token_path, mmap_mode="r", allow_pickle=False)
        length = int(row["length"])
        starts = c.registered_starts(length)
        c.require(tokens.dtype == np.float16 and tokens.shape == (len(starts), c.N_COLS, c.D_TOKEN)
                  and row["n_windows"] == len(starts)
                  and c.array_sha256(starts) == row["starts_sha256"]
                  and c.array_sha256(np.asarray(tokens)) == row["token_sha256"], f"{rid}: tokens")
        with np.load(score_path, allow_pickle=False) as archive:
            c.require(sorted(archive.files) == sorted(c.INPUT_SCORES), f"{rid}: score keys")
            scores = {k: np.asarray(archive[k], dtype=np.float32) for k in c.INPUT_SCORES}
        for name, value in scores.items():
            c.require(value.shape == (length,) and np.isfinite(value).all()
                      and c.array_sha256(value) == row["score_sha256"][name], f"{rid}/{name}: score")
        out[rid] = {"tokens": tokens, "starts": starts, "length": length, "scores": scores,
                    "token_sha256": row["token_sha256"]}
    return manifest, out


# --------------------------------------------------------------------------- bundles
@dataclass
class SystemBundle:
    system: str
    checkpoints: dict[int, Path]
    checkpoint_sha256: dict[int, str]
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    scaler_fit_ids_sha256: str
    n_fit_ids: int
    source: dict
    phase1_selection: dict | None = None
    synthetic: bool = False
    extra: dict = field(default_factory=dict)


def _scaler_arrays(scaler: Mapping, dim: int, where: str) -> tuple[np.ndarray, np.ndarray, str, int]:
    fit_ids = [str(s) for s in scaler["fit_ids"]]
    mean = np.asarray(scaler["mean"], dtype=np.float32)
    scale = np.asarray(scaler["scale"], dtype=np.float32)
    c.require(mean.shape == (dim,) and scale.shape == (dim,) and np.isfinite(mean).all()
              and np.isfinite(scale).all() and (scale > 0).all(), f"{where}: scaler shape/values")
    digest = c.id_list_sha256(fit_ids)
    if "fit_ids_sha256" in scaler:
        c.require(scaler["fit_ids_sha256"] == digest, f"{where}: scaler fit-ID hash")
    return mean, scale, digest, len(fit_ids)


def bundle_from_final_receipt(system: str, receipt_path: Path, *,
                              expected_sha256: str | None = None,
                              synthetic_ok: bool = False) -> SystemBundle:
    """P2 / P3-RANK / P3-PATH: bind the full-pool final training receipt."""
    c.require(system in ("P2", "P3-RANK", "P3-PATH"), f"{system} has no P2-style receipt")
    receipt_path = Path(receipt_path)
    digest = c.file_sha256(receipt_path)
    if expected_sha256 is not None:
        c.require(digest == expected_sha256, f"{system}: final receipt SHA-256 differs")
    receipt = c.read_json(receipt_path)
    allowed = {"PASS_TRAINED"} | ({"PASS_SYNTHETIC_ONLY"} if synthetic_ok else set())
    c.require(receipt.get("status") in allowed, f"{system}: final receipt status")
    if system == "P2":
        c.require(receipt.get("schema") == "s7-p2-final-training-receipt-v1"
                  and "P2" in receipt.get("modes", []), "P2 final receipt schema/modes")
        rows = [r for r in receipt["training"] if r.get("mode") == "P2"]
    else:
        c.require(receipt.get("schema") == "s7-p3-final-training-receipt-v1"
                  and receipt.get("arm") == system, f"{system} final receipt schema/arm")
        rows = [r for r in receipt["training"] if r.get("arm") == system]
    c.require(sorted(int(r["seed"]) for r in rows) == list(c.SEEDS), f"{system}: three seeds")
    checkpoints = {}
    for row in rows:
        c.require(row.get("outer_fold") is None and list(row.get("test_ids", [])) == []
                  and row.get("checkpoint"), f"{system}/{row['seed']}: not a full-pool final fit")
        checkpoints[int(row["seed"])] = Path(row["checkpoint"])
    mean, scale, fit_sha, n_fit = _scaler_arrays(receipt["context_scaler"], 6, system)
    c.require(fit_sha == receipt.get("cohort_ids_sha256"), f"{system}: scaler is not full-pool")
    selection = receipt.get("phase1_final_selection")
    c.require(isinstance(selection, dict), f"{system}: missing Phase-1 final selection")
    return SystemBundle(
        system=system, checkpoints=checkpoints,
        checkpoint_sha256={s: c.file_sha256(p) for s, p in checkpoints.items()},
        scaler_mean=mean, scaler_scale=scale, scaler_fit_ids_sha256=fit_sha, n_fit_ids=n_fit,
        source={"receipt": str(receipt_path), "receipt_sha256": digest},
        phase1_selection={k: selection.get(k) for k in ("R", "T", "H")},
        synthetic=receipt.get("status") != "PASS_TRAINED",
    )


def bundle_from_p4_final_dir(system: str, final_dir: Path, *, status_path: Path | None = None,
                             synthetic_ok: bool = False) -> SystemBundle:
    """P4-ROUTE / P4-ROUTE+PT: ``final/route_<seed>.pt`` (scaler inside)."""
    import torch

    c.require(system in ("P4-ROUTE", "P4-ROUTE+PT"), f"{system} is not a P4 arm")
    final_dir = Path(final_dir)
    checkpoints = {s: final_dir / f"route_{s}.pt" for s in c.SEEDS}
    scalers, source = [], {"final_dir": str(final_dir)}
    if status_path is not None:
        status = c.read_json(status_path)
        c.require(status.get("status") == "P4_COMPLETE", "P4 run is not complete")
        c.require(status.get("synthetic") is False or synthetic_ok, "P4 status is synthetic")
        listed = sorted(os.path.realpath(p) for p in status["final_models_by_arm"][system])
        c.require(listed == sorted(os.path.realpath(p) for p in checkpoints.values()),
                  "P4 STATUS final model list differs")
        source.update(status=str(status_path), status_sha256=c.file_sha256(status_path))
    for seed, path in checkpoints.items():
        ck = torch.load(path, map_location="cpu", weights_only=True)
        c.require(ck["seed"] == seed and ck["arm"] == system and ck["split"] == "final",
                  f"{system}/{seed}: checkpoint identity")
        scalers.append(ck["scaler"])
    first = scalers[0]
    c.require(all(s == first for s in scalers), f"{system}: seed scalers differ")
    dim = 21 if system == "P4-ROUTE+PT" else 18
    mean, scale, fit_sha, n_fit = _scaler_arrays(first, dim, system)
    return SystemBundle(
        system=system, checkpoints=checkpoints,
        checkpoint_sha256={s: c.file_sha256(p) for s, p in checkpoints.items()},
        scaler_mean=mean, scaler_scale=scale, scaler_fit_ids_sha256=fit_sha, n_fit_ids=n_fit,
        source=source, synthetic=status_path is None,
    )


# --------------------------------------------------------------------------- inputs per system
def p1_score_name(selection: Mapping) -> str:
    """Full-pool Phase-1 selection -> stored INCART point score.

    B0 (all None) -> ``B0``; T7 -> ``B0__T7_k3`` (the slot P4 verifies against
    P2's T7 context, ``p4_route.partitions``).  Anything else fails closed.
    """
    choice = {k: selection.get(k) for k in ("R", "T", "H")}
    if choice == {"R": None, "T": None, "H": None}:
        return "B0"
    if choice == {"R": None, "T": "T7", "H": None}:
        return "B0__T7_k3"
    raise c.IncartContractError(f"no INCART score is prepared for Phase-1 selection {choice}")


def build_items(bundle: SystemBundle, inputs: Mapping[str, dict]) -> dict[str, object]:
    data, = _import_stage7("p2_data")
    items = {}
    if bundle.system in ("P2", "P3-RANK", "P3-PATH"):
        p1_name = p1_score_name(bundle.phase1_selection)
        for rid, rec in inputs.items():
            experts = (rec["scores"][p1_name], rec["scores"]["B0"])
            starts = rec["starts"]
            items[rid] = data.P2SeriesInput(
                tokens=rec["tokens"],
                expert_logits=np.stack(
                    [data.point_scores_to_column_rank_logits(v, starts) for v in experts], axis=-1),
                starts=starts, length=rec["length"],
                sequence_stats=data.grid_context_stats(
                    [data.point_scores_to_grid_max(v, starts) for v in experts]),
                token_sha256=rec["token_sha256"], expert_names=("P1", "B0"),
            )
        return items
    route, p4_pt = _import_stage7("p4_route", "p4_pt")
    for rid, rec in inputs.items():
        token = {"tokens": rec["tokens"], "starts": rec["starts"], "length": rec["length"],
                 "token_sha256": rec["token_sha256"]}
        item = route.series(token, rec["scores"])
        if bundle.system == "P4-ROUTE+PT":
            p4_pt.augment(item, rec["scores"]["PT"].astype(np.float64))
        items[rid] = item
    return items


def _make_model(system: str):
    if system in ("P2", "P3-RANK"):
        p2, = _import_stage7("p2_model")
        return p2.P2EGRModel(2)
    if system == "P3-PATH":
        p3, = _import_stage7("p3_model")
        return p3.P3PathModel(2)
    route, = _import_stage7("p4_route")
    return route.Route(system)


def _check_checkpoint(bundle: SystemBundle, seed: int, ck: Mapping) -> None:
    c.require(int(ck["seed"]) == seed, f"{bundle.system}/{seed}: checkpoint seed")
    if bundle.system == "P2":
        c.require(ck.get("mode") == "P2" and ck.get("fixed_expert_count") == 2, "P2 checkpoint")
    elif bundle.system in ("P3-RANK", "P3-PATH"):
        c.require(ck.get("arm") == bundle.system and ck.get("fixed_expert_count") == 2,
                  f"{bundle.system} checkpoint")
    else:
        c.require(ck.get("arm") == bundle.system and ck.get("split") == "final", "P4 checkpoint")
    if "training" in ck:
        c.require(list(ck["training"].get("test_ids", [])) == [], "checkpoint is not full-pool")


def predict_system(bundle: SystemBundle, inputs: Mapping[str, dict], *, device: str = "cpu"
                   ) -> tuple[dict[str, np.ndarray], dict[int, dict[str, np.ndarray]], dict]:
    """Per-seed point probabilities and their three-seed mean."""
    import torch

    p2, = _import_stage7("p2_model")
    c.require(sorted(bundle.checkpoints) == list(c.SEEDS), "exactly the three registered seeds")
    items = build_items(bundle, inputs)
    ctx = {}
    for rid, item in items.items():
        stats = np.asarray(item.sequence_stats, dtype=np.float32)
        c.require(stats.shape == bundle.scaler_mean.shape, f"{rid}: context width vs scaler")
        ctx[rid] = ((stats - bundle.scaler_mean) / bundle.scaler_scale).astype(np.float32)
        c.require(np.isfinite(ctx[rid]).all(), f"{rid}: non-finite scaled context")
    per_seed, gates = {}, {}
    dev = torch.device(device)
    for seed in c.SEEDS:
        path = bundle.checkpoints[seed]
        c.require(c.file_sha256(path) == bundle.checkpoint_sha256[seed], f"{seed}: checkpoint changed")
        ck = torch.load(path, map_location="cpu", weights_only=True)
        _check_checkpoint(bundle, seed, ck)
        model = _make_model(bundle.system)
        model.load_state_dict(ck["state_dict"], strict=True)
        model = model.to(dev).eval()
        per_seed[seed], gates[seed] = {}, {}
        for rid in sorted(items):
            item = items[rid]
            item.hidden_mean = p2._model_hidden_mean(model, item.tokens, dev)
            if bundle.system == "P3-PATH":
                p3, = _import_stage7("p3_model")
                score, gate = p3._path_predict_one(model, item, ctx[rid], dev)
            elif bundle.system == "P4-ROUTE+PT":
                p4_pt, = _import_stage7("p4_pt")
                score, gate = p4_pt.predict(model, item, ctx[rid], dev)
            else:  # P2, P3-RANK, P4-ROUTE all use the P2 window predictor (as in training)
                score, gate = p2._predict_one(model, "P2", item, ctx[rid], dev)
            score = np.asarray(score, dtype=np.float32)
            c.require(score.shape == (item.length,) and np.isfinite(score).all(),
                      f"{bundle.system}/{seed}/{rid}: malformed probabilities")
            per_seed[seed][rid] = score
            gates[seed][rid] = np.asarray(gate, dtype=np.float32)
    mean = p2.mean_seed_probabilities(per_seed)
    gate_mean = {rid: np.mean([gates[s][rid] for s in c.SEEDS], axis=0, dtype=np.float64)
                 .astype(np.float32) for rid in items}
    return mean, per_seed, gate_mean


# --------------------------------------------------------------------------- freeze
def _freeze(out_root: Path, name: str, scores: Mapping[str, np.ndarray], *, kind: str,
            input_manifest: Mapping, extra: Mapping, seed_scores=None) -> dict:
    folder = c.freeze_dir(out_root, name)
    c.require(not (folder / "receipt.json").exists(), f"{name}: freeze already exists")
    folder.mkdir(parents=True, exist_ok=True)
    arrays = {rid: np.asarray(v, dtype=np.float32) for rid, v in sorted(scores.items())}
    ids = sorted(arrays)
    c.require(ids == sorted(r["record_id"] for r in input_manifest["records"]),
              f"{name}: scores do not cover every input record")
    receipt = {
        "schema": c.FREEZE_SCHEMA,
        "system": name,
        "kind": kind,
        "n_records": len(ids),
        "record_ids_sha256": c.id_list_sha256(ids),
        "lengths": {rid: int(len(v)) for rid, v in arrays.items()},
        "per_record_sha256": {rid: c.array_sha256(v) for rid, v in arrays.items()},
        "scores_file_sha256": c.atomic_npz(folder / "scores.npz", arrays),
        "input_manifest_sha256": c.file_sha256(Path(input_manifest["_path"])),
        "input_record_ids_sha256": input_manifest["record_ids_sha256"],
        "synthetic_inputs": bool(input_manifest.get("synthetic")),
        "labels_read": False,
        "metrics_computed": False,
        "created_utc": c.utc_now(),
        "code_sha256": {p.name: c.file_sha256(p) for p in (
            Path(__file__).resolve(), HERE / "incart_contract.py")},
        **extra,
    }
    if seed_scores is not None:
        receipt["seed_score_files_sha256"] = {
            str(seed): c.atomic_npz(folder / f"seed_{seed}.npz", values)
            for seed, values in seed_scores.items()}
    receipt["receipt_sha256"] = c.atomic_json(folder / "receipt.json", receipt)
    return receipt


def freeze_system(out_root: Path, bundle: SystemBundle, input_dir: Path, *,
                  device: str = "cpu", formal: bool = True) -> dict:
    manifest, inputs = load_inputs(input_dir, formal=formal)
    manifest["_path"] = str(Path(input_dir) / "manifest.json")
    if formal:
        c.require(not bundle.synthetic, "formal guard refuses synthetic final models")
    mean, per_seed, gates = predict_system(bundle, inputs, device=device)
    folder = c.freeze_dir(out_root, bundle.system)
    folder.mkdir(parents=True, exist_ok=True)
    c.atomic_npz(folder / "gate_means.npz", gates)
    return _freeze(out_root, bundle.system, mean, kind="full_pool_three_seed_mean",
                   input_manifest=manifest, seed_scores=per_seed, extra={
                       "seeds": list(c.SEEDS),
                       "checkpoints": {str(s): {"path": str(p), "sha256": bundle.checkpoint_sha256[s]}
                                       for s, p in bundle.checkpoints.items()},
                       "scaler": {"mean": bundle.scaler_mean.tolist(),
                                  "scale": bundle.scaler_scale.tolist(),
                                  "fit_ids_sha256": bundle.scaler_fit_ids_sha256,
                                  "n_fit_ids": bundle.n_fit_ids},
                       "phase1_selection": bundle.phase1_selection,
                       "model_source": bundle.source,
                       "synthetic_model": bundle.synthetic,
                       "hidden_mean": "full-sequence mean per seed model (p2._model_hidden_mean)",
                   })


def freeze_reference(out_root: Path, name: str, input_dir: Path, *,
                     selection: Mapping | None = None, source: Mapping | None = None,
                     formal: bool = True) -> dict:
    """B0, or P1 = the full-pool Phase-1 selection (deterministic; no seeds)."""
    c.require(name in c.REFERENCE_SYSTEMS, f"unknown reference {name}")
    manifest, inputs = load_inputs(input_dir, formal=formal)
    manifest["_path"] = str(Path(input_dir) / "manifest.json")
    if name == "B0":
        score_name = "B0"
    else:
        c.require(selection is not None, "P1 needs the full-pool Phase-1 selection")
        score_name = p1_score_name(selection)
    scores = {rid: rec["scores"][score_name] for rid, rec in inputs.items()}
    return _freeze(out_root, name, scores, kind="fixed_zero_shot_point_score",
                   input_manifest=manifest, extra={
                       "score_name": score_name, "phase1_selection": dict(selection or {}),
                       "selection_source": dict(source or {})})


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="INCART-only S7 modelling adapter (label-free)")
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--system", choices=MODEL_SYSTEMS)
    what.add_argument("--reference", choices=c.REFERENCE_SYSTEMS)
    parser.add_argument("--final-receipt", type=Path, help="P2/P3 final training receipt "
                        "(for --reference P1: the P2 final receipt carrying the selection)")
    parser.add_argument("--final-receipt-sha256")
    parser.add_argument("--p4-final-dir", type=Path)
    parser.add_argument("--p4-status", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--custody-root", type=Path, action="append")
    parser.add_argument("--synthetic", action="store_true", help="tests only")
    args = parser.parse_args(argv)
    install_label_guard(args.custody_root or DEFAULT_CUSTODY_ROOTS)
    formal = not args.synthetic
    if args.reference:
        selection = source = None
        if args.reference == "P1":
            receipt = c.read_json(args.final_receipt)
            if args.final_receipt_sha256:
                c.require(c.file_sha256(args.final_receipt) == args.final_receipt_sha256, "receipt SHA")
            c.require(receipt.get("schema") == "s7-p2-final-training-receipt-v1", "P1 needs P2 receipt")
            selection = receipt["phase1_final_selection"]
            source = {"receipt": str(args.final_receipt),
                      "receipt_sha256": c.file_sha256(args.final_receipt)}
        result = freeze_reference(args.out, args.reference, args.inputs, selection=selection,
                                  source=source, formal=formal)
    else:
        if args.system.startswith("P4"):
            bundle = bundle_from_p4_final_dir(args.system, args.p4_final_dir,
                                              status_path=args.p4_status, synthetic_ok=args.synthetic)
        else:
            bundle = bundle_from_final_receipt(args.system, args.final_receipt,
                                               expected_sha256=args.final_receipt_sha256,
                                               synthetic_ok=args.synthetic)
        result = freeze_system(args.out, bundle, args.inputs, device=args.device, formal=formal)
    print(result["system"], result["n_records"], result["receipt_sha256"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
