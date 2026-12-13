#!/usr/bin/env python3
"""Custodian side of the S7 INCART guard (EDB-A9).  Labels are read only here.

Order of operations (fail-closed; every failure -> ``NOT_MET_UNAVAILABLE``):

1. re-verify the frozen score sets of the system, its A9 control and B0
   (receipt + file + per-record hashes, identical record set and input
   manifest).  Nothing is labelled yet; a missing/invalid freeze returns
   without calling the label source;
2. read INCART labels through the label source (formal: the frozen S5-P5 D-B
   custody path, INCART-only — the MCM label loop of ``evaluate_db`` is not
   run);
3. drop single-class records (D-B rule), compute per-record VUS-PR
   (formal: ``lab.vus_pr(score, labels, sw=100)``), check the registered common
   scope (56 records / 27 patients);
4. patient-equal contrast (mean within patient, then equal patient weight;
   P5 ``_unit_bootstrap`` reproduced verbatim, 10,000 draws, seed
   202712100504) and the guard: point estimate >= -0.020 -> ``MET``.

This module never imports torch or the modelling adapter.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Callable, Mapping, Protocol, Sequence

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import incart_contract as c  # noqa: E402

Metric = Callable[[np.ndarray, np.ndarray], float]
CUSTODY_OWNER = "S7 INCART-only adaptation of frozen S5-P5 D-B evaluator"
TRANSFER_SCHEMA = {
    "P2": "s7-p2-incart-transfer-v1",
    "P3-RANK": "s7-p3-incart-transfer-v1",
    "P3-PATH": "s7-p3-incart-transfer-v1",
    "P4-ROUTE": "s7-p4-incart-transfer-v1",
}


class LabelSource(Protocol):
    def load(self, record_ids: Sequence[str], length: int) -> dict[str, dict]: ...

    def describe(self) -> dict: ...


class ArrayLabelSource:
    """In-memory labels (synthetic tests).  ``labels[rid] = (unit, cohort, array)``."""

    def __init__(self, labels: Mapping[str, tuple[str, str, np.ndarray]]):
        self._labels = dict(labels)
        self.calls = 0

    def load(self, record_ids, length):
        self.calls += 1
        return {rid: {"unit": str(u), "cohort": str(k), "labels": np.asarray(y, dtype=np.uint8)}
                for rid, (u, k, y) in self._labels.items()}

    def describe(self):
        return {"source": "synthetic in-memory labels"}


class FrozenP5IncartLabels:
    """INCART-only re-implementation of P5 ``_read_custodian_labels`` (kuo only).

    Same receipt revalidation, provenance validation, file hashes, identity
    checks and ``[:40000]`` slice; the MCM label loop is omitted.
    """

    def __init__(self, core: Path = Path.home() / "core2612"):
        self.core = Path(core)
        p4 = self.core / "S5_P4"
        self.paths = {
            "evaluator": p4 / "code/s5_p4_a1_evaluate_once.py",
            "custodian": self.core / "S5_DATA/unseal_incart_s5_after_score_freeze.py",
            "receipt": p4 / "A1/freeze_receipt.json",
            "cohorts": p4 / "inputs/incart_s5_cohorts_v1.csv",
            "roster": self.core / "S5_DATA/incart_s5_unseal_roster_v1.csv",
            "mcm_manifest": p4 / "external/MCM/label_free_manifest.csv",
            "s5_labels": self.core / "S4_DATA/confirm_incart_v1/unsealed_s5/labels",
            "s4_labels": self.core / "S4_DATA/confirm_incart_v1/unsealed/labels",
        }
        self.provenance: dict | None = None

    @staticmethod
    def _module(name: str, path: Path):
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot load frozen module: {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def load(self, record_ids, length):
        p = self.paths
        evaluator = self._module("s5_p4_a1_evaluate_once_for_s7_incart", p["evaluator"])
        custodian = evaluator.import_custodian(p["custodian"])
        receipt_sha = evaluator.EXPECTED_S5_RECEIPT_SHA256
        validation = custodian.validate_score_receipt(
            receipt_path=p["receipt"], expected_receipt_sha256=receipt_sha,
            base_root=self.core, cohort_csv=p["cohorts"], roster_path=p["roster"],
            mcm_manifest_path=p["mcm_manifest"])
        c.require(validation.get("status") == "PASS_RECEIPT"
                  and c.file_sha256(p["receipt"]) == receipt_sha,
                  "previously released P4 label receipt failed revalidation")
        cohorts = evaluator.read_csv_rows(p["cohorts"])
        mcm_inventory = custodian.read_mcm_scored_inventory(p["mcm_manifest"])  # metadata only
        provenance = evaluator.validate_label_provenance(
            custodian=custodian, receipt_sha256=receipt_sha, cohort_rows=cohorts,
            mcm_inventory=mcm_inventory)
        labels = {}
        for row in cohorts:
            rid = str(row["record_id"])
            cohort = str(row["cohort"])
            unit = custodian.normalize_patient_id(row["patient_id"])
            if cohort in ("INCART-S", "INCART-P"):
                path = p["s5_labels"] / f"{rid}.npz"
                expected = provenance["s5_label_file_sha256"][f"labels/{rid}.npz"]
            else:
                path = p["s4_labels"] / f"{rid}.npz"
                expected = provenance["stage4_released_label_npz_sha256"][rid]
            c.require(path.is_file() and c.file_sha256(path) == expected,
                      f"INCART label hash mismatch: {rid}")
            saved = evaluator.load_label_npz(path, required_fields={"label", "record_id", "patient_id"})
            c.require(str(saved["record_id"].item()) == rid
                      and custodian.normalize_patient_id(saved["patient_id"].item()) == unit,
                      f"INCART label identity mismatch: {rid}")
            y = np.asarray(saved["label"], dtype=np.uint8)[:length]
            c.require(y.shape == (length,) and np.isin(y, (0, 1)).all(),
                      f"INCART label shape/content invalid: {rid}")
            labels[rid] = {"unit": unit, "cohort": cohort, "labels": y}
        self.provenance = {
            "p4_score_receipt_sha256": receipt_sha,
            "status": "PASS_RECEIPT_AND_UNSEAL_LEDGER_REVALIDATION",
            "provenance": provenance,
            "code_sha256": {k: c.file_sha256(v) for k, v in p.items()
                            if k in ("evaluator", "custodian")},
        }
        return labels

    def describe(self):
        return {"source": "S5-P5 D-B custody (INCART-only adapter)",
                "label_dirs": ["unsealed_s5/labels (INCART-S/P)", "unsealed/labels (others)"],
                **(self.provenance or {})}


def load_formal_vus_pr(core: Path = Path.home() / "core2612") -> tuple[Metric, dict]:
    """``lab.vus_pr(sw=100)`` from the S4_MAIN lab used by P5 D-B (kuo)."""
    code = core / "S4_MAIN/lab_remote/code"
    if str(code) not in sys.path:
        sys.path.insert(0, str(code))
    import lab

    def metric(score, labels):
        return float(lab.vus_pr(score, labels, sw=c.VUS_SLIDING_WINDOW))

    return metric, {"metric": "lab.vus_pr(sw=100)", "lab_sha256": c.file_sha256(Path(lab.__file__))}


# --------------------------------------------------------------------------- statistics
def unit_bootstrap(frame: pd.DataFrame, left: str, right: str, scope: str) -> dict:
    """Verbatim P5 ``p5_db_evaluation._unit_bootstrap`` (+ ``point_estimate`` alias)."""
    grouped = frame.groupby("unit", sort=True)[[left, right]].mean()
    differences = (grouped[left] - grouped[right]).to_numpy(dtype=np.float64)
    if not len(differences) or not np.isfinite(differences).all():
        raise RuntimeError(f"Invalid D-B unit bootstrap input: {scope}/{left}-{right}")
    rng = np.random.default_rng(c.BOOTSTRAP_SEED)
    draws = differences[
        rng.integers(0, len(differences), size=(c.BOOTSTRAPS, len(differences)))
    ].mean(axis=1)
    loo = [
        float(np.delete(differences, index).mean())
        for index in range(len(differences))
        if len(differences) > 1
    ]
    result = {
        "scope": scope,
        "left": left,
        "right": right,
        "n_units": int(len(differences)),
        "difference": float(differences.mean()),
        "ci_low_2_5": float(np.percentile(draws, 2.5)),
        "ci_high_97_5": float(np.percentile(draws, 97.5)),
        "leave_one_unit_out_min": min(loo) if loo else None,
        "leave_one_unit_out_max": max(loo) if loo else None,
        "bootstrap_replicates": c.BOOTSTRAPS,
        "bootstrap_seed": c.BOOTSTRAP_SEED,
        "unit_differences": differences.tolist(),
    }
    # Keep the legacy alias identical to the canonical difference.
    result["point_estimate"] = result["difference"]
    return result


def guard_status(point_estimate: float) -> str:
    if point_estimate is None or not np.isfinite(point_estimate):
        return c.STATUS_UNAVAILABLE
    return c.STATUS_MET if point_estimate >= c.GUARD_THRESHOLD - c.GUARD_FLOAT_TOLERANCE \
        else c.STATUS_NOT_MET


def _unavailable(system: str, control: str, reason: str, *, labels_read: bool, **extra) -> dict:
    return {
        "schema": c.GUARD_SCHEMA,
        "system": system,
        "control": control,
        "guard": {"status": c.STATUS_UNAVAILABLE, "reason": reason,
                  "threshold": c.GUARD_THRESHOLD},
        "labels_read": labels_read,
        **extra,
    }


def evaluate_guard(*, system: str, freeze_root: Path, label_source: LabelSource, metric: Metric,
                   metric_info: Mapping | None = None,
                   expected_scope: tuple[int, int] | None = c.EXPECTED_ELIGIBLE_SCOPE,
                   allow_synthetic: bool = False) -> dict:
    """A9 guard for one system.  Never raises for data problems; returns UNAVAILABLE."""
    if system not in c.GUARDED_SYSTEMS:
        raise ValueError(f"{system} has no registered INCART guard")
    control = c.GUARD_CONTROL[system]
    methods = [system, control, "B0"]
    # 1. score freezes first, labels untouched
    freezes, receipts = {}, {}
    for name in methods:
        try:
            receipts[name], freezes[name] = c.load_verified_freeze(freeze_root, name)
        except FileNotFoundError as exc:
            return _unavailable(system, control, f"missing_score_freeze:{name}: {exc}",
                                labels_read=False)
        except (c.IncartContractError, KeyError, ValueError, OSError) as exc:
            return _unavailable(system, control, f"invalid_score_freeze:{name}: {exc}",
                                labels_read=False)
    ids = sorted(freezes[system])
    if any(sorted(freezes[m]) != ids for m in methods) or len(
            {receipts[m]["input_manifest_sha256"] for m in methods}) != 1:
        return _unavailable(system, control, "score_freezes_differ_in_records_or_inputs",
                            labels_read=False)
    synthetic = any(receipts[m].get("synthetic_inputs") or receipts[m].get("synthetic_model")
                    for m in methods)
    if synthetic and not allow_synthetic:
        return _unavailable(system, control, "synthetic_score_freeze_in_formal_guard",
                            labels_read=False)
    freeze_hashes = {m: receipts[m]["receipt_file_sha256"] for m in methods}
    lengths = {rid: len(freezes[system][rid]) for rid in ids}
    if len(set(lengths.values())) != 1:
        return _unavailable(system, control, "unequal_record_lengths", labels_read=False)
    # 2. labels
    try:
        labels = label_source.load(ids, next(iter(lengths.values())))
    except Exception as exc:  # noqa: BLE001 - any custody failure is UNAVAILABLE
        return _unavailable(system, control, f"labels_unavailable: {type(exc).__name__}: {exc}",
                            labels_read=False, score_freeze_receipts=freeze_hashes)
    if sorted(labels) != ids:
        return _unavailable(system, control, "label_and_score_record_sets_differ",
                            labels_read=True, score_freeze_receipts=freeze_hashes)
    # 3. per-record metrics on two-class records
    rows, excluded = [], []
    for rid in ids:
        y = np.asarray(labels[rid]["labels"])
        if y.shape != (lengths[rid],) or not np.isin(y, (0, 1)).all():
            return _unavailable(system, control, f"invalid_labels:{rid}", labels_read=True,
                                score_freeze_receipts=freeze_hashes)
        positives = int(y.sum())
        if positives == 0 or positives == len(y):
            excluded.append(rid)
            continue
        row = {"record_id": rid, "unit": str(labels[rid]["unit"]), "cohort": labels[rid]["cohort"]}
        for name in methods:
            value = float(metric(freezes[name][rid], y))
            if not np.isfinite(value):
                return _unavailable(system, control, f"non_finite_metric:{name}/{rid}",
                                    labels_read=True, score_freeze_receipts=freeze_hashes)
            row[name] = value
        rows.append(row)
    frame = pd.DataFrame(rows)
    n_records = len(frame)
    n_units = int(frame.unit.nunique()) if n_records else 0
    scope = {"records": n_records, "units": n_units, "excluded_single_class": len(excluded),
             "excluded_record_ids": excluded, "expected": list(expected_scope or [])}
    if n_records == 0:
        return _unavailable(system, control, "no_two_class_records", labels_read=True,
                            eligible_scope=scope, score_freeze_receipts=freeze_hashes)
    if expected_scope is not None and (n_records, n_units) != tuple(expected_scope):
        return _unavailable(system, control, "eligible_scope_differs_from_registered_56_27",
                            labels_read=True, eligible_scope=scope,
                            score_freeze_receipts=freeze_hashes)
    # 4. patient-equal contrasts
    primary = unit_bootstrap(frame, system, control, "INCART")
    references = {f"{name} - B0": unit_bootstrap(frame, name, "B0", "INCART")
                  for name in (system, control) if name != "B0"}
    status = guard_status(primary["difference"])
    transfer = {
        "schema": TRANSFER_SCHEMA[system],
        "contrast": f"{system} - {control}",
        "unit": "patient",
        "p5_db_bootstrap": primary,
        "custody_owner": CUSTODY_OWNER,
    }
    return {
        "schema": c.GUARD_SCHEMA,
        "system": system,
        "control": control,
        "guard": {
            "status": status,
            "difference": primary["difference"],
            "point_estimate": primary["difference"],
            "threshold": c.GUARD_THRESHOLD,
            "float_tolerance": c.GUARD_FLOAT_TOLERANCE,
            "rule": "patient-equal VUS-PR(system) - VUS-PR(control) point estimate >= -0.020",
            "ci_is_descriptive_only": True,
        },
        "transfer_block": transfer,
        "reference_vs_B0": references,
        "eligible_scope": scope,
        "per_record_metrics": rows,
        "metric": dict(metric_info or {}),
        "label_source": label_source.describe(),
        "score_freeze_receipts": freeze_hashes,
        "synthetic": bool(synthetic),
        "labels_read": True,
        "EDB_accessed": False,
        "created_utc": c.utc_now(),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="S7 INCART guard (custodian side, kuo only)")
    parser.add_argument("--freeze-root", type=Path, required=True)
    parser.add_argument("--system", choices=c.GUARDED_SYSTEMS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    metric, info = load_formal_vus_pr()
    result = evaluate_guard(system=args.system, freeze_root=args.freeze_root,
                            label_source=FrozenP5IncartLabels(), metric=metric, metric_info=info)
    c.atomic_json(args.out, result)
    print(args.system, result["guard"]["status"], result["guard"].get("point_estimate"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
