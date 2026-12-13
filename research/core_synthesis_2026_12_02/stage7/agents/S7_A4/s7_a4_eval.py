#!/usr/bin/env python3
"""S7-A4 evaluation entry: point-score store -> common mask -> nested selection.

Replaces the superseded ``S7_P1/run_s7_phase1.py`` evaluation path (which is
inert and still wired to the token cache).  ``S7_P1`` is imported read-only and
is never modified.  Everything that computes a candidate-arm metric is routed
through ``s7_a4_lock.GatedMetric`` so it stays refused until the Owner or main
model supplies a run-bound unlock file.

Pipeline (PREREG S7-A4):
  store loader -> primary-arm metric preflight -> common failure mask ->
  5-fold nested R->T->H selection -> OOF -> full-pool final (fold 0) ->
  Eva-343 common-population table (+ descriptive R x T7 interaction table).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

sys.dont_write_bytecode = True

_HERE = Path(__file__).resolve().parent
_P1_DIR = _HERE.parent / "S7_P1"
for _path in (_P1_DIR, _HERE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import s7_p1 as s7  # noqa: E402  (read-only import of the S7_P1 primitives)
import s7_streaming_scores as stream  # noqa: E402
from s7_a4_lock import (  # noqa: E402
    EvaluationLock, GatedMetric, Ledger, file_sha256, score_sha256, tree_sha256,
)

# --------------------------------------------------------------------------
# Constants: the preregistered selection space and wording
# --------------------------------------------------------------------------
STRATA = ("UCR", "TSB-MULTI", "TSB-SINGLE")
PRIMARY_R = tuple(s7.R_CANDIDATES)  # R1a, R1b-x30, R1b-k3, R2
PRIMARY_T = ("T7",)
PRIMARY_H = tuple(s7.H_CANDIDATES)  # H1, H2
PRIMARY_COMPONENTS = (*PRIMARY_R, *PRIMARY_T, *PRIMARY_H)
T7_SUFFIX = f"__T7_k{s7.T7_POOL_K}"
PRIMARY_FUSION_WEIGHT = 0.5
PRIMARY_FUSION_PCT = 50
MIN_ACTIVE_GROUPS = 8
ADMISSION_GAP = 0.03
ADMISSION_CORRELATION = 0.5
EXPECTED_EVA_POPULATION = 343
EXPECTED_ELIGIBLE = 589
B0_PARITY_TOLERANCE = 1e-6
INTERACTION_SEED = 202712100703  # S7-A5 item 3: separate from the outer seed 202712100701
LEGACY_EVA_METHODS = {
    # Eva-table row name -> method name in the S4_BENCH per-series table
    "B0_PCW_x30": "PCW_x30",
    "RAW_x30": "RAW_x30",
    "PCW_k3": "PCW_k3",
    "MatrixProfile": "MatrixProfile",
    "Sub_PCA": "Sub_PCA",
    "discord_multiscale": "discord_multiscale",
    "NUM_knn1_m4": "NUM_knn1_m4",
}
# S4 score keys (in analyze_dev_core.METHOD_KEYS) that the S7 documents refer to
LEGACY_SCORE_KEY_CLAIMS = {
    "RAW_x30": "score_AP_x30_ovl_PONLY",
    "PCW_k3": "score_AP_k3_ovl_PCW_PONLY",
    "PCW_x30": "score_AP_x30_ovl_PCW_PONLY",
}

R_SENSITIVITY_ARMS = {
    "R1a": ("sens_R1a_gap960",),
    "R1b-x30": ("sens_R1b-x30_w480", "sens_R1b-x30_w1920"),
    "R1b-k3": ("sens_R1b-k3_w480", "sens_R1b-k3_w1920"),
    "R2": ("sens_R2_q05", "sens_R2_q20"),
}
T7_SENSITIVITY_K = (1, 5)
H_SENSITIVITY_PCT = (30, 70)

CI_LABEL = "conditional_exploratory_interval"
CI_NOTE = (
    "外折 bootstrap CI 是『固定折與固定選擇下的條件性探索區間』：只重抽來源組，"
    "不重新執行選擇器；結論限於已曝光 DEV 上的巢狀估計。另報五折選擇頻率。"
)
H_NOT_ADMITTED_NOTE = (
    "H 未被准入只代表『此准入政策下未被准入』（含 active_insufficient），"
    "不是『該專家沒有互補性』。"
)
ZERO_EVENT_NOTE = (
    "零事件序列（標籤無正例）在任何臂的指標之前依標籤移除並單獨揭露，不計入 2% 上限。"
)
R1B_NOTE = (
    "R1b 是『固定的不同時間區塊』上的 block-min；區塊依起點切成固定寬度，"
    "跨多個區塊的長事件仍可在每個區塊各提供近鄰。"
)
EVA_DISCLOSURE = (
    "TSB-AD official Eva 350 appeared in the study's development history; "
    "this table is the lineage-eligible Eva 343 common valid population."
)


class FailClosedError(RuntimeError):
    """A NaN/empty/invalid input reached a decision point."""


class SelectionSpaceError(ValueError):
    """A non-whitelisted arm/component was requested by selection or OOF code."""


class StoreIntegrityError(ValueError):
    """The point-score store violates its contract (not a maskable failure)."""


def _validate_constants() -> None:
    base = stream.preregistered_reference_variants()
    if set(PRIMARY_R) - set(base):
        raise AssertionError("primary R arms must exist in the stored variant set")
    if PRIMARY_R != ("R1a", "R1b-x30", "R1b-k3", "R2"):
        raise AssertionError("primary R whitelist changed")
    if PRIMARY_H != ("H1", "H2"):
        raise AssertionError("primary H whitelist changed")
    if s7.T7_POOL_K != 3 or tuple(stream.T7_POOL_SENSITIVITY) != (1, 3, 5):
        raise AssertionError("T7 primary/sensitivity k set changed")
    for variants in R_SENSITIVITY_ARMS.values():
        for name in variants:
            if name not in base:
                raise AssertionError(f"unknown sensitivity arm {name}")


_validate_constants()


# --------------------------------------------------------------------------
# Arm naming and the primary/sensitivity separation (S7-A4 §2(c))
# --------------------------------------------------------------------------
def visual_arm_key(reference: str | None, use_t7: bool) -> str:
    """Stored visual arm for a primary (R, T7) setting; anything else is refused."""
    name = "B0" if reference is None else str(reference)
    if name != "B0" and name not in PRIMARY_R:
        raise SelectionSpaceError(
            f"{reference!r} is not a primary R candidate {PRIMARY_R}"
        )
    return name + (T7_SUFFIX if use_t7 else "")


def fused_arm_key(visual_key: str, expert: str, pct: int = PRIMARY_FUSION_PCT) -> str:
    return f"{visual_key}__{expert}_fusion_w{int(pct):02d}"


def all_visual_arm_names() -> set[str]:
    """The 48 stored visual arms (12 reference variants x {pcw_k1, T7 k1/k3/k5})."""
    base = set(stream.preregistered_reference_variants())
    return base | {f"{n}__T7_k{k}" for n in base for k in stream.T7_POOL_SENSITIVITY}


PRIMARY_VISUAL_ARMS = tuple(
    visual_arm_key(reference, use_t7)
    for reference in (None, *PRIMARY_R)
    for use_t7 in (False, True)
)
_FUSION_RE = re.compile(r"^(?P<visual>.+)__(?P<expert>H[12])_fusion_w(?P<pct>\d\d)$")


def classify_stored_arm(name: str, hydra_available: bool = True) -> str:
    """primary_visual | primary_expert | primary_fusion | sensitivity."""
    if name in PRIMARY_VISUAL_ARMS:
        return "primary_visual"
    if name in PRIMARY_H:
        return "primary_expert" if name != "H2" or hydra_available else "sensitivity"
    match = _FUSION_RE.match(name)
    if (
        match
        and match["visual"] in PRIMARY_VISUAL_ARMS
        and int(match["pct"]) == PRIMARY_FUSION_PCT
        and (match["expert"] != "H2" or hydra_available)
    ):
        return "primary_fusion"
    return "sensitivity"


@dataclass(frozen=True)
class ArmCatalog:
    primary_visual: tuple[str, ...]
    primary_expert: tuple[str, ...]
    primary_fusion: tuple[str, ...]
    sensitivity: tuple[str, ...]

    @property
    def n_total(self) -> int:
        return (
            len(self.primary_visual) + len(self.primary_expert)
            + len(self.primary_fusion) + len(self.sensitivity)
        )

    @property
    def primary(self) -> tuple[str, ...]:
        return (*self.primary_visual, *self.primary_expert, *self.primary_fusion)

    @staticmethod
    def from_arm_names(names: Iterable[str], hydra_available: bool) -> "ArmCatalog":
        groups: dict[str, list[str]] = {
            "primary_visual": [], "primary_expert": [],
            "primary_fusion": [], "sensitivity": [],
        }
        for name in sorted(set(names)):
            groups[classify_stored_arm(name, hydra_available)].append(name)
        catalog = ArmCatalog(**{k: tuple(v) for k, v in groups.items()})
        experts = ("H1", "H2") if hydra_available else ("H1",)
        expected_primary = (
            set(PRIMARY_VISUAL_ARMS) | set(experts)
            | {fused_arm_key(v, e) for v in PRIMARY_VISUAL_ARMS for e in experts}
        )
        if set(catalog.primary) != expected_primary:
            raise StoreIntegrityError(
                "stored arm set lacks primary arms: "
                f"{sorted(expected_primary - set(catalog.primary))}"
            )
        return catalog

    def assert_selection_arm(self, name: str) -> None:
        if name not in self.primary:
            raise SelectionSpaceError(
                f"arm {name!r} is a sensitivity/unknown arm and cannot enter selection"
            )


def combination_name(selected: Mapping[str, str | None]) -> str:
    parts = [selected.get(slot) for slot in ("R", "T", "H")]
    parts = [part for part in parts if part]
    return "+".join(parts) if parts else "B0"


# --------------------------------------------------------------------------
# Point-score store loader (verifies, never computes a metric)
# --------------------------------------------------------------------------
def _canonical_sha(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def pearson_or_one(visual: np.ndarray, expert: np.ndarray) -> float:
    """Series Pearson; degenerate/NaN counts as 1.0 (not evidence of complementarity)."""
    v = np.asarray(visual, dtype=np.float64).reshape(-1)
    e = np.asarray(expert, dtype=np.float64).reshape(-1)
    if v.shape != e.shape:
        raise ValueError("visual/expert point score length mismatch")
    if len(v) >= 2 and np.std(v) > 0 and np.std(e) > 0:
        corr = float(np.corrcoef(v, e)[0, 1])
        return corr if np.isfinite(corr) else 1.0
    return 1.0


class PointScoreStore:
    """Validated view of the S7 streamed point-score store (338 or 193 arms/ID).

    Loader failures that are series-level (missing store, non-finite primary
    scores) are *recorded* in ``failures`` and later fed to the common mask;
    contract violations (hash/schema/shape/H-availability inconsistencies)
    raise ``StoreIntegrityError``.
    """

    def __init__(
        self,
        score_dir: Path,
        records: Sequence[Mapping],
        *,
        verify_all_scores: bool = True,
        verify_fusion: bool = True,
        max_failure_fraction: float = s7.FAIL_CLOSED_MAX_FRACTION,
        enforce_cap: bool = True,
    ):
        self.score_dir = Path(score_dir)
        self.records = [dict(row) for row in records]
        ids = [str(row["id"]) for row in self.records]
        if not ids:
            raise FailClosedError("empty cohort")
        if len(ids) != len(set(ids)):
            raise FailClosedError("duplicate cohort IDs")
        self.all_ids = tuple(ids)
        self.failures: dict[str, list[dict]] = {}
        self.meta: dict[str, dict] = {}
        self.h1_gate_open: dict[str, bool] = {}
        self._hydra: set[bool] = set()
        self._arm_names: set[str] | None = None
        for row in self.records:
            self._open_one(
                row, verify_all_scores=verify_all_scores,
                verify_fusion=verify_fusion,
            )
        self.valid_ids = tuple(sid for sid in ids if sid in self.meta)
        fraction = len(self.failures) / len(ids)
        if enforce_cap and fraction > max_failure_fraction:
            raise FailClosedError(
                f"store failures {len(self.failures)}/{len(ids)} ({fraction:.4%}) exceed "
                f"{max_failure_fraction:.2%}; stop and report to the main model"
            )
        if not self.valid_ids:
            raise FailClosedError("no valid series in the point-score store")
        if len(self._hydra) != 1:
            raise StoreIntegrityError(
                "H2 availability differs between series; it must be global"
            )
        self.hydra_available = next(iter(self._hydra))
        self.catalog = ArmCatalog.from_arm_names(
            self._arm_names or (), self.hydra_available
        )
        self.expected_b0_sha256 = {
            sid: str(self.meta[sid]["point_scores"]["B0"]["point_score_sha256"])
            for sid in self.valid_ids
        }

    # ---- opening -------------------------------------------------------
    def _directory(self, sid: str) -> Path:
        return stream.score_store_dir(self.score_dir, sid)

    def _read_arm(self, sid: str, arm: str) -> np.ndarray:
        entry = self.meta[sid]["point_scores"][arm]
        values = np.load(
            self._directory(sid) / str(entry["file"]), allow_pickle=False
        )
        if values.dtype != np.float32 or values.ndim != 1:
            raise StoreIntegrityError(f"{sid}/{arm}: not a float32 vector")
        return values

    def _open_one(self, row: Mapping, *, verify_all_scores: bool, verify_fusion: bool):
        sid = str(row["id"])
        try:
            meta, _b0 = stream.load_score_store(
                self.score_dir, sid, verify_all_scores=verify_all_scores,
                require_expert_scores=True,
            )
        except FileNotFoundError as exc:
            self.failures[sid] = [{"arm": "*store*", "reason": "missing_store",
                                   "detail": str(exc)}]
            return
        expected_length = row.get("T", row.get("series_length"))
        if expected_length is not None and int(meta["series_length"]) != int(expected_length):
            raise StoreIntegrityError(
                f"{sid}: store length {meta['series_length']} != manifest {expected_length}"
            )
        availability = meta.get("expert_availability")
        if (
            not isinstance(availability, dict)
            or availability.get("H1") not in ("gated_off", "available")
            or availability.get("H2") not in ("available", "unavailable")
        ):
            raise StoreIntegrityError(f"{sid}: invalid expert_availability {availability!r}")
        h1_open = availability["H1"] == "available"
        info = (meta.get("expert_gate_info") or {}).get("H1", {})
        if "gate_open" in info and bool(info["gate_open"]) != h1_open:
            raise StoreIntegrityError(f"{sid}: H1 gate_open contradicts expert_availability")
        hydra = availability["H2"] == "available"
        arm_names = set(meta["point_scores"])
        if self._arm_names is not None and self._arm_names != arm_names:
            raise StoreIntegrityError(f"{sid}: arm set differs from the rest of the store")
        catalog = ArmCatalog.from_arm_names(arm_names, hydra)

        # Registered before the finiteness scan so that ``_read_arm`` can resolve
        # entries; removed again if the series is masked.
        self.meta[sid] = meta
        arrays = {arm: self._read_arm(sid, arm) for arm in catalog.primary}
        bad = sorted(arm for arm, v in arrays.items() if not np.isfinite(v).all())
        if bad:
            # Series-level failure: excluded from every arm by the common mask.
            self.failures[sid] = [
                {"arm": arm, "reason": "non_finite_point_score"} for arm in bad
            ]
            del self.meta[sid]
            return
        self._arm_names = arm_names
        self.h1_gate_open[sid] = h1_open
        self._hydra.add(hydra)
        if verify_fusion:
            self._verify_fusion(sid, arrays, availability, hydra)

    def _verify_fusion(self, sid, arrays, availability, hydra) -> None:
        """Every stored H arm (primary w50 *and* sensitivity w30/w70, all 48 visual
        arms) must equal the recomputed sequence-wise rank fusion, or the current
        visual score itself when the H1 gate is closed (no re-fusing of B0)."""
        experts = ("H1", "H2") if hydra else ("H1",)
        visual_names = sorted(all_visual_arm_names())
        rank_cache: dict[str, np.ndarray] = {}

        def array(name: str) -> np.ndarray:
            return arrays[name] if name in arrays else self._read_arm(sid, name)

        def rank(name: str) -> np.ndarray:
            if name not in rank_cache:
                rank_cache[name] = s7.rank_percentile(array(name))
            return rank_cache[name]

        for expert in experts:
            gated_off = expert == "H1" and availability["H1"] == "gated_off"
            if gated_off and not np.array_equal(array("H1"), array("B0")):
                raise StoreIntegrityError(
                    f"{sid}: gated-off H1 file is expected to hold the B0 copy"
                )
            for visual in visual_names:
                for weight in stream.EXPERT_FUSION_WEIGHTS:
                    key = f"{visual}__{expert}_fusion_w{int(round(weight * 100)):02d}"
                    if gated_off:
                        expected = array(visual)
                    else:
                        expected = (
                            (1.0 - weight) * rank(visual) + weight * rank(expert)
                        ).astype(np.float32)
                    if not np.array_equal(array(key), expected):
                        raise StoreIntegrityError(
                            f"{sid}: stored {key} disagrees with recomputed rank "
                            "fusion / gate-off no-op"
                        )
            rank_cache.pop(expert, None)

    # ---- primary accessors (the only things selection/OOF code may call) ---
    def series_length(self, sid: str) -> int:
        return int(self.meta[str(sid)]["series_length"])

    def visual(self, sid: str, reference: str | None, use_t7: bool) -> np.ndarray:
        return self._read_arm(str(sid), visual_arm_key(reference, use_t7))

    def b0(self, sid: str) -> np.ndarray:
        return self._read_arm(str(sid), "B0")

    def expert_active(self, sid: str, expert: str) -> bool:
        self._check_expert(expert)
        return True if expert == "H2" else bool(self.h1_gate_open[str(sid)])

    def _check_expert(self, expert: str) -> None:
        if expert not in PRIMARY_H:
            raise SelectionSpaceError(f"{expert!r} is not a primary H candidate")
        if expert == "H2" and not self.hydra_available:
            raise SelectionSpaceError("H2 is unavailable in this store")

    def expert(self, sid: str, expert: str) -> np.ndarray | None:
        """Real expert scores, or None when the gate is closed.

        A closed H1 gate must *not* be read back from the stored ``H1.npy``: for
        gated-off series that file is only a copy of B0 and would otherwise be
        fused as if it were a real expert.
        """
        if not self.expert_active(sid, expert):
            return None
        return self._read_arm(str(sid), expert)

    def fused(
        self, sid: str, reference: str | None, use_t7: bool, expert: str,
    ) -> np.ndarray:
        """Current combination fused with ``expert``; closed gate == no-op."""
        current = self.visual(sid, reference, use_t7)
        values = self.expert(sid, expert)
        if values is None:
            return np.array(current, dtype=np.float32, copy=True)
        return np.asarray(
            s7.fuse_rank_scores(current, values, PRIMARY_FUSION_WEIGHT),
            dtype=np.float32,
        )

    def combination_score(self, sid: str, selected: Mapping[str, str | None]) -> np.ndarray:
        reference = selected.get("R")
        use_t7 = selected.get("T") == "T7"
        if selected.get("H"):
            return self.fused(sid, reference, use_t7, str(selected["H"]))
        return self.visual(sid, reference, use_t7)

    def sensitivity_score(self, sid: str, arm: str) -> np.ndarray:
        """Section-7 sensitivity arms only; refused for primary arms."""
        if classify_stored_arm(arm, self.hydra_available) != "sensitivity":
            raise SelectionSpaceError(f"{arm!r} is not a sensitivity arm")
        if arm not in self.catalog.sensitivity:
            raise SelectionSpaceError(f"{arm!r} is not stored")
        return self._read_arm(str(sid), arm)

    # ---- fingerprints -------------------------------------------------------
    def fingerprint(self) -> str:
        rows = []
        for sid in self.all_ids:
            path = self._directory(sid) / "meta.json"
            rows.append([sid, file_sha256(path) if path.is_file() else "MISSING"])
        return _canonical_sha(rows)


def cohort_ids_sha256(records: Sequence[Mapping]) -> str:
    return hashlib.sha256(
        "\n".join(sorted(str(row["id"]) for row in records)).encode("utf-8")
    ).hexdigest()


def eva_ids_of(records: Sequence[Mapping]) -> tuple[str, ...]:
    return tuple(sorted(
        str(row["id"]) for row in records if str(row["dataset"]) == "TSB-AD-U"
    ))


# --------------------------------------------------------------------------
# Official metric callable (copy of S7_P1.official_metric_fn's body, unguarded;
# every call must go through GatedMetric)
# --------------------------------------------------------------------------
def _make_official_evaluator(
    lock: EvaluationLock,
    records_by_id: Mapping[str, Mapping],
    *,
    s4_metrics,
    record_loader: Callable[[str], Mapping],
    method_name: str = "S7_A4",
) -> Callable[..., dict]:
    """Private: the raw official-metric adapter.  Body mirrors ``S7_P1.official_metric_fn``.

    ``s4_metrics`` must be the module object returned by
    ``s7_a4_data.load_s4_metrics_module`` (the single, fingerprinted source) and
    ``record_loader`` the receipt-verifying loader; neither is looked up by name or
    path here.  It refuses to compute unless the caller presents the single-use
    token that ``lock.issue_token`` minted for exactly this (series, score) input,
    so a reference to it is useless without an authorized lock.
    """

    def evaluate(sid: str, score_f32: np.ndarray, *, token=None) -> dict:
        values = np.ascontiguousarray(np.asarray(score_f32, dtype=np.float32))
        lock.consume_token(token, str(sid), score_sha256(values))
        row = records_by_id[str(sid)]
        record = record_loader(str(sid))
        output = s4_metrics.evaluate_one(
            SimpleNamespace(
                id=str(sid), dataset=str(row["dataset"]),
                family=str(row["family"]), train_end=int(row["train_end"]),
            ),
            np.asarray(record["label"], dtype=np.uint8),
            np.asarray(record["x"], dtype=np.float64),
            {method_name: np.asarray(values, dtype=np.float64)},
        )
        result: dict[str, object] = {}
        errors, status = [], []
        for item in output:
            if item["method"] != method_name or item["scope"] != "whole_series":
                continue
            if item["metric"] == "official_error":
                errors.append(str(item["value"]))
            elif item["metric"] == "official_vus_pr_status":
                status.append(str(item["value"]))
            elif item["metric"] in {"VUS-PR", "AUC-PR"}:
                result[str(item["metric"])] = float(item["value"])
        if errors:
            result["metric_status"] = "official_error"
            result["official_error"] = " | ".join(errors)
        elif "VUS-PR" not in result:
            result["metric_status"] = status[0] if status else "missing_VUS-PR_row"
        elif not np.isfinite(float(result["VUS-PR"])):
            result["metric_status"] = status[0] if status else "non_finite_VUS-PR"
        else:
            result["metric_status"] = "ok"
        return result

    evaluate.requires_auth_token = True  # type: ignore[attr-defined]
    return evaluate


def make_gated_official_metric(
    lock: EvaluationLock,
    records_by_id: Mapping[str, Mapping],
    *,
    expected_b0_sha256: Mapping[str, str],
    s4_metrics,
    record_loader: Callable[[str], Mapping],
    method_name: str = "S7_A4",
) -> GatedMetric:
    """The only public constructor of an official-metric callable (always gated).

    There is deliberately no ``harness_dir``/``data_dir`` here: the module and the
    record loader must be the already-verified objects from ``s7_a4_data``.
    """
    raw = _make_official_evaluator(
        lock, records_by_id, s4_metrics=s4_metrics, record_loader=record_loader,
        method_name=method_name,
    )
    return GatedMetric(raw, lock, expected_b0_sha256=expected_b0_sha256)


# --------------------------------------------------------------------------
# Metric table, preflight, common failure mask (S7-A4 §1, S7-A1 §5)
# --------------------------------------------------------------------------
def result_value(result: Mapping, sid: str, arm: str, key: str) -> float:
    """Fail-closed read of one metric from an official-metric result."""
    status = str(result.get("metric_status", "ok"))
    if status != "ok":
        raise FailClosedError(f"{sid}/{arm}: metric status {status}")
    try:
        value = float(result[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise FailClosedError(f"{sid}/{arm}: missing {key}") from exc
    if not math.isfinite(value):
        raise FailClosedError(f"{sid}/{arm}: non-finite {key}")
    return value


class MetricTable:
    """Per-(series, arm) official-metric results; reads are fail-closed."""

    def __init__(self):
        self._rows: dict[tuple[str, str], dict] = {}

    def put(self, sid: str, arm: str, result: Mapping) -> None:
        self._rows[(str(sid), str(arm))] = dict(result)

    def alias(self, sid: str, arm: str, source_arm: str) -> None:
        self._rows[(str(sid), str(arm))] = self._rows[(str(sid), str(source_arm))]

    def row(self, sid: str, arm: str) -> dict:
        try:
            return self._rows[(str(sid), str(arm))]
        except KeyError as exc:
            raise FailClosedError(f"{sid}: no metric for arm {arm}") from exc

    def vus(self, sid: str, arm: str) -> float:
        return result_value(self.row(sid, arm), sid, arm, "VUS-PR")

    def ap(self, sid: str, arm: str) -> float:
        return result_value(self.row(sid, arm), sid, arm, "AUC-PR")

    def by_arm(self, ids: Iterable[str]) -> dict[str, dict[str, dict]]:
        out: dict[str, dict[str, dict]] = {}
        wanted = set(map(str, ids))
        for (sid, arm), result in self._rows.items():
            if sid in wanted:
                out.setdefault(arm, {})[sid] = result
        return out


def primary_metric_arms(hydra_available: bool) -> tuple[str, ...]:
    experts = ("H1", "H2") if hydra_available else ("H1",)
    return (
        *PRIMARY_VISUAL_ARMS,
        *(fused_arm_key(v, e) for e in experts for v in PRIMARY_VISUAL_ARMS),
        *(f"expert:{e}" for e in experts),
    )


def compute_primary_metrics(
    store: PointScoreStore, ids: Iterable[str], gate: GatedMetric,
    *, scope: str = "phase1_selection",
) -> MetricTable:
    """Metrics for every primary arm (10 visual + fused + expert-only arms).

    Gated-off H1 series are *aliased* to the current combination (closed gate
    == no-op); their stored ``H1.npy`` is never scored as an expert.
    """
    table = MetricTable()
    experts = ("H1", "H2") if store.hydra_available else ("H1",)
    settings = [
        (reference, use_t7, visual_arm_key(reference, use_t7))
        for reference in (None, *PRIMARY_R) for use_t7 in (False, True)
    ]
    for sid in map(str, ids):
        for reference, use_t7, key in settings:
            table.put(sid, key, gate(
                sid, store.visual(sid, reference, use_t7), arm=key, scope=scope
            ))
        for expert in experts:
            values = store.expert(sid, expert)
            if values is not None:
                table.put(sid, f"expert:{expert}", gate(
                    sid, values, arm=f"expert:{expert}", scope=scope
                ))
            for reference, use_t7, key in settings:
                fused = fused_arm_key(key, expert)
                if values is None:
                    table.alias(sid, fused, key)  # closed gate == no-op
                    continue
                table.put(sid, fused, gate(
                    sid, store.fused(sid, reference, use_t7, expert),
                    arm=fused, scope=scope,
                ))
    return table


def common_failure_mask(
    records: Sequence[Mapping],
    store_failures: Mapping[str, Sequence[Mapping]],
    metrics_by_arm: Mapping[str, Mapping[str, Mapping]],
    *,
    max_fraction: float = s7.FAIL_CLOSED_MAX_FRACTION,
    applicable: Mapping[str, set[str]] | None = None,
    pool_size: int | None = None,
) -> tuple[list[Mapping], list[dict]]:
    """A series failing in *any* arm is removed from *all* arms and counted.

    ``applicable[arm]`` restricts an arm to the series where it is defined (the
    expert-only arm of a closed H1 gate has no metric by design).  ``pool_size`` is
    the denominator of the 2 % cap (S7-A5: the 589-ID pool, not the cohort left
    after the label-based zero-event removal).
    """
    ids = [str(row["id"]) for row in records]
    if not ids:
        raise FailClosedError("empty cohort before the common failure mask")
    if len(ids) != len(set(ids)):
        raise FailClosedError("duplicate IDs before the common failure mask")
    failures: dict[str, list[dict]] = {sid: [] for sid in ids}
    for sid, reasons in store_failures.items():
        if sid in failures:
            failures[sid].extend(dict(item) for item in reasons)
    for arm in sorted(metrics_by_arm):
        arm_rows = metrics_by_arm[arm]
        scope = None if applicable is None else applicable.get(arm)
        for sid in ids:
            if sid in store_failures or (scope is not None and sid not in scope):
                continue
            result = arm_rows.get(sid)
            if result is None:
                failures[sid].append({"arm": arm, "reason": "missing_metric_result"})
                continue
            status = str(result.get("metric_status", "ok"))
            if status != "ok":
                failures[sid].append({
                    "arm": arm, "reason": status,
                    "detail": str(result.get("official_error", "")),
                })
                continue
            for key in ("VUS-PR", "AUC-PR"):
                try:
                    value = float(result[key])
                except (KeyError, TypeError, ValueError):
                    value = float("nan")
                if not math.isfinite(value):
                    failures[sid].append({"arm": arm, "reason": f"non_finite_{key}"})
    excluded = [{"id": sid, "reasons": failures[sid]} for sid in ids if failures[sid]]
    denominator = int(pool_size) if pool_size is not None else len(ids)
    fraction = len(excluded) / denominator
    if fraction > max_fraction:
        raise FailClosedError(
            f"common failure mask excludes {len(excluded)}/{denominator} ({fraction:.4%}) "
            f"> {max_fraction:.2%}; stop and report to the main model"
        )
    drop = {row["id"] for row in excluded}
    retained = [row for row in records if str(row["id"]) not in drop]
    if not retained:
        raise FailClosedError("common failure mask left an empty cohort")
    return retained, excluded


# --------------------------------------------------------------------------
# Fail-closed classification (S7-A4 §2(d)); S7_P1.classify_primary_result is
# left untouched (it returns POSITIVE_SMALL for NaN input)
# --------------------------------------------------------------------------
def _finite(value, name: str) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError) as exc:
        raise FailClosedError(f"{name} is not numeric: {value!r}") from exc
    if not math.isfinite(x):
        raise FailClosedError(f"{name} is not finite")
    return x


def classify_primary_result_strict(
    delta: float, ci_low: float, ci_high: float, strata_deltas: Mapping[str, float],
) -> str:
    delta = _finite(delta, "delta")
    ci_low = _finite(ci_low, "ci_low")
    ci_high = _finite(ci_high, "ci_high")
    if ci_low > ci_high:
        raise FailClosedError("ci_low > ci_high")
    if not isinstance(strata_deltas, Mapping):
        raise FailClosedError("strata_deltas must be a mapping")
    checked = {name: _finite(strata_deltas.get(name), f"stratum {name}") for name in STRATA}
    return s7.classify_primary_result(delta, ci_low, ci_high, checked)


# --------------------------------------------------------------------------
# H admission policy (S7-A4 §3)
# --------------------------------------------------------------------------
def admission_diagnostics_a4(
    gap_by_id: Mapping[str, float],
    active_correlation_by_id: Mapping[str, float],
    groups_by_id: Mapping[str, str],
    *,
    min_active_groups: int = MIN_ACTIVE_GROUPS,
    gap_threshold: float = ADMISSION_GAP,
    corr_threshold: float = ADMISSION_CORRELATION,
) -> dict:
    """Oracle gap on *all* training series; Pearson median on gate-open series.

    Gate-closed series contribute a gap of exactly 0 (their expert equals the
    current combination) and are excluded from the correlation median.  The
    training fold needs at least ``min_active_groups`` source groups holding a
    gate-open series, otherwise H is recorded as ``active_insufficient``.
    """
    gaps = {sid: _finite(v, f"gap[{sid}]") for sid, v in gap_by_id.items()}
    if not gaps:
        raise FailClosedError("admission requires at least one training series")
    active = {
        sid: _finite(v, f"pearson[{sid}]") for sid, v in active_correlation_by_id.items()
    }
    if not set(active) <= set(gaps):
        raise FailClosedError("active series are not a subset of the training series")
    gap_macro = s7.group_macro_mean(gaps, groups_by_id)
    n_active_groups = len({str(groups_by_id[sid]) for sid in active})
    median = float(np.median(list(active.values()))) if active else float("nan")
    if n_active_groups < int(min_active_groups):
        reason = "active_insufficient"
    elif not gap_macro >= gap_threshold:
        reason = "gap_below_threshold"
    elif not median < corr_threshold:
        reason = "correlation_not_below_threshold"
    else:
        reason = "admitted"
    return {
        "n_series": len(gaps),
        "n_active_series": len(active),
        "n_active_groups": int(n_active_groups),
        "min_active_groups": int(min_active_groups),
        "group_macro_oracle_gap": float(gap_macro),
        "median_active_pearson": median,
        "gap_threshold": float(gap_threshold),
        "correlation_threshold": float(corr_threshold),
        "reason": reason,
        "admitted": reason == "admitted",
    }


# --------------------------------------------------------------------------
# Nested R -> T -> H selection on precomputed metrics
# --------------------------------------------------------------------------
@dataclass
class EvalContext:
    store: PointScoreStore
    metrics: MetricTable
    hydra_available: bool
    _pearson_cache: dict | None = None

    def pearson(self, sid: str, vkey: str, reference, use_t7, expert: str) -> float:
        if self._pearson_cache is None:
            self._pearson_cache = {}
        key = (str(sid), vkey, expert)
        if key not in self._pearson_cache:
            values = self.store.expert(sid, expert)
            if values is None:
                raise FailClosedError(f"{sid}: correlation requested for a closed gate")
            self._pearson_cache[key] = pearson_or_one(
                self.store.visual(sid, reference, use_t7), values
            )
        return self._pearson_cache[key]


def ordered_candidates(slot: str, hydra_available: bool) -> tuple[str, ...]:
    if slot == "R":
        return PRIMARY_R
    if slot == "T":
        return PRIMARY_T
    if slot == "H":
        return tuple(c for c in PRIMARY_H if c != "H2" or hydra_available)
    raise SelectionSpaceError(f"unknown slot {slot!r}")


def _require_training_cohort(records: Sequence[Mapping]) -> None:
    if not records:
        raise FailClosedError("empty training partition")
    present = {str(row["stratum"]) for row in records}
    missing = [name for name in STRATA if name not in present]
    if missing:
        raise FailClosedError(f"training partition lacks strata {missing}")


def nested_select_a4(
    train_records: Sequence[Mapping], ctx: EvalContext, *, fold: int,
) -> dict:
    """One outer-training partition of the fixed R -> T -> H greedy procedure."""
    _require_training_cohort(train_records)
    ids = [str(row["id"]) for row in train_records]
    groups = {str(row["id"]): str(row["group_id"]) for row in train_records}
    strata = {str(row["id"]): str(row["stratum"]) for row in train_records}
    metrics = ctx.metrics
    current_ref: str | None = None
    use_t7 = False
    current_key = visual_arm_key(None, False)
    current_vus = {sid: metrics.vus(sid, current_key) for sid in ids}
    selected: dict[str, str | None] = {"R": None, "T": None, "H": None}
    audit: list[dict] = []
    evaluated_names: list[str] = []

    for slot in ("R", "T", "H"):
        candidates = ordered_candidates(slot, ctx.hydra_available)
        candidate_vus: dict[str, dict[str, float]] = {}
        admission: dict[str, dict] = {}
        for candidate in candidates:
            if slot == "R":
                key = visual_arm_key(candidate, False)
            elif slot == "T":
                key = visual_arm_key(current_ref, True)
            else:
                gap: dict[str, float] = {}
                correlation: dict[str, float] = {}
                for sid in ids:
                    if not ctx.store.expert_active(sid, candidate):
                        gap[sid] = 0.0  # closed gate: expert == current combination
                        continue
                    expert_vus = metrics.vus(sid, f"expert:{candidate}")
                    gap[sid] = max(current_vus[sid], expert_vus) - current_vus[sid]
                    correlation[sid] = ctx.pearson(
                        sid, current_key, current_ref, use_t7, candidate
                    )
                diagnostics = admission_diagnostics_a4(gap, correlation, groups)
                admission[candidate] = diagnostics
                if not diagnostics["admitted"]:
                    continue
                key = fused_arm_key(current_key, candidate)
            evaluated_names.append(candidate)
            candidate_vus[candidate] = {sid: metrics.vus(sid, key) for sid in ids}
        deltas = {
            candidate: {
                sid: values[sid] - current_vus[sid] for sid in ids
            }
            for candidate, values in candidate_vus.items()
        }
        for candidate, values in deltas.items():
            for sid, value in values.items():
                _finite(value, f"delta[{candidate}][{sid}]")
        if deltas:
            decision = s7.accept_greedy_candidate(
                deltas, groups, strata, fold=fold,
                candidates_in_order=tuple(c for c in candidates if c in deltas),
            )
        else:
            decision = {
                "fold": int(fold),
                "bootstrap_seed": s7.BOOTSTRAP_INNER_SEED + int(fold),
                "evaluated": [], "selected": None, "selected_delta": None,
            }
        decision["slot"] = slot
        decision["admission"] = admission
        audit.append(decision)
        picked = decision["selected"]
        selected[slot] = picked
        if picked is None:
            continue
        if slot == "R":
            current_ref = picked
        elif slot == "T":
            use_t7 = True
        current_vus = candidate_vus[picked]
        current_key = (
            visual_arm_key(current_ref, use_t7) if slot != "H"
            else fused_arm_key(current_key, picked)
        )
    return {
        "fold": int(fold),
        "selected": selected,
        "current_ref": current_ref,
        "use_t7": use_t7,
        "final_arm_key": current_key,
        "combination": combination_name(selected),
        "train_ids": ids,
        "train_vus": current_vus,
        "selection_audit": audit,
        "evaluated_components": evaluated_names,
    }


def select_final_a4(records: Sequence[Mapping], ctx: EvalContext) -> dict:
    """Full-pool selection with the S7-A1 §4 fold number 0."""
    return nested_select_a4(records, ctx, fold=s7.FINAL_SELECTION_FOLD)


def _selected_arm_key(selected: Mapping[str, str | None]) -> str:
    key = visual_arm_key(selected.get("R"), selected.get("T") == "T7")
    return fused_arm_key(key, str(selected["H"])) if selected.get("H") else key


def nested_outer_evaluate_a4(
    records: Sequence[Mapping], ctx: EvalContext,
) -> dict:
    """Evaluate the whole selection flow on held-out source-group folds."""
    folds = s7.make_outer_folds(records)
    by_id = {str(row["id"]): row for row in records}
    metrics = ctx.metrics
    oof: list[dict] = []
    fold_audit: list[dict] = []
    component_counts = {name: 0 for name in PRIMARY_COMPONENTS}
    combination_counts: dict[str, int] = {}
    for fold in range(1, s7.OUTER_FOLDS + 1):
        test_ids = sorted(folds[fold])
        if not test_ids:
            raise FailClosedError(f"outer fold {fold} has no test series")
        test_set = set(test_ids)
        train = [row for row in records if str(row["id"]) not in test_set]
        choice = nested_select_a4(train, ctx, fold=fold)
        for name in choice["selected"].values():
            if name is not None:
                component_counts[name] += 1
        combination_counts[choice["combination"]] = (
            combination_counts.get(choice["combination"], 0) + 1
        )
        fold_audit.append({
            "fold": fold, "n_train_ids": len(train), "n_test_ids": len(test_ids),
            "selected": choice["selected"], "combination": choice["combination"],
            "selection_audit": choice["selection_audit"],
        })
        arm_key = choice["final_arm_key"]
        h_name = choice["selected"]["H"]
        for sid in test_ids:
            row = by_id[sid]
            base_vus = metrics.vus(sid, "B0")
            combo_vus = metrics.vus(sid, arm_key)
            oof.append({
                "id": sid,
                "group_id": str(row["group_id"]),
                "fold": fold,
                "stratum": str(row["stratum"]),
                "selected_R": choice["selected"]["R"],
                "selected_T": choice["selected"]["T"],
                "selected_H": h_name,
                "h_active": (
                    ctx.store.expert_active(sid, h_name) if h_name else False
                ),
                "B0_VUS-PR": base_vus,
                "combo_VUS-PR": combo_vus,
                "delta_VUS-PR": combo_vus - base_vus,
                "B0_AP": metrics.ap(sid, "B0"),
                "combo_AP": metrics.ap(sid, arm_key),
            })
    if len(oof) != len(records) or len({r["id"] for r in oof}) != len(records):
        raise AssertionError("outer fold assignment did not evaluate each ID once")
    return {
        "oof": oof,
        "fold_audit": fold_audit,
        "component_selection_counts": component_counts,
        "combination_selection_counts": combination_counts,
        "n_folds": s7.OUTER_FOLDS,
    }


def single_component_rows(
    records: Sequence[Mapping], ctx: EvalContext,
) -> list[dict]:
    """Descriptive per-component difference vs B0 (no selection involved)."""
    rows = []
    specs: list[tuple[str, str]] = [(r, visual_arm_key(r, False)) for r in PRIMARY_R]
    specs.append(("T7", visual_arm_key(None, True)))
    for expert in ("H1", "H2"):
        if expert == "H2" and not ctx.hydra_available:
            continue
        specs.append((expert, fused_arm_key("B0", expert)))
    for row in records:
        sid = str(row["id"])
        base = ctx.metrics.vus(sid, "B0")
        for component, arm in specs:
            value = ctx.metrics.vus(sid, arm)
            rows.append({
                "id": sid, "group_id": str(row["group_id"]),
                "stratum": str(row["stratum"]), "component": component,
                "B0_VUS-PR": base, "component_VUS-PR": value,
                "delta_VUS-PR": value - base,
            })
    return rows


def _bootstrap_summary(
    deltas: Mapping[str, float], groups: Mapping[str, str],
    *, seed: int = s7.BOOTSTRAP_OUTER_SEED,
) -> dict:
    estimate, low, high, _ = s7.paired_group_bootstrap(
        deltas, groups, replicates=s7.BOOTSTRAP_OUTER, seed=int(seed),
    )
    for name, value in (("estimate", estimate), ("ci95_low", low), ("ci95_high", high)):
        _finite(value, name)
    return {
        "delta": float(estimate), "ci95_low": float(low), "ci95_high": float(high),
        "n_series": len(deltas), "n_groups": len({groups[s] for s in deltas}),
    }


def summarize_oof_a4(oof_rows: Sequence[Mapping]) -> dict:
    if not oof_rows:
        raise FailClosedError("empty OOF set")
    deltas = {str(r["id"]): _finite(r["delta_VUS-PR"], "delta") for r in oof_rows}
    groups = {str(r["id"]): str(r["group_id"]) for r in oof_rows}
    strata = {str(r["id"]): str(r["stratum"]) for r in oof_rows}
    overall = _bootstrap_summary(deltas, groups)
    stratum_estimates = {}
    stratum_cis = {}
    for name in STRATA:
        subset = {sid: v for sid, v in deltas.items() if strata[sid] == name}
        if not subset:
            raise FailClosedError(f"OOF set has no series in stratum {name}")
        stratum_cis[name] = _bootstrap_summary(subset, groups)
        stratum_estimates[name] = stratum_cis[name]["delta"]
    ap_deltas = {
        str(r["id"]): _finite(r["combo_AP"], "AP") - _finite(r["B0_AP"], "AP")
        for r in oof_rows
    }
    return {
        "n_series": len(oof_rows),
        "n_groups": overall["n_groups"],
        "delta_VUS-PR": overall["delta"],
        "ci95_low": overall["ci95_low"],
        "ci95_high": overall["ci95_high"],
        "ci_label": CI_LABEL,
        "ci_note": CI_NOTE,
        "strata_delta_VUS-PR": stratum_estimates,
        "strata_conditional_ci": stratum_cis,
        "group_macro_delta_AP": s7.group_macro_mean(ap_deltas, groups),
        "decision": classify_primary_result_strict(
            overall["delta"], overall["ci95_low"], overall["ci95_high"],
            stratum_estimates,
        ),
    }


def summarize_single_components(rows: Sequence[Mapping]) -> dict:
    out = {}
    for component in sorted({r["component"] for r in rows}):
        subset = [r for r in rows if r["component"] == component]
        deltas = {str(r["id"]): float(r["delta_VUS-PR"]) for r in subset}
        groups = {str(r["id"]): str(r["group_id"]) for r in subset}
        summary = _bootstrap_summary(deltas, groups)
        summary["ci_label"] = CI_LABEL
        out[component] = summary
    return out


# --------------------------------------------------------------------------
# Descriptive R x T7 interaction (S7-A4 §4); never enters selection
# --------------------------------------------------------------------------
def interaction_table(records: Sequence[Mapping], metrics: MetricTable) -> list[dict]:
    """J(R,T)=M(R,T)-M(R,0)-M(0,T)+M(0,0), M = source-group macro VUS-PR."""
    if not records:
        raise FailClosedError("empty cohort for the interaction table")
    levels = (None, *PRIMARY_R)
    rows: list[dict] = []
    scopes = [("ALL", list(records))] + [
        (name, [r for r in records if str(r["stratum"]) == name]) for name in STRATA
    ]
    for scope, subset in scopes:
        if not subset:
            raise FailClosedError(f"interaction scope {scope} is empty")
        groups = {str(r["id"]): str(r["group_id"]) for r in subset}
        ids = list(groups)

        def macro(reference, use_t7) -> float:
            key = visual_arm_key(reference, use_t7)
            return s7.group_macro_mean({s: metrics.vus(s, key) for s in ids}, groups)

        base = macro(None, False)
        m_t = macro(None, True)
        for reference in levels:
            m_r = macro(reference, False)
            m_rt = macro(reference, True)
            j = m_rt - m_r - m_t + base
            per_series = {
                s: (
                    metrics.vus(s, visual_arm_key(reference, True))
                    - metrics.vus(s, visual_arm_key(reference, False))
                    - metrics.vus(s, visual_arm_key(None, True))
                    + metrics.vus(s, "B0")
                )
                for s in ids
            }
            if reference is None:
                ci = {"ci95_low": 0.0, "ci95_high": 0.0}
            else:
                boot = _bootstrap_summary(per_series, groups, seed=INTERACTION_SEED)
                ci = {"ci95_low": boot["ci95_low"], "ci95_high": boot["ci95_high"]}
            rows.append({
                "scope": scope,
                "R": reference or "none",
                "M(R,0)": m_r, "M(R,T7)": m_rt,
                "M(0,T7)": m_t, "M(0,0)": base,
                "T7_effect_given_R": m_rt - m_r,
                "J": j, **ci,
                "n_series": len(ids), "n_groups": len(set(groups.values())),
                "descriptive_only": True,
                "ci_label": CI_LABEL,
                "bootstrap_seed": INTERACTION_SEED,
            })
    return rows


# --------------------------------------------------------------------------
# Common-population Eva table (S7-A4 §1)
# --------------------------------------------------------------------------
def build_common_eva_table(
    rows_by_method: Mapping[str, Mapping[str, Mapping]],
    *,
    population_ids: Iterable[str],
    group_by_id: Mapping[str, str],
    methods: Sequence[str],
    reference_method: str = "B0_PCW_x30",
    population_label: str = "Eva343_lineage_eligible_common_valid",
    expected_population: int | None = EXPECTED_EVA_POPULATION,
    max_exclusion_fraction: float = s7.FAIL_CLOSED_MAX_FRACTION,
    comparable_to_eva343: bool = True,
    preexcluded_ids: Iterable[str] = (),
    zero_event_ids: Iterable[str] = (),
) -> dict:
    """Fix the population first; drop any series missing/NaN in *any* arm from all arms.

    ``zero_event_ids`` (S7-A5): label-based zero-event series already removed from
    ``population_ids`` before any metric; they are disclosed here, count toward
    the fixed table size (``expected_population`` and the cap denominator, e.g.
    343) but never toward the exclusion cap.

    ``preexcluded_ids`` are series already removed (and counted against the 2 %
    cap on the 589-ID pool) by the global common failure mask.  They stay in the
    fixed population, are reported as excluded, and do not count again toward the
    table-level cap, which applies to the *additional* table-level exclusions.
    """
    population = tuple(str(sid) for sid in population_ids)
    if len(population) != len(set(population)):
        raise FailClosedError("duplicate IDs in the table population")
    zero_event = tuple(str(sid) for sid in zero_event_ids)
    if set(zero_event) & set(population):
        raise FailClosedError("zero-event IDs must be removed from the population")
    full_size = len(population) + len(zero_event)
    if expected_population is not None and full_size != int(expected_population):
        raise FailClosedError(
            f"table population has {full_size} IDs, expected {expected_population}"
        )
    if not population:
        raise FailClosedError("empty table population")
    methods = tuple(methods)
    if reference_method not in methods:
        raise FailClosedError("reference method must be one of the compared methods")
    reasons: dict[str, list[dict]] = {sid: [] for sid in population}
    pre = {str(s) for s in preexcluded_ids} & set(population)
    for sid in pre:
        reasons[sid].append({"method": "*all*", "reason": "global_common_failure_mask"})
    for method in methods:
        values = rows_by_method.get(method, {})
        for sid in population:
            if sid in pre:
                continue
            row = values.get(sid)
            if row is None:
                reasons[sid].append({"method": method, "reason": "missing"})
                continue
            if str(row.get("metric_status", "ok")) != "ok":
                reasons[sid].append({"method": method, "reason": str(row["metric_status"])})
                continue
            try:
                value = float(row["VUS-PR"])
            except (KeyError, TypeError, ValueError):
                value = float("nan")
            if not math.isfinite(value):
                reasons[sid].append({"method": method, "reason": "non_finite_VUS-PR"})
    excluded = [{"id": sid, "reasons": reasons[sid]} for sid in population if reasons[sid]]
    additional = [e for e in excluded if e["id"] not in pre]
    fraction = len(additional) / full_size
    if fraction > max_exclusion_fraction:
        raise FailClosedError(
            f"{population_label}: common exclusion {len(additional)}/{full_size} "
            f"({fraction:.4%}) > {max_exclusion_fraction:.2%}; stop and report"
        )
    common = tuple(sid for sid in population if not reasons[sid])
    if not common:
        raise FailClosedError(f"{population_label}: no common valid series")
    for sid in common:
        if sid not in group_by_id:
            raise FailClosedError(f"{sid}: missing source group")
    out_rows = []
    per_method: dict[str, dict[str, float]] = {}
    for method in methods:
        values = {sid: float(rows_by_method[method][sid]["VUS-PR"]) for sid in common}
        per_method[method] = values
        out_rows.append({
            "method": method,
            "population": population_label,
            "n_population": len(population),
            "n_common_valid": len(common),
            "n_excluded_common": len(excluded),
            "series_mean_VUS-PR": float(np.mean(list(values.values()))),
            "source_group_macro_VUS-PR": s7.group_macro_mean(values, group_by_id),
            "n_source_groups": len({group_by_id[sid] for sid in common}),
        })
    paired = []
    if comparable_to_eva343:
        base = per_method[reference_method]
        for method in methods:
            if method == reference_method:
                continue
            delta = {sid: per_method[method][sid] - base[sid] for sid in common}
            paired.append({
                "method": method, "reference": reference_method,
                "series_mean_delta": float(np.mean(list(delta.values()))),
                "source_group_macro_delta": s7.group_macro_mean(delta, group_by_id),
                "n_common_valid": len(common),
            })
    return {
        "population_label": population_label,
        "comparable_to_eva343": bool(comparable_to_eva343),
        "n_population": len(population),
        "n_population_before_zero_event_removal": full_size,
        "zero_event_removed_ids": list(zero_event),
        "n_zero_event_removed": len(zero_event),
        "n_common_valid": len(common),
        "common_ids": list(common),
        "excluded": excluded,
        "n_excluded_global_mask": len(pre),
        "n_excluded_table_level": len(additional),
        "rows": out_rows,
        "paired_vs_reference": paired,
        "disclosure": EVA_DISCLOSURE,
        "historical_note": (
            None if comparable_to_eva343 else
            "歷史參照（Eva 350）：不得與 Eva 343 表直接相減或排名。"
        ),
    }


# --------------------------------------------------------------------------
# Sensitivity (Section 7): reported only, never part of selection
# --------------------------------------------------------------------------
def sensitivity_report(
    records: Sequence[Mapping], ctx: EvalContext, final: Mapping,
    gate: GatedMetric,
) -> list[dict]:
    store, metrics = ctx.store, ctx.metrics
    ids = [str(r["id"]) for r in records]
    groups = {str(r["id"]): str(r["group_id"]) for r in records}
    strata = {str(r["id"]): str(r["stratum"]) for r in records}
    selected = final["selected"]
    final_key = final["final_arm_key"]
    ref, has_t7, h = selected["R"], selected["T"] == "T7", selected["H"]
    cache: dict[tuple[str, str], dict] = {}

    def metric(sid: str, arm: str) -> dict:
        if (sid, arm) not in cache:
            cache[(sid, arm)] = gate(
                sid, store.sensitivity_score(sid, arm), arm=arm,
                scope="phase1_sensitivity",
            )
        return cache[(sid, arm)]

    def vus(sid: str, arm: str) -> float:
        return result_value(metric(sid, arm), sid, arm, "VUS-PR")

    def summarize(arm: str, baseline: Callable[[str], float]) -> dict:
        deltas = {sid: vus(sid, arm) - baseline(sid) for sid in ids}
        out = _bootstrap_summary(deltas, groups)
        out["strata_delta"] = {
            name: s7.stratum_macro_mean(deltas, groups, strata, name) for name in STRATA
        }
        out["ci_label"] = CI_LABEL
        return out

    entries: list[dict] = []

    def add(setting, kind, arm, counterpart_key):
        entry = {
            "setting": setting, "kind": kind, "arm": arm,
            "vs_B0": summarize(arm, lambda s: metrics.vus(s, "B0")),
            "vs_primary_counterpart": summarize(
                arm, lambda s: metrics.vus(s, counterpart_key)
            ),
            "counterpart_arm": counterpart_key,
            "descriptive_only": True,
        }
        entries.append(entry)

    for reference, variants in R_SENSITIVITY_ARMS.items():
        for variant in variants:
            add(f"R:{variant}", "single", variant, visual_arm_key(reference, False))
            if ref == reference:
                arm = variant + (T7_SUFFIX if has_t7 else "")
                if h:
                    arm = fused_arm_key(arm, h)
                add(f"R:{variant}", "on_final_combination", arm, final_key)
    for k in T7_SENSITIVITY_K:
        add(f"T7:k{k}", "single", f"B0__T7_k{k}", visual_arm_key(None, True))
        if has_t7:
            arm = f"{ref or 'B0'}__T7_k{k}"
            if h:
                arm = fused_arm_key(arm, h)
            add(f"T7:k{k}", "on_final_combination", arm, final_key)
    for expert in ("H1", "H2"):
        if expert == "H2" and not ctx.hydra_available:
            continue
        for pct in H_SENSITIVITY_PCT:
            add(
                f"{expert}:w{pct}", "single", fused_arm_key("B0", expert, pct),
                fused_arm_key("B0", expert),
            )
            if h == expert:
                add(
                    f"{expert}:w{pct}", "on_final_combination",
                    fused_arm_key(visual_arm_key(ref, has_t7), expert, pct), final_key,
                )
    return entries


# --------------------------------------------------------------------------
# Descriptive mechanism metrics (halo profile, fixed-budget recall)
# --------------------------------------------------------------------------
def descriptive_mechanism(
    oof_rows: Sequence[Mapping], store: PointScoreStore,
    label_fn: Callable[[str], np.ndarray], lock: EvaluationLock,
) -> dict:
    """Stage-6 halo / candidate-budget recall for B0 and the OOF combination."""
    lock.authorize(arm="combo", scope="phase1_mechanism", what="label-dependent mechanism metric")
    halo = {"B0": {}, "combo": {}}
    recall: dict[str, dict[str, dict[str, float]]] = {"B0": {}, "combo": {}}
    groups = {}
    for row in oof_rows:
        sid = str(row["id"])
        groups[sid] = str(row["group_id"])
        labels = np.asarray(label_fn(sid), dtype=np.uint8)
        selected = {"R": row["selected_R"], "T": row["selected_T"], "H": row["selected_H"]}
        for name, score in (
            ("B0", store.b0(sid)), ("combo", store.combination_score(sid, selected)),
        ):
            profile = s7.halo_distance_profile(score, labels)
            if profile["status"] == "defined":
                halo[name][sid] = float(profile["primary_halo"])
            budget = s7.fixed_candidate_budget_recall(score, labels)
            recall[name][sid] = {
                f"event_recall@{item['p']}": float(item["event_recall"]) for item in budget
            }

    def macro(values: Mapping[str, float]) -> float:
        return s7.group_macro_mean(values, groups) if values else float("nan")

    both = sorted(set(halo["B0"]) & set(halo["combo"]))
    halo_delta = {sid: halo["combo"][sid] - halo["B0"][sid] for sid in both}
    recall_out = {}
    keys = sorted({k for per in recall["B0"].values() for k in per})
    for key in keys:
        entry = {}
        for name in ("B0", "combo"):
            vals = {s: per[key] for s, per in recall[name].items() if math.isfinite(per.get(key, float("nan")))}
            entry[name] = macro(vals)
        recall_out[key] = entry
    return {
        "descriptive_only": True,
        "halo_primary": {
            "B0": macro(halo["B0"]), "combo": macro(halo["combo"]),
            "paired_delta_defined_in_both": macro(halo_delta),
            "n_defined_B0": len(halo["B0"]), "n_defined_combo": len(halo["combo"]),
            "n_paired": len(both),
        },
        "fixed_budget_event_recall_group_macro": recall_out,
    }


# --------------------------------------------------------------------------
# B0 endpoint-parity artefact check (store-based; replaces the token-cache check)
# --------------------------------------------------------------------------
PROVENANCE_TO_PARITY_INPUT = {
    # store ``provenance`` key -> key in the parity JSON's ``input_sha256``
    "manifest_sha256": "dev_manifest",
    "groups_sha256": "groups_manifest",
    "lineage_sha256": "lineage_exclusion",
    "s4_artifact_manifest_sha256": "s4_artifact_manifest",
    "lab_period_source_sha256": "lab_period_source",
    "hydra_source_sha256": "hydra_source_tree",
    "s4_vit4ts_sha256": "s4_vit4ts",
    "s7_p1_sha256": "s7_p1",
    "s7_encode_helpers_sha256": "s7_encode_helpers",
    "s7_streaming_scores_sha256": "s7_streaming_scores",
    "encode_s7_stream_sha256": "s7_stream_encoder",
}


def current_parity_inputs(
    *, manifest: Path, groups: Path, lineage: Path, official_table: Path,
    harness_dir: Path, metrics_dir: Path, s4_artifact_manifest: Path,
    lab_path: Path, hydra_repo: Path,
) -> dict[str, str]:
    """Recompute the parity checker's input fingerprint from the files used *now*.

    Uses S7_P1's own ``parity_input_sha256`` (read-only import) so the two can
    never drift apart.
    """
    import encode_s7_tokens as s7_encoder  # S7_P1 module, imported read-only

    return s7_encoder.parity_input_sha256(
        manifest=Path(manifest), s4_artifact_manifest=Path(s4_artifact_manifest),
        groups=Path(groups), lineage=Path(lineage), official_table=Path(official_table),
        harness_dir=Path(harness_dir), metrics_dir=Path(metrics_dir),
        lab_path=Path(lab_path), hydra_repo=Path(hydra_repo),
    )


def verify_store_provenance(
    store: PointScoreStore,
    current_inputs: Mapping[str, str],
    raw_series_sha256_by_id: Mapping[str, str],
    *,
    expected_program_sha256: str,
) -> dict:
    """Bind the store to the files/manifest used at run time (S7-A4 review 6.2).

    ``expected_program_sha256`` is the *current* S7_P1 source-tree SHA-256.  Every
    store records the tree SHA it was produced under
    (``visual_checkpointing.program_sha256``); if S7_P1 changed after that, the
    store is stale and rejected, whichever S7_P1 file changed.
    """
    checked = 0
    for sid in store.valid_ids:
        meta = store.meta[sid]
        produced_under = (meta.get("visual_checkpointing") or {}).get("program_sha256")
        if produced_under != expected_program_sha256:
            raise StoreIntegrityError(
                f"{sid}: store was produced under S7_P1 tree {produced_under!r}, "
                f"current tree is {expected_program_sha256!r} (stale store)"
            )
        provenance = meta.get("provenance")
        if not isinstance(provenance, dict):
            raise StoreIntegrityError(f"{sid}: store lacks a provenance record")
        for key, parity_key in PROVENANCE_TO_PARITY_INPUT.items():
            if parity_key not in current_inputs:
                raise StoreIntegrityError(f"current inputs lack {parity_key!r}")
            if provenance.get(key) != current_inputs[parity_key]:
                raise StoreIntegrityError(
                    f"{sid}: store provenance {key} differs from the file used now "
                    f"({parity_key})"
                )
        expected_raw = raw_series_sha256_by_id.get(sid)
        if expected_raw is None:
            raise StoreIntegrityError(f"{sid}: no runtime manifest raw-series SHA-256")
        if (
            meta.get("raw_series_sha256") != expected_raw
            or provenance.get("raw_series_sha256") != expected_raw
        ):
            raise StoreIntegrityError(
                f"{sid}: store raw_series_sha256 differs from the runtime manifest"
            )
        checked += 1
    return {"n_series_checked": checked, "checked_keys": sorted(PROVENANCE_TO_PARITY_INPUT)}


def _exact_float(value, what: str, sid: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise FailClosedError(f"{sid}: parity {what} is not numeric") from exc


def check_parity_against_store(
    parity: Mapping, records: Sequence[Mapping], store: PointScoreStore,
    *, current_inputs: Mapping[str, str], expected_n: int | None = None,
) -> dict:
    """Validate the Stage 7 B0 parity JSON against this cohort, store and inputs.

    ``expected_n`` (the formal entry passes ``EXPECTED_ELIGIBLE`` = 589) makes the
    full-pool requirement explicit: every one of the 589 rows must have passed, with
    no pending row, no pilot-only run and no 2 % allowance (S7-A6 item 2).
    """
    if parity.get("status") != "passed":
        raise FailClosedError("S7 B0 endpoint parity has not passed")
    if parity.get("pilot_only"):
        raise FailClosedError("a pilot-only parity run cannot stand in for the full pool")
    ids = {str(r["id"]) for r in records}
    if expected_n is not None and len(ids) != int(expected_n):
        raise FailClosedError(f"cohort has {len(ids)} IDs, expected {expected_n}")
    if expected_n is not None and int(parity.get("n_compared_ids", -1)) != int(expected_n):
        raise FailClosedError(
            f"parity compared {parity.get('n_compared_ids')} IDs; {expected_n}/{expected_n} required"
        )
    if "n_metric_errors" in parity and int(parity["n_metric_errors"]) != 0:
        raise FailClosedError("parity reports metric errors")
    if parity.get("failed_ids"):
        raise FailClosedError(f"parity reports failed IDs: {list(parity['failed_ids'])[:5]}")
    if "n_defined" in parity and "n_undefined_both" in parity and (
        int(parity["n_defined"]) + int(parity["n_undefined_both"]) != len(ids)
    ):
        raise FailClosedError("parity defined + both-undefined counts do not cover the cohort")
    if int(parity.get("n_compared_ids", -1)) != len(ids):
        raise FailClosedError(
            f"parity cohort size {parity.get('n_compared_ids')} != {len(ids)}"
        )
    if int(parity.get("n_over_tolerance", -1)) != 0 or int(parity.get("n_pending_ids", -1)) != 0:
        raise FailClosedError("parity has over-tolerance or pending IDs")
    tolerance = _exact_float(parity.get("tolerance", float("inf")), "tolerance", "*")
    if tolerance > B0_PARITY_TOLERANCE:
        raise FailClosedError("parity tolerance exceeds 1e-6")
    max_diff = _exact_float(
        parity.get("max_absolute_difference", float("inf")), "max difference", "*"
    )
    if not math.isfinite(max_diff) or max_diff > B0_PARITY_TOLERANCE:
        raise FailClosedError("parity max difference exceeds 1e-6")
    if parity.get("input_sha256") != dict(current_inputs):
        raise FailClosedError(
            "parity input_sha256 differs from the inputs used now (stale parity)"
        )
    rows = parity.get("per_series_B0_only")
    if not isinstance(rows, list):
        raise FailClosedError("parity lacks per-series rows")
    by_id = {str(row.get("id")): row for row in rows}
    if len(by_id) != len(rows) or set(by_id) != ids:
        raise FailClosedError("parity per-series IDs do not match the cohort")
    defined_diffs = []
    for sid, row in by_id.items():
        if row.get("status") != "ok":
            raise FailClosedError(f"{sid}: parity row not ok")
        official = _exact_float(row.get("official_S4_BENCH_PCW_x30_VUS-PR"), "official value", sid)
        recomputed = _exact_float(row.get("recomputed_S7_B0_VUS-PR"), "recomputed value", sid)
        diff = _exact_float(row.get("absolute_difference"), "absolute_difference", sid)
        if row.get("input_sha256") != dict(current_inputs):
            raise FailClosedError(f"{sid}: parity row input_sha256 is stale")
        undefined = bool(row.get("both_undefined"))
        if undefined:
            if str(row.get("metric_status", "")) != "undefined_no_positive_events":
                raise FailClosedError(f"{sid}: invalid undefined parity row")
            if math.isfinite(official) or math.isfinite(recomputed) or diff != 0.0:
                raise FailClosedError(f"{sid}: undefined parity row has finite values")
        else:
            if str(row.get("metric_status", "")) != "ok":
                raise FailClosedError(f"{sid}: non-ok parity metric status")
            if not (math.isfinite(official) and math.isfinite(recomputed) and math.isfinite(diff)):
                raise FailClosedError(f"{sid}: parity values are not finite")
            if diff != abs(official - recomputed):
                raise FailClosedError(
                    f"{sid}: parity absolute_difference is not |official - recomputed|"
                )
            if diff > B0_PARITY_TOLERANCE:
                raise FailClosedError(f"{sid}: parity difference exceeds 1e-6")
            defined_diffs.append(diff)
        if sid in store.meta:
            meta = store.meta[sid]
            if (
                row.get("token_sha256") != meta.get("token_sha256")
                or row.get("image_sha256") != meta.get("image_sha256")
            ):
                raise FailClosedError(f"{sid}: parity row is stale relative to the store")
            stored_b0 = meta["point_scores"]["B0"]["point_score_sha256"]
            if row.get("b0_point_score_sha256") != stored_b0:
                raise FailClosedError(
                    f"{sid}: parity b0_point_score_sha256 differs from the store's B0"
                )
    if defined_diffs and max(defined_diffs) != max_diff:
        raise FailClosedError("parity max_absolute_difference disagrees with its rows")
    return {"n_ids": len(ids), "max_absolute_difference": max_diff}


def zero_event_ids(
    ids: Iterable[str], label_fn: Callable[[str], np.ndarray],
) -> list[str]:
    """IDs whose label has no positive point (arm-independent; read before any metric)."""
    out = []
    for sid in map(str, ids):
        labels = np.asarray(label_fn(sid))
        if labels.ndim != 1 or labels.size == 0:
            raise FailClosedError(f"{sid}: invalid label vector")
        if not np.asarray(labels, dtype=bool).any():
            out.append(sid)
    return out


# --------------------------------------------------------------------------
# B0-only (locked) report and the Phase 1 orchestration
# --------------------------------------------------------------------------
def run_b0_only(
    records: Sequence[Mapping], store: PointScoreStore, gate: GatedMetric,
    *, s4_b0_vus: Mapping[str, float] | None = None,
    tolerance: float = B0_PARITY_TOLERANCE,
) -> dict:
    """The only evaluation allowed while locked: B0 official metrics (parity)."""
    rows = []
    for sid in store.valid_ids:
        result = gate(sid, store.b0(sid), arm="B0", scope="b0_parity")
        row = {"id": sid, "metric_status": str(result.get("metric_status", "ok")),
               "VUS-PR": result.get("VUS-PR")}
        if s4_b0_vus is not None and sid in s4_b0_vus:
            ours, theirs = result.get("VUS-PR"), s4_b0_vus[sid]
            if ours is not None and math.isfinite(float(ours)) and math.isfinite(float(theirs)):
                row["abs_diff_vs_s4"] = abs(float(ours) - float(theirs))
        rows.append(row)
    over = [r["id"] for r in rows if r.get("abs_diff_vs_s4", 0.0) > tolerance]
    return {
        "mode": "b0_only_locked",
        "n_series": len(rows),
        "n_over_tolerance": len(over),
        "over_tolerance_ids": over,
        "tolerance": tolerance,
        "rows": rows,
    }


def run_phase1(
    records: Sequence[Mapping],
    store: PointScoreStore,
    gate: GatedMetric,
    lock: EvaluationLock,
    *,
    eva_baselines: Mapping[str, Mapping[str, Mapping]] | None = None,
    label_fn: Callable[[str], np.ndarray] | None = None,
    expected_eva_population: int | None = EXPECTED_EVA_POPULATION,
    include_sensitivity: bool = True,
    include_mechanism: bool = True,
) -> dict:
    """Store -> zero-event removal -> mask -> 5-fold selection -> OOF -> final -> Eva table."""
    # The very first action: refuse everything while the lock is closed.
    lock.authorize(arm="phase1", scope="phase1_selection", what="Phase 1 selection")
    if label_fn is None:
        raise FailClosedError("label_fn is required for the label-based zero-event removal")
    ledger = lock.ledger
    pool = [dict(r) for r in records]
    group_by_id_all = {str(r["id"]): str(r["group_id"]) for r in pool}
    eva_full = eva_ids_of(pool)
    if expected_eva_population is not None and len(eva_full) != int(expected_eva_population):
        # S7-A6 item 3: the Eva population is fixed before any candidate metric
        raise FailClosedError(
            f"pool has {len(eva_full)} Eva IDs, expected {expected_eva_population} "
            "(Eva 350 is only a historical reference)"
        )

    # S7-A5 item 1: zero-event series are removed by label, before any arm's metric,
    # disclosed separately and NOT counted toward the 2 % cap.
    zero_ids = zero_event_ids((str(r["id"]) for r in pool), label_fn)
    zero_set = set(zero_ids)
    records = [r for r in pool if str(r["id"]) not in zero_set]
    if not records:
        raise FailClosedError("every series is a zero-event series")
    zero_eva = [sid for sid in eva_full if sid in zero_set]
    eva_population = tuple(sid for sid in eva_full if sid not in zero_set)
    ledger.record(
        "zero_event_removal", n_pool=len(pool), n_zero_event=len(zero_ids),
        zero_event_ids=zero_ids, n_zero_event_eva=len(zero_eva),
        counted_toward_cap=False,
    )

    table = compute_primary_metrics(
        store, [sid for sid in store.valid_ids if sid not in zero_set], gate
    )
    arms = table.by_arm(store.valid_ids)
    applicable = {
        f"expert:{expert}": {
            sid for sid in store.valid_ids if store.expert_active(sid, expert)
        }
        for expert in (("H1", "H2") if store.hydra_available else ("H1",))
    }
    retained, excluded = common_failure_mask(
        records, store.failures, arms, applicable=applicable,
        pool_size=len(pool),
    )
    ledger.record(
        "common_failure_mask", n_pool=len(pool), n_retained=len(retained),
        n_excluded=len(excluded), excluded=[
            {"id": e["id"], "reasons": e["reasons"][:3]} for e in excluded
        ],
    )
    retained_fingerprint = cohort_ids_sha256(retained)
    validity_before = {
        "n_pool": len(pool), "n_zero_event_removed": len(zero_ids),
        "n_store_failures": len(store.failures),
        "n_metric_failures_masked": len(excluded) - sum(
            1 for e in excluded if e["id"] in store.failures),
        "retained_ids_sha256": retained_fingerprint,
        "h1_gate_open_in_retained": int(sum(
            1 for r in retained if store.h1_gate_open.get(str(r["id"]), False))),
        "determined_by": "labels (zero-event), store integrity, metric status/finiteness; "
                         "never metric values",
    }
    ctx = EvalContext(store=store, metrics=table, hydra_available=store.hydra_available)
    import s7_a4_x30_diag  # descriptive, reference counts only (R11-5A)

    x30_diag = s7_a4_x30_diag.x30_capacity_diagnostic(
        retained, {str(r["id"]): store.series_length(str(r["id"])) for r in retained}
    )

    outer = nested_outer_evaluate_a4(retained, ctx)
    summary = summarize_oof_a4(outer["oof"])
    final = select_final_a4(retained, ctx)
    singles = single_component_rows(retained, ctx)
    interaction = interaction_table(retained, table)
    ledger.record(
        "selection_done", combination=final["combination"],
        fold_combinations=outer["combination_selection_counts"],
        decision=summary["decision"],
    )

    # Eva-343 common-population table.
    final_key = final["final_arm_key"]
    final_method = f"Final_{final['combination']}"
    retained_ids = {str(r["id"]) for r in retained}
    rows_by_method: dict[str, dict[str, dict]] = {
        "B0_PCW_x30": {}, final_method: {},
    }
    methods = ["B0_PCW_x30"]
    s4_crosscheck = None
    omitted = [
        m for m in s7.OFFICIAL_EVA_METHODS[1:]
        if m != "HYDRA" and m not in (eva_baselines or {})
    ]
    for method in s7.OFFICIAL_EVA_METHODS[1:]:
        if method != "HYDRA" and method in (eva_baselines or {}):
            methods.append(method)
            rows_by_method[method] = {
                sid: eva_baselines[method][sid] for sid in eva_population
                if sid in eva_baselines[method]
            }
    if store.hydra_available:
        methods.append("HYDRA")
        rows_by_method["HYDRA"] = {}
    methods.append(final_method)
    for sid in eva_population:
        if sid not in retained_ids:
            continue
        rows_by_method["B0_PCW_x30"][sid] = table.row(sid, "B0")
        rows_by_method[final_method][sid] = table.row(sid, final_key)
        if store.hydra_available:
            rows_by_method["HYDRA"][sid] = table.row(sid, "expert:H2")
    s4_b0 = (eva_baselines or {}).get("B0_PCW_x30")
    if s4_b0:
        diffs = [
            abs(float(s4_b0[sid]["VUS-PR"]) - table.vus(sid, "B0"))
            for sid in eva_population
            if sid in retained_ids and sid in s4_b0
            and math.isfinite(float(s4_b0[sid]["VUS-PR"]))
        ]
        s4_crosscheck = max(diffs) if diffs else None
        if s4_crosscheck is not None and s4_crosscheck > B0_PARITY_TOLERANCE:
            raise FailClosedError(
                f"pipeline B0 differs from the S4_BENCH PCW_x30 table by {s4_crosscheck}"
            )
    eva = build_common_eva_table(
        rows_by_method, population_ids=eva_population, group_by_id=group_by_id_all,
        methods=methods, expected_population=expected_eva_population,
        preexcluded_ids=[s for s in eva_population if s not in retained_ids],
        zero_event_ids=zero_eva,
    )
    eva["s4_b0_crosscheck_max_abs_diff"] = s4_crosscheck
    eva["omitted_legacy_methods"] = omitted

    # The validity set must be exactly the one fixed before selection: every downstream
    # table covers the same retained IDs and nothing about the choice changed it.
    retained_set = {str(r["id"]) for r in retained}
    covered = {
        "outer_oof": {str(r["id"]) for r in outer["oof"]},
        "single_components": {str(r["id"]) for r in singles},
        "final_training_set": set(final["train_ids"]),
        "interaction_all": {str(r["id"]) for r in retained},
    }
    for name, ids_covered in covered.items():
        if ids_covered != retained_set:
            raise FailClosedError(f"validity set changed after it was fixed: {name}")
    if cohort_ids_sha256(retained) != retained_fingerprint:
        raise FailClosedError("retained-set fingerprint changed during selection")
    import s7_a4_run  # frozen selection contract fingerprint

    rules = s7_a4_run.selection_rules()
    result = {
        "schema": "s7-a4-phase1-result-v1",
        "selection_rules": rules,
        "selection_rules_sha256": _canonical_sha(rules),
        "validity_audit": validity_before,
        "wording": {
            "R1b": R1B_NOTE, "outer_ci": CI_NOTE, "H_not_admitted": H_NOT_ADMITTED_NOTE,
            "zero_event": ZERO_EVENT_NOTE,
        },
        "cohort": {
            "n_pool": len(pool),
            "n_zero_event_removed": len(zero_ids),
            "zero_event_removed_ids": zero_ids,
            "n_after_zero_event_removal": len(records),
            "n_retained": len(retained),
            "n_excluded": len(excluded), "excluded": excluded,
            "n_eva_population": len(eva_population),
            "n_eva_zero_event_removed": len(zero_eva),
        },
        "hydra_available": store.hydra_available,
        "arm_catalog": {
            "n_stored_arms": store.catalog.n_total,
            "n_primary_arms": len(store.catalog.primary),
            "n_sensitivity_arms": len(store.catalog.sensitivity),
            "selection_space": list(PRIMARY_COMPONENTS if store.hydra_available
                                    else tuple(c for c in PRIMARY_COMPONENTS if c != "H2")),
        },
        "outer": {
            "summary": summary,
            "component_selection_counts": outer["component_selection_counts"],
            "combination_selection_counts": outer["combination_selection_counts"],
            "n_folds": outer["n_folds"],
            "fold_audit": outer["fold_audit"],
            "oof": outer["oof"],
        },
        "single_components": summarize_single_components(singles),
        "single_component_rows": singles,
        "final": {
            "selected": final["selected"], "combination": final["combination"],
            "bootstrap_seed": s7.BOOTSTRAP_INNER_SEED + s7.FINAL_SELECTION_FOLD,
            "selection_audit": final["selection_audit"],
            "final_arm_key": final_key,
        },
        "interaction_R_x_T7": interaction,
        "eva343_table": eva,
        "x30_capacity_diagnostic": x30_diag,
    }
    if include_sensitivity:
        result["sensitivity"] = sensitivity_report(retained, ctx, final, gate)
    if include_mechanism:
        result["mechanism"] = descriptive_mechanism(
            outer["oof"], store, label_fn, lock
        )
    return result


# --------------------------------------------------------------------------
# Serialization helpers
# --------------------------------------------------------------------------
def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.floating, float)):
        x = float(value)
        return x if math.isfinite(x) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def write_result(result: Mapping, output_dir: Path) -> dict[str, Path]:
    import pandas as pd

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {"json": output_dir / "s7_a4_result.json"}
    paths["json"].write_text(
        json.dumps(
            json_safe(result), indent=2, sort_keys=True, allow_nan=False,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )
    tables = {
        "oof": result["outer"]["oof"],
        "interaction": result["interaction_R_x_T7"],
        "eva343": result["eva343_table"]["rows"],
        "single_components": result["single_component_rows"],
        "x30_capacity_per_variant": [
            {"variant": name, **{k: v for k, v in row.items() if k != "arms"},
             "arms": " ".join(row["arms"])}
            for name, row in result["x30_capacity_diagnostic"]["per_variant"].items()
        ],
    }
    for name, rows in tables.items():
        paths[name] = output_dir / f"s7_a4_{name}.csv"
        pd.DataFrame(rows).to_csv(paths[name], index=False)
    return paths
