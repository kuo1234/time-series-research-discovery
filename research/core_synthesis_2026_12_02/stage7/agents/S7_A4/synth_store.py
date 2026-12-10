#!/usr/bin/env python3
"""Synthetic point-score store with the real store's shape (test helper).

Builds ``s7-streamed-point-scores-v1`` directories using the real S7_P1 writers
(``_write_point_score`` / ``append_expert_point_scores``), so the loader under
test reads exactly the on-disk layout the encoder produces: 48 visual arms,
H1/H2 files, and 288 score-level fusion arms (338 total; 193 without H2).

No real token, score, or label is read; all numbers are random.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from unittest import mock

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import s7_a4_eval as ev  # noqa: E402
from s7_a4_eval import s7, stream  # noqa: E402

LENGTH = 300
N_SYNTHETIC_EVA = 310  # + the 40 synthetic TSB records = the 350 Eva members
BASE_STRENGTH = {
    "B0": 0.6, "R1a": 1.1, "R1b-x30": 0.55, "R1b-k3": 0.7, "R2": 0.8,
}
T7_BONUS = 0.4
H_NOISE = 3.0
TRAP_STRENGTH = 12.0  # sensitivity arms that would dominate if selectable
TRAP_ARMS = ("sens_R2_q05", "B0__T7_k5", "sens_R1a_gap960")


def _rng(*parts) -> np.random.Generator:
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def visual_strength(arm: str) -> float:
    if arm in TRAP_ARMS:
        return TRAP_STRENGTH
    base, _, suffix = arm.partition("__")
    strength = BASE_STRENGTH.get(base, 1.0)
    if suffix.startswith("T7"):
        strength += T7_BONUS
    return strength


def make_records(n_groups: int = 30, per_group: int = 2) -> list[dict]:
    records = []
    for g in range(n_groups):
        third = n_groups // 3
        if g < third:
            dataset, stratum, events = "UCR-Archive-2021", "UCR", 1
        elif g < 2 * third:
            dataset, stratum, events = "TSB-AD-U", "TSB-MULTI", 2
        else:
            dataset, stratum, events = "TSB-AD-U", "TSB-SINGLE", 1
        group = f"grp{g:02d}"
        for k in range(per_group):
            sid = f"{group}-s{k}"
            records.append({
                "id": sid, "dataset": dataset, "family": "synthetic",
                "T": LENGTH, "train_end": 60, "event_count": events,
                "group_id": group, "stratum": stratum,
                "fold": s7.fold_for_group(group),
            })
    return records


def make_labels(records) -> dict[str, np.ndarray]:
    labels = {}
    for row in records:
        rng = _rng("label", row["id"])
        y = np.zeros(LENGTH, dtype=np.uint8)
        for _ in range(int(row["event_count"])):
            start = int(rng.integers(40, LENGTH - 60))
            y[start:start + int(rng.integers(12, 25))] = 1
        labels[row["id"]] = y
    return labels


def _visual_names() -> list[str]:
    names = set(stream.preregistered_reference_variants())
    names.update(
        f"{n}__T7_k{k}" for n in stream.preregistered_reference_variants()
        for k in stream.T7_POOL_SENSITIVITY
    )
    return sorted(names)


_PROGRAM_SHA: list[str] = []


def program_sha256() -> str:
    """Tree SHA of the real (read-only) S7_P1 directory, as the encoder would record."""
    if not _PROGRAM_SHA:
        from s7_a4_lock import tree_sha256

        _PROGRAM_SHA.append(tree_sha256(ev._P1_DIR))
    return _PROGRAM_SHA[0]


def raw_sha(sid: str) -> str:
    return hashlib.sha256(f"raw|{sid}".encode()).hexdigest()


def write_stub_inputs(root: Path, records) -> dict:
    """Deterministic stand-ins for the files a parity fingerprint covers.

    Contents never depend on ``root`` so the same bytes hash the same everywhere.
    Returns keyword arguments for ``s7_a4_eval.current_parity_inputs``.
    """
    import pandas as pd

    root = Path(root)
    for name in ("harness", "hydra"):
        (root / name).mkdir(parents=True, exist_ok=True)
    rows = [
        {"id": r["id"], "dataset": r["dataset"],
         "eva_member": r["dataset"] == "TSB-AD-U",
         "source_file": f"{r['id']}.csv", "sha256": raw_sha(r["id"])}
        for r in records
    ] + [
        {"id": f"eva350-{i}", "dataset": "TSB-AD-U", "eva_member": True,
         "source_file": f"eva{i}.csv", "sha256": raw_sha(f"eva350-{i}")}
        for i in range(N_SYNTHETIC_EVA)
    ]
    pd.DataFrame(rows).to_csv(root / "manifest.csv", index=False)
    tsb = [r for r in records if r["dataset"] == "TSB-AD-U"]
    pd.DataFrame({
        "series_id": [f"{r['id']}.csv" for r in tsb] + [f"eva{i}.csv" for i in range(N_SYNTHETIC_EVA)],
        "dataset": "TSB-AD-U",
        "group_id": [r["group_id"] for r in tsb]
        + [f"eg{i // 2}" for i in range(N_SYNTHETIC_EVA)],
    }).to_csv(root / "groups.csv", index=False)
    (root / "lineage.csv").write_text("group\n")
    (root / "s4_artifact_manifest.json").write_text('{"stub": "s4 artifact manifest"}\n')
    (root / "lab.py").write_text("# stub lab period source\n")
    (root / "hydra" / "HYDRA_loader.py").write_text("# stub hydra\n")
    (root / "harness" / "s4_vit4ts.py").write_text("# stub s4_vit4ts\n")
    (root / "harness" / "s4_nuisance.py").write_text("# stub s4_nuisance\n")
    (root / "harness" / "s4_metrics.py").write_text("# stub s4_metrics (parity input)\n")
    (root / "official.csv").write_text("id,method,VUS-PR\n")
    return dict(
        manifest=root / "manifest.csv", groups=root / "groups.csv",
        lineage=root / "lineage.csv", official_table=root / "official.csv",
        harness_dir=root / "harness", metrics_dir=root / "harness",
        s4_artifact_manifest=root / "s4_artifact_manifest.json",
        lab_path=root / "lab.py", hydra_repo=root / "hydra",
    )


def provenance_from_inputs(current_inputs) -> dict:
    return {
        key: current_inputs[parity_key]
        for key, parity_key in ev.PROVENANCE_TO_PARITY_INPUT.items()
    }


def build_store(
    root: Path,
    records,
    labels,
    *,
    provenance: dict | None = None,
    with_h2: bool = True,
    h1_open_groups: set[str] | None = None,
    h1_strength: float = 8.0,
    h2_strength: float = 0.2,
) -> None:
    """Write one store directory per record under ``root``."""
    with mock.patch.object(os, "fsync", lambda fd: None):
        for row in records:
            _build_one(
                Path(root), row, labels[row["id"]], with_h2=with_h2,
                h1_open=(
                    row["group_id"] in h1_open_groups
                    if h1_open_groups is not None else True
                ),
                h1_strength=h1_strength, h2_strength=h2_strength,
                provenance=provenance,
            )


def _score(sid: str, arm: str, strength: float, y: np.ndarray, noise: float) -> np.ndarray:
    common = _rng("common", sid).normal(size=LENGTH)
    own = _rng("arm", sid, arm).normal(size=LENGTH)
    return (0.7 * common + noise * own + strength * y).astype(np.float32)


def _build_one(root, row, y, *, with_h2, h1_open, h1_strength, h2_strength,
               provenance=None):
    sid = row["id"]
    directory = stream.score_store_dir(root, sid)
    directory.mkdir(parents=True, exist_ok=True)
    point_scores = {}
    for arm in _visual_names():
        point_scores[arm] = stream._write_point_score(
            directory / f"{arm}.npy",
            _score(sid, arm, visual_strength(arm), y, 0.3),
            n_points=LENGTH,
        )
    meta = {
        "schema": "s7-streamed-point-scores-v1", "status": "complete", "id": sid,
        "series_length": LENGTH, "point_score_dtype": "float32",
        "official_metrics_computed": False,
        "image_sha256": hashlib.sha256(f"img{sid}".encode()).hexdigest(),
        "token_sha256": hashlib.sha256(f"tok{sid}".encode()).hexdigest(),
        "point_scores": point_scores, "expert_scores_present": False,
        "expert_gate_info": {},
        "visual_checkpointing": {"program_sha256": program_sha256()},
        "raw_series_sha256": raw_sha(sid),
        "provenance": {
            **(provenance or {"fixture": "s7-a4-synthetic"}),
            "raw_series_sha256": raw_sha(sid),
        },
    }
    (directory / "meta.json").write_text(json.dumps(meta, sort_keys=True))
    h1 = _score(sid, "H1", h1_strength, y, H_NOISE) if h1_open else None
    h2 = _score(sid, "H2", h2_strength, y, H_NOISE) if with_h2 else None
    stream.append_expert_point_scores(
        root, sid,
        expert_points={"H1": h1, "H2": h2},
        expert_gate_info={
            "H1": {"gate_open": bool(h1_open), "period": 25, "acf_at_period": 0.8},
            "H2": (
                {"status": "available"} if with_h2
                else {"status": "unavailable", "reason": "fixture"}
            ),
        },
    )


# ---- cheap deterministic official-metric stand-ins (NOT the official harness) ----
def average_precision(score: np.ndarray, y: np.ndarray) -> float:
    s = np.asarray(score, dtype=np.float64)
    order = np.argsort(-s, kind="stable")
    hits = np.asarray(y, dtype=bool)[order]
    if not hits.any():
        return float("nan")
    ranks = np.arange(1, len(hits) + 1)
    return float(np.mean(np.cumsum(hits)[hits] / ranks[hits]))


def roc_auc(score: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import rankdata

    y = np.asarray(y, dtype=bool)
    ranks = rankdata(np.asarray(score, dtype=np.float64))
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


class SyntheticMetric:
    """``raw_evaluator(sid, score)``; reads labels from a mutable mapping."""

    def __init__(self, labels, override=None):
        self.labels = labels
        self.calls = 0
        self.override = override  # (sid, score, call_index) -> dict | None

    def __call__(self, sid: str, score: np.ndarray) -> dict:
        self.calls += 1
        y = self.labels[sid]
        if self.override is not None:
            replaced = self.override(sid, score, self.calls)
            if replaced is not None:
                return replaced
        return {
            "metric_status": "ok",
            "VUS-PR": average_precision(score, y),
            "AUC-PR": roc_auc(score, y),
        }
