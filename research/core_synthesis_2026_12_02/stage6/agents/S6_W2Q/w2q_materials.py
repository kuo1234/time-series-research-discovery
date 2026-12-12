"""W1a nuisance and W1b' context/control views for fold-local W2-Q losses."""
from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping

import numpy as np

HERE = Path(__file__).resolve().parent
W0_DIR = HERE.parent / "S6_W0"
E1_DIR = HERE.parent / "S6_E1"
for _path in (W0_DIR, E1_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from w1_probes import (  # noqa: E402
    PREF_LENGTH,
    QUERY_START,
    WINDOW,
    apply_fixed_renderer_fit,
    build_w1a,
    fit_fixed_renderer,
    REFERENCE_STARTS,
)
from e1_probes import (  # noqa: E402
    CONTEXT_START_C0,
    CROSSFADE,
    DONOR_BEGIN,
    DONOR_END,
    W1BP_ZONE,
    _crossfade_context_prime,
    build_w1b_prime,
    half_period,
    pixel_check,
    seam_quality_prime,
)
from s6_analysis import W1_COMMON_ANCHOR_SLOTS  # noqa: E402
from w1_probes import w1b_renderer_clip_fractions  # noqa: E402

from w2q_data import (  # noqa: E402
    benign_point_replacement,
    label_change_mask,
)


@dataclass(frozen=True)
class PairedViews:
    group: str
    series: str
    fold: int
    kind: str
    clean_images: np.ndarray
    intervention_images: np.ndarray
    benign_images: np.ndarray
    labels: np.ndarray
    intervention_labels: np.ndarray
    benign_labels: np.ndarray
    valid_label_mask: np.ndarray
    benign_valid_label_mask: np.ndarray
    metadata: Mapping

    def validate(self) -> None:
        expected = (240, 240)
        if (
            self.clean_images.ndim != 3
            or self.clean_images.shape[1:] != expected
            or self.intervention_images.shape != self.clean_images.shape
            or self.benign_images.shape != self.clean_images.shape
            or self.clean_images.dtype != np.uint8
            or self.intervention_images.dtype != np.uint8
            or self.benign_images.dtype != np.uint8
        ):
            raise ValueError(f"{self.kind}: paired intervention images are malformed")
        if self.labels.shape != (len(self.clean_images), WINDOW):
            raise ValueError(f"{self.kind}: paired labels must be [pairs,240]")
        if (
            self.intervention_labels.shape != self.labels.shape
            or self.benign_labels.shape != self.labels.shape
            or self.valid_label_mask.shape != self.labels.shape
            or self.benign_valid_label_mask.shape != self.labels.shape
        ):
            raise ValueError(f"{self.kind}: label-preservation mask is malformed")
        if any(
            not np.isin(array, (0, 1)).all()
            for array in (self.labels, self.intervention_labels, self.benign_labels)
        ):
            raise ValueError(f"{self.kind}: paired labels must be binary")


@dataclass(frozen=True)
class ContextViews:
    group: str
    series: str
    fold: int
    baseline_images: np.ndarray
    q2_cell_images: np.ndarray
    q3_cell_images: np.ndarray
    masked_cell_images: np.ndarray
    labels: np.ndarray
    valid_label_mask: np.ndarray
    metadata: Mapping

    def validate(self) -> None:
        expected = (4, 240, 240)
        if (
            self.baseline_images.shape != expected
            or self.q2_cell_images.shape != expected
            or self.q3_cell_images.shape != expected
            or self.masked_cell_images.shape != expected
            or self.baseline_images.dtype != np.uint8
            or self.q2_cell_images.dtype != np.uint8
            or self.q3_cell_images.dtype != np.uint8
            or self.masked_cell_images.dtype != np.uint8
        ):
            raise ValueError("W1b' Q2/Q3 views must each contain four uint8 images")
        if self.labels.shape != (4, WINDOW) or self.valid_label_mask.shape != self.labels.shape:
            raise ValueError("W1b' labels/masks must have shape [4,240]")
        if not np.isin(self.labels, (0, 1)).all():
            raise ValueError("W1b' context labels must be binary")


def build_w1_probe_images(
    clean_segment: np.ndarray,
    *,
    group_index: int,
    draw: Callable[[np.ndarray], np.ndarray],
) -> dict[str, np.ndarray]:
    """Render frozen W1a query probes and the eleven common clean anchors."""
    clean = np.asarray(clean_segment, dtype=np.float64)
    if clean.shape != (PREF_LENGTH,) or not np.isfinite(clean).all():
        raise ValueError("W1 probe assets need one finite 1740-point clean segment")
    fit = fit_fixed_renderer(clean)
    anchors = []
    for slot in W1_COMMON_ANCHOR_SLOTS:
        start = int(REFERENCE_STARTS[int(slot)])
        anchors.append(
            _render(
                clean[start : start + WINDOW],
                absolute_start=start,
                fit=fit,
                draw=draw,
            )
        )
    output = {"w1_anchor_images": np.stack(anchors)}
    for target in ("normal", "weak"):
        arms = build_w1a(clean, group_index=int(group_index), target=target)
        for arm in ("A", "C"):
            output[f"w1a_probe_{target}_{arm}_images"] = _render(
                arms[arm].query,
                absolute_start=QUERY_START,
                fit=fit,
                draw=draw,
            )[None]
    return output


def _render(window: np.ndarray, *, absolute_start: int, fit, draw) -> np.ndarray:
    image = np.asarray(
        draw(apply_fixed_renderer_fit(window, absolute_start=absolute_start, fit=fit))
    )
    if image.shape != (240, 240) or image.dtype != np.uint8:
        raise ValueError("W2-Q intervention renderer must return 240x240 uint8 images")
    return image


def _quality_threshold(clean: np.ndarray) -> float:
    values = np.asarray(clean, dtype=np.float64)
    if values.shape != (PREF_LENGTH,) or not np.isfinite(values).all():
        raise ValueError("quality threshold requires one finite 1740-point clean segment")
    return float(2.0 * np.quantile(np.abs(np.diff(values)), 0.95))


def build_w1a_paired_views(
    clean_segment: np.ndarray,
    clean_labels: np.ndarray,
    *,
    series: str,
    group: str,
    fold: int,
    group_index: int,
    draw: Callable[[np.ndarray], np.ndarray],
) -> PairedViews:
    """Construct clean / +6σ / same-sequence benign one-point views via frozen W1a."""
    clean = np.asarray(clean_segment, dtype=np.float64)
    labels = np.asarray(clean_labels, dtype=np.uint8)
    if clean.shape != (PREF_LENGTH,) or labels.shape != (PREF_LENGTH,):
        raise ValueError("W1a pair needs exactly 1740 signal points and labels")
    if not np.isfinite(clean).all() or labels.any():
        raise ValueError("W1a source must be finite and verified all-normal")
    arms = build_w1a(clean, group_index=int(group_index), target="normal")
    q0 = arms["A"].query
    q1 = arms["C"].query
    fit = fit_fixed_renderer(clean)
    threshold = _quality_threshold(clean)
    q3, benign_donor_index, benign_jump, benign_seam_quality_pass = benign_point_replacement(
        q0,
        clean,
        position=60,
        jump_limit=threshold,
        forbidden_donor_indices=(QUERY_START + 60,),
    )
    images = {
        "clean": _render(q0, absolute_start=QUERY_START, fit=fit, draw=draw),
        "nuisance": _render(q1, absolute_start=QUERY_START, fit=fit, draw=draw),
        "benign": _render(q3, absolute_start=QUERY_START, fit=fit, draw=draw),
    }
    clean_pair_labels = np.zeros((1, WINDOW), dtype=np.uint8)
    nuisance_pair_labels = clean_pair_labels.copy()
    nuisance_pair_labels[:, 60] = 1
    benign_pair_labels = clean_pair_labels.copy()
    valid = label_change_mask(clean_pair_labels, nuisance_pair_labels)
    benign_valid = label_change_mask(clean_pair_labels, benign_pair_labels)
    result = PairedViews(
        group=str(group),
        series=str(series),
        fold=int(fold),
        kind="W1A_POINT",
        clean_images=images["clean"][None],
        intervention_images=images["nuisance"][None],
        benign_images=images["benign"][None],
        labels=clean_pair_labels,
        intervention_labels=nuisance_pair_labels,
        benign_labels=benign_pair_labels,
        valid_label_mask=valid,
        benign_valid_label_mask=benign_valid,
        metadata={
            "group_index": int(group_index),
            "query_start": QUERY_START,
            "nuisance_position": 60,
            "nuisance_delta": float(q1[60] - q0[60]),
            "sigma": float(clean.std(ddof=0)),
            "benign_donor_index": int(benign_donor_index),
            "benign_seam_max_abs": float(benign_jump),
            "benign_seam_threshold": threshold,
            "benign_seam_quality_pass": bool(benign_seam_quality_pass),
            "benign_seam_fallback_used": not bool(benign_seam_quality_pass),
            "labels_retained": bool(
                nuisance_pair_labels[0, 60] == 1
                and np.count_nonzero(~valid) == 1
                and benign_valid.all()
            ),
        },
    )
    result.validate()
    return result


def _candidate_benign_donors(
    clean: np.ndarray,
    context_starts: tuple[int, int],
    original_donor_starts: tuple[int, int],
    *,
    jump_limit: float,
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Find two non-overlapping all-normal donors for each context seam."""
    length = DONOR_END - DONOR_BEGIN
    forbidden = [(int(start), int(start) + length) for start in original_donor_starts]
    donors_by_context = []
    for context_start in context_starts:
        excluded_context = (int(context_start), int(context_start) + WINDOW)
        candidates = []
        context = clean[context_start : context_start + WINDOW]
        for donor_start in range(0, len(clean) - length + 1):
            donor_end = donor_start + length
            if (
                any(donor_start < end and donor_end > begin for begin, end in forbidden)
                or donor_start < excluded_context[1]
                and donor_end > excluded_context[0]
            ):
                continue
            donor = clean[donor_start:donor_end]
            view = _crossfade_context_prime(context, donor)
            if (
                abs(float(view[DONOR_BEGIN] - view[DONOR_BEGIN - 1])) <= jump_limit
                and abs(float(view[DONOR_END] - view[DONOR_END - 1])) <= jump_limit
            ):
                candidates.append(donor_start)
        pair = next(
            (
                (int(left), int(right))
                for index, left in enumerate(candidates)
                for right in candidates[index + 1 :]
                if abs(right - left) >= length
            ),
            None,
        )
        if pair is None:
            raise ValueError(
                f"no two distinct same-sequence benign donors pass context {context_start} seam QC"
            )
        donors_by_context.append(pair)
    return donors_by_context[0], donors_by_context[1]


def build_w1bp_paired_views(
    clean_segment: np.ndarray,
    clean_labels: np.ndarray,
    *,
    series: str,
    group: str,
    fold: int,
    period: int,
    acf_at_period: float,
    draw: Callable[[np.ndarray], np.ndarray],
) -> PairedViews:
    """Construct W1b' 2×2 cells and a label-preserving benign-donor 2×2 control."""
    clean = np.asarray(clean_segment, dtype=np.float64)
    labels = np.asarray(clean_labels, dtype=np.uint8)
    if clean.shape != (PREF_LENGTH,) or labels.shape != (PREF_LENGTH,):
        raise ValueError("W1b' pair needs exactly 1740 signal points and labels")
    if not np.isfinite(clean).all() or labels.any():
        raise ValueError("W1b' source must be finite and verified all-normal")
    material = build_w1b_prime(
        clean, period=int(period), acf_at_period=float(acf_at_period)
    )
    if not material.windows or len(material.windows) != 4:
        raise AssertionError("W1b' must produce the registered four balanced cells")
    seam = seam_quality_prime(material, clean)
    fit = fit_fixed_renderer(clean)
    images = {}
    for name, values in material.windows.items():
        images[name] = _render(
            values,
            # W1b' windows are always rendered as query views at QUERY_START,
            # matching S6-E1's frozen render_w1b_images contract.
            absolute_start=QUERY_START,
            fit=fit,
            draw=draw,
        )

    threshold = float(seam["clean_abs_diff_q95"] * seam["multiplier"])
    benign_donor_starts = _candidate_benign_donors(
        clean,
        material.context_starts,
        material.donor_starts,
        jump_limit=threshold,
    )
    benign_images = {}
    benign_jumps = {}
    baseline_images = {}
    baseline_fit = fit_fixed_renderer(clean)
    for ci, context_start in enumerate(material.context_starts):
        context = clean[context_start : context_start + WINDOW]
        baseline = _render(
            context,
            absolute_start=QUERY_START,
            fit=baseline_fit,
            draw=draw,
        )
        baseline_images[f"u0_c{ci}"] = baseline
        baseline_images[f"u1_c{ci}"] = baseline.copy()
    for ci, context_start in enumerate(material.context_starts):
        context = clean[context_start : context_start + WINDOW]
        for ui, donor_start in enumerate(benign_donor_starts[ci]):
            donor = clean[donor_start : donor_start + (DONOR_END - DONOR_BEGIN)]
            view = _crossfade_context_prime(context, donor)
            name = f"u{ui}_c{ci}"
            benign_jumps[name] = (
                float(abs(view[DONOR_BEGIN] - view[DONOR_BEGIN - 1])),
                float(abs(view[DONOR_END] - view[DONOR_END - 1])),
            )
            benign_images[name] = _render(
                view,
                absolute_start=QUERY_START,
                fit=fit,
                draw=draw,
            )
    ordered_cells = ("u0_c0", "u0_c1", "u1_c0", "u1_c1")
    clean_images = np.stack([images[name] for name in ordered_cells])
    benign_batch = np.stack([benign_images[name] for name in ordered_cells])
    masked_batch = np.stack(
        [
            _render(
                material.masked_windows[name],
                absolute_start=QUERY_START,
                fit=fit,
                draw=draw,
            )
            for name in ordered_cells
        ]
    )
    cell_labels = np.zeros((4, WINDOW), dtype=np.uint8)
    valid = label_change_mask(cell_labels, cell_labels)
    pixels = pixel_check(images)
    clipping = w1b_renderer_clip_fractions(material, clean)
    result = ContextViews(
        group=str(group),
        series=str(series),
        fold=int(fold),
        baseline_images=np.stack([baseline_images[name] for name in ordered_cells]),
        q2_cell_images=clean_images,
        q3_cell_images=benign_batch,
        masked_cell_images=masked_batch,
        labels=cell_labels,
        valid_label_mask=valid,
        metadata={
            "period": int(period),
            "acf_at_period": float(acf_at_period),
            "context_starts": list(material.context_starts),
            "registered_donor_starts": list(material.donor_starts),
            "benign_donor_starts": list(benign_donor_starts),
            "context_zone": list(W1BP_ZONE),
            "crossfade_width": CROSSFADE,
            "seam_threshold": threshold,
            "registered_seam_quality_pass": bool(seam["pass"]),
            "pixel_check_pass": bool(pixels["pass"]),
            "pixel_check": pixels,
            "render_clipping_fractions": dict(clipping["unmasked"]),
            "render_quality_pass": bool(
                all(value <= 0.50 for value in clipping["unmasked"].values())
            ),
            "benign_seam_jumps": {
                key: list(value) for key, value in benign_jumps.items()
            },
            "benign_seam_quality_pass": bool(
                all(value <= threshold for pair in benign_jumps.values() for value in pair)
            ),
            "labels_retained": bool(valid.all()),
        },
    )
    result.validate()
    if not result.metadata["benign_seam_quality_pass"]:
        raise AssertionError("benign W1b' donor failed the registered seam threshold")
    if not result.metadata["pixel_check_pass"]:
        raise AssertionError("W1b' rendered cells failed the frozen pixel equality check")
    return result


def material_manifest_hash(rows: Mapping[str, Mapping]) -> str:
    digest = hashlib.sha256()
    for group in sorted(rows):
        digest.update(str(group).encode("utf-8"))
        digest.update(b"\0")
        digest.update(
            json_bytes(
                {
                    key: value
                    for key, value in sorted(rows[group].items())
                    if key not in {"clean_segment", "clean_labels"}
                }
            )
        )
    return digest.hexdigest()


def json_bytes(value: Mapping) -> bytes:
    import json

    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()


__all__ = [
    "ContextViews",
    "PairedViews",
    "build_w1a_paired_views",
    "build_w1_probe_images",
    "build_w1bp_paired_views",
    "material_manifest_hash",
]
