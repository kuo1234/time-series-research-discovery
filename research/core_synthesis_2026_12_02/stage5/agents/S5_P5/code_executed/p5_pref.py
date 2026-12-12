"""Synthetic-ready P-REF renderer and token-space intervention primitives.

The functions accept signal arrays or supplied token arrays only.  They do not
read labels, perform purity checks, or calculate evaluation metrics.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
import pandas as pd

from rr_features import (
    PATCH_COUNT,
    TOKEN_DIM,
    WINDOW,
    apply_pcw_transform,
    e21_k3_x30_grids,
    fit_pcw_transform,
)

PREF_LENGTH = 1740
REFERENCE_SLOTS = tuple(range(22))
REFERENCE_STARTS = np.arange(22, dtype=np.int64) * 60
QUERY_START = 1500
COPY_SEED_BASE = 20261212
SHAPES = ("spike", "level", "frequency")
SIMILAR_COPY_SLOTS = (1, 5, 9, 13, 17)
ADJACENT_COPY_SLOTS = tuple(range(8, 13))
ARM_SLOTS = {
    "A": (),
    "B1": (9,),
    "C5": SIMILAR_COPY_SLOTS,
    "D5": SIMILAR_COPY_SLOTS,
    "F5": ADJACENT_COPY_SLOTS,
    "DF5": ADJACENT_COPY_SLOTS,
    "F8": tuple(range(7, 15)),
    "E5": SIMILAR_COPY_SLOTS,
    "A0": (),
}
COMMON_ANCHOR_SLOTS = (0, 2, 3, 4, 6, 15, 16, 18, 19, 20, 21)
CopyMode = Literal["perturbed", "exact"]
Renderer = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class SharedRenderTransform:
    slope: float
    intercept: float
    minimum: float
    maximum: float
    fit_length: int

    @classmethod
    def fit(cls, clean_region: np.ndarray) -> "SharedRenderTransform":
        values = np.asarray(clean_region, dtype=np.float64)
        if values.ndim != 1 or len(values) != PREF_LENGTH:
            raise ValueError("P-REF normalizer fits exactly the clean [0,1740) segment")
        if not np.isfinite(values).all():
            raise ValueError("P-REF clean signal must be finite")
        time = np.arange(len(values), dtype=np.float64)
        centered_time = time - time.mean()
        slope = float(
            np.dot(centered_time, values - values.mean())
            / np.dot(centered_time, centered_time)
        )
        intercept = float(values.mean() - slope * time.mean())
        residual = values - (slope * time + intercept)
        minimum = float(residual.min())
        maximum = float(residual.max())
        if not maximum > minimum:
            raise ValueError("P-REF clean segment has no min-max range")
        return cls(slope, intercept, minimum, maximum, len(values))

    def apply(self, window: np.ndarray, absolute_start: int) -> np.ndarray:
        values = np.asarray(window, dtype=np.float64)
        if values.shape != (WINDOW,):
            raise ValueError(f"P-REF windows must contain {WINDOW} points")
        absolute_time = np.arange(absolute_start, absolute_start + WINDOW)
        residual = values - (self.slope * absolute_time + self.intercept)
        return ((residual - self.minimum) / (self.maximum - self.minimum)).astype(
            np.float32
        )


def _inject_shape(
    clean_window: np.ndarray,
    shape: str,
    *,
    amplitude_multiplier: float = 1.0,
    location_shift: int = 0,
) -> np.ndarray:
    values = np.asarray(clean_window, dtype=np.float64).copy()
    if values.shape != (WINDOW,) or shape not in SHAPES:
        raise ValueError("Invalid P-REF window or injection shape")
    sigma = float(np.std(values, ddof=0))
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("P-REF injection requires a positive finite window std")
    amplitude = sigma * float(amplitude_multiplier)
    if shape == "spike":
        index = int(np.clip(120 + location_shift, 0, WINDOW - 1))
        values[index] += 6.0 * amplitude
    else:
        start = int(np.clip(90 + location_shift, 0, WINDOW - 60))
        positions = np.arange(60, dtype=np.float64)
        if shape == "level":
            values[start : start + 60] += 3.0 * amplitude
        else:
            values[start : start + 60] += (
                2.0
                * amplitude
                * np.sin(2.0 * np.pi * positions / 10.0)
            )
    return values


def _perturbed_copy(
    clean_window: np.ndarray,
    shape: str,
    *,
    group_index: int,
    slot: int,
    mode: CopyMode,
) -> tuple[np.ndarray, dict]:
    seed = COPY_SEED_BASE + 100 * int(group_index) + int(slot)
    if mode == "exact":
        amplitude_multiplier, location_shift = 1.0, 0
    elif mode == "perturbed":
        rng = np.random.default_rng(seed)
        amplitude_multiplier = float(rng.uniform(0.8, 1.2))
        location_shift = int(rng.integers(-10, 11))
    else:
        raise ValueError(f"Unknown P-REF copy mode: {mode}")
    return _inject_shape(
        clean_window,
        shape,
        amplitude_multiplier=amplitude_multiplier,
        location_shift=location_shift,
    ), {
        "group_index": int(group_index),
        "slot": int(slot),
        "seed": seed,
        "amplitude_multiplier": amplitude_multiplier,
        "location_shift": location_shift,
        "shape": shape,
        "copy_mode": mode,
    }


def _shape_alternatives(query_shape: str) -> tuple[str, str]:
    if query_shape not in SHAPES:
        raise ValueError(query_shape)
    return tuple(shape for shape in SHAPES if shape != query_shape)  # type: ignore[return-value]


@dataclass(frozen=True)
class PrefRenderedArm:
    arm: str
    query_shape: str
    query_start: int
    reference_starts: np.ndarray
    query_image: np.ndarray
    reference_images: np.ndarray
    intervention_metadata: tuple[dict, ...]


def render_pref_arm(
    series: np.ndarray,
    *,
    arm: str,
    query_shape: str,
    group_index: int,
    draw: Renderer,
    copy_mode: CopyMode = "perturbed",
) -> PrefRenderedArm:
    """Render a fixed-query P-REF arm from a synthetic (or later approved) signal.

    Slot IDs use the literal preregistered indices as zero-based Python indices.
    Interventions change reference slots only; the anomalous query is identical
    across A/B1/C5/D5/F5/F8, while E5/A0 use a clean query.
    """
    if arm not in ARM_SLOTS:
        raise ValueError(f"Unknown P-REF arm: {arm}")
    if query_shape not in SHAPES:
        raise ValueError(f"Unknown P-REF shape: {query_shape}")
    values = np.asarray(series, dtype=np.float64)
    if values.ndim != 1 or len(values) < PREF_LENGTH:
        raise ValueError("P-REF needs a one-dimensional series of at least 1740 points")
    clean = values[:PREF_LENGTH].copy()
    normalizer = SharedRenderTransform.fit(clean)
    reference_clean = [
        clean[int(start) : int(start) + WINDOW].copy()
        for start in REFERENCE_STARTS
    ]
    query_clean = clean[QUERY_START : QUERY_START + WINDOW].copy()
    if arm in ("E5", "A0"):
        query = query_clean.copy()
    else:
        query = _inject_shape(query_clean, query_shape)

    references = [window.copy() for window in reference_clean]
    metadata: list[dict] = []
    if arm == "E5":
        for slot in SIMILAR_COPY_SLOTS:
            references[slot] = query_clean.copy()
            metadata.append(
                {
                    "slot": int(slot),
                    "seed": None,
                    "shape": "clean_query_copy",
                    "copy_mode": "clean",
                }
            )
    elif arm in ("B1", "C5", "F5", "F8"):
        for slot in ARM_SLOTS[arm]:
            copied, info = _perturbed_copy(
                reference_clean[slot],
                query_shape,
                group_index=group_index,
                slot=slot,
                mode=copy_mode,
            )
            references[slot] = copied
            metadata.append(info)
    elif arm in ("D5", "DF5"):
        alternatives = _shape_alternatives(query_shape)
        slots = ARM_SLOTS[arm]
        for i, slot in enumerate(slots):
            copied, info = _perturbed_copy(
                reference_clean[slot],
                alternatives[i % len(alternatives)],
                group_index=group_index,
                slot=slot,
                mode=copy_mode,
            )
            references[slot] = copied
            metadata.append(info)

    query_rendered = normalizer.apply(query, QUERY_START)
    ref_rendered = np.stack(
        [
            normalizer.apply(window, int(start))
            for window, start in zip(references, REFERENCE_STARTS)
        ]
    )
    query_image = np.asarray(draw(query_rendered))
    reference_images = np.stack([np.asarray(draw(row)) for row in ref_rendered])
    if len(reference_images) != 22:
        raise AssertionError("P-REF must preserve 22 reference slots")
    return PrefRenderedArm(
        arm=arm,
        query_shape=query_shape,
        query_start=QUERY_START,
        reference_starts=REFERENCE_STARTS.copy(),
        query_image=query_image,
        reference_images=reference_images,
        intervention_metadata=tuple(metadata),
    )


def render_clean_pcw_fit_windows(
    series: np.ndarray, draw: Renderer
) -> tuple[np.ndarray, np.ndarray]:
    """Render all 26 stride-60 clean windows in [0,1740) for shared PCW fit."""
    values = np.asarray(series, dtype=np.float64)
    if values.ndim != 1 or len(values) < PREF_LENGTH:
        raise ValueError("P-REF PCW fit needs at least 1740 clean points")
    clean = values[:PREF_LENGTH]
    normalizer = SharedRenderTransform.fit(clean)
    starts = np.arange(0, PREF_LENGTH - WINDOW + 1, 60, dtype=np.int64)
    if len(starts) != 26 or int(starts[-1]) != QUERY_START:
        raise AssertionError("P-REF clean PCW fit must use 26 windows through start 1500")
    images = np.stack(
        [
            np.asarray(draw(normalizer.apply(clean[s : s + WINDOW], int(s))))
            for s in starts
        ]
    )
    return images, starts


def select_pref_ucr_groups(
    e21_items: pd.DataFrame, prefix_metadata: pd.DataFrame
) -> pd.DataFrame:
    """Select the longest DEV-A train-prefix sequence in each of 17 UCR groups.

    ``prefix_metadata`` must contain only ``series_id`` and
    ``train_prefix_length``.  The label-derived purity field is neither read nor
    accepted by this function; purity screening is a later authorized stage.
    """
    required_items = {"name", "group", "split"}
    if not required_items.issubset(e21_items.columns):
        raise ValueError(f"E21 metadata missing columns: {required_items - set(e21_items)}")
    if not {"series_id", "train_prefix_length"}.issubset(prefix_metadata.columns):
        raise ValueError("Prefix metadata must contain series_id/train_prefix_length only")
    items = e21_items.loc[
        e21_items["split"].astype(str).eq("DEV-A")
        & e21_items["name"].astype(str).str.contains("_UCR_", regex=False)
    ].copy()
    if items.empty:
        raise ValueError("No DEV-A UCR Archive rows are present")
    items["series_key"] = (
        items["name"].astype(str).str.removesuffix(".csv")
    )
    prefixes = prefix_metadata[["series_id", "train_prefix_length"]].copy()
    prefixes["series_key"] = (
        prefixes["series_id"].astype(str).str.removesuffix(".csv")
    )
    prefixes["train_prefix_length"] = pd.to_numeric(
        prefixes["train_prefix_length"], errors="raise"
    ).astype(int)
    if prefixes["series_key"].duplicated().any():
        raise ValueError("Prefix metadata contains duplicate series IDs")
    merged = items.merge(
        prefixes[["series_key", "train_prefix_length"]],
        on="series_key",
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(items):
        raise ValueError("Train-prefix metadata does not cover all candidate UCR rows")
    selected = (
        merged.sort_values(
            ["group", "train_prefix_length", "name"],
            ascending=[True, False, True],
            kind="stable",
        )
        .drop_duplicates("group", keep="first")
        .sort_values("group", kind="stable")
        .reset_index(drop=True)
    )
    if selected["group"].nunique() != 17 or len(selected) != 17:
        raise ValueError(
            f"P-REF requires exactly 17 UCR Archive groups, got {selected['group'].nunique()}"
        )
    if (selected["train_prefix_length"] < 1830).any():
        raise ValueError("Every selected UCR train prefix must be at least 1830 points")
    return selected[["name", "group", "train_prefix_length"]]


def encode_pref_arm(
    rendered_arm: PrefRenderedArm,
    encode: Callable[[np.ndarray], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Encode only caller-supplied rendered windows; intended synthetic-first."""
    all_images = np.concatenate(
        (rendered_arm.query_image[None, ...], rendered_arm.reference_images), axis=0
    )
    tokens = np.asarray(encode(all_images), dtype=np.float32)
    if tokens.shape != (23, PATCH_COUNT, TOKEN_DIM):
        raise ValueError(f"Encoder must return [23,225,896], got {tokens.shape}")
    if not np.isfinite(tokens).all():
        raise ValueError("P-REF tokens must be finite")
    return tokens[:1], tokens[1:]


def clean_pcw_state(clean_tokens: np.ndarray):
    """Fit the common P-REF PCW transform once on all clean-window tokens."""
    return fit_pcw_transform(clean_tokens, shrinkage=0.1)


def transform_pref_tokens(
    query_tokens: np.ndarray,
    reference_tokens: np.ndarray,
    pcw_state,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Apply one shared clean-fitted PCW transform to a query and 22 refs."""
    query = np.asarray(query_tokens, dtype=np.float32)
    reference = np.asarray(reference_tokens, dtype=np.float32)
    if query.shape != (1, PATCH_COUNT, TOKEN_DIM):
        raise ValueError("P-REF query tokens must have shape [1,225,896]")
    if reference.shape != (22, PATCH_COUNT, TOKEN_DIM):
        raise ValueError("P-REF reference tokens must have shape [22,225,896]")
    raw_query = query
    raw_reference = reference
    pcw_query = apply_pcw_transform(query, pcw_state)
    pcw_reference = apply_pcw_transform(reference, pcw_state)
    return {
        "RAW": (raw_query, raw_reference),
        "PCW": (pcw_query, pcw_reference),
    }


def pref_e21_profiles(
    geometry_token_pairs: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    device: str = "cpu",
) -> dict[str, dict[str, np.ndarray]]:
    """Return raw query k3/x30 grids for both geometries; no readout/metric."""
    result = {}
    for geometry, (query, references) in geometry_token_pairs.items():
        if geometry not in ("RAW", "PCW"):
            raise ValueError(f"Unexpected P-REF geometry {geometry}")
        # Treat the fixed query and its 22 references as one temporary sequence.
        # At query start 1500, all 22 references are non-overlapping.
        combined = np.concatenate(
            (
                np.asarray(references, dtype=np.float32),
                np.asarray(query, dtype=np.float32),
            ),
            axis=0,
        )
        starts = np.concatenate((REFERENCE_STARTS, np.asarray([QUERY_START])))
        grids = e21_k3_x30_grids(combined, starts, device=device)
        result[geometry] = {
            "k3_query": grids["k3"][-1].copy(),
            "x30_query": grids["x30"][-1].copy(),
            "query_valid_reference_count": np.asarray([22], dtype=np.int32),
        }
    return result


def synthetic_pref_checks() -> dict:
    """Exercise registered P-REF shapes/arms and token array interfaces only."""
    import hashlib

    t = np.arange(1900, dtype=np.float64)
    synthetic = (
        0.7 * np.sin(2 * np.pi * t / 73.0)
        + 0.2 * np.cos(2 * np.pi * t / 29.0)
        + 0.0003 * t
    )

    def synthetic_renderer(window: np.ndarray) -> np.ndarray:
        # Deterministic image-like fixture; no vision model or real-series encoder.
        x = np.asarray(window, dtype=np.float32)
        scaled = np.clip(x, 0.0, 1.0)
        row = np.broadcast_to(scaled[None, :], (16, WINDOW))
        return np.rint(row * 255).astype(np.uint8)

    rendered: dict[tuple[str, str], PrefRenderedArm] = {}
    for shape in SHAPES:
        for arm in ARM_SLOTS:
            rendered[(shape, arm)] = render_pref_arm(
                synthetic,
                arm=arm,
                query_shape=shape,
                group_index=3,
                draw=synthetic_renderer,
            )
            current = rendered[(shape, arm)]
            if current.reference_images.shape != (22, 16, WINDOW):
                raise AssertionError(f"{shape}/{arm}: reference image shape mismatch")
            if current.query_start != QUERY_START:
                raise AssertionError(f"{shape}/{arm}: query start mismatch")
        anomalous_query = rendered[(shape, "A")].query_image
        for arm in ("B1", "C5", "D5", "F5", "DF5", "F8"):
            if not np.array_equal(anomalous_query, rendered[(shape, arm)].query_image):
                raise AssertionError(f"{shape}: intervention changed the fixed query")
        if not np.array_equal(
            rendered[(shape, "E5")].query_image,
            rendered[(shape, "A0")].query_image,
        ):
            raise AssertionError(f"{shape}: E5/A0 must share the clean query")

    level_arms = {arm: rendered[("level", arm)] for arm in ARM_SLOTS}
    if level_arms["B1"].intervention_metadata[0]["seed"] != COPY_SEED_BASE + 300 + 9:
        raise AssertionError("P-REF perturbation seed does not follow preregistration")
    if tuple(level_arms["D5"].intervention_metadata[i]["shape"] for i in range(5)) != (
        "spike",
        "frequency",
        "spike",
        "frequency",
        "spike",
    ):
        raise AssertionError("D5 must alternate the two non-query shapes")
    if tuple(
        level_arms["DF5"].intervention_metadata[i]["slot"] for i in range(5)
    ) != ADJACENT_COPY_SLOTS:
        raise AssertionError("DF5 must use the same adjacent slots as F5")
    if tuple(
        level_arms["F5"].intervention_metadata[i]["slot"] for i in range(5)
    ) != tuple(level_arms["DF5"].intervention_metadata[i]["slot"] for i in range(5)):
        raise AssertionError("F5 and DF5 must have matched adjacent slot placement")

    def synthetic_encoder(images: np.ndarray) -> np.ndarray:
        encoded = np.empty((len(images), PATCH_COUNT, TOKEN_DIM), dtype=np.float32)
        for index, image in enumerate(images):
            digest = hashlib.sha256(np.ascontiguousarray(image).view(np.uint8)).digest()
            rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
            # Deterministic image-keyed token fixture; deliberately not a model.
            encoded[index] = rng.normal(size=(PATCH_COUNT, TOKEN_DIM)).astype(
                np.float32
            )
        return encoded

    clean_images, clean_starts = render_clean_pcw_fit_windows(
        synthetic, synthetic_renderer
    )
    if clean_images.shape != (26, 16, WINDOW) or clean_starts.shape != (26,):
        raise AssertionError("P-REF clean PCW fit fixture must contain 26 windows")
    clean_tokens = synthetic_encoder(clean_images)
    pcw_state = clean_pcw_state(clean_tokens)
    q, r = encode_pref_arm(level_arms["C5"], synthetic_encoder)
    if q.shape != (1, PATCH_COUNT, TOKEN_DIM) or r.shape != (
        22,
        PATCH_COUNT,
        TOKEN_DIM,
    ):
        raise AssertionError("P-REF token-space synthetic shape mismatch")
    transformed = transform_pref_tokens(q, r, pcw_state)
    profiles = pref_e21_profiles(transformed)
    if set(profiles) != {"RAW", "PCW"}:
        raise AssertionError("P-REF profiles must include RAW and PCW")
    for geometry in ("RAW", "PCW"):
        for statistic in ("k3_query", "x30_query"):
            values = profiles[geometry][statistic]
            if values.shape != (PATCH_COUNT,) or not np.isfinite(values).all():
                raise AssertionError(f"P-REF {geometry}/{statistic} shape/finiteness")
        if profiles[geometry]["query_valid_reference_count"].item() != 22:
            raise AssertionError("P-REF query must have exactly 22 legal references")
    return {
        "status": "PASS_SYNTHETIC_PREF_RENDER_AND_TOKEN_SHAPES",
        "arms": list(ARM_SLOTS),
        "common_anchor_slots": list(COMMON_ANCHOR_SLOTS),
        "query_shapes": list(SHAPES),
        "reference_slots": 22,
        "query_start": QUERY_START,
        "clean_pcw_fit_windows": int(len(clean_starts)),
        "synthetic_query_shape": list(q.shape),
        "synthetic_reference_shape": list(r.shape),
        "synthetic_profile_shapes": {
            geometry: {
                statistic: list(profiles[geometry][statistic].shape)
                for statistic in ("k3_query", "x30_query")
            }
            for geometry in ("RAW", "PCW")
        },
        "perturbation_seed_rule": "20261212 + 100*group_index + slot",
        "real_sequences_encoded": False,
        "purity_checks_performed": False,
        "labels_read": False,
        "metrics_computed": False,
    }


__all__ = [
    "ARM_SLOTS",
    "COPY_SEED_BASE",
    "PREF_LENGTH",
    "QUERY_START",
    "REFERENCE_STARTS",
    "clean_pcw_state",
    "encode_pref_arm",
    "pref_e21_profiles",
    "render_clean_pcw_fit_windows",
    "render_pref_arm",
    "select_pref_ucr_groups",
    "synthetic_pref_checks",
    "transform_pref_tokens",
]
