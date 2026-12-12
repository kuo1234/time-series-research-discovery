"""S6-A12 descriptive identification add-ons (new file; nothing here changes an earlier number).

1. residual x geometry decomposition cells (``CellSpec``, ``make_state``, ``geometry_stats``);
2. actual-match tracking (``track_arm``, ``readout_weights``, ``copy_shape_masks``);
3. seam x remote-context cross control (``build_seamx_windows``, ``seamx_audit``,
   ``seamx_contrasts``);
4. key-block per-control stratification (``control_set_features``, ``stratified_report``).

Plan text: stage6/STAGE6_PLAN_DRAFT.md, "修正案 S6-A12".  Everything is descriptive.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

W0_DIR = Path(__file__).resolve().parents[1] / "S6_W0"
if str(W0_DIR) not in sys.path:
    sys.path.insert(0, str(W0_DIR))
E1_DIR = Path(__file__).resolve().parent
if str(E1_DIR) not in sys.path:
    sys.path.insert(0, str(E1_DIR))

from s6_scoring import apply_pcw_state, fit_pcw_state  # noqa: E402
from w1_probes import (  # noqa: E402
    QUERY_START,
    SIMILAR_SLOTS,
    apply_fixed_renderer_fit,
    fit_fixed_renderer,
)

from e1_probes import RENDER_CLIP_MAX, SEAM_MULTIPLIER  # noqa: E402

N_PATCH = 225
TARGET_COLUMNS = (6, 7, 8)
SCORED_PATCHES = np.asarray([r * 15 + c for r in range(15) for c in TARGET_COLUMNS], dtype=np.int64)
COPY_SLOTS = tuple(SIMILAR_SLOTS)  # (8, 9, 10, 11, 12)
W1A_ZONE = (105, 135)


# =========================================================================== 1. cells
@dataclass(frozen=True)
class CellSpec:
    """One preprocessing cell: which variant's tokens, which transform.

    ``mode``: ``none`` (L2 normalisation only, which every cell performs inside the
    cosine), ``center`` (position-mean + global-mean removal), ``full`` (centering and
    the shrinkage-ZCA whitening of PCW).  ``mean_src`` / ``cov_src`` are ``own`` (the
    variant's own clean 22-window bank) or ``a`` (standard CLIP's); they are separate.
    ``contract`` marks the two E1 contracts (pipeline = own/own, attribution = a/a).
    """

    variant: str
    mode: str
    mean_src: str | None = None
    cov_src: str | None = None

    @property
    def name(self) -> str:
        if self.mode == "none":
            return f"{self.variant}|none"
        if self.mode == "center":
            return f"{self.variant}|center-mean:{self.mean_src}"
        return f"{self.variant}|full-mean:{self.mean_src}-cov:{self.cov_src}"

    @property
    def contract(self) -> str | None:
        if self.mode != "full":
            return None
        if self.mean_src == "own" and self.cov_src == "own":
            return "pipeline"
        if self.mean_src == "a" and self.cov_src == "a":
            return "attribution"
        return None


def build_cells(
    decomposition_variants: Sequence[str] = ("a", "b", "d"),
    contract_only_variants: Sequence[str] = ("c", "e", "f", "e_proj"),
) -> list[CellSpec]:
    """S6-A12 item 1 grid for a/b/d plus the two E1 contracts for the other variants.

    For variant ``a`` ``own`` and ``a`` coincide, so a has only none / center / full (the
    pipeline and attribution contracts are the same cell).  ``e_proj`` (640-d) cannot take
    standard-CLIP statistics, so it only has its pipeline cell."""
    cells: list[CellSpec] = []
    for v in decomposition_variants:
        cells.append(CellSpec(v, "none"))
        sources = ("a",) if v == "a" else ("own", "a")
        for m in sources:
            cells.append(CellSpec(v, "center", mean_src=m))
        for m in sources:
            for c in sources:
                cells.append(CellSpec(v, "full", mean_src=m, cov_src=c))
    for v in contract_only_variants:
        cells.append(CellSpec(v, "full", mean_src="own", cov_src="own"))
        if v != "e_proj":
            cells.append(CellSpec(v, "full", mean_src="a", cov_src="a"))
    return cells


def cell_for_contract(variant: str, contract: str) -> CellSpec:
    """The grid cell that reproduces an E1 (variant, contract) pair."""
    if variant == "a":
        return CellSpec("a", "full", mean_src="a", cov_src="a")
    if contract == "pipeline":
        return CellSpec(variant, "full", mean_src="own", cov_src="own")
    if contract == "attribution":
        return CellSpec(variant, "full", mean_src="a", cov_src="a")
    raise ValueError(contract)


def make_state(spec: CellSpec, fits: Mapping[str, tuple], dim: int):
    """``(position_mean, mean, whitening)`` for ``apply_pcw_state``.

    ``fits[variant]`` is ``fit_pcw_state`` of that variant's clean tokens.  Mean source and
    covariance source are crossed independently: the whitening is the matrix fitted on the
    covariance source's own centered data, applied to tokens centered with the mean source's
    statistics."""
    def source(name: str) -> tuple:
        return fits["a" if name == "a" else spec.variant]

    if spec.mode == "none":
        return (
            np.zeros((1, N_PATCH, dim)),
            np.zeros(dim),
            np.eye(dim),
        )
    position_mean, mean, _ = source(spec.mean_src)
    if spec.mode == "center":
        return position_mean, mean, np.eye(dim)
    if spec.mode == "full":
        return position_mean, mean, source(spec.cov_src)[2]
    raise ValueError(spec.mode)


def transform_map(token_map: Mapping[str, np.ndarray], state) -> dict[str, np.ndarray]:
    """Apply one state to every [225,D] array of a token map in one stacked pass."""
    keys = list(token_map)
    stacked = np.stack([np.asarray(token_map[k], dtype=np.float32) for k in keys])
    out = apply_pcw_state(stacked, state)
    return {k: out[i] for i, k in enumerate(keys)}


def _angles(vectors: np.ndarray, pairs: np.ndarray) -> tuple[float, float]:
    a, b = vectors[pairs[:, 0]], vectors[pairs[:, 1]]
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-30)
    cos = np.clip(cos, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)).mean()), float(cos.mean())


def _effective_ranks(normalized: np.ndarray) -> dict:
    """Effective rank (exp of the entropy of normalised eigenvalues) of the L2-normalised
    final vectors: uncentered second moment and centered covariance; plus the participation
    ratio of the centered spectrum."""
    n = len(normalized)
    out = {}
    for name, matrix in (
        ("uncentered", normalized),
        ("centered", normalized - normalized.mean(0, keepdims=True)),
    ):
        gram = matrix.T.astype(np.float64) @ matrix.astype(np.float64) / n
        eig = np.linalg.eigvalsh(gram)
        eig = np.clip(eig, 0.0, None)
        total = eig.sum()
        p = eig / total if total > 0 else eig
        p = p[p > 0]
        out[f"erank_{name}"] = float(np.exp(-(p * np.log(p)).sum())) if len(p) else 0.0
        out[f"participation_ratio_{name}"] = (
            float(total**2 / (eig**2).sum()) if total > 0 else 0.0
        )
    return out


def geometry_stats(raw_tokens: np.ndarray, state, *, seed: int = 20261211, n_pairs: int = 4000) -> dict:
    """Norm, pairwise angle and effective rank before centering, after centering and after
    whitening, on a group's clean 22-window token bank (4,950 vectors).

    Pairs are random patches of *different* windows (fixed seed, same pairs in every cell).
    The effective rank is of the L2-normalised final vectors (what the cosine sees)."""
    position_mean, mean, whitening = state
    values = np.asarray(raw_tokens, dtype=np.float64)
    windows, patches, dim = values.shape
    centered = (values - position_mean).reshape(-1, dim) - mean
    final = centered @ whitening
    raw = values.reshape(-1, dim)
    rng = np.random.default_rng(seed)
    first = rng.integers(0, len(raw), size=n_pairs)
    second = rng.integers(0, len(raw), size=n_pairs)
    keep = (first // patches) != (second // patches)
    pairs = np.stack([first[keep], second[keep]], axis=1)
    out = {}
    for name, vectors in (("raw", raw), ("centered", centered), ("final", final)):
        angle, cosine = _angles(vectors, pairs)
        out[name] = {
            "mean_norm": float(np.linalg.norm(vectors, axis=1).mean()),
            "median_norm": float(np.median(np.linalg.norm(vectors, axis=1))),
            "mean_pair_angle_deg": angle,
            "mean_pair_cosine": cosine,
        }
    normalized = final / np.maximum(np.linalg.norm(final, axis=1, keepdims=True), 1e-30)
    out["final"].update(_effective_ranks(normalized.astype(np.float32)))
    return out


# =========================================================================== 2. tracking
_READOUT_CACHE: dict = {}


def _readout_matrices():
    """Row and column interpolation matrices of the frozen P-only readout, obtained by
    pushing unit grids through the same ``i96_core`` operations (needs torch + lab path)."""
    if "m" not in _READOUT_CACHE:
        import i96_core as core
        import torch

        F = torch.nn.functional
        eye = torch.eye(15, dtype=torch.float64)
        rows = F.interpolate(
            eye.reshape(15, 15, 1).unsqueeze(1), size=(core.WIN, 1), mode="bilinear", align_corners=False
        ).squeeze(1)  # [15 one-hot rows, 240, 1]
        mr = rows[:, :, 0].T.contiguous()  # [240,15]
        cols = core.interp_cols(eye.reshape(15, 1, 15), core.coarse_centres(), np.arange(core.WIN))
        mc = cols[:, 0, :].T.contiguous()  # [240 pixels, 15 cols]
        _READOUT_CACHE["m"] = (mr, mc, core.TOPK_ROWS)
    return _READOUT_CACHE["m"]


def readout_weights(grid: np.ndarray, zone: tuple[int, int] = W1A_ZONE) -> np.ndarray:
    """d(zone score)/d(grid cell) of the P-only readout for one 225-cell distance grid.

    Score = mean over zone pixels p of the mean of the top-60 rows of
    ``full = Mr S Mc^T`` (S the 15x15 grid).  The top set is fixed by the actual grid, so the
    score is linear with these weights (tested against the real readout)."""
    import torch

    mr, mc, top = _readout_matrices()
    s = torch.as_tensor(np.asarray(grid, dtype=np.float64).reshape(15, 15))
    full = mr @ s @ mc.T  # [240 rows, 240 pixels]
    idx = torch.topk(full, top, dim=0).indices  # [top, 240]
    selector = torch.zeros_like(full)  # [rows, pixels]
    selector.scatter_(0, idx, 1.0)
    begin, end = zone
    a = selector[:, begin:end].T @ mr  # [pixels, 15 rows]
    weights = a.T @ mc[begin:end] / ((end - begin) * top)  # [15 rows, 15 cols]
    return weights.numpy()


def copy_shape_masks(named: Mapping, arm_keys: Mapping, target: str, arm: str) -> dict[int, np.ndarray]:
    """Per copy slot: bool [15,15] of patches containing any pixel that differs between the
    arm's reference image and the clean (A-arm) reference image of the same slot -- the
    exact footprint of the pasted event."""
    out = {}
    for slot in COPY_SLOTS:
        base = np.asarray(named[arm_keys[target]["A"]["references"][slot]])
        copy = np.asarray(named[arm_keys[target][arm]["references"][slot]])
        changed = (base != copy).reshape(15, 16, 15, 16).any(axis=(1, 3))
        out[slot] = changed
    return out


def track_arm(
    q_pcw: np.ndarray,
    refs_pcw: np.ndarray,
    grid: np.ndarray,
    shape_masks: Mapping[int, np.ndarray],
    *,
    device: str,
) -> dict:
    """Per scored query patch (rows x columns 6-8 = 45): nearest and 3rd-nearest reference
    window, the argmax reference patch inside it, whether that patch lies inside the pasted
    event's footprint, the distances, the P-only readout weight of the query patch, and the
    copy-vs-clean nearest-distance margin."""
    q = np.asarray(q_pcw, dtype=np.float32)[SCORED_PATCHES]
    r = np.asarray(refs_pcw, dtype=np.float32)
    n_ref, n_patch, dim = r.shape
    if device == "cpu":
        qn = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
        rn = r / np.maximum(np.linalg.norm(r, axis=-1, keepdims=True), 1e-12)
        sim = np.einsum("pd,rjd->prj", qn, rn)
        best, arg = sim.max(-1), sim.argmax(-1)
    else:
        import torch
        import torch.nn.functional as F

        target = torch.device(device)
        qt = F.normalize(torch.from_numpy(np.ascontiguousarray(q)).to(target), dim=-1)
        rt = F.normalize(torch.from_numpy(np.ascontiguousarray(r)).to(target), dim=-1)
        sim = (qt @ rt.reshape(-1, dim).T).reshape(len(q), n_ref, n_patch)
        values, arg_t = sim.max(dim=-1)
        best, arg = values.cpu().numpy(), arg_t.cpu().numpy()
    dist = 0.5 * (1.0 - best)  # [45, R]
    order = np.argsort(dist, axis=1, kind="stable")
    rows = np.arange(len(q))
    k1, k3 = order[:, 0], order[:, 2]
    copy_mask = np.zeros(n_ref, dtype=bool)
    copy_mask[list(COPY_SLOTS)] = True

    def in_shape(windows, patches):
        out = np.zeros(len(windows), dtype=bool)
        for i, (w, p) in enumerate(zip(windows, patches)):
            if w in shape_masks:
                out[i] = bool(shape_masks[w].reshape(-1)[p])
        return out

    p1, p3 = arg[rows, k1], arg[rows, k3]
    weights = readout_weights(grid)[:, list(TARGET_COLUMNS)].reshape(-1)  # row-major (row, col)
    d_copy = dist[:, copy_mask].min(axis=1)
    d_clean = dist[:, ~copy_mask].min(axis=1)
    return {
        "k1_window": k1.astype(np.int16),
        "k3_window": k3.astype(np.int16),
        "k1_patch": p1.astype(np.int16),
        "k3_patch": p3.astype(np.int16),
        "k1_in_copy_window": copy_mask[k1],
        "k3_in_copy_window": copy_mask[k3],
        "k1_in_copy_shape": in_shape(k1, p1),
        "k3_in_copy_shape": in_shape(k3, p3),
        "d1": dist[rows, k1],
        "d3": dist[rows, k3],
        "readout_weight": weights,
        "d_nearest_copy": d_copy,
        "d_nearest_clean": d_clean,
        "margin": d_clean - d_copy,
    }


def attraction_rates(t: Mapping) -> dict:
    """Equal-weight and readout-weight-weighted attraction rates of one tracked arm."""
    w = np.asarray(t["readout_weight"], dtype=np.float64)
    total = w.sum()
    out = {"weight_mass": float(total), "n_patches": int(len(w))}
    for key in ("k1_in_copy_window", "k3_in_copy_window", "k1_in_copy_shape", "k3_in_copy_shape"):
        flag = np.asarray(t[key], dtype=np.float64)
        out[f"{key}_eq"] = float(flag.mean())
        out[f"{key}_weighted"] = float((w * flag).sum() / total) if total > 0 else None
    margin = np.asarray(t["margin"], dtype=np.float64)
    out["margin_mean_eq"] = float(margin.mean())
    out["margin_mean_weighted"] = float((w * margin).sum() / total) if total > 0 else None
    out["margin_positive_eq"] = float((margin > 0).mean())
    out["margin_positive_weighted"] = (
        float((w * (margin > 0)).sum() / total) if total > 0 else None
    )
    return out


# =========================================================================== 3. seam x remote
SEAMX_CROSSFADE = 4
REMOTE_LEFT = (0, 60)
REMOTE_RIGHT = (180, 240)


def _contexts(material, clean: np.ndarray) -> list[np.ndarray]:
    return [clean[s : s + 240].copy() for s in material.context_starts]


def build_seamx_windows(material, clean: np.ndarray) -> dict[str, np.ndarray]:
    """Cross-control windows.  For donor ``u`` (phase of context ``c_u``), near/seam context
    ``n`` (which context supplies [60,84) and [156,180) and hence the seam) and remote ``r``
    (which context supplies [0,60) and [180,240)):

    ``wave_u{u}_n{n}_r{r}``  remote waveform of context ``r`` (r == n reproduces W1b' cell
                             u{u}_c{n}); 4-point linear crossfade [56,60) and [180,184) from the
                             remote to the core context.
    ``fill_u{u}_n{n}_r{r}``  remote replaced by the constant mean of context ``r``'s remote
                             segments, with the same crossfade (matched boundary and fill value).
    [60,180) is a literal copy of W1b' cell ``u{u}_c{n}`` in every window."""
    contexts = _contexts(material, clean)
    windows: dict[str, np.ndarray] = {}
    for u in (0, 1):
        for n in (0, 1):
            core = np.asarray(material.windows[f"u{u}_c{n}"], dtype=np.float64)
            for r in (0, 1):
                for kind in ("wave", "fill"):
                    if kind == "wave" and r == n:
                        continue  # the original W1b' cell
                    w = core.copy()
                    remote = contexts[r]
                    if kind == "wave":
                        left, right = remote[REMOTE_LEFT[0] : REMOTE_LEFT[1]], remote[REMOTE_RIGHT[0] : REMOTE_RIGHT[1]]
                        w[0:60], w[180:240] = left, right
                    else:
                        fill = float(np.concatenate([remote[0:60], remote[180:240]]).mean())
                        w[0:60] = fill
                        w[180:240] = fill
                        left = np.full(60, fill)
                        right = np.full(60, fill)
                    for i in range(SEAMX_CROSSFADE):
                        alpha = (i + 1) / (SEAMX_CROSSFADE + 1)
                        # left: remote -> core over [56,60); right: core -> remote over [180,184)
                        w[56 + i] = (1.0 - alpha) * left[56 + i] + alpha * core[56 + i]
                        w[180 + i] = (1.0 - alpha) * core[180 + i] + alpha * right[i]
                    if not np.array_equal(w[60:180], core[60:180]):
                        raise AssertionError("seam x remote window changed the fixed core [60,180)")
                    windows[f"{kind}_u{u}_n{n}_r{r}"] = w
    return windows


def seamx_audit(
    material, clean: np.ndarray, windows: Mapping[str, np.ndarray], original_images: Mapping[str, np.ndarray], draw
) -> dict:
    """Constructibility of a group's cross cells (pixel check across r with the seam/near
    signal fixed, render clipping) plus boundary-jump covariates; renders the new windows."""
    fit = fit_fixed_renderer(clean)
    images: dict[str, np.ndarray] = {}
    clip = {}
    for name, w in windows.items():
        scaled = apply_fixed_renderer_fit(w, absolute_start=QUERY_START, fit=fit)
        clip[name] = float(np.mean((scaled < 0.0) | (scaled > 1.0)))
        image = np.asarray(draw(scaled))
        if image.shape != (240, 240) or image.dtype != np.uint8:
            raise ValueError("renderer must return 240x240 uint8")
        images[name] = image
    reasons = []
    pixel = {}
    for u in (0, 1):
        for n in (0, 1):
            pairs = {
                f"wave_u{u}_n{n}": (original_images[f"u{u}_c{n}"], images[f"wave_u{u}_n{n}_r{1 - n}"]),
                f"fill_u{u}_n{n}": (images[f"fill_u{u}_n{n}_r0"], images[f"fill_u{u}_n{n}_r1"]),
            }
            for label, (left, right) in pairs.items():
                same = bool(np.array_equal(left[:, 96:144], right[:, 96:144]))
                pixel[label] = same
                if not same:
                    reasons.append(f"pixel_check_failed:{label}")
    if any(v > RENDER_CLIP_MAX for v in clip.values()):
        reasons.append("render_clipping_over_50pct")
    threshold = SEAM_MULTIPLIER * float(np.quantile(np.abs(np.diff(clean)), 0.95))
    jumps = {}
    for name, w in windows.items():
        jumps[name] = {
            "left_jump": float(abs(w[60] - w[59])),
            "right_jump": float(abs(w[180] - w[179])),
            "max_step_in_crossfades": float(
                max(np.abs(np.diff(w[55:61])).max(), np.abs(np.diff(w[179:185])).max())
            ),
        }
    jump_ok = all(
        max(j["left_jump"], j["right_jump"]) <= threshold for j in jumps.values()
    )
    return {
        "constructible": not reasons,
        "reasons": reasons,
        "pixel_check_columns_6_8": pixel,
        "render_clipping_fractions": clip,
        "boundary_jumps": jumps,
        "boundary_jump_threshold": threshold,
        "boundary_jump_ok": bool(jump_ok),
        "images": images,
    }


def _avg_u(fn, u_values=(0, 1)) -> float:
    return float(np.mean([fn(u) for u in u_values]))


def seamx_contrasts(S: Mapping[tuple[int, int, int], float]) -> dict:
    """Contrasts of a 2x2x2 table ``S[(u, n, r)]`` (donor, near/seam context, remote context;
    the donor's own phase is context ``u``, so ``n == u`` / ``r == u`` mean "matches").

    Orientation = W1b': positive means the mismatching cell scores higher.  Cells per donor:
    M=(u,u) matching both, A=(n match, r mismatch), B=(n mismatch, r match), X=(mismatch both)."""
    def cell(u, n_match: bool, r_match: bool):
        return S[(u, u if n_match else 1 - u, u if r_match else 1 - u)]

    m = lambda u: cell(u, True, True)  # noqa: E731
    a = lambda u: cell(u, True, False)  # noqa: E731
    b = lambda u: cell(u, False, True)  # noqa: E731
    x = lambda u: cell(u, False, False)  # noqa: E731
    out = {
        "c_ctx_original": _avg_u(lambda u: x(u) - m(u)),
        "remote_effect_seam_matching": _avg_u(lambda u: a(u) - m(u)),
        "remote_effect_seam_mismatching": _avg_u(lambda u: x(u) - b(u)),
        "near_effect_remote_matching": _avg_u(lambda u: b(u) - m(u)),
        "near_effect_remote_mismatching": _avg_u(lambda u: x(u) - a(u)),
    }
    out["remote_main"] = 0.5 * (out["remote_effect_seam_matching"] + out["remote_effect_seam_mismatching"])
    out["near_main"] = 0.5 * (out["near_effect_remote_matching"] + out["near_effect_remote_mismatching"])
    out["interaction"] = out["remote_effect_seam_mismatching"] - out["remote_effect_seam_matching"]
    return out


# =========================================================================== 4. control strata
def control_set_features(columns: Sequence[int]) -> dict:
    """Distance to the scored columns (6-8) and left/right placement of one control set."""
    cols = sorted(int(c) for c in columns)
    distance = [6 - c if c < 6 else c - 8 for c in cols]
    left = [c for c in cols if c < 6]
    right = [c for c in cols if c > 8]
    side = "left" if not right else ("right" if not left else "mixed")
    d_min = int(min(distance))
    return {
        "columns": cols,
        "side": side,
        "min_distance": d_min,
        "mean_distance": float(np.mean(distance)),
        "distance_bin": "near(1-2)" if d_min <= 2 else ("mid(3-4)" if d_min <= 4 else "far(5-6)"),
    }


__all__ = [
    "CellSpec",
    "COPY_SLOTS",
    "SCORED_PATCHES",
    "attraction_rates",
    "build_cells",
    "build_seamx_windows",
    "cell_for_contract",
    "control_set_features",
    "copy_shape_masks",
    "geometry_stats",
    "make_state",
    "readout_weights",
    "seamx_audit",
    "seamx_contrasts",
    "track_arm",
    "transform_map",
]
