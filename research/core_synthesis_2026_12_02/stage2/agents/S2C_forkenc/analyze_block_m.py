#!/usr/bin/env python3
"""CPU token-cache analysis for preregistered Block M.

Token packs are NPZ files containing layer-12 patch-token arrays:
  final pack: ``<base>|<condition>|c`` and ``...|ctilde`` -> [21,225,D]
  arm pack:   ``<base>|<condition>|<view>|c`` and ``...|ctilde`` -> [225,D]
The scoring backend is CPU-only and imports no encoder/model weights.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np


SEED = 20261204
BOOTSTRAPS = 10_000
T = 1440
MIN_EVALUABLE_BASES = 5
TOKEN_DENOMINATOR_EPS = 1e-12


class AnalysisError(RuntimeError):
    """Invalid token cache or analysis contract."""


def require(condition: object, message: str) -> None:
    if not condition:
        raise AnalysisError(message)


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cosine_distance(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.shape != b.shape:
        raise AnalysisError(f"token pair shape mismatch: {a.shape} != {b.shape}")
    an = np.linalg.norm(a, axis=-1)
    bn = np.linalg.norm(b, axis=-1)
    denom = np.maximum(an * bn, 1e-12)
    cosine = np.sum(a * b, axis=-1) / denom
    return 1.0 - np.clip(cosine, -1.0, 1.0)


def token_delta(
    left: np.ndarray,
    right: np.ndarray,
    patch_ids_by_view: dict[int, list[int]],
) -> tuple[float, int]:
    values = []
    for view, patch_ids in patch_ids_by_view.items():
        ids = np.asarray(sorted(set(map(int, patch_ids))), dtype=int)
        if ids.size:
            values.append(cosine_distance(left[int(view), ids], right[int(view), ids]))
    if not values:
        return math.nan, 0
    merged = np.concatenate(values)
    return float(merged.mean()), int(merged.size)


def rho_from_deltas(delta_arm: float, delta_final: float) -> float:
    if (
        not np.isfinite(delta_arm)
        or not np.isfinite(delta_final)
        or delta_final <= TOKEN_DENOMINATOR_EPS
    ):
        return math.nan
    return float(1.0 - delta_arm / delta_final)


def r_from_q(q_arm: float, q_final: float, n0_iqr: float) -> float:
    if not all(np.isfinite(x) for x in (q_arm, q_final, n0_iqr)):
        return math.nan
    if n0_iqr <= 0 or q_final <= 0.05 * n0_iqr:
        return math.nan
    return float(1.0 - q_arm / q_final)


def paired_q(score_fn, c_arm: np.ndarray, ct_arm: np.ndarray, reference: np.ndarray,
             h1: np.ndarray, stitch_fn) -> float:
    """Mean paired score difference on H1, with the preregistered fixed reference."""
    c_score = stitch_fn(score_fn(c_arm, reference))
    ct_score = stitch_fn(score_fn(ct_arm, reference))
    mask = np.asarray(h1, dtype=bool)
    if c_score.shape != ct_score.shape or c_score.shape != mask.shape:
        raise AnalysisError("paired score/H1 shape mismatch")
    if not np.isfinite(c_score).all() or not np.isfinite(ct_score).all():
        raise AnalysisError("paired scorer emitted non-finite values")
    return float((c_score[mask] - ct_score[mask]).mean())


def h1_mask(start: int, end: int, n: int = T) -> np.ndarray:
    if not (0 <= start < end <= n):
        raise AnalysisError(f"invalid strong span [{start},{end})")
    points = np.arange(n)
    distance = np.maximum(np.maximum(start - points, points - (end - 1)), 0)
    return (distance >= 8) & (distance <= 60)


def column_distance_stratum(distance: int) -> str:
    if distance == 0:
        return "0"
    if distance == 1:
        return "1"
    if distance <= 4:
        return "2-4"
    return ">=5"


def base_bootstrap(values: list[float] | np.ndarray) -> dict:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n_base = int(len(x))
    if n_base < MIN_EVALUABLE_BASES:
        return {
            "mean": float(x.mean()) if n_base else None,
            "ci95_low": None,
            "ci95_high": None,
            "n_base": n_base,
            "n_positive": int((x > 0).sum()),
            "n_negative": int((x < 0).sum()),
            "status": "not_evaluable_fewer_than_5_bases",
        }
    rng = np.random.default_rng(SEED)
    draws = x[rng.integers(0, len(x), size=(BOOTSTRAPS, len(x)))].mean(axis=1)
    return {
        "mean": float(x.mean()),
        "ci95_low": float(np.quantile(draws, 0.025)),
        "ci95_high": float(np.quantile(draws, 0.975)),
        "n_base": int(len(x)),
        "n_positive": int((x > 0).sum()),
        "n_negative": int((x < 0).sum()),
        "status": "evaluable",
    }


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AnalysisError(f"invalid JSON at {path}:{line_no}") from exc
        if not isinstance(row, dict):
            raise AnalysisError(f"non-object row at {path}:{line_no}")
        rows.append(row)
    return rows


def _pack_array(archive, key: str, expected_shape: tuple | None = None) -> np.ndarray:
    if key not in archive:
        raise AnalysisError(f"token pack missing key {key!r}")
    value = np.asarray(archive[key], dtype=np.float32)
    if not np.isfinite(value).all():
        raise AnalysisError(f"non-finite tokens in key {key!r}")
    if expected_shape is not None and value.shape != expected_shape:
        raise AnalysisError(
            f"token shape for {key!r} is {value.shape}, expected {expected_shape}"
        )
    return value


def load_final_pack(path: Path) -> dict[tuple[str, str, str], np.ndarray]:
    result = {}
    with np.load(path, allow_pickle=False) as archive:
        for key in archive.files:
            prefix, separator, side = key.rpartition("|")
            case_parts = prefix.split("|", 1)
            if (
                not separator
                or len(case_parts) != 2
                or not all(case_parts)
                or side not in {"c", "ctilde"}
            ):
                raise AnalysisError(f"bad final-token key {key!r}")
            arr = _pack_array(archive, key)
            if arr.ndim == 4 and arr.shape[:3] == (21, 15, 15):
                arr = arr.reshape(21, 225, arr.shape[-1])
            if arr.ndim != 3 or arr.shape[:2] != (21, 225):
                raise AnalysisError(f"final token array must be [21,225,D] or [21,15,15,D]: {key}")
            result[(case_parts[0], case_parts[1], side)] = arr
    return result


def load_arm_pack(path: Path) -> dict[tuple[str, str, int, str], np.ndarray]:
    result = {}
    with np.load(path, allow_pickle=False) as archive:
        for key in archive.files:
            prefix, separator, side = key.rpartition("|")
            case_prefix, view_sep, view_text = prefix.rpartition("|")
            case_parts = case_prefix.split("|", 1)
            if (
                not separator
                or not view_sep
                or len(case_parts) != 2
                or not all(case_parts)
                or side not in {"c", "ctilde", "c_interp", "ctilde_interp"}
            ):
                raise AnalysisError(f"bad arm-token key {key!r}")
            try:
                view = int(view_text)
            except ValueError as exc:
                raise AnalysisError(f"bad token view in {key!r}") from exc
            arr = _pack_array(archive, key)
            if arr.ndim == 3 and arr.shape[:2] == (15, 15):
                arr = arr.reshape(225, arr.shape[-1])
            if arr.ndim != 2 or arr.shape[0] != 225:
                raise AnalysisError(f"arm token array must be [225,D] or [15,15,D]: {key}")
            result[(case_parts[0], case_parts[1], view, side)] = arr
    return result


def expected_arm_keys(
    rows: list[dict], arm: str
) -> set[tuple[str, str, int, str]]:
    expected: set[tuple[str, str, int, str]] = set()
    for row in rows:
        base, cond, view = row["base"], row["condition"], int(row["view"])
        if arm == "DISP":
            selected = row.get("DISP_status") == "placed"
        elif arm == "ID3":
            selected = (
                cond.startswith("S|SHIFT128_a3|")
                and bool(row.get("K_patch_columns"))
            )
        else:
            selected = bool(row.get("K_patch_columns"))
        if selected:
            expected.add((base, cond, view, "c"))
            expected.add((base, cond, view, "ctilde"))
    return expected


def validate_arm_pack_keys(
    arm: str,
    pack: dict[tuple[str, str, int, str], np.ndarray],
    rows: list[dict],
) -> None:
    expected = expected_arm_keys(rows, arm)
    actual = set(pack)
    missing, extra = expected - actual, actual - expected
    require(
        not missing and not extra,
        f"{arm} token keys differ from dispatched manifest "
        f"(missing={len(missing)}, extra={len(extra)})",
    )


def validate_interp_pack_keys(
    pack: dict[tuple[str, str, int, str], np.ndarray],
    rows: list[dict],
) -> None:
    expected = {
        (row["base"], row["condition"], int(row["view"]), side)
        for row in rows if row.get("raster_nonempty")
        for side in ("c_interp", "ctilde_interp")
    }
    actual = set(pack)
    require(
        actual == expected,
        "INTERP token keys differ from dispatched manifest "
        f"(missing={len(expected - actual)}, extra={len(actual - expected)})",
    )


def _ids_by_view(rows: list[dict], arm: str) -> dict[tuple[str, str], dict[int, list[int]]]:
    result: dict[tuple[str, str], dict[int, list[int]]] = {}
    for row in rows:
        key = (row["base"], row["condition"])
        if arm == "INTERP":
            ids = row.get("INTERP_O_equal_patch_ids", [])
        else:
            ids = row.get("O_patch_ids_bitwise_equal", [])
        result.setdefault(key, {})[int(row["view"])] = list(map(int, ids))
    return result


def _distance_bins_for_view(row: dict, arm: str) -> dict[str, list[int]]:
    if arm == "INTERP":
        key_columns = row.get("INTERP_raster_patch_columns", [])
    else:
        key_columns = row.get("K_patch_columns", [])
    if not key_columns:
        return {}
    key_columns = np.asarray(key_columns, dtype=int)
    patch_ids = (
        row.get("INTERP_O_equal_patch_ids", [])
        if arm == "INTERP"
        else row.get("O_patch_ids_bitwise_equal", [])
    )
    bins: dict[str, list[int]] = {}
    for patch_id in patch_ids:
        col = int(patch_id) % 15
        distance = int(np.min(np.abs(key_columns - col)))
        bins.setdefault(column_distance_stratum(distance), []).append(int(patch_id))
    return bins


def _arm_tokens(
    final: dict[tuple[str, str, str], np.ndarray],
    arm: dict[tuple[str, str, int, str], np.ndarray],
    base: str,
    cond: str,
    side: str,
    arm_name: str,
) -> np.ndarray:
    base_side = "c" if side in {"c", "c_interp"} else "ctilde"
    key = (base, cond, base_side)
    if key not in final:
        raise AnalysisError(f"final cache missing {key}")
    values = final[key].copy()
    token_side = (
        "c_interp" if arm_name == "INTERP" and base_side == "c"
        else "ctilde_interp" if arm_name == "INTERP"
        else base_side
    )
    selected = [
        (view, token)
        for (b, c, view, token_side_key), token in arm.items()
        if b == base and c == cond and token_side_key == token_side
    ]
    for view, token in selected:
        if token.shape != values[view].shape:
            raise AnalysisError(f"arm/final token shape mismatch {base}|{cond}|{view}")
        values[view] = token
    return values


def _condition_distance(
    final_c: np.ndarray,
    final_ct: np.ndarray,
    arm_c: np.ndarray,
    arm_ct: np.ndarray,
    o_by_view: dict[int, list[int]],
) -> tuple[float, float, int]:
    delta_final, n_tokens = token_delta(final_c, final_ct, o_by_view)
    delta_arm, n_arm = token_delta(arm_c, arm_ct, o_by_view)
    if n_tokens != n_arm:
        raise AnalysisError("paired token counts differ between FINAL and arm")
    return delta_arm, delta_final, n_tokens


def validate_noop_and_injected_direction() -> dict:
    """Synthetic CPU contract check for no-op and difference-collapse direction."""
    c = np.zeros((21, 225, 2), dtype=np.float32)
    ct = np.zeros_like(c)
    c[..., 0] = 1.0
    ct[..., 1] = 1.0
    ids = {view: [0, 1, 2] for view in range(21)}
    delta_final, _ = token_delta(c, ct, ids)
    delta_noop, _ = token_delta(c, ct, ids)
    rho_noop = rho_from_deltas(delta_noop, delta_final)
    collapsed = np.full_like(c, 0.5)
    delta_injected, _ = token_delta(collapsed, collapsed, ids)
    rho_injected = rho_from_deltas(delta_injected, delta_final)

    def synthetic_score(query: np.ndarray, _reference: np.ndarray) -> np.ndarray:
        value = np.asarray(query)[..., 0].mean(axis=1)
        return np.repeat(value[:, None], 240, axis=1)

    h1 = np.zeros(T, dtype=bool)
    h1[8:100] = True
    q_final = paired_q(synthetic_score, c, ct, c, h1, TokenScorer.stitch_windows)
    q_noop = paired_q(synthetic_score, c, ct, c, h1, TokenScorer.stitch_windows)
    q_injected = paired_q(
        synthetic_score, collapsed, collapsed, c, h1, TokenScorer.stitch_windows
    )
    r_noop = r_from_q(q_noop, q_final, 1.0)
    r_injected = r_from_q(q_injected, q_final, 1.0)
    require(abs(rho_noop) <= 1e-12 and abs(r_noop) <= 1e-12, "no-op contract is not zero")
    require(
        rho_injected > rho_noop and r_injected > r_noop,
        "injected difference-collapse did not increase rho and R",
    )
    return {
        "rho_noop": rho_noop,
        "R_noop": r_noop,
        "rho_injected": rho_injected,
        "R_injected": r_injected,
        "passed": True,
    }


def _cross_oewk(query, reference, allowed, torch):
    """Exact k=3 OEWK patch scores against a fixed set of reference views."""
    import torch.nn.functional as F

    q = F.normalize(query.float(), dim=-1)
    r = F.normalize(reference.float(), dim=-1)
    if q.ndim != 3 or r.ndim != 3 or q.shape[1:] != r.shape[1:]:
        raise AnalysisError(f"OEWK expects matching [views,tokens,dim] arrays: {q.shape}, {r.shape}")
    out = []
    for view, refs in enumerate(allowed):
        if len(refs) < 1:
            raise AnalysisError(f"OEWK view {view} has no disjoint reference")
        ref_ids = torch.as_tensor(refs, dtype=torch.long)
        bank = r.index_select(0, ref_ids).reshape(-1, r.shape[-1])
        sim = q[view] @ bank.T
        best = sim.reshape(q.shape[1], len(refs), q.shape[1]).amax(dim=2)
        distance = 0.5 * (1.0 - best)
        k = min(3, distance.shape[1])
        out.append(torch.kthvalue(distance, k, dim=1).values)
    return torch.stack(out)


class TokenScorer:
    """CPU-only adapter to the existing i94/i96 score primitives; no model load."""

    def __init__(self, i96_code: Path, vlm_src: Path):
        sys.path[:0] = [
            str(i96_code),
            str(i96_code / "vendor_i94"),
            str(vlm_src),
        ]
        try:
            import torch
            import i96_core as core
            import i94_pipeline as i94
            import models.model_utils as mu
            from models.clip_vision import multi_scale_aggregation
        except Exception as exc:
            raise AnalysisError(f"CPU score dependencies unavailable: {exc}") from exc
        torch.set_num_threads(min(6, torch.get_num_threads()))
        self.torch = torch
        self.core = core
        self.i94 = i94
        self.mu = mu
        self.msa = multi_scale_aggregation
        self.MASK = mu.patch_scale(image_size=(240, 240))
        self.allowed = core.disjoint_sets(core.STARTS60)

    def _scales(self, tokens: np.ndarray):
        torch = self.torch
        value = torch.as_tensor(tokens, dtype=torch.float32)
        if value.ndim == 4 and value.shape[:3] == (21, 15, 15):
            value = value.reshape(21, 225, value.shape[-1])
        if value.ndim != 3 or value.shape[:2] != (21, 225):
            raise AnalysisError(f"tokens must be [21,225,D], got {tuple(value.shape)}")
        return value

    def score_lmp_windows(self, query: np.ndarray, reference: np.ndarray) -> np.ndarray:
        torch = self.torch
        import torch.nn.functional as F

        q, r = self._scales(query), self._scales(reference)
        lmp = self.i94.ViT4TSScorer._prims
        # Build the same scoring primitives as i94_pipeline without constructing
        # ViT4TSScorer (whose initializer loads model weights).
        class _PrimsOnly:
            pass
        prims_obj = _PrimsOnly()
        prims_obj.torch = torch
        prims_obj.mu = self.mu
        prims_obj.msa = self.msa
        prims_obj.MASK = self.MASK
        prims = lmp(prims_obj)
        q_scales, membership, _ = prims["scales"](q)
        r_scales, _, _ = prims["scales"](r)
        score_scales = {
            name: _cross_oewk(q_scales[name], r_scales[name], self.allowed, torch)
            for name in ("L", "M", "P")
        }
        windows = []
        for start in range(0, 21, 25):
            l2 = prims["harmonic_fast"](
                score_scales["L"][start:start + 25], membership["L"]
            )
            m2 = prims["harmonic_fast"](
                score_scales["M"][start:start + 25], membership["M"]
            )
            p2 = score_scales["P"][start:start + 25].reshape(-1, 15, 15)
            maps = prims["fuse_maps"](l2, m2, p2)
            map_tensor = torch.as_tensor(maps, dtype=torch.float64)
            windows.append(
                torch.topk(map_tensor, self.core.TOPK_ROWS, dim=1)
                .values.mean(1).numpy()
            )
        result = np.concatenate(windows, axis=0)
        if result.shape != (21, 240) or not np.isfinite(result).all():
            raise AnalysisError(f"invalid LMP window scores {result.shape}")
        return result

    def score_p_windows(self, query: np.ndarray, reference: np.ndarray) -> np.ndarray:
        q = self._scales(query)
        r = self._scales(reference)
        patch = _cross_oewk(q, r, self.allowed, self.torch).reshape(21, 15, 15)
        vectors = self.core.grid_to_window_vectors(
            patch, self.core.coarse_centres()
        ).cpu().numpy()
        if vectors.shape != (21, 240) or not np.isfinite(vectors).all():
            raise AnalysisError(f"invalid BASE_P window scores {vectors.shape}")
        return vectors

    @staticmethod
    def stitch_windows(windows: np.ndarray) -> np.ndarray:
        x = np.asarray(windows, dtype=np.float64)
        if x.shape != (21, 240):
            raise AnalysisError(f"expected [21,240] score windows, got {x.shape}")
        out = np.zeros(T, dtype=np.float64)
        count = np.zeros(T, dtype=np.float64)
        for i, start in enumerate(range(0, 1201, 60)):
            out[start:start + 240] += x[i]
            count[start:start + 240] += 1
        if np.any(count == 0):
            raise AnalysisError("score windows do not cover the full series")
        return out / count


def parity_cached_final(
    scorer: TokenScorer,
    *,
    p1_run: Path,
    i1_dir: Path,
    p1_factorial_dir: Path,
    i1_factorial_dir: Path,
    p1_manifest: Path,
    i1_ledger: Path,
) -> dict:
    p1 = json.loads(p1_manifest.read_text())
    p1_entries = {(row["base"], row["cond"]): row for row in p1["entries"]}
    i1_rows = [
        json.loads(line)
        for line in i1_ledger.read_text().splitlines()
        if line.strip()
    ]
    i1_entries = {row["key"]: row for row in i1_rows if row.get("key") != "smoke"}
    comparisons = []
    verified_token_caches: dict[str, str] = {}
    source_archives: dict[str, str] = {}
    noop_checks = []
    for base in sorted({key[0] for key in p1_entries}):
        p1_archive_path = p1_factorial_dir / f"{base}.npz"
        i1_archive_path = i1_factorial_dir / f"{base}.npz"
        if not p1_archive_path.is_file() or not i1_archive_path.is_file():
            raise AnalysisError(
                f"cached score parity archives missing for {base}: "
                f"{p1_archive_path}, {i1_archive_path}"
            )
        source_archives[str(p1_archive_path)] = file_sha(p1_archive_path)
        source_archives[str(i1_archive_path)] = file_sha(i1_archive_path)
        with np.load(p1_archive_path, allow_pickle=False) as p1_factorial, \
                np.load(i1_archive_path, allow_pickle=False) as i1_factorial:
            for b, cond in sorted(p1_entries):
                if b != base or not cond.startswith("S|"):
                    continue
                ctilde_entry = i1_entries.get(f"{base}|{cond}")
                if ctilde_entry is None:
                    raise AnalysisError(f"I1 ledger missing {base}|{cond}")
                c_path = p1_run / p1_entries[(base, cond)]["cache_path"]
                ct_path = i1_dir / "tokens" / f"{base}__{cond.replace('|', '~')}.npz"
                if file_sha(c_path) != p1_entries[(base, cond)]["cache_sha256"]:
                    raise AnalysisError(f"P1 token cache SHA mismatch: {c_path}")
                if file_sha(ct_path) != ctilde_entry["file_sha256"]:
                    raise AnalysisError(f"I1 token cache SHA mismatch: {ct_path}")
                verified_token_caches[str(c_path)] = file_sha(c_path)
                verified_token_caches[str(ct_path)] = file_sha(ct_path)
                with np.load(c_path, allow_pickle=False) as z:
                    c = _pack_array(z, "global").reshape(21, 225, -1)
                with np.load(ct_path, allow_pickle=False) as z:
                    ct = _pack_array(z, "global_").reshape(21, 225, -1)
                for readout, scorer_fn, cache_key in (
                    ("LMP", scorer.score_lmp_windows, "LMP_OEWK"),
                    ("P", scorer.score_p_windows, "BASE_P"),
                ):
                    actual_by_case = {}
                    cases = [
                        ("c_ref_c", c, c, p1_factorial,
                         f"self|OEWK|{cache_key}|{cond}"),
                        ("c_ref_ctilde", c, ct, i1_factorial,
                         f"i1xq|{cache_key}|{cond}"),
                        ("ctilde_ref_c", ct, c, i1_factorial,
                         f"i1xr|{cache_key}|{cond}"),
                        ("ctilde_ref_ctilde", ct, ct, i1_factorial,
                         f"i1self|{cache_key}|{cond}"),
                    ]
                    for name, query, ref, cache, expected_key in cases:
                        if expected_key not in cache.files:
                            raise AnalysisError(
                                f"H1 cached scorer output missing {expected_key!r}"
                            )
                        actual = scorer_fn(query, ref)
                        actual_by_case[name] = actual
                        expected = np.asarray(cache[expected_key], dtype=float)
                        if actual.shape != expected.shape:
                            raise AnalysisError(
                                f"parity shape mismatch {expected_key}: "
                                f"{actual.shape} != {expected.shape}"
                            )
                        max_abs = float(np.max(np.abs(actual - expected)))
                        comparisons.append(
                            {
                                "base": base,
                                "condition": cond,
                                "readout": readout,
                                "case": name,
                                "max_abs": max_abs,
                                "n": int(actual.size),
                            }
                        )
                    delta, _ = token_delta(
                        c, ct, {view: list(range(225)) for view in range(21)}
                    )
                    rho_noop = rho_from_deltas(delta, delta)
                    q_final = float(np.mean(
                        scorer.stitch_windows(actual_by_case["c_ref_c"])
                        - scorer.stitch_windows(actual_by_case["ctilde_ref_c"])
                    ))
                    q_noop = q_final
                    r_noop = (
                        r_from_q(q_noop, q_final, abs(q_final) / 10.0)
                        if q_final > 0 else None
                    )
                    require(
                        abs(rho_noop) <= 1e-12,
                        f"cached no-op rho is non-zero for {base}|{cond}/{readout}",
                    )
                    if r_noop is not None and np.isfinite(r_noop):
                        require(
                            abs(r_noop) <= 1e-12,
                            f"cached no-op R is non-zero for {base}|{cond}/{readout}",
                        )
                    noop_checks.append(
                        {
                            "base": base,
                            "condition": cond,
                            "readout": readout,
                            "rho": rho_noop,
                            "R": r_noop,
                            "Q_FINAL": q_final,
                        }
                    )
    require(comparisons, "no cached FINAL score parity comparisons were made")
    max_abs = max(row["max_abs"] for row in comparisons)
    worst = max(comparisons, key=lambda row: row["max_abs"])
    require(
        max_abs <= 1e-5,
        f"FINAL-token H1/I1 score parity failed: {max_abs}; worst={worst}",
    )
    return {
        "n_comparisons": len(comparisons),
        "max_abs": max_abs,
        "tolerance": 1e-5,
        "passed": True,
        "cache_sources": {
            "p1_cache_manifest_sha256": file_sha(p1_manifest),
            "i1_ledger_sha256": file_sha(i1_ledger),
            "p1_and_i1_factorial_archive_sha256": source_archives,
            "verified_p1_and_i1_token_cache_sha256": verified_token_caches,
        },
        "no_op_checks": {
            "n_condition_readout_pairs": len(noop_checks),
            "rho_max_abs": max(abs(row["rho"]) for row in noop_checks),
            "R_max_abs_evaluable": max(
                (abs(row["R"]) for row in noop_checks if row["R"] is not None),
                default=0.0,
            ),
            "R_non_evaluable": sum(row["R"] is None for row in noop_checks),
            "passed": True,
        },
        "comparisons": comparisons,
    }


def _save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise AnalysisError(f"refusing to write empty analysis table {path.name}")
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def analyze(
    *,
    manifest_dir: Path,
    final_pack_path: Path,
    arm_pack_dir: Path,
    scorer: TokenScorer,
    out_dir: Path,
) -> dict:
    m_path = manifest_dir / "m_manifest.json"
    counts_path = manifest_dir / "m_forward_counts.json"
    views_path = manifest_dir / "m_view_manifest.jsonl"
    interp_views_path = manifest_dir / "m_interp_view_manifest.jsonl"
    m_manifest = json.loads(m_path.read_text())
    counts = json.loads(counts_path.read_text())
    require(
        counts["counts"]["M_scheduled_exact_unique_forwards"] <= 2450,
        "M manifest exceeds the registered 2,450-forward cap",
    )
    view_rows = load_jsonl(views_path)
    interp_rows = load_jsonl(interp_views_path)
    final = load_final_pack(final_pack_path)
    arm_names = ("KB_ALL", "KB_CLSOPEN", "KB_EARLY", "KB_LATE", "DISP", "ID3")
    arms = {
        name: load_arm_pack(arm_pack_dir / f"{name}.npz")
        for name in arm_names
    }
    interp_pack = None
    if counts.get("INTERP", {}).get("scheduled_forwards", 0):
        interp_pack = load_arm_pack(arm_pack_dir / "INTERP.npz")
    rows_by_key: dict[tuple[str, str], list[dict]] = {}
    for row in view_rows:
        rows_by_key.setdefault((row["base"], row["condition"]), []).append(row)
    interp_by_key: dict[tuple[str, str], list[dict]] = {}
    for row in interp_rows:
        interp_by_key.setdefault((row["base"], row["condition"]), []).append(row)
    condition_keys = sorted(rows_by_key)
    bases = sorted({base for base, _ in condition_keys})
    require(len(condition_keys) == 36 and len(bases) == 6, "M condition/base coverage mismatch")
    require(
        len(view_rows) == 36 * 21
        and len(interp_rows) == 36 * 21,
        "M view manifests must contain exactly 21 rows per condition",
    )
    for base, cond in condition_keys:
        condition_rows = rows_by_key[(base, cond)]
        require(
            sorted(int(row["view"]) for row in condition_rows) == list(range(21)),
            f"M manifest view IDs are incomplete or duplicated for {base}|{cond}",
        )
        for row in condition_rows:
            view = int(row["view"])
            o_ids = list(map(int, row["O_patch_ids_bitwise_equal"]))
            k_ids = list(map(int, row["K_token_ids_row_major_ex_cls"]))
            inside_k = list(map(
                int,
                row["O_equal_patch_ids_inside_K_excluded_from_outside_token_analysis"],
            ))
            outside_k = list(map(
                int, row["O_patch_ids_bitwise_equal_outside_K"]
            ))
            k_cols = sorted(set(map(int, row["K_patch_columns"])))
            expected_k = [
                patch_id
                for patch_id in range(225)
                if patch_id % 15 in k_cols
            ]
            require(
                len(o_ids) == len(set(o_ids))
                and set(o_ids) <= set(range(225))
                and k_ids == expected_k
                and inside_k == sorted(set(o_ids) & set(k_ids))
                and outside_k == sorted(set(o_ids) - set(inside_k)),
                f"M O/K partition or key-token list is inconsistent "
                f"for {base}|{cond}|view={view}",
            )
        interp_condition_rows = interp_by_key[(base, cond)]
        require(
            sorted(int(row["view"]) for row in interp_condition_rows)
            == list(range(21)),
            f"INTERP manifest view IDs are incomplete for {base}|{cond}",
        )
    expected_final_keys = {
        (base, cond, side)
        for base, cond in condition_keys for side in ("c", "ctilde")
    }
    required_n0_keys = {(base, "N0", "c") for base in bases}
    require(
        set(final) == expected_final_keys | required_n0_keys,
        "FINAL token keys differ from the 36-condition manifest plus BASE N0",
    )
    for arm_name, arm_pack in arms.items():
        validate_arm_pack_keys(arm_name, arm_pack, view_rows)
    if interp_pack is not None:
        validate_interp_pack_keys(interp_pack, interp_rows)

    # Task-free token-distance contrasts.
    token_condition_rows: list[dict] = []
    strata_condition_rows: list[dict] = []
    token_base_rows: list[dict] = []
    outside_k_condition_rows: list[dict] = []
    outside_k_base_rows: list[dict] = []
    condition_delta: dict[tuple[str, str, str], tuple[float, float]] = {}
    for arm_name in arm_names:
        arm_pack = arms[arm_name]
        token_rows = rows_by_key
        id_field = "O_patch_ids_bitwise_equal"
        key_field = "K_patch_columns"
        by_base_arm: dict[str, list[dict]] = {}
        by_base_outside_k: dict[str, list[dict]] = {}
        for base, cond in condition_keys:
            manifest_rows = token_rows[(base, cond)]
            o_by_view = {
                int(row["view"]): list(map(int, row[id_field]))
                for row in manifest_rows
            }
            o_outside_k_by_view = {
                int(row["view"]): sorted(
                    set(map(int, row["O_patch_ids_bitwise_equal"]))
                    - set(map(
                        int,
                        row.get(
                            "O_equal_patch_ids_inside_K_excluded_from_outside_token_analysis",
                            [],
                        ),
                    ))
                )
                for row in manifest_rows
            }
            final_c = final[(base, cond, "c")]
            final_ct = final[(base, cond, "ctilde")]
            arm_c = _arm_tokens(final, arm_pack, base, cond, "c", arm_name)
            arm_ct = _arm_tokens(final, arm_pack, base, cond, "ctilde", arm_name)
            delta_arm, delta_final, n = _condition_distance(
                final_c, final_ct, arm_c, arm_ct, o_by_view
            )
            condition_delta[(arm_name, base, cond)] = (delta_arm, delta_final)
            delta_arm_outside_k, n_outside_arm = token_delta(
                arm_c, arm_ct, o_outside_k_by_view
            )
            delta_final_outside_k, n_outside_final = token_delta(
                final_c, final_ct, o_outside_k_by_view
            )
            require(
                n_outside_arm == n_outside_final,
                "O\\K paired token counts differ between FINAL and arm",
            )
            token_condition_rows.append(
                {
                    "arm": arm_name,
                    "base": base,
                    "condition": cond,
                    "delta_arm": delta_arm,
                    "delta_final": delta_final,
                    "rho_condition_diagnostic": rho_from_deltas(
                        delta_arm, delta_final
                    ),
                    "n_O_tokens": n,
                }
            )
            outside_k_condition_rows.append(
                {
                    "arm": arm_name,
                    "base": base,
                    "condition": cond,
                    "delta_arm_O_minus_K": delta_arm_outside_k,
                    "delta_final_O_minus_K": delta_final_outside_k,
                    "rho_O_minus_K_descriptive": rho_from_deltas(
                        delta_arm_outside_k, delta_final_outside_k
                    ),
                    "n_O_minus_K_tokens": n_outside_final,
                }
            )
            by_base_arm.setdefault(base, []).append(
                {
                    "condition": cond,
                    "delta_arm": delta_arm,
                    "delta_final": delta_final,
                }
            )
            by_base_outside_k.setdefault(base, []).append(
                {
                    "condition": cond,
                    "delta_arm": delta_arm_outside_k,
                    "delta_final": delta_final_outside_k,
                }
            )
            for row in manifest_rows:
                view = int(row["view"])
                if arm_name == "INTERP":
                    kcols = row.get(key_field, [])
                    patch_ids = row.get(id_field, [])
                else:
                    kcols = row.get(key_field, [])
                    patch_ids = row.get(id_field, [])
                if not kcols:
                    continue
                bins: dict[str, list[int]] = {}
                for patch_id in patch_ids:
                    col = int(patch_id) % 15
                    d = int(np.min(np.abs(np.asarray(kcols, dtype=int) - col)))
                    bins.setdefault(column_distance_stratum(d), []).append(int(patch_id))
                for stratum, ids in bins.items():
                    if not ids:
                        continue
                    distance_arm = float(
                        cosine_distance(arm_c[view, ids], arm_ct[view, ids]).mean()
                    )
                    distance_final = float(
                        cosine_distance(final_c[view, ids], final_ct[view, ids]).mean()
                    )
                    strata_condition_rows.append(
                        {
                            "arm": arm_name,
                            "base": base,
                            "condition": cond,
                            "view": view,
                            "column_distance": stratum,
                            "delta_arm": distance_arm,
                            "delta_final": distance_final,
                            "n_O_tokens": len(ids),
                        }
                    )
        for base, condition_values in by_base_arm.items():
            arm_mean = float(np.mean([row["delta_arm"] for row in condition_values]))
            final_mean = float(np.mean([row["delta_final"] for row in condition_values]))
            token_base_rows.append(
                {
                    "arm": arm_name,
                    "base": base,
                    "delta_arm": arm_mean,
                    "delta_final": final_mean,
                    "rho": rho_from_deltas(arm_mean, final_mean),
                    "n_conditions": len(condition_values),
                    "rho_status": (
                        "evaluable"
                        if np.isfinite(rho_from_deltas(arm_mean, final_mean))
                        else "not_evaluable_zero_or_small_FINAL_delta"
                    ),
                }
            )
        for base, condition_values in by_base_outside_k.items():
            arm_mean = float(np.mean([row["delta_arm"] for row in condition_values]))
            final_mean = float(np.mean([row["delta_final"] for row in condition_values]))
            outside_k_base_rows.append(
                {
                    "arm": arm_name,
                    "base": base,
                    "delta_arm_O_minus_K": arm_mean,
                    "delta_final_O_minus_K": final_mean,
                    "rho_O_minus_K_descriptive": rho_from_deltas(arm_mean, final_mean),
                    "n_conditions": len(condition_values),
                }
            )

    token_summary_rows = []
    for arm_name in arm_names:
        values = [
            row["rho"] for row in token_base_rows if row["arm"] == arm_name
        ]
        token_summary_rows.append(
            {"arm": arm_name, "estimand": "rho", **base_bootstrap(values)}
        )
    for stratum in ("0", "1", "2-4", ">=5"):
        for arm_name in arm_names:
            per_base = []
            data = [
                row for row in strata_condition_rows
                if row["column_distance"] == stratum and row["arm"] == arm_name
            ]
            for base in bases:
                cond_means = []
                for cond in sorted(
                    {row["condition"] for row in data if row["base"] == base}
                ):
                    samples = [
                        row for row in data
                        if row["base"] == base and row["condition"] == cond
                    ]
                    if samples:
                        cond_means.append(
                            float(np.average(
                                [row["delta_arm"] for row in samples],
                                weights=[row["n_O_tokens"] for row in samples],
                            ))
                        )
                if cond_means:
                    per_base.append(float(np.mean(cond_means)))
            if per_base:
                token_summary_rows.append(
                    {
                        "arm": arm_name,
                        "estimand": f"delta_{stratum}",
                        **base_bootstrap(per_base),
                    }
                )

    # Paired score contrasts and shared BASE N0-IQR normalization.
    score_condition_rows: list[dict] = []
    score_base_rows: list[dict] = []
    condition_scores: dict[tuple[str, str, str, str, str], float] = {}
    n0_iqr: dict[tuple[str, str], float] = {}
    n0_key: dict[str, str] = {}
    for base in bases:
        candidate = next(
            (key[1] for key in final if key[0] == base and key[1] == "N0"),
            None,
        )
        if candidate is None:
            raise AnalysisError(f"final token pack missing BASE N0 tokens for {base}")
        n0_key[base] = candidate
        n0_tokens = final[(base, candidate, "c")]
        lmp_n0 = scorer.stitch_windows(
            scorer.score_lmp_windows(n0_tokens, n0_tokens)
        )
        p_n0 = scorer.stitch_windows(scorer.score_p_windows(n0_tokens, n0_tokens))
        for readout, scores in (("LMP", lmp_n0), ("P", p_n0)):
            iqr = float(np.quantile(scores, 0.75) - np.quantile(scores, 0.25))
            if not np.isfinite(iqr) or iqr <= 0:
                raise AnalysisError(f"invalid BASE N0-IQR for {base}/{readout}")
            n0_iqr[(base, readout)] = iqr

    for arm_name in arm_names:
        arm_pack = arms[arm_name]
        for base, cond in condition_keys:
            final_c = final[(base, cond, "c")]
            final_ct = final[(base, cond, "ctilde")]
            arm_c = _arm_tokens(final, arm_pack, base, cond, "c", arm_name)
            arm_ct = _arm_tokens(final, arm_pack, base, cond, "ctilde", arm_name)
            span_row = next(
                row for row in rows_by_key[(base, cond)] if int(row["view"]) == 0
            )
            mask = h1_mask(
                int(span_row["strong_span_start"]),
                int(span_row["strong_span_end_exclusive"]),
            )
            for readout, score_fn in (
                ("LMP", scorer.score_lmp_windows),
                ("P", scorer.score_p_windows),
            ):
                q_final = paired_q(
                    score_fn, final_c, final_ct, final_c, mask,
                    scorer.stitch_windows,
                )
                q_arm = paired_q(
                    score_fn, arm_c, arm_ct, final_c, mask,
                    scorer.stitch_windows,
                )
                q_ct_final = paired_q(
                    score_fn, final_c, final_ct, final_ct, mask,
                    scorer.stitch_windows,
                )
                q_ct_arm = paired_q(
                    score_fn, arm_c, arm_ct, final_ct, mask,
                    scorer.stitch_windows,
                )
                iqr = n0_iqr[(base, readout)]
                condition_scores[(arm_name, base, cond, readout, "ref_c")] = q_arm
                condition_scores[(arm_name, base, cond, readout, "ref_ctilde")] = q_ct_arm
                score_condition_rows.append(
                    {
                        "arm": arm_name,
                        "base": base,
                        "condition": cond,
                        "readout": readout,
                        "Q_pair_ref_c_raw": q_arm,
                        "Q_final_ref_c_raw": q_final,
                        "Q_pair_ref_c_over_BASE_N0_IQR": q_arm / iqr,
                        "Q_final_ref_c_over_BASE_N0_IQR": q_final / iqr,
                        "R_ref_c": r_from_q(q_arm, q_final, iqr),
                        "Q_pair_ref_ctilde_final_raw": q_ct_arm,
                        "Q_final_ref_ctilde_final_raw": q_ct_final,
                        "Q_pair_ref_ctilde_over_BASE_N0_IQR": q_ct_arm / iqr,
                        "Q_final_ref_ctilde_over_BASE_N0_IQR": q_ct_final / iqr,
                        "R_ref_ctilde_sensitivity": r_from_q(
                            q_ct_arm, q_ct_final, iqr
                        ),
                        "H1_points": int(mask.sum()),
                        "BASE_N0_IQR": iqr,
                    }
                )
        for readout in ("LMP", "P"):
            for ref in ("ref_c", "ref_ctilde"):
                base_rows = []
                for base in bases:
                    records = [
                        row for row in score_condition_rows
                        if row["arm"] == arm_name
                        and row["base"] == base
                        and row["readout"] == readout
                    ]
                    qcol = (
                        "Q_pair_ref_c_raw" if ref == "ref_c"
                        else "Q_pair_ref_ctilde_final_raw"
                    )
                    fcol = (
                        "Q_final_ref_c_raw" if ref == "ref_c"
                        else "Q_final_ref_ctilde_final_raw"
                    )
                    if records:
                        q = float(np.mean([row[qcol] for row in records]))
                        qf = float(np.mean([row[fcol] for row in records]))
                        scale = n0_iqr[(base, readout)]
                        r_value = r_from_q(q, qf, scale)
                        if not np.isfinite(scale) or scale <= 0:
                            r_reason = "invalid_BASE_N0_IQR"
                        elif not np.isfinite(qf):
                            r_reason = "nonfinite_Q_FINAL"
                        elif qf <= 0.05 * scale:
                            r_reason = "Q_FINAL_at_or_below_0.05_BASE_N0_IQR"
                        else:
                            r_reason = None
                        base_rows.append(
                            {
                                "arm": arm_name,
                                "base": base,
                                "base_id": base,
                                "readout": readout,
                                "reference": ref,
                                "Q_pair_raw": q,
                                "Q_final_raw": qf,
                                "absolute_delta_Q_raw": q - qf,
                                "Q_pair_over_BASE_N0_IQR": q / scale,
                                "Q_final_over_BASE_N0_IQR": qf / scale,
                                "R": r_value,
                                "R_status": "evaluable" if r_reason is None else "not_evaluable",
                                "R_non_evaluable_reason": r_reason or "",
                                "n_conditions": len(records),
                            }
                        )
                score_base_rows.extend(base_rows)

    score_summary_rows = []
    for arm_name in arm_names:
        for readout in ("LMP", "P"):
            for ref in ("ref_c", "ref_ctilde"):
                selected = [
                    row for row in score_base_rows
                    if row["arm"] == arm_name
                    and row["readout"] == readout
                    and row["reference"] == ref
                ]
                for metric in ("Q_pair_raw", "Q_pair_over_BASE_N0_IQR", "R"):
                    boot = base_bootstrap([row[metric] for row in selected])
                    metric_rows = [
                        row for row in selected if np.isfinite(row[metric])
                    ]
                    excluded = [
                        {
                            "base": row["base"],
                            "reason": row.get("R_non_evaluable_reason")
                            or "nonfinite_metric",
                        }
                        for row in selected if not np.isfinite(row[metric])
                    ]
                    score_summary_rows.append(
                        {
                            "arm": arm_name,
                            "readout": readout,
                            "reference": ref,
                            "estimand": metric,
                            "base_ids": [row["base"] for row in selected],
                            "evaluable_base_ids": [row["base"] for row in metric_rows],
                            "excluded_bases": excluded,
                            **boot,
                        }
                    )

    # DISP spatial-specificity uses only the 137 placed views and recomputes KB_ALL on them.
    disp_diff_rows = []
    disp_condition_rows = []
    for base in bases:
        condition_contrasts = []
        for cond in sorted(
            cond for b, cond in condition_keys if b == base
        ):
            placed = [
                row for row in rows_by_key[(base, cond)]
                if row.get("DISP_status") == "placed"
            ]
            if not placed:
                continue
            kb_c = _arm_tokens(final, arms["KB_ALL"], base, cond, "c", "KB_ALL")
            kb_ct = _arm_tokens(final, arms["KB_ALL"], base, cond, "ctilde", "KB_ALL")
            disp_c = _arm_tokens(final, arms["DISP"], base, cond, "c", "DISP")
            disp_ct = _arm_tokens(final, arms["DISP"], base, cond, "ctilde", "DISP")
            o = {
                int(row["view"]): row["O_patch_ids_bitwise_equal"]
                for row in placed
            }
            delta_kb, n_kb = token_delta(kb_c, kb_ct, o)
            delta_disp, n_disp = token_delta(disp_c, disp_ct, o)
            delta_final, n_final = token_delta(
                final[(base, cond, "c")],
                final[(base, cond, "ctilde")],
                o,
            )
            require(
                n_kb == n_disp == n_final,
                f"DISP paired O token count mismatch for {base}|{cond}",
            )
            rho_kb = rho_from_deltas(delta_kb, delta_final)
            rho_disp = rho_from_deltas(delta_disp, delta_final)
            condition_contrasts.append(
                {
                    "base": base,
                    "condition": cond,
                    "n_placed_views": len(placed),
                    "n_O_tokens": n_final,
                    "delta_KB_ALL": delta_kb,
                    "delta_DISP": delta_disp,
                    "delta_FINAL": delta_final,
                    "rho_KB_ALL": rho_kb,
                    "rho_DISP": rho_disp,
                    "rho_difference": rho_kb - rho_disp,
                }
            )
            disp_condition_rows.append(condition_contrasts[-1])
        if condition_contrasts:
            # Preregistered weighting: same O tokens within each condition,
            # then conditions equally within base, then paired base bootstrap.
            rho_kb_base = float(np.mean([
                row["rho_KB_ALL"] for row in condition_contrasts
            ]))
            rho_disp_base = float(np.mean([
                row["rho_DISP"] for row in condition_contrasts
            ]))
            disp_diff_rows.append(
                {
                    "base": base,
                    "n_conditions": len(condition_contrasts),
                    "rho_KB_ALL_placed_subset": rho_kb_base,
                    "rho_DISP_placed_subset": rho_disp_base,
                    "rho_difference": rho_kb_base - rho_disp_base,
                }
            )
    disp_summary = {
        "estimand": "rho_KB_ALL_minus_rho_DISP_on_137_placed_views",
        **base_bootstrap([row["rho_difference"] for row in disp_diff_rows]),
    }

    interp_repair_condition_rows = []
    interp_repair_base_rows = []
    if interp_pack is not None:
        interp_by_condition: dict[tuple[str, str], list[dict]] = {}
        for row in interp_rows:
            if row.get("raster_nonempty"):
                interp_by_condition.setdefault(
                    (row["base"], row["condition"]), []
                ).append(row)
        for base, cond in condition_keys:
            selected_interp = interp_by_condition.get((base, cond), [])
            if not selected_interp:
                continue
            original_rows = {
                int(row["view"]): row for row in rows_by_key[(base, cond)]
            }
            final_c = final[(base, cond, "c")]
            final_ct = final[(base, cond, "ctilde")]
            kb_c = _arm_tokens(final, arms["KB_ALL"], base, cond, "c", "KB_ALL")
            totals = {"c_interp": [], "c_FINAL": [], "c_KB_ALL": []}
            n_tokens = 0
            for interp_row in selected_interp:
                view = int(interp_row["view"])
                original_row = original_rows[view]
                o_ids = np.asarray(
                    original_row["O_patch_ids_bitwise_equal"], dtype=int
                )
                if not o_ids.size:
                    continue
                n_tokens += int(o_ids.size)
                interp_tokens = interp_pack[
                    (base, cond, view, "c_interp")
                ]
                totals["c_interp"].append(
                    cosine_distance(interp_tokens[o_ids], final_ct[view, o_ids])
                )
                totals["c_FINAL"].append(
                    cosine_distance(final_c[view, o_ids], final_ct[view, o_ids])
                )
                totals["c_KB_ALL"].append(
                    cosine_distance(kb_c[view, o_ids], final_ct[view, o_ids])
                )
            if not n_tokens:
                continue
            distances = {
                key: float(np.concatenate(values).mean())
                for key, values in totals.items()
            }
            interp_repair_condition_rows.append(
                {
                    "base": base,
                    "condition": cond,
                    "n_raster_nonempty_views": len(selected_interp),
                    "n_original_O_tokens": n_tokens,
                    "d_c_interp_to_ctilde_FINAL": distances["c_interp"],
                    "d_c_FINAL_to_ctilde_FINAL": distances["c_FINAL"],
                    "d_c_KB_ALL_to_ctilde_FINAL": distances["c_KB_ALL"],
                    "interpretation": "descriptive_repair_error_only_no_rho_R_or_paired_Q",
                }
            )
        for base in bases:
            base_conditions = [
                row for row in interp_repair_condition_rows if row["base"] == base
            ]
            if not base_conditions:
                continue
            interp_repair_base_rows.append(
                {
                    "base": base,
                    "n_conditions": len(base_conditions),
                    "d_c_interp_to_ctilde_FINAL": float(np.mean([
                        row["d_c_interp_to_ctilde_FINAL"]
                        for row in base_conditions
                    ])),
                    "d_c_FINAL_to_ctilde_FINAL": float(np.mean([
                        row["d_c_FINAL_to_ctilde_FINAL"]
                        for row in base_conditions
                    ])),
                    "d_c_KB_ALL_to_ctilde_FINAL": float(np.mean([
                        row["d_c_KB_ALL_to_ctilde_FINAL"]
                        for row in base_conditions
                    ])),
                    "interpretation": "descriptive_repair_error_only_no_rho_R_or_paired_Q",
                }
            )

    # Frozen §2 decision table: KB_ALL point/CI/base signs, R, and spatial specificity.
    rho_kb = next(
        row for row in token_summary_rows
        if row["arm"] == "KB_ALL" and row["estimand"] == "rho"
    )
    r_kb = next(
        row for row in score_summary_rows
        if row["arm"] == "KB_ALL" and row["readout"] == "LMP"
        and row["reference"] == "ref_c" and row["estimand"] == "R"
    )
    kb_token_bases = [
        row for row in token_base_rows if row["arm"] == "KB_ALL"
    ]
    evaluable_token_bases = [
        row for row in kb_token_bases if np.isfinite(row["rho"])
    ]
    non_evaluable_token_bases = [
        {
            "base": row["base"],
            "reason": "zero_or_small_FINAL_token_delta",
        }
        for row in kb_token_bases if not np.isfinite(row["rho"])
    ]
    positive_rho_bases = sum(row["rho"] > 0 for row in evaluable_token_bases)

    def summary_ready(summary: dict) -> bool:
        return (
            summary.get("status") == "evaluable"
            and summary.get("n_base", 0) >= MIN_EVALUABLE_BASES
            and summary.get("mean") is not None
            and summary.get("ci95_low") is not None
            and np.isfinite(summary["mean"])
            and np.isfinite(summary["ci95_low"])
        )

    token_gate = (
        summary_ready(rho_kb)
        and rho_kb["ci95_low"] > 0
        and rho_kb["mean"] >= 0.50
        and positive_rho_bases >= 5
    )
    score_gate = (
        summary_ready(r_kb)
        and r_kb["ci95_low"] > 0
        and r_kb["mean"] >= 0.50
    )
    spatial_gate = (
        summary_ready(disp_summary) and disp_summary["ci95_low"] > 0
    )
    if token_gate and score_gate and spatial_gate:
        decision = "路徑成立"
    elif token_gate and score_gate:
        decision = "token 路徑及分數傳導成立；空間特異性未證實"
    elif token_gate and spatial_gate:
        decision = "token 路徑及空間特異性成立；分數傳導未證實"
    elif token_gate:
        decision = "token 層路徑成立；分數傳導與空間特異性未證實"
    elif score_gate and spatial_gate:
        decision = "分數傳導與空間特異性判準通過；token 路徑未證實"
    elif score_gate:
        decision = "分數傳導判準通過；token 路徑與空間特異性未證實"
    elif spatial_gate:
        decision = "空間特異性判準通過；token 路徑與分數傳導未證實"
    else:
        decision = "本介入未證實路徑"
    decision_rows = [
        {
            "criterion": "KB_ALL rho: CI lower > 0, mean >= .50, >=5/6 bases positive",
            "estimate": rho_kb["mean"],
            "ci95_low": rho_kb["ci95_low"],
            "ci95_high": rho_kb["ci95_high"],
            "n_positive_bases": positive_rho_bases,
            "evaluable_bases": [row["base"] for row in evaluable_token_bases],
            "non_evaluable_bases": non_evaluable_token_bases,
            "passed": token_gate,
        },
        {
            "criterion": "KB_ALL LMP R_ref_c: CI lower > 0 and mean >= .50",
            "estimate": r_kb["mean"],
            "ci95_low": r_kb["ci95_low"],
            "ci95_high": r_kb["ci95_high"],
            "n_positive_bases": r_kb["n_positive"],
            "evaluable_bases": r_kb.get("evaluable_base_ids", []),
            "non_evaluable_bases": r_kb.get("excluded_bases", []),
            "passed": score_gate,
        },
        {
            "criterion": "rho_KB_ALL - rho_DISP CI lower > 0 on placed subset",
            "estimate": disp_summary["mean"],
            "ci95_low": disp_summary["ci95_low"],
            "ci95_high": disp_summary["ci95_high"],
            "n_positive_bases": disp_summary["n_positive"],
            "evaluable_bases": [row["base"] for row in disp_diff_rows
                                if np.isfinite(row["rho_difference"])],
            "non_evaluable_bases": [
                {"base": row["base"], "reason": "zero_or_small_FINAL_token_delta"}
                for row in disp_diff_rows if not np.isfinite(row["rho_difference"])
            ],
            "passed": spatial_gate,
        },
        {
            "criterion": "§2 overall classification",
            "estimate": decision,
            "ci95_low": "",
            "ci95_high": "",
            "n_positive_bases": "",
            "passed": token_gate and score_gate and spatial_gate,
        },
    ]

    out_dir.mkdir(parents=True, exist_ok=False)
    _save_csv(out_dir / "m_token_condition_rows.csv", token_condition_rows)
    _save_csv(out_dir / "m_token_base_rows.csv", token_base_rows)
    _save_csv(out_dir / "m_token_summary.csv", token_summary_rows)
    _save_csv(out_dir / "m_token_outside_k_condition_rows.csv", outside_k_condition_rows)
    _save_csv(out_dir / "m_token_outside_k_base_rows.csv", outside_k_base_rows)
    _save_csv(out_dir / "m_column_distance_rows.csv", strata_condition_rows)
    _save_csv(out_dir / "m_score_condition_rows.csv", score_condition_rows)
    _save_csv(out_dir / "m_score_base_rows.csv", score_base_rows)
    _save_csv(out_dir / "m_score_summary.csv", score_summary_rows)
    _save_csv(out_dir / "m_disp_spatial_specificity_condition_rows.csv", disp_condition_rows)
    _save_csv(out_dir / "m_disp_spatial_specificity.csv", disp_diff_rows)
    _save_csv(out_dir / "m_decision_table.csv", decision_rows)
    if interp_pack is not None:
        _save_csv(
            out_dir / "m_interp_repair_error_condition_rows.csv",
            interp_repair_condition_rows,
        )
        _save_csv(
            out_dir / "m_interp_repair_error_base_rows.csv",
            interp_repair_base_rows,
        )
    contract_checks = validate_noop_and_injected_direction()
    manifest = {
        "format_version": 1,
        "status": "CPU_token_cache_analysis_no_encode",
        "minimum_evaluable_bases": MIN_EVALUABLE_BASES,
        "token_ratio_small_final_denominator_epsilon": TOKEN_DENOMINATOR_EPS,
        "INTERP_interpretation": (
            "same-original-O descriptive one-sided repair distances only; "
            "no rho, R, or paired Q"
        ),
        "m_manifest_sha256": file_sha(m_path),
        "m_forward_counts_sha256": file_sha(counts_path),
        "m_view_manifest_sha256": file_sha(views_path),
        "m_interp_view_manifest_sha256": file_sha(interp_views_path),
        "final_token_pack_sha256": file_sha(final_pack_path),
        "arm_token_pack_sha256": {
            name: file_sha(arm_pack_dir / f"{name}.npz") for name in arm_names
        },
        "bootstrap_seed": SEED,
        "bootstrap_replicates": BOOTSTRAPS,
        "no_op_and_injected_direction_checks": contract_checks,
        "decision": decision,
        "decision_gates": {
            "token_path": token_gate,
            "score_transmission": score_gate,
            "spatial_specificity": spatial_gate,
            "minimum_evaluable_bases": MIN_EVALUABLE_BASES,
            "non_evaluable_KB_ALL_token_bases": non_evaluable_token_bases,
        },
        "DISP_spatial_specificity": disp_summary,
        "output_sha256": {},
    }
    for path in sorted(out_dir.iterdir()):
        if path.is_file() and path.name != "analysis_manifest.json":
            manifest["output_sha256"][path.name] = file_sha(path)
    (out_dir / "analysis_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--i96-code", type=Path, required=True)
    parser.add_argument("--vlm-src", type=Path, required=True)
    parser.add_argument("--final-token-pack", type=Path)
    parser.add_argument("--arm-token-dir", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--parity-only", action="store_true")
    parser.add_argument("--p1-run", type=Path)
    parser.add_argument("--i1-dir", type=Path)
    parser.add_argument("--factorial-dir", type=Path)
    parser.add_argument("--i1-factorial-dir", type=Path)
    parser.add_argument("--p1-cache-manifest", type=Path)
    parser.add_argument("--i1-ledger", type=Path)
    args = parser.parse_args()
    scorer = TokenScorer(args.i96_code, args.vlm_src)
    if args.parity_only:
        required = (
            args.p1_run, args.i1_dir, args.factorial_dir,
            args.i1_factorial_dir,
            args.p1_cache_manifest, args.i1_ledger,
        )
        require(all(value is not None for value in required), "--parity-only requires all cache paths")
        result = parity_cached_final(
            scorer,
            p1_run=args.p1_run,
            i1_dir=args.i1_dir,
            p1_factorial_dir=args.factorial_dir,
            i1_factorial_dir=args.i1_factorial_dir,
            p1_manifest=args.p1_cache_manifest,
            i1_ledger=args.i1_ledger,
        )
        args.out_dir.mkdir(parents=True, exist_ok=False)
        (args.out_dir / "final_score_parity.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n"
        )
        print(json.dumps({key: result[key] for key in ("n_comparisons", "max_abs", "passed")}))
        return 0
    require(
        args.final_token_pack is not None and args.arm_token_dir is not None,
        "analysis requires --final-token-pack and --arm-token-dir",
    )
    result = analyze(
        manifest_dir=args.manifest_dir,
        final_pack_path=args.final_token_pack,
        arm_pack_dir=args.arm_token_dir,
        scorer=scorer,
        out_dir=args.out_dir,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except AnalysisError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, sort_keys=True), file=sys.stderr)
        raise SystemExit(2)
