#!/usr/bin/env python3
"""Label-free scoring for the preregistered S4_POP pilot; run on kuo only."""
from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import re
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from pathlib import PurePosixPath

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lab  # noqa: E402

W, STRIDE, R, LAM = 240, 60, 400, 0.1
READONLY_CACHE = Path(os.environ.get(
    "S4POP_READONLY_CACHE", str(Path.home() / "core2612/S4_MAIN/lab_remote/cache")
))
AGENT_CACHE = Path(os.environ.get(
    "S4LAB_CACHE", str(Path.home() / "core2612/S4_POP/cache")
))
DATA = lab.DATA
UCR_ZIP = Path(os.environ.get(
    "S4POP_UCR_ZIP",
    str(Path.home() / "core2612/S3_DATA/ucr_raw/UCR_TimeSeriesAnomalyDatasets2021.zip"),
))
_UCR_INNER: zipfile.ZipFile | None = None
_UCR_ARRAYS: dict[str, np.ndarray] = {}
MANIFEST = HERE / "pilot_manifest.csv"
SPLIT = HERE / "dev_split_v1.csv"
E20_LIST = HERE / "e20_list.csv"
OUT = HERE
SCORES = OUT / "scores"
RREF = OUT / "reference_manifest.csv"


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_train_end(series_id: str) -> int:
    match = re.search(r"_tr_(\d+)_", str(series_id))
    if match is not None:
        return int(match.group(1))
    # Original UCR files encode the train-prefix length in the first of the
    # final three numeric filename fields: <series>_<train>_<event-start>_<end>.
    if str(series_id).endswith(".txt"):
        stem = Path(str(series_id)).stem
        fields = stem.rsplit("_", 3)
        if len(fields) == 4 and all(part.isdigit() for part in fields[1:]):
            return int(fields[1])
    raise ValueError(f"No train-prefix boundary in {series_id}")


def load_ucr_values(series_id: str) -> np.ndarray:
    global _UCR_INNER
    if series_id in _UCR_ARRAYS:
        return _UCR_ARRAYS[series_id]
    if _UCR_INNER is None:
        with zipfile.ZipFile(UCR_ZIP) as outer:
            inner_name = next(
                name for name in outer.namelist()
                if PurePosixPath(name).name == "UCR_TimeSeriesAnomalyDatasets2021.zip"
            )
            inner_bytes = outer.read(inner_name)
        _UCR_INNER = zipfile.ZipFile(io.BytesIO(inner_bytes))
    member = next(
        name for name in _UCR_INNER.namelist()
        if PurePosixPath(name).name == series_id
    )
    values = np.fromstring(_UCR_INNER.read(member).decode("ascii", errors="ignore"), sep="\n")
    if values.size == 0:
        values = np.fromstring(_UCR_INNER.read(member).decode("ascii", errors="ignore"), sep=" ")
    values = values.astype(np.float64, copy=False)
    _UCR_ARRAYS[series_id] = values
    return values


def load_data_only(series_id: str, crop: bool = False) -> np.ndarray:
    # Do not read Label during any score/reference construction.
    if str(series_id).endswith(".txt"):
        values = load_ucr_values(str(series_id))
    else:
        values = pd.read_csv(DATA / series_id, usecols=["Data"])["Data"].to_numpy(dtype=np.float64)
    if crop:
        values = values[:40000]
    return values


def full_windows(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    starts = lab.starts_of(len(x), W, STRIDE)
    z = lab.own(x)
    imgs = np.stack([lab.draw(z[s:s + W]) for s in starts]).astype(np.uint8)
    return starts, imgs


def cache_path(imgs: np.ndarray, root: Path) -> Path:
    return root / f"tok_{lab._sha(imgs)[:24]}_12.npz"


def read_l12(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as z:
        key = "L12" if "L12" in z.files else z.files[0]
        return z[key]


def read_cached_full(imgs: np.ndarray) -> tuple[np.ndarray | None, str]:
    name = cache_path(imgs, READONLY_CACHE)
    if name.exists():
        return read_l12(name), "shared"
    name = cache_path(imgs, AGENT_CACHE)
    if name.exists():
        return read_l12(name), "agent"
    return None, "miss"


def target_rows() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, bool]]:
    targets = pd.read_csv(MANIFEST)
    split = pd.read_csv(SPLIT)
    e20 = pd.read_csv(E20_LIST)
    crop_map = {
        str(row["name"]) + ".csv": bool(row["crop"])
        for _, row in e20.iterrows()
    }
    deva = split[split["split"].eq("DEV-A")].copy()
    return targets, deva, crop_map


def build_candidate_pool(
    target: pd.Series,
    deva: pd.DataFrame,
    crop_map: dict[str, bool],
    length_cache: dict[str, int],
) -> list[tuple[str, int, str]]:
    family = target["group_family"]
    group = target["group_id"]
    candidates = deva[
        deva["group_family"].eq(family) & ~deva["group_id"].eq(group)
    ].sort_values("series_id")
    pool: list[tuple[str, int, str]] = []
    for _, ref in candidates.iterrows():
        sid = str(ref["series_id"])
        if sid not in length_cache:
            x = load_data_only(sid, crop_map.get(sid, False))
            length_cache[sid] = len(x)
            del x
        starts = lab.starts_of(length_cache[sid], W, STRIDE)
        train_end = parse_train_end(sid)
        for start in starts:
            if int(start) + W <= train_end:
                pool.append((sid, int(start), str(ref["group_id"])))
    return pool


def uniform_cap(pool: list[tuple[str, int, str]], r: int = R) -> list[tuple[str, int, str]]:
    pool = sorted(pool, key=lambda row: (row[0], row[1]))
    if len(pool) <= r:
        return pool
    ix = np.linspace(0, len(pool) - 1, num=r).round().astype(np.int64)
    return [pool[int(i)] for i in ix]


def make_images(x: np.ndarray, starts: list[int]) -> np.ndarray:
    z = lab.own(x)
    return np.stack([lab.draw(z[s:s + W]) for s in starts]).astype(np.uint8)


def target_cache_plan(target: pd.Series, crop_map: dict[str, bool]) -> dict[str, object]:
    sid = str(target["series_id"])
    x = load_data_only(sid, crop_map.get(sid, False))
    starts, imgs = full_windows(x)
    tok, source = read_cached_full(imgs)
    return {
        "x": x,
        "starts": starts,
        "imgs": imgs,
        "tok": tok,
        "cache_source": source,
    }


def reference_tokens(
    selected: list[tuple[str, int, str]],
    e20_ids: set[str],
    crop_map: dict[str, bool],
    image_cache: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, list[dict[str, object]], int]:
    """Load full cached tokens for in-list references; encode only selected
    windows from DEV-A sequences outside the 289-series target list.
    """
    image_cache = image_cache if image_cache is not None else {}
    refs = np.zeros((len(selected), 225, 896), dtype=np.float16)
    present = np.zeros(len(selected), dtype=bool)
    by_sid: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    for out_i, (sid, start, group) in enumerate(selected):
        by_sid[sid].append((out_i, start, group))
    audit: list[dict[str, object]] = []
    new_forwards = 0

    for sid in sorted(by_sid):
        entries = by_sid[sid]
        wanted_starts = [start for _, start, _ in entries]
        if sid in e20_ids:
            x = load_data_only(sid, crop_map.get(sid, False))
            full_starts, imgs = full_windows(x)
            tokens, source = read_cached_full(imgs)
            if tokens is not None:
                lookup = {int(s): i for i, s in enumerate(full_starts)}
                for out_i, start, group in entries:
                    if start in lookup:
                        refs[out_i] = tokens[lookup[start]]
                        present[out_i] = True
                        audit.append({
                            "reference_series_id": sid,
                            "reference_group_id": group,
                            "window_start": start,
                            "token_source": source,
                            "new_forward": False,
                        })
            else:
                for out_i, start, group in entries:
                    audit.append({
                        "reference_series_id": sid,
                        "reference_group_id": group,
                        "window_start": start,
                        "token_source": "missing_in_target_cache",
                        "new_forward": False,
                    })
            del x, full_starts, imgs, tokens
            continue

        x = load_data_only(sid, crop_map.get(sid, False))
        images = image_cache.get(sid)
        if images is None:
            images = make_images(x, wanted_starts)
        # A single bank cannot repeat a source/start pair.
        before = cache_path(images, AGENT_CACHE).exists()
        tokens = lab.tokens(images, layers=(12,), tag="S4_POP-reference-prefix")
        encoded = not before
        if encoded:
            new_forwards += len(images)
        t12 = np.asarray(tokens[12], dtype=np.float16)
        for j, (out_i, start, group) in enumerate(entries):
            refs[out_i] = t12[j]
            present[out_i] = True
            audit.append({
                "reference_series_id": sid,
                "reference_group_id": group,
                "window_start": start,
                "token_source": "agent_cache" if not encoded else "new_encode",
                "new_forward": bool(encoded),
            })
        del x, images, tokens, t12

    if not np.all(present):
        refs = refs[present]
    return refs, audit, new_forwards


def fit_pcw(ref: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-position centering and pooled shrinkage ZCA using references only."""
    ref64 = np.asarray(ref, dtype=np.float64)
    query64 = np.asarray(query, dtype=np.float64)
    pos_mean = ref64.mean(axis=0, keepdims=True)
    ref_centered = ref64 - pos_mean
    query_centered = query64 - pos_mean
    mu, whitening = zca(ref_centered.reshape(-1, ref.shape[-1]), LAM)
    zref = ((ref_centered.reshape(-1, ref.shape[-1]) - mu) @ whitening).reshape(ref.shape)
    zquery = ((query_centered.reshape(-1, query.shape[-1]) - mu) @ whitening).reshape(query.shape)
    return zref.astype(np.float32), zquery.astype(np.float32)


def percentile_rank(x: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata
    x = np.asarray(x, dtype=np.float64)
    return rankdata(x, method="average") / len(x)


def zca(X: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=np.float64)
    mu = X.mean(0)
    Xc = X - mu
    covariance = Xc.T @ Xc / len(Xc)
    covariance = (
        (1 - lam) * covariance
        + lam * np.trace(covariance) / covariance.shape[0] * np.eye(covariance.shape[0])
    )
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    return mu, eigenvectors @ np.diag(eigenvalues ** -0.5) @ eigenvectors.T


def self_knn_grid(
    query: np.ndarray,
    reference: np.ndarray,
    excluded: np.ndarray,
    k: int = 3,
) -> np.ndarray:
    """OEWK self-reference kNN matching E20 when fewer than k refs are allowed.

    The population bank always has at least k references. Self-reference can
    have only one or two non-overlapping windows, so use the k-th available
    neighbor (rather than padding to k with infinity and later mapping it to
    zero as the generic cross scorer does).
    """
    import torch
    import torch.nn.functional as F

    dev = lab.DEVICE if lab.DEVICE == "cuda" else (
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    zq = F.normalize(torch.from_numpy(np.asarray(query, np.float32)).to(dev), dim=-1)
    zr = F.normalize(torch.from_numpy(np.asarray(reference, np.float32)).to(dev), dim=-1)
    n, n_patches, dim = zq.shape
    n_refs = zr.shape[0]
    flat_refs = zr.reshape(n_refs * n_patches, dim)
    ex = torch.from_numpy(np.asarray(excluded, bool)).to(dev)
    output = []
    for a in range(0, n, 8):
        q = zq[a:a + 8]
        similarities = (
            q.reshape(-1, dim) @ flat_refs.T
        ).view(q.shape[0], n_patches, n_refs, n_patches).amax(3)
        distances = (0.5 * (1 - similarities)).masked_fill(
            ex[a:a + 8][:, None, :], float("inf")
        )
        ordered = torch.topk(
            distances, min(k, n_refs), dim=2, largest=False
        ).values
        available = (~ex[a:a + 8]).sum(1)
        kth = available.clamp(min=1, max=k) - 1
        chosen = torch.gather(
            ordered,
            2,
            kth[:, None, None].expand(-1, n_patches, 1),
        ).squeeze(2)
        chosen = chosen.masked_fill((available == 0)[:, None], 0)
        output.append(chosen.cpu())
    return torch.cat(output).numpy()


def score_target(
    target: pd.Series,
    deva: pd.DataFrame,
    crop_map: dict[str, bool],
    e20_ids: set[str],
    length_cache: dict[str, int],
) -> tuple[dict[str, object] | None, list[dict[str, object]], dict[str, object]]:
    sid = str(target["series_id"])
    plan = target_cache_plan(target, crop_map)
    if plan["tok"] is None:
        info = {
            "series_id": sid,
            "status": "target_cache_miss",
            "cache_source": plan["cache_source"],
            "n_query_views": len(plan["starts"]),
            "new_forwards": 0,
        }
        return None, [], info

    query = np.asarray(plan["tok"], dtype=np.float32)
    starts = np.asarray(plan["starts"], dtype=np.int64)
    T = len(plan["x"])
    fallback = not bool(target["has_external_group"])
    pool = [] if fallback else build_candidate_pool(target, deva, crop_map, length_cache)
    selected = uniform_cap(pool)
    if not selected and not fallback:
        info = {
            "series_id": sid,
            "status": "empty_external_pool",
            "cache_source": plan["cache_source"],
            "n_query_views": len(starts),
            "n_pool_windows": 0,
            "new_forwards": 0,
        }
        return None, [], info

    if fallback:
        # Protocol-prescribed fallback: the population arm is exactly the
        # corresponding self-reference score; it is marked in all outputs.
        selected = []
        self_ref_ix = np.unique(np.linspace(0, len(query) - 1, min(len(query), R)).round().astype(int))
        exclude = np.abs(starts[:, None] - starts[self_ref_ix][None, :]) < W
        self_grid = self_knn_grid(query, query[self_ref_ix], exclude, k=3)
        self_score = lab.readout(self_grid, starts, T, W)
        _, self_pcw = fit_pcw(query, query)
        self_pcw_grid = self_knn_grid(
            self_pcw, self_pcw[self_ref_ix], exclude, k=3
        )
        pop_raw_score = self_score
        pop_pcw_score = lab.readout(self_pcw_grid, starts, T, W)
        self_grid_saved = self_grid
        pop_raw_grid_saved = self_grid
        pop_pcw_grid_saved = self_pcw_grid
        ref_audit: list[dict[str, object]] = []
        n_new = 0
        n_pool_windows = 0
        n_actual_refs = len(self_ref_ix)
        n_ref_series = 0
        n_ref_groups = 0
    else:
        ref, ref_audit, n_new = reference_tokens(
            selected, e20_ids, crop_map
        )
        n_pool_windows = len(pool)
        n_actual_refs = len(ref)
        if n_actual_refs < 3:
            info = {
                "series_id": sid,
                "status": "insufficient_cached_external_refs",
                "cache_source": plan["cache_source"],
                "n_query_views": len(starts),
                "n_pool_windows": n_pool_windows,
                "n_selected_refs": len(selected),
                "n_actual_refs": n_actual_refs,
                "new_forwards": n_new,
            }
            return None, ref_audit, info

        allow = np.zeros((len(query), n_actual_refs), dtype=bool)
        raw_grid = lab.knn_grid(query, ref, allow, k=3, mode="cross")
        pop_raw_score = lab.readout(raw_grid, starts, T, W)
        zref, zquery = fit_pcw(ref, query)
        pcw_grid = lab.knn_grid(zquery, zref, allow, k=3, mode="cross")
        pop_pcw_score = lab.readout(pcw_grid, starts, T, W)

        self_ref_ix = np.unique(np.linspace(0, len(query) - 1, min(len(query), R)).round().astype(int))
        self_exclude = np.abs(starts[:, None] - starts[self_ref_ix][None, :]) < W
        self_grid = self_knn_grid(
            query, query[self_ref_ix], self_exclude, k=3
        )
        self_score = lab.readout(self_grid, starts, T, W)
        self_grid_saved = self_grid
        pop_raw_grid_saved = raw_grid
        pop_pcw_grid_saved = pcw_grid
        n_ref_series = len({row[0] for row in selected})
        n_ref_groups = len({row[2] for row in selected})
        del zref, zquery, ref, allow

    n = len(pop_raw_score)
    pop_rank = percentile_rank(pop_raw_score)
    self_rank = percentile_rank(self_score)
    rank_mean = 0.5 * (pop_rank + self_rank)
    route_delta = pop_rank - self_rank
    points = {
        "POP_RAW_k3": np.asarray(pop_raw_score, dtype=np.float32),
        "POP_PCW_k3": np.asarray(pop_pcw_score, dtype=np.float32),
        "SELF_RAW_k3": np.asarray(self_score, dtype=np.float32),
        "POP_SELF_RANK_MEAN": np.asarray(rank_mean, dtype=np.float32),
    }
    output = SCORES / (re.sub(r"[^A-Za-z0-9_.-]", "_", sid) + ".npz")
    np.savez_compressed(
        output,
        starts=starts,
        POP_RAW_k3_grid=np.asarray(pop_raw_grid_saved, dtype=np.float32),
        POP_PCW_k3_grid=np.asarray(pop_pcw_grid_saved, dtype=np.float32),
        SELF_RAW_k3_grid=np.asarray(self_grid_saved, dtype=np.float32),
        **points,
        route_gap=np.asarray(np.mean(np.abs(route_delta)), dtype=np.float64),
        route_signed=np.asarray(np.mean(route_delta), dtype=np.float64),
    )
    info = {
        "series_id": sid,
        "name": str(target["name"]),
        "group_id": str(target["group_id"]),
        "group_family": str(target["group_family"]),
        "stratum": str(target["stratum"]),
        "pilot_bucket": str(target["pilot_bucket"]),
        "status": "ok",
        "fallback": fallback,
        "query_cache_source": plan["cache_source"],
        "n_query_views": len(starts),
        "n_pool_windows": n_pool_windows,
        "n_selected_refs": len(selected),
        "n_actual_refs": n_actual_refs,
        "n_reference_series": n_ref_series,
        "n_reference_groups": n_ref_groups,
        "new_forwards": n_new,
        "route_gap": float(np.mean(np.abs(route_delta))),
        "route_signed": float(np.mean(route_delta)),
        "score_npz": str(output),
        "score_sha256": sha_file(output),
        "target_data_sha256_from_split": str(target["hash_sha256"]),
    }
    del query, plan
    return info, ref_audit, info


def run_preflight() -> None:
    targets, deva, crop_map = target_rows()
    e20_frame = pd.read_csv(E20_LIST)
    e20_ids = {str(name) + ".csv" for name in e20_frame["name"]}
    length_cache: dict[str, int] = {}
    rows = []
    extra_view_estimate = 0
    miss_target = 0
    missing_inlist_ref_estimate = 0
    for _, target in targets.iterrows():
        plan = target_cache_plan(target, crop_map)
        pool = [] if not bool(target["has_external_group"]) else build_candidate_pool(
            target, deva, crop_map, length_cache
        )
        chosen = uniform_cap(pool)
        source_ids = sorted({row[0] for row in chosen})
        extra = sum(1 for row in chosen if row[0] not in e20_ids)
        row = {
            "series_id": target["series_id"],
            "group_id": target["group_id"],
            "group_family": target["group_family"],
            "stratum": target["stratum"],
            "pilot_bucket": target["pilot_bucket"],
            "fallback": not bool(target["has_external_group"]),
            "target_token_cache": plan["cache_source"],
            "query_views": len(plan["starts"]),
            "candidate_prefix_windows": len(pool),
            "selected_pool_refs": len(chosen),
            "selected_ref_series": len(source_ids),
            "selected_out_of_e20_refs_upper_bound": extra,
        }
        if plan["tok"] is None:
            miss_target += 1
        extra_view_estimate += extra
        rows.append(row)
        del plan
    pd.DataFrame(rows).to_csv(OUT / "preflight_coverage.csv", index=False)
    summary = {
        "n_pilot": len(rows),
        "target_cache_misses": miss_target,
        "candidate_window_reference_sum": int(sum(r["candidate_prefix_windows"] for r in rows)),
        "selected_reference_sum": int(sum(r["selected_pool_refs"] for r in rows)),
        "selected_out_of_e20_forward_upper_bound": int(extra_view_estimate),
        "quota_forwards": 25000,
        "input_hashes": {
            str(MANIFEST): sha_file(MANIFEST),
            str(SPLIT): sha_file(SPLIT),
            str(E20_LIST): sha_file(E20_LIST),
        },
        "label_fields_read": False,
        "scores_read_or_written": False,
    }
    (OUT / "preflight_coverage.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main() -> None:
    if "--preflight" in sys.argv:
        run_preflight()
        return
    if "--run" not in sys.argv:
        raise SystemExit("Use --preflight or --run")

    started = time.time()
    SCORES.mkdir(parents=True, exist_ok=True)
    AGENT_CACHE.mkdir(parents=True, exist_ok=True)
    targets, deva, crop_map = target_rows()
    e20_frame = pd.read_csv(E20_LIST)
    e20_ids = {str(name) + ".csv" for name in e20_frame["name"]}
    length_cache: dict[str, int] = {}
    info_rows = []
    ref_rows = []
    for index, target in targets.iterrows():
        info, audit, fallback_info = score_target(
            target, deva, crop_map, e20_ids, length_cache
        )
        info_rows.append(fallback_info)
        for row in audit:
            row["target_series_id"] = str(target["series_id"])
            row["target_group_id"] = str(target["group_id"])
            row["target_group_family"] = str(target["group_family"])
            row["target_fallback"] = not bool(target["has_external_group"])
            ref_rows.append(row)
        print(json.dumps({
            "i": index + 1,
            "series_id": target["series_id"],
            "status": fallback_info["status"],
            "n_pool_windows": fallback_info.get("n_pool_windows"),
            "n_actual_refs": fallback_info.get("n_actual_refs"),
            "new_forwards": fallback_info.get("new_forwards"),
        }), flush=True)
        pd.DataFrame(info_rows).to_csv(OUT / "series_run_manifest.csv", index=False)
        pd.DataFrame(ref_rows).to_csv(RREF, index=False)

    import torch
    try:
        import scipy
        scipy_version = scipy.__version__
    except Exception:
        scipy_version = "unknown"
    manifest = {
        "agent": "S4_POP",
        "status": "scores_written_label_free",
        "utc_started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        "wall_seconds": round(time.time() - started, 3),
        "n_targets": len(targets),
        "n_ok": sum(row.get("status") == "ok" for row in info_rows),
        "n_forward_agent": int(sum(row.get("new_forwards", 0) or 0 for row in info_rows)),
        "device": lab.DEVICE,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy_version,
        "torch": torch.__version__,
        "r_max": R,
        "window": W,
        "stride": STRIDE,
        "pcw_lambda": LAM,
        "pcw_stats_source": "external_reference_bank_only; self query tokens for fallback",
        "input_sha256": {
            str(MANIFEST): sha_file(MANIFEST),
            str(SPLIT): sha_file(SPLIT),
            str(E20_LIST): sha_file(E20_LIST),
            str(HERE / "pop_runner.py"): sha_file(HERE / "pop_runner.py"),
            str(HERE / "lab.py"): sha_file(HERE / "lab.py"),
        },
        "labels_read": False,
        "metric_outputs_read": False,
    }
    (OUT / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
