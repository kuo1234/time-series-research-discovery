#!/usr/bin/env python3
"""Label-free synthetic-injection selector pilot for Stage 4 (DEV-A only).

Selection phase reads series values but not labels or any label-derived scores.
Only after all proxy-based choices are checkpointed does evaluation read labels
and score the four fixed arms on the original series.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")
os.environ.setdefault("NUMBA_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

OUT = Path(
    "/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/"
    "stage4/agents/S4_SELECT"
)
MAIN = Path(
    "/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/"
    "stage4/agents/S4_MAIN"
)
LIST = MAIN / "e18_list.csv"
E18_BASELINE = MAIN / "e18_split_all.csv"
DATA = Path(
    "/private/tmp/claude-501/-Users-kuo-Desktop-code-time-series-research-discovery/"
    "5fb41114-37c0-41ee-8ecd-4fa51445ddbd/scratchpad/data/tsbadu/TSB-AD-U"
)
SCRATCH_CACHE = Path(
    "/private/tmp/claude-501/-Users-kuo-Desktop-code-time-series-research-discovery/"
    "5fb41114-37c0-41ee-8ecd-4fa51445ddbd/scratchpad/main/cache"
)
SEED = 202712080401
M = 6
W = 240
STRIDE = 60
R = 400
LAMBDA = 0.1
FORWARD_BUDGET = 120000
ARMS = ("RAW_k3", "RAW_x30", "PCW_k3", "PCW_x30")
INJECTION_TYPES = ("spike", "level_shift", "noise_burst", "time_warp", "scale_half", "flat")
INJECTION_CSV = OUT / "s4_select_injections.csv"
PROXY_CSV = OUT / "s4_select_proxy.csv"
BASELINE_CSV = OUT / "s4_select_baseline_evaluation.csv"
PER_SERIES_CSV = OUT / "s4_select_per_series.csv"
LEDGER = OUT / "s4_select_ledger.jsonl"
REPORT = OUT / "S4_SELECT_REPORT.md"

sys.path.insert(0, str(MAIN))
import lab  # noqa: E402
from e3_whiten_mech import zca  # noqa: E402


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_array(a: np.ndarray) -> str:
    return sha_bytes(np.ascontiguousarray(a).view(np.uint8).tobytes())


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        f.flush()


def log_compute(purpose: str, n_forward: int, seconds: float, inputs_sha: str, status="ok") -> None:
    append_jsonl(
        LEDGER,
        {
            "agent": "S4_SELECT",
            "utc": utc_now(),
            "purpose": purpose,
            "n_forward": int(n_forward),
            "gpu_seconds": round(float(seconds), 3),
            "device": "mps" if _mps_available() else "cpu",
            "code_sha256": sha_file(Path(__file__)),
            "inputs_sha256": inputs_sha,
            "status": status,
        },
    )


def _mps_available() -> bool:
    import torch

    return bool(torch.backends.mps.is_available())


def input_data(name: str, crop: bool) -> np.ndarray:
    d = pd.read_csv(DATA / f"{name}.csv", usecols=["Data"])
    x = d["Data"].to_numpy(dtype=np.float64)
    return x[:40000] if crop else x


def input_labels(name: str, crop: bool) -> np.ndarray:
    # Deliberately called only after the label-free selector has finished.
    d = pd.read_csv(DATA / f"{name}.csv", usecols=["Label"])
    y = d["Label"].to_numpy(dtype=np.int8)
    return y[:40000] if crop else y


def base_images(z: np.ndarray, starts: np.ndarray) -> np.ndarray:
    return np.stack([lab.draw(z[int(s) : int(s) + W]) for s in starts]).astype(np.uint8)


def _encode(imgs: np.ndarray, purpose: str) -> np.ndarray:
    import torch

    already_used = _ledger_forward_total()
    if already_used + len(imgs) > FORWARD_BUDGET:
        raise RuntimeError(
            f"Forward budget guard: {already_used}+{len(imgs)} > {FORWARD_BUDGET}"
        )
    t0 = time.perf_counter()
    enc = lab.enc()
    out = enc.tokens(imgs, layers=(12,))
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
    arr = (
        out[12]
        .detach()
        .float()
        .cpu()
        .numpy()
        .reshape(len(imgs), 225, -1)
        .astype(np.float16)
    )
    seconds = time.perf_counter() - t0
    log_compute(purpose, len(imgs), seconds, sha_array(imgs))
    return arr


def get_base_tokens(imgs: np.ndarray, name: str) -> np.ndarray:
    """Read an existing immutable S4_MAIN image-token cache or encode on MPS."""
    key = f"{lab._sha(imgs)[:24]}_12"
    cache_file = SCRATCH_CACHE / f"tok_{key}.npz"
    if cache_file.exists():
        with np.load(cache_file, allow_pickle=False) as z:
            if "L12" in z.files:
                tok = z["L12"]
                if tok.shape[:2] == (len(imgs), 225):
                    return tok
    return _encode(imgs, f"S4_SELECT baseline layer-12 tokens: {name}")


def _robust_scale(z: np.ndarray) -> float:
    med = np.median(z)
    scale = 1.4826 * np.median(np.abs(z - med))
    if not np.isfinite(scale) or scale < 1e-8:
        q25, q75 = np.quantile(z, (0.25, 0.75))
        scale = (q75 - q25) / 1.349
    if not np.isfinite(scale) or scale < 1e-8:
        scale = float(np.std(z))
    return max(float(scale), 1e-6)


def _inject(
    z: np.ndarray,
    kind: str,
    start: int,
    length: int,
    scale: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Inject into the fixed Own-normalized signal domain, retaining [0,1]."""
    out = z.copy()
    end = start + length
    seg = out[start:end].copy()
    if kind == "spike":
        v = float(seg[0])
        # Use the side with more room, then clip to the original normalized range.
        sign = 1.0 if (1.0 - v) >= v else -1.0
        seg[0] = np.clip(v + sign * 4.0 * scale, 0.0, 1.0)
    elif kind == "level_shift":
        amp = 3.0 * scale
        room_up = np.minimum(1.0 - seg, amp).sum()
        room_down = np.minimum(seg, amp).sum()
        sign = 1.0 if room_up >= room_down else -1.0
        seg = np.clip(seg + sign * amp, 0.0, 1.0)
    elif kind == "noise_burst":
        seg = np.clip(seg + rng.normal(0.0, 3.0 * scale, size=length), 0.0, 1.0)
    elif kind == "time_warp":
        stretched_n = max(length + 1, int(np.ceil(1.3 * length)))
        stretched = np.interp(
            np.linspace(0.0, length - 1.0, stretched_n),
            np.arange(length, dtype=float),
            seg,
        )
        left = (stretched_n - length) // 2
        seg = stretched[left : left + length]
    elif kind == "scale_half":
        med = float(np.median(seg))
        seg = med + 0.5 * (seg - med)
    elif kind == "flat":
        seg[:] = float(np.median(seg))
    else:
        raise ValueError(f"Unknown injection type: {kind}")
    out[start:end] = np.clip(seg, 0.0, 1.0)
    return out


def _series_seed(name: str) -> tuple[int, int]:
    name_word = int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:4], "little")
    ss = np.random.SeedSequence([SEED, name_word])
    return name_word, int(ss.generate_state(1, dtype=np.uint32)[0])


def _rep_rng(name_word: int, rep: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([SEED, name_word, int(rep)]))


def _duration(kind: str, period: int, period_found: bool, max_len: int) -> int:
    if kind == "spike":
        return 1
    if kind == "level_shift":
        d = period if period_found else 60
    elif kind == "noise_burst":
        d = 60
    else:
        d = period
    return max(1, min(int(d), int(max_len)))


def _pcw(tok: np.ndarray) -> np.ndarray:
    # Match e8_pw_design.pw (full per-sequence covariance, shrinkage lambda=.1).
    n, npos, dim = tok.shape
    z = tok.astype(np.float64)
    zc = (z - z.mean(0, keepdims=True)).reshape(-1, dim)
    mu, wmat = zca(zc, LAMBDA)
    return ((zc - mu) @ wmat).reshape(n, npos, dim).astype(np.float32)


def _stats(features: np.ndarray, starts: np.ndarray, refs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OEWK reference-window cross-position distance; return k3 and mean lowest 30%."""
    import torch
    import torch.nn.functional as F

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    # float16 cache values are exactly representable as float32; normalize exactly as lab.py.
    zq = F.normalize(torch.from_numpy(np.asarray(features, dtype=np.float32)).to(device), dim=-1)
    zr = F.normalize(torch.from_numpy(np.asarray(features[refs], dtype=np.float32)).to(device), dim=-1)
    n, npos, dim = zq.shape
    m = zr.shape[0]
    if m < 3:
        raise ValueError(f"OEWK k3 requires at least 3 references; got {m}")
    flat = zr.reshape(m * npos, dim)
    allowed_np = np.abs(starts[:, None] - starts[refs][None, :]) >= W
    allowed = torch.as_tensor(allowed_np, dtype=torch.bool, device=device)
    max_count = int(allowed_np.sum(1).max())
    max_kk = max(1, int(math.ceil(0.30 * max_count)))
    kmax = min(m, max(3, max_kk))
    kk_np = np.maximum(1, np.ceil(0.30 * allowed_np.sum(1)).astype(np.int64))
    all_k3, all_x30 = [], []
    with torch.inference_mode():
        # Four query windows per block bounds peak unified memory below the 8 GB/process cap.
        for q0 in range(0, n, 4):
            q1 = min(n, q0 + 4)
            q = zq[q0:q1]
            sim = (q.reshape(-1, dim) @ flat.T).view(q1 - q0, npos, m, npos).amax(3)
            dist = 0.5 * (1.0 - sim)
            dist = dist.masked_fill(~allowed[q0:q1, None, :], float("inf"))
            vals = torch.topk(dist, kmax, dim=2, largest=False, sorted=True).values
            k3 = vals[..., 2]
            kk = torch.as_tensor(kk_np[q0:q1], dtype=torch.float32, device=device)
            rank = torch.arange(kmax, device=device)[None, None, :]
            selected = (rank < kk[:, None, None]).to(vals.dtype)
            finite_vals = torch.where(torch.isfinite(vals), vals, torch.zeros_like(vals))
            x30 = (finite_vals * selected).sum(2) / kk[:, None]
            all_k3.append(k3)
            all_x30.append(x30)
    gk3 = torch.cat(all_k3, dim=0).detach().cpu().numpy()
    gx30 = torch.cat(all_x30, dim=0).detach().cpu().numpy()
    del zq, zr, flat, allowed, all_k3, all_x30
    if device == "mps":
        torch.mps.empty_cache()
    return gk3, gx30


def _score_pair(features: np.ndarray, starts: np.ndarray, refs: np.ndarray, T: int):
    gk3, gx30 = _stats(features, starts, refs)
    s_k3 = lab.readout(gk3, starts, T, W)
    s_x30 = lab.readout(gx30, starts, T, W)
    del gk3, gx30
    return s_k3, s_x30


def _auc_pr(scores: np.ndarray, start: int, length: int) -> float:
    from sklearn.metrics import average_precision_score

    y = np.zeros(len(scores), dtype=np.uint8)
    y[start : start + length] = 1
    return float(average_precision_score(y, scores))


def _load_checkpoint(path: Path, keys: tuple[str, ...]) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=list(keys))
    d = pd.read_csv(path)
    if d.empty:
        return pd.DataFrame(columns=list(keys))
    return d


def _write_frame(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def run_selection(lst: pd.DataFrame) -> pd.DataFrame:
    """Label-free only. Does not load e18 metrics and reads only Data columns."""
    done_long = _load_checkpoint(INJECTION_CSV, ("series", "replicate"))
    done_keys = set(zip(done_long.get("series", []), done_long.get("replicate", [])))
    long_rows = done_long.to_dict("records")
    proxy_rows = []
    for _, row in lst.iterrows():
        name, group, src = str(row["name"]), str(row["group_id"]), str(row["src"])
        crop = str(row["crop"]).lower() in ("true", "1")
        existing = [r for r in long_rows if r["series"] == name]
        if len(existing) == M:
            records = sorted(existing, key=lambda r: int(r["replicate"]))
            proxy_rows.append(_proxy_summary(name, group, src, records))
            continue

        x = input_data(name, crop)
        data_sha = sha_array(x)
        z = lab.own(x)
        T = len(z)
        starts = lab.starts_of(T, W, STRIDE)
        imgs0 = base_images(z, starts)
        tok0 = get_base_tokens(imgs0, name)
        if tok0.shape != (len(starts), 225, 896):
            raise ValueError(f"Unexpected layer-12 token shape for {name}: {tok0.shape}")
        acf_period = int(lab.period_acf(x))
        period_found = acf_period > 1
        period = acf_period if period_found else 120
        max_len = T - 2 * W
        if max_len < 1:
            raise ValueError(f"{name}: T={T} cannot satisfy 240-point edge guards")
        scale = _robust_scale(z)
        name_word, series_seed = _series_seed(name)
        refs = (
            np.arange(len(starts))
            if len(starts) <= R
            else np.unique(np.linspace(0, len(starts) - 1, R).round().astype(int))
        )

        for rep, kind in enumerate(INJECTION_TYPES, start=1):
            if (name, rep) in done_keys:
                continue
            rng = _rep_rng(name_word, rep)
            length = _duration(kind, period, period_found, max_len)
            high = T - W - length + 1
            if high <= W:
                raise ValueError(f"{name}: no valid random injection location for len={length}, T={T}")
            start = int(rng.integers(W, high))
            z1 = _inject(z, kind, start, length, scale, rng)
            changed_views = np.flatnonzero(
                (starts < start + length) & (starts + W > start)
            )
            changed_imgs = []
            changed_indices = []
            for j in changed_views:
                im = lab.draw(z1[int(starts[j]) : int(starts[j]) + W]).astype(np.uint8)
                if not np.array_equal(im, imgs0[j]):
                    changed_imgs.append(im)
                    changed_indices.append(int(j))
            tok = tok0.astype(np.float32)
            if changed_imgs:
                encoded = _encode(
                    np.stack(changed_imgs),
                    f"S4_SELECT injected {kind} layer-12 tokens: {name} rep{rep}",
                )
                tok[np.asarray(changed_indices)] = encoded.astype(np.float32)

            t0 = time.perf_counter()
            raw_k3, raw_x30 = _score_pair(tok, starts, refs, T)
            pw = _pcw(tok)
            pcw_k3, pcw_x30 = _score_pair(pw, starts, refs, T)
            values = {
                "RAW_k3_AUPRC": _auc_pr(raw_k3, start, length),
                "RAW_x30_AUPRC": _auc_pr(raw_x30, start, length),
                "PCW_k3_AUPRC": _auc_pr(pcw_k3, start, length),
                "PCW_x30_AUPRC": _auc_pr(pcw_x30, start, length),
            }
            # Keep score arrays until all four proxy AUPRCs have been computed.
            score_seconds = time.perf_counter() - t0
            log_compute(
                f"S4_SELECT label-free scoring {kind}: {name} rep{rep}",
                0,
                score_seconds,
                data_sha,
            )
            rec = {
                "series": name,
                "group": group,
                "src": src,
                "T": T,
                "data_sha256": data_sha,
                "series_seed": series_seed,
                "replicate": rep,
                "injection_type": kind,
                "period_acf": acf_period,
                "period_used": period,
                "period_found": int(period_found),
                "robust_scale_own": scale,
                "injection_start": start,
                "injection_end_exclusive": start + length,
                "injection_length": length,
                "affected_views": len(changed_views),
                "n_forward": len(changed_imgs),
                **values,
            }
            long_rows.append(rec)
            done_keys.add((name, rep))
            _write_frame(INJECTION_CSV, pd.DataFrame(long_rows))
            print(
                f"proxy {len(done_keys)}/{len(lst) * M} {name} rep{rep} "
                f"n_forward={len(changed_imgs)} scores="
                + ",".join(f"{values[k]:.3f}" for k in values),
                flush=True,
            )
            del z1, tok, pw, pcw_k3, pcw_x30, raw_k3, raw_x30

        records = sorted(
            [r for r in long_rows if r["series"] == name],
            key=lambda r: int(r["replicate"]),
        )
        if len(records) == M:
            proxy_rows.append(_proxy_summary(name, group, src, records))
        del x, z, imgs0, tok0

    # Rebuild from the checkpoint so an interrupted run cannot omit completed series.
    all_long = pd.read_csv(INJECTION_CSV)
    for _, row in lst.iterrows():
        name = str(row["name"])
        records = all_long[all_long.series == name].sort_values("replicate").to_dict("records")
        if len(records) != M:
            raise RuntimeError(f"Incomplete label-free proxy results for {name}: {len(records)}/{M}")
        proxy_rows.append(
            _proxy_summary(name, str(row["group_id"]), str(row["src"]), records)
        )
    proxy = pd.DataFrame(proxy_rows).drop_duplicates("series", keep="last")
    proxy = proxy.set_index("series").loc[lst.name].reset_index()
    _write_frame(PROXY_CSV, proxy)
    return proxy


def _proxy_summary(name: str, group: str, src: str, records: list[dict]) -> dict:
    arm_values = {
        arm: float(np.mean([float(r[f"{arm}_AUPRC"]) for r in records]))
        for arm in ARMS
    }
    max_value = max(arm_values.values())
    selected = "RAW_k3" if arm_values["RAW_k3"] == max_value else next(
        arm for arm in ARMS if arm_values[arm] == max_value
    )
    row = {
        "series": name,
        "group": group,
        "src": src,
        "selected_setting": selected,
        "selection_rule": "argmax mean synthetic AUC-PR; exact ties -> RAW_k3",
        "n_injections": len(records),
        "mean_proxy_RAW_k3": arm_values["RAW_k3"],
        "mean_proxy_RAW_x30": arm_values["RAW_x30"],
        "mean_proxy_PCW_k3": arm_values["PCW_k3"],
        "mean_proxy_PCW_x30": arm_values["PCW_x30"],
        "proxy_winner_value": max_value,
        "proxy_seed": SEED,
    }
    for r in records:
        rep = int(r["replicate"])
        row[f"rep{rep}_type"] = r["injection_type"]
        for arm in ARMS:
            row[f"rep{rep}_{arm}_AUPRC"] = float(r[f"{arm}_AUPRC"])
    return row


def _baseline_images_and_tokens(name: str, crop: bool):
    x = input_data(name, crop)
    z = lab.own(x)
    starts = lab.starts_of(len(z), W, STRIDE)
    imgs = base_images(z, starts)
    tok = get_base_tokens(imgs, name).astype(np.float32)
    refs = (
        np.arange(len(starts))
        if len(starts) <= R
        else np.unique(np.linspace(0, len(starts) - 1, R).round().astype(int))
    )
    return x, z, starts, refs, tok


def run_baseline_evaluation(lst: pd.DataFrame, proxy: pd.DataFrame) -> pd.DataFrame:
    """After selection is fixed, read labels and compute original-series VUS-PR."""
    done = _load_checkpoint(BASELINE_CSV, ("series",))
    completed = set(done.get("series", []))
    rows = done.to_dict("records")
    selected = proxy.set_index("series")["selected_setting"].to_dict()
    for _, row in lst.iterrows():
        name, group, src = str(row["name"]), str(row["group_id"]), str(row["src"])
        if name in completed:
            continue
        crop = str(row["crop"]).lower() in ("true", "1")
        x, z, starts, refs, tok = _baseline_images_and_tokens(name, crop)
        T = len(z)
        t0 = time.perf_counter()
        raw_k3, raw_x30 = _score_pair(tok, starts, refs, T)
        pcw = _pcw(tok)
        pcw_k3, pcw_x30 = _score_pair(pcw, starts, refs, T)
        # Selection is already fixed in proxy.csv before this label load.
        y = input_labels(name, crop)
        if len(y) != T:
            raise ValueError(f"{name}: label/data length mismatch {len(y)} != {T}")
        score_map = {
            "RAW_k3": raw_k3,
            "RAW_x30": raw_x30,
            "PCW_k3": pcw_k3,
            "PCW_x30": pcw_x30,
        }
        metrics = {arm: lab.vus_pr(score_map[arm], y) for arm in ARMS}
        oracle = "RAW_k3" if metrics["RAW_k3"] == max(metrics.values()) else next(
            arm for arm in ARMS if metrics[arm] == max(metrics.values())
        )
        chosen = selected[name]
        result = {
            "series": name,
            "group": group,
            "src": src,
            "T": T,
            "selected_setting": chosen,
            "selected_VUS_PR": metrics[chosen],
            "oracle_setting": oracle,
            "oracle_VUS_PR": metrics[oracle],
            "oracle_regret": metrics[oracle] - metrics[chosen],
            "selection_matches_oracle": int(chosen == oracle),
            "positive_points": int(y.sum()),
            **{f"{arm}_VUS_PR": metrics[arm] for arm in ARMS},
        }
        rows.append(result)
        completed.add(name)
        _write_frame(BASELINE_CSV, pd.DataFrame(rows))
        log_compute(
            f"S4_SELECT post-selection baseline VUS scoring: {name}",
            0,
            time.perf_counter() - t0,
            sha_array(x),
        )
        print(
            f"eval {len(completed)}/{len(lst)} {name} select={chosen} "
            f"VUS={metrics[chosen]:.4f} oracle={oracle} ({metrics[oracle]:.4f})",
            flush=True,
        )
        del x, z, starts, refs, tok, pcw, y, score_map, raw_k3, raw_x30, pcw_k3, pcw_x30
    out = pd.read_csv(BASELINE_CSV)
    if len(out) != len(lst):
        raise RuntimeError(f"Incomplete baseline evaluation {len(out)}/{len(lst)}")
    return out


def _group_means(df: pd.DataFrame, group_col: str, value_col: str) -> pd.Series:
    return df.groupby(group_col)[value_col].mean()


def _cluster_bootstrap(
    frame: pd.DataFrame,
    value_cols: list[str],
    group_col: str = "group",
    n_boot: int = 10000,
    seed: int = SEED + 1,
) -> dict:
    """Equal-weight paired cluster bootstrap; group means are the resampling units."""
    grouped = frame.groupby(group_col)[value_cols].mean()
    groups = grouped.index.to_numpy()
    vals = grouped.to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(groups), size=(n_boot, len(groups)))
    sampled = vals[draws].mean(axis=1)
    ans = {}
    for j, col in enumerate(value_cols):
        point = float(vals[:, j].mean())
        lo, hi = np.quantile(sampled[:, j], [0.025, 0.975])
        ans[col] = {"mean": point, "ci_low": float(lo), "ci_high": float(hi)}
    return ans


def _paired_difference(
    frame: pd.DataFrame,
    left: str,
    right: str,
    group_col: str = "group",
    n_boot: int = 10000,
    seed: int = SEED + 2,
) -> dict:
    d = frame.assign(_diff=frame[left] - frame[right]).groupby(group_col)["_diff"].mean()
    vals = d.to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    samples = vals[draws].mean(axis=1)
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return {
        "mean_difference": float(vals.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "bootstrap_probability_difference_gt0": float((samples > 0).mean()),
        "n_groups": int(len(vals)),
    }


def _confusion(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.crosstab(
        pd.Categorical(frame.selected_setting, categories=ARMS),
        pd.Categorical(frame.oracle_setting, categories=ARMS),
        rownames=["selected"],
        colnames=["oracle"],
        dropna=False,
    ).reindex(index=ARMS, columns=ARMS, fill_value=0)


def _confusion_dict(frame: pd.DataFrame) -> dict:
    tab = _confusion(frame)
    return {str(i): {str(j): int(tab.loc[i, j]) for j in ARMS} for i in ARMS}


def _count_dict(s: pd.Series) -> dict:
    return {str(k): int(v) for k, v in s.items()}


def run_analysis(lst: pd.DataFrame, proxy: pd.DataFrame, eval_df: pd.DataFrame) -> dict:
    # The selection was fixed before this function first reads label-derived scores.
    df = proxy.merge(
        eval_df.drop(columns=["selected_setting", "group", "src", "T"]),
        on="series",
        validate="one_to_one",
    )
    meta = lst.rename(columns={"name": "series", "group_id": "group"})[
        ["series", "group", "src"]
    ]
    check = df[["series", "group", "src"]].merge(
        meta, on="series", suffixes=("", "_input"), validate="one_to_one"
    )
    if not (
        (check.group == check.group_input).all()
        and (check.src == check.src_input).all()
    ):
        raise ValueError("Input group/source metadata does not match E18 list")
    df.to_csv(PER_SERIES_CSV, index=False)

    fixed_cols = {arm: f"{arm}_VUS_PR" for arm in ARMS}
    df["SELECTED"] = df.selected_VUS_PR
    df["ORACLE"] = df.oracle_VUS_PR
    values = list(fixed_cols.values()) + ["SELECTED", "ORACLE"]
    overall_means = _cluster_bootstrap(df, values, seed=SEED + 11)
    strata = {
        "UCR": df[df.src == "E12_UCR"].copy(),
        "非 UCR": df[df.src == "E5_nonUCR"].copy(),
        "多事件": df[df.src == "E15_multi"].copy(),
    }
    group_results = {}
    for name, part in strata.items():
        if part.empty:
            continue
        cols = list(fixed_cols.values()) + ["SELECTED", "ORACLE"]
        bmeans = _cluster_bootstrap(part, cols, seed=SEED + 100 + len(group_results))
        best_col = max(
            fixed_cols.values(),
            key=lambda col: _group_means(part, "group", col).mean(),
        )
        paired = {
            arm: _paired_difference(
                part,
                "SELECTED",
                col,
                seed=SEED + 200 + len(group_results) * 10 + i,
            )
            for i, (arm, col) in enumerate(fixed_cols.items())
        }
        best_arm = next(arm for arm, col in fixed_cols.items() if col == best_col)
        paired["vs_best_fixed_point_estimate"] = {
            **_paired_difference(
                part, "SELECTED", best_col, seed=SEED + 300 + len(group_results)
            ),
            "best_fixed_setting": best_arm,
        }
        paired["vs_oracle"] = _paired_difference(
            part, "SELECTED", "ORACLE", seed=SEED + 400 + len(group_results)
        )
        group_results[name] = {
            "n_series": int(len(part)),
            "n_groups": int(part.group.nunique()),
            "means_bootstrap": bmeans,
            "paired_differences": paired,
            "best_fixed_by_point_estimate": best_arm,
            "selection_counts": _count_dict(part.selected_setting.value_counts().reindex(ARMS, fill_value=0)),
            "oracle_counts": _count_dict(part.oracle_setting.value_counts().reindex(ARMS, fill_value=0)),
            "confusion": _confusion_dict(part),
        }

    global_fixed_means = {arm: float(df[col].mean()) for arm, col in fixed_cols.items()}
    global_group_fixed_means = {
        arm: float(_group_means(df, "group", col).mean())
        for arm, col in fixed_cols.items()
    }
    global_best_fixed = max(global_group_fixed_means, key=global_group_fixed_means.get)
    global_paired = {
        arm: _paired_difference(
            df,
            "SELECTED",
            col,
            seed=SEED + 500 + i,
        )
        for i, (arm, col) in enumerate(fixed_cols.items())
    }
    global_paired["vs_best_fixed_point_estimate"] = {
        **_paired_difference(
            df, "SELECTED", fixed_cols[global_best_fixed], seed=SEED + 510
        ),
        "best_fixed_setting": global_best_fixed,
    }
    global_paired["vs_oracle"] = _paired_difference(
        df, "SELECTED", "ORACLE", seed=SEED + 511
    )

    # Parity check to the already-exposed E18 results; PCW here deliberately uses e8.pw.
    e18 = pd.read_csv(E18_BASELINE).set_index("series")
    parity = {}
    for arm in ARMS:
        col = f"{arm}|VUS_PR"
        delta = df.set_index("series")[f"{arm}_VUS_PR"] - e18.loc[df.series, col].to_numpy()
        parity[arm] = {
            "mean_abs_delta": float(np.mean(np.abs(delta))),
            "median_abs_delta": float(np.median(np.abs(delta))),
            "max_abs_delta": float(np.max(np.abs(delta))),
        }

    return {
        "overall": {
            "n_series": int(len(df)),
            "n_groups": int(df.group.nunique()),
            "means_bootstrap": overall_means,
            "fixed_means_series_weighted": global_fixed_means,
            "fixed_means_group_weighted": global_group_fixed_means,
            "best_fixed_by_group_weighted_mean": global_best_fixed,
            "paired_differences_group_bootstrap": global_paired,
            "selected_counts": _count_dict(df.selected_setting.value_counts().reindex(ARMS, fill_value=0)),
            "oracle_counts": _count_dict(df.oracle_setting.value_counts().reindex(ARMS, fill_value=0)),
            "confusion": _confusion_dict(df),
        },
        "strata": group_results,
        "e18_parity": parity,
        "per_series": df,
    }


def _fmt_metric(metric: dict) -> str:
    return f'{metric["mean"]:.4f} [{metric["ci_low"]:.4f}, {metric["ci_high"]:.4f}]'


def write_report(lst: pd.DataFrame, proxy: pd.DataFrame, analysis: dict) -> None:
    df = analysis["per_series"]
    overall = analysis["overall"]
    best_fixed = overall["best_fixed_by_group_weighted_mean"]
    diff = overall["paired_differences_group_bootstrap"]["vs_best_fixed_point_estimate"]
    if diff["mean_difference"] < 0:
        interpretation = (
            f"【推論】此 DEV-A pilot 中 selector 未勝過 group 等權最佳固定設定 "
            f"{best_fixed}（差值 {diff['mean_difference']:+.4f}，95% CI "
            f"[{diff['ci_low']:+.4f}, {diff['ci_high']:+.4f}]）；不支持以此規則取代固定設定。"
        )
    elif diff["ci_low"] > 0:
        interpretation = (
            f"【推論】此 DEV-A pilot 中 selector 高於 group 等權最佳固定設定 "
            f"{best_fixed}（差值 {diff['mean_difference']:+.4f}，95% CI "
            f"[{diff['ci_low']:+.4f}, {diff['ci_high']:+.4f}]）；仍非獨立確認證據。"
        )
    else:
        interpretation = (
            f"【推論】此 DEV-A pilot 的 selector 點估計高於最佳固定設定 {best_fixed}，"
            f"但 paired CI 包含 0（差值 {diff['mean_difference']:+.4f}，95% CI "
            f"[{diff['ci_low']:+.4f}, {diff['ci_high']:+.4f}]），沒有明確差異證據。"
        )
    lines = [
        "# S4_SELECT：每序列 label-free 度量選擇 pilot",
        "",
        f"- 【事實】資料：DEV-A 已曝光 153 序列、{df.group.nunique()} 個 group；選擇器使用 6 種固定型態合成注入。",
        f"- 【事實】模型：frozen OpenCLIP ViT-B-16-plus-240 layer 12；Own → 240/60 視窗 → OEWK；四設定為 RAW/PCW × k3/x30。",
        f"- 【事實】選擇器：每序列 6 份合成資料的 pseudo-label AUC-PR 平均最大者；平手選 RAW_k3。",
        f"- 【事實】本機 MPS 執行；新增 forward 總數 {_ledger_forward_total()}；上限 120,000。",
        "- 【事實】評估標籤只在全部 proxy 選擇完成後讀取；資料不是新確認集。",
        "- 【事實】主結果為 group 等權 paired bootstrap，10,000 次；逐序列結果在 `s4_select_per_series.csv`。",
        f"- {interpretation}",
        "- 【假說】合成注入的形態覆蓋與自然異常的貼近程度，可能決定 selector 是否可泛化；需新確認資料驗證。",
        "",
        "## 結果",
        "",
        "下表為 group 等權平均 VUS-PR 與 10,000 次 paired cluster-bootstrap percentile 95% CI。固定設定、選擇器、oracle 均逐序列同資料比較。",
        "",
        "| 分層 | 序列 | group | RAW_k3 | RAW_x30 | PCW_k3 | PCW_x30 | 選擇結果 | Oracle | 選擇器 vs 該層最佳固定（差值，95% CI） |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    strata_map = {
        "整體": df,
        **{
            n: df[df.src == src]
            for n, src in (("UCR", "E12_UCR"), ("非 UCR", "E5_nonUCR"), ("多事件", "E15_multi"))
        },
    }
    for idx, (name, part) in enumerate(strata_map.items()):
        if name == "整體":
            means = overall["means_bootstrap"]
            diff = overall["paired_differences_group_bootstrap"]["vs_best_fixed_point_estimate"]
            best_fixed = overall["best_fixed_by_group_weighted_mean"]
        else:
            r = analysis["strata"][name]
            means = r["means_bootstrap"]
            diff = r["paired_differences"]["vs_best_fixed_point_estimate"]
            best_fixed = r["best_fixed_by_point_estimate"]
        cells = [_fmt_metric(means[f"{arm}_VUS_PR"]) for arm in ARMS]
        cells += [_fmt_metric(means["SELECTED"]), _fmt_metric(means["ORACLE"])]
        dcell = (
            f'{best_fixed}: {diff["mean_difference"]:+.4f} '
            f'[{diff["ci_low"]:+.4f}, {diff["ci_high"]:+.4f}]'
        )
        lines.append(
            f"| {name} | {len(part)} | {part.group.nunique()} | "
            + " | ".join(cells)
            + f" | {dcell} |"
        )
    lines.extend(
        [
            "",
            "差值的 group paired bootstrap 另逐一比較四個固定設定，見 `s4_select_statistics.json`。點估計的「最佳固定」在同一 DEV-A 標籤上挑選，僅作描述性比較，不是未偏的確認性檢定。",
            "",
            "### 選擇混淆表（列＝selector，欄＝逐序列 oracle）",
            "",
            "| Selector \\ Oracle | RAW_k3 | RAW_x30 | PCW_k3 | PCW_x30 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    conf = _confusion(df)
    for arm in ARMS:
        lines.append("| " + arm + " | " + " | ".join(str(int(v)) for v in conf.loc[arm]) + " |")
    lines.extend(
        [
            "",
            "### 分層樣本與組別",
            "",
        ]
    )
    for name, r in analysis["strata"].items():
        lines.append(
            f"- {name}：{r['n_series']} 序列、{r['n_groups']} group；"
            f"selector 選擇數：{r['selection_counts']}；oracle 設定數：{r['oracle_counts']}。"
        )
    lines.extend(
        [
            "",
            "## 方法與可重現性",
            "",
            "- 六種依序注入：單點尖峰、水準偏移、60 點雜訊爆發、1.3 倍時間伸縮、振幅 ×0.5、平坦段。位置由每序列固定 seed 隨機抽取，起點至少距首尾各 240 點；週期用 `lab.period_acf`（前 20,000 點、首個 ACF 零交叉後最多搜尋 5,000 lag），估不到時週期型注入採 120 點、水準偏移採 60 點。若周期長於可用內段則裁到 `T−480`。",
            "- 固定幅度：robust 尺度為 Own 序列的 `1.4826×MAD`（退化時依序用 IQR/1.349、標準差）；尖峰幅度 4×尺度，往可用 headroom 較大的一側；水準偏移幅度 3×尺度、往總 headroom 較大的一側；雜訊爆發為標準差 3×尺度的高斯噪聲。時間伸縮先插值到 1.3 倍再置中裁回；縮放以片段中位數為中心乘 0.5；平坦段設為片段中位數。所有值限制在 `[0,1]`。",
            "- 為保持 Own 對所有版本不變，注入發生在原序列 Own 正規化後的 `[0,1]` 域，所有值裁限於原 min/max；只有像素影像不同的視窗才重新 encode，其他 layer-12 token 沿用原 token。這是本 pilot 的實作約定，不應誤稱為對「原始 raw 序列」重做 detrend 後完全等價。",
            "- PCW 每個合成版本都重新以全序列 token 擬合 per-position centering + ZCA（lambda=0.1），再計算 OEWK；k3 為第三小可用參考視窗距離，x30 為最小 30% 距離的平均。參考窗上限 400、重疊排除、點分數 readout 與 `S4_MAIN/lab.py` 相同。",
            "- Proxy 正例只有注入區間，其餘點（包含未知真實異常）均為負例；每份注入 AUC-PR 取六份平均後選設定。",
            "- TSB-AD VUS-PR 使用 `lab.vus_pr`，固定設定與 oracle 均由未注入原序列計算；group 為 `e18_list.csv` 的 `group_id`，bootstrap 在各 strata 中以 group 為 paired resampling unit。",
            "- 論文查證：Goswami et al., *Unsupervised Model Selection for Time-series Anomaly Detection*, ICLR 2023，arXiv:2210.01078v3，§3、§5.3–5.4、Appendix A.5。論文對多份序列副本一次注入 9 類之一；依 ACF 找週期，除尖峰外在週期起點注入，長度於 `[1,max_length]` 均勻抽樣；注入區間作 pseudo-positive、其他點作 pseudo-negative，以 pseudo-label 的 adjusted best F1 衡量各候選模型。作者報告沒有單一 surrogate 能跨資料集穩定最佳，而合成注入這一類整體優於預測誤差與中心性；MIM/robust Borda 與部分標註 selection 大致相當。論文也明示真實異常型態可能與注入不符、既有異常會被當負例。",
            "- 與該論文不同，本 pilot 固定六種注入類型各一份、在序列內部隨機放置（非週期起點）、固定 robust-scale 幅度/週期或 60 點長度，proxy 用 AUC-PR，直接逐序列 argmax，不做跨 proxy 的 rank aggregation。論文 §5.3 的五種注入代理（scale/noise/cutoff/contextual/speedup）是在先前用標籤做的初步比較後選出；因此本 pilot 僅受其 synthetic-injection surrogate 啟發，不是其 label-free 結果的重現。",
            "- 本結果只屬已曝光 DEV-A 的探索；沒有使用、解封或推論新的確認資料。",
            "",
            "### E18 parity 與解讀",
            "",
        ]
    )
    for arm, p in analysis["e18_parity"].items():
        lines.append(
            f"- {arm}：相對 `S4_MAIN/e18_split_all.csv` 的 VUS-PR 絕對差平均 "
            f"{p['mean_abs_delta']:.6g}、中位數 {p['median_abs_delta']:.6g}、最大 {p['max_abs_delta']:.6g}。"
        )
    lines.extend(
        [
            "",
            "RAW arms 應與 E18 同設定 parity；PCW 使用任務指定的完整全序列 `e8_pw_design.py::pw`，而 E18 對 token 數超過 100,000 的序列用固定隨機子樣本估計 covariance，因此 PCW 差異不一定為零。",
            "",
            "## 事實／推論／假說",
            "",
            "- 【事實】逐序列 selector 代理分數、被選臂、各注入位置與長度見 `s4_select_injections.csv`、`s4_select_proxy.csv`；真實標籤評估見 `s4_select_per_series.csv`。",
            "- 【事實】encoder forward 帳本、輸入資料雜湊與程式雜湊見 `s4_select_ledger.jsonl`；統計數值及 10,000 次 bootstrap seed 見 `s4_select_statistics.json`。",
            "- 【推論】依上表 selector 相對各固定臂與 oracle 的差值解讀；此 DEV-A 結果有選模/評估資料重用，不代表泛化能力。",
            "- 【假說】可用真實資料固定的無標籤形態診斷或少量多樣注入類型補足單一注入 proxy，但需另立預註冊確認實驗。",
            "",
            "## 輸入、版本與引用",
            "",
            f"- `e18_list.csv` SHA-256：`{sha_file(LIST)}`",
            f"- `e18_split_all.csv` SHA-256：`{sha_file(E18_BASELINE)}`",
            f"- `s4_select.py` SHA-256：`{sha_file(Path(__file__))}`",
            f"- 實際計分/選擇程式 SHA-256（帳本記錄）：`{', '.join(_ledger_code_hashes())}`；其後僅補充文獻做法與固定參數說明，沒有更動計分或選擇邏輯。",
            f"- CLIP 權重 SHA-256：`{sha_file(lab.WEIGHTS)}`",
            f"- Python `{platform.python_version()}`；torch `{_version('torch')}`；numpy `{np.__version__}`；scipy `{_version('scipy')}`；pandas `{pd.__version__}`；scikit-learn `{_version('scikit-learn')}`；open_clip `{_version('open_clip_torch')}`；裝置 `{'MPS' if _mps_available() else 'CPU'}`。",
            "- Goswami et al. (2023), https://arxiv.org/abs/2210.01078 ; ICLR poster: https://iclr.cc/virtual/2023/poster/11903",
            "",
        ]
    )
    REPORT.write_text("\n".join(lines), encoding="utf-8")

    stats = {
        "seed": SEED,
        "bootstrap_replicates": 10000,
        "bootstrap_group_unit": "group_id; paired; equal weight per group",
        "overall": {k: v for k, v in overall.items() if k != "confusion"},
        "strata": analysis["strata"],
        "e18_parity": analysis["e18_parity"],
        "source_counts": _count_dict(lst.src.value_counts()),
        "source_group_counts": _count_dict(lst.groupby("src").group_id.nunique()),
        "inputs_sha256": {
            "e18_list.csv": sha_file(LIST),
            "e18_split_all.csv": sha_file(E18_BASELINE),
            "dev_series_data_manifest": sha_bytes(
                json.dumps(
                    sorted(
                        set(
                            zip(
                                pd.read_csv(INJECTION_CSV).series.astype(str),
                                pd.read_csv(INJECTION_CSV).data_sha256.astype(str),
                            )
                        )
                    ),
                    separators=(",", ":"),
                ).encode("utf-8")
            ),
            "clip_weights": sha_file(lab.WEIGHTS),
        },
        "outputs_sha256": {
            "s4_select_proxy.csv": sha_file(PROXY_CSV),
            "s4_select_injections.csv": sha_file(INJECTION_CSV),
            "s4_select_per_series.csv": sha_file(PER_SERIES_CSV),
            "s4_select_baseline_evaluation.csv": sha_file(BASELINE_CSV),
        },
        "code_sha256": sha_file(Path(__file__)),
        "compute_code_sha256_from_ledger": _ledger_code_hashes(),
        "versions": {
            "python": platform.python_version(),
            "torch": _version("torch"),
            "numpy": np.__version__,
            "scipy": _version("scipy"),
            "pandas": pd.__version__,
            "scikit-learn": _version("scikit-learn"),
            "open_clip_torch": _version("open_clip_torch"),
        },
    }
    (OUT / "s4_select_statistics.json").write_text(
        json.dumps(stats, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8"
    )


def _version(pkg: str) -> str:
    try:
        return importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _ledger_forward_total() -> int:
    if not LEDGER.exists():
        return 0
    total = 0
    for line in LEDGER.read_text(encoding="utf-8").splitlines():
        if line.strip():
            total += int(json.loads(line)["n_forward"])
    return total


def _ledger_code_hashes() -> list[str]:
    if not LEDGER.exists():
        return []
    return sorted(
        {
            str(json.loads(line)["code_sha256"])
            for line in LEDGER.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lst = pd.read_csv(LIST)
    if len(lst) != 153:
        raise ValueError(f"Expected 153 DEV-A rows from e18_list.csv, got {len(lst)}")
    if not {"name", "group_id", "src", "crop"}.issubset(lst.columns):
        raise ValueError(f"Unexpected e18_list.csv schema: {lst.columns.tolist()}")

    proxy = run_selection(lst)
    # No access to labels or label-derived score CSV before the proxy result is complete.
    eval_df = run_baseline_evaluation(lst, proxy)
    analysis = run_analysis(lst, proxy, eval_df)
    write_report(lst, proxy, analysis)
    total_forward = sum(
        int(json.loads(line)["n_forward"])
        for line in LEDGER.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    if total_forward > 120000:
        raise RuntimeError(f"Forward budget exceeded: {total_forward} > 120000")
    print(
        f"complete: series={len(lst)} groups={analysis['overall']['n_groups']} "
        f"forward={total_forward} report={REPORT}",
        flush=True,
    )


if __name__ == "__main__":
    main()
