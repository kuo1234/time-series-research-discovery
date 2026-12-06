#!/usr/bin/env python3
"""Frozen S4_ONLINE experiment runner; runs on the shared DGX GPU slot."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.home() / "core2612/S4_ONLINE"
TOKEN_DIR = ROOT / "tokens"
SCORE_DIR = ROOT / "scores"
SCRATCH_DIR = ROOT / "scratch"
SAMPLE_FILE = ROOT / "sample_manifest.csv"
TOY_FILE = ROOT / "toy_sources.csv"
MANIFEST = Path.home() / "core2612/S4_BENCH/data/dev_series_v1.csv"
DATA_DIR = Path.home() / "core2612/S4_BENCH/data/series"
UPSTREAM = Path.home() / "core2612/S4_BENCH/code/upstream/src"
WEIGHTS = Path.home() / ".claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
REMOTE_LEDGER = Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl"
AGENT_LEDGER = ROOT / "agent_ledger.jsonl"

W, STRIDE, MARKER, X_RARITY = 240, 60, 0.1, 0.30
LAMBDA, HALF_LIFE, HARD_CAP, DECAY_CAP = 0.1, 200.0, 200, 400
GATE_HISTORY, GATE_Q, GATE_MIN_HISTORY = 8, 0.75, 20
GATE_R_QUANTILE, GATE_THRESHOLD_QUANTILE = 0.95, 0.99
DRIFT_THRESHOLD, BOOTSTRAP_SEED, BOOTSTRAP_REPS = 0.05, 202712070102, 10000
FORWARD_CAP = 150000
DEVICE = "cuda"
METHODS = (
    "OFF_X_k3", "OFF_PCW_k3", "OFF_PCW_x30",
    "ON_K0", "ON_K1", "ON_M1", "ON_M23", "ON_FULL",
    "ON_K1_raw", "ON_FULL_raw",
)
COMPARISONS = (
    ("ON_FULL", "ON_K1"),
    ("ON_M1", "ON_K1"),
    ("ON_M23", "ON_K1"),
    ("ON_FULL", "ON_K0"),
    ("OFF_X_k3", "ON_FULL"),
    ("OFF_PCW_k3", "ON_FULL"),
    ("OFF_PCW_x30", "ON_FULL"),
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "dependencies"))
import s4_vit4ts as vit  # noqa: E402


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def jsonl_append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row, sort_keys=True, default=str) + "\n")


def start_gpu_runtime(torch) -> dict:
    free = subprocess.check_output(["free", "-g"], text=True)
    available = None
    for line in free.splitlines():
        fields = line.split()
        if fields and fields[0] == "Mem:":
            available = int(fields[6])
            break
    if available is None or available < 20:
        raise RuntimeError(f"GPU start prohibited: available memory is {available} GiB")

    gpu_output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
        text=True,
    )
    ps_output = subprocess.check_output(
        ["ps", "-eo", "pid=,comm=,args="], text=True
    )
    if "vllm" in ps_output.lower() or "vllm" in gpu_output.lower():
        raise RuntimeError("vLLM detected; do not start under the 0.08 memory policy")
    pids = {
        line.split(",", 1)[0].strip()
        for line in gpu_output.splitlines()
        if "," in line and line.split(",", 1)[0].strip().isdigit()
    }
    if len(pids) >= 6:
        raise RuntimeError(f"GPU process limit reached ({len(pids)} active)")
    bench_gpu = 0
    for pid in pids:
        try:
            command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(
                b"\0", b" "
            ).decode(errors="replace")
        except OSError:
            command = ""
        if "/core2612/S4_BENCH/" in command and "python" in command:
            bench_gpu += 1
    torch.cuda.set_per_process_memory_fraction(0.08)
    torch.manual_seed(202712070101)
    np.random.seed(202712070101 % (2**32))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    return {
        "available_gib_at_start": available,
        "gpu_processes_before_start": len(pids),
        "s4_bench_gpu_processes_before_start": bench_gpu,
        "vllm_present": False,
        "memory_fraction": 0.08,
        "device_name": torch.cuda.get_device_name(0),
    }


def starts_of(length: int) -> np.ndarray:
    if length < W:
        return np.empty(0, dtype=np.int64)
    starts = list(range(0, length - W + 1, STRIDE))
    if starts[-1] + W < length:
        starts.append(length - W)
    return np.asarray(starts, dtype=np.int64)


def record_key(series_id: str) -> str:
    return hashlib.sha256(series_id.encode()).hexdigest()[:24]


def tsbad_record(series_id: str) -> dict:
    path = DATA_DIR / f"{record_key(series_id)}.npz"
    if not path.exists():
        path = DATA_DIR / record_key(series_id) / "series.npz"
    if not path.exists():
        raise FileNotFoundError(f"DEV-A record missing: {series_id}")
    rec = vit.load_series(path)
    if str(rec["id"].item()) != series_id:
        raise RuntimeError(f"record id mismatch in {path}")
    return rec


def render_and_encode_one(
    rec: dict, series_id: str, x: np.ndarray, starts: np.ndarray,
    preprocess, draw_image, model, torch, code_sha: str,
) -> tuple[Path, str, int, float]:
    key = record_key(series_id)
    token_path = TOKEN_DIR / f"{key}.npy"
    image_hash = ""
    if token_path.exists():
        existing = np.load(token_path, mmap_mode="r")
        if existing.shape != (len(starts), 225, 896):
            raise RuntimeError(f"cached token shape mismatch: {token_path}")
        return token_path, "cached", 0, 0.0

    TOKEN_DIR.mkdir(parents=True, exist_ok=True)
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    z = np.asarray(preprocess(np.asarray(x, dtype=float)), dtype=np.float64)
    images_path = SCRATCH_DIR / f"{key}_images.npy"
    images = np.lib.format.open_memmap(
        images_path, mode="w+", dtype=np.float32, shape=(len(starts), 3, W, W)
    )
    params = ("-", 1, "*", MARKER, "black", (0, 1))
    for i, start in enumerate(starts):
        image, _ = draw_image(
            series_id="s4_online", save_path=".", time_series=z[start:start + W],
            time_points=np.arange(start, start + W, dtype=np.float64),
            override=True, save_image=False, image_size=(W, W), dpi=100,
            plot_params=params, transform_type="line",
        )
        if image.shape != (3, W, W):
            raise RuntimeError(f"unexpected rendered image shape {image.shape}")
        images[i] = np.asarray(image, dtype=np.float32)
    images.flush()
    image_hash = vit.array_sha256(images)

    partial = token_path.with_suffix(".partial.npy")
    tokens = np.lib.format.open_memmap(
        partial, mode="w+", dtype=np.float16, shape=(len(starts), 225, 896)
    )
    batch = 32
    forwards = 0
    start = time.perf_counter()
    try:
        with torch.no_grad():
            for i in range(0, len(starts), batch):
                j = min(i + batch, len(starts))
                pixels = np.array(images[i:j], dtype=np.float32, copy=True)
                tensor = torch.from_numpy(pixels).to(DEVICE, dtype=torch.float32)
                forwards += len(tensor)
                _l, _m, p, _aux, _lm, _mm = model.encode_image(tensor, 16)
                tokens[i:j] = p.squeeze(2).detach().float().cpu().numpy().astype(np.float16)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        tokens.flush()
        del tokens
        partial.replace(token_path)
        entry = {
            "agent": "S4_ONLINE",
            "utc": utc_now(),
            "purpose": f"layer12_P encode {series_id}",
            "n_forward": int(forwards),
            "gpu_seconds": round(elapsed, 3),
            "device": torch.cuda.get_device_name(0),
            "code_sha256": code_sha,
            "inputs_sha256": image_hash,
            "status": "ok",
        }
        jsonl_append(REMOTE_LEDGER, entry)
        jsonl_append(AGENT_LEDGER, entry)
        del images
        images_path.unlink(missing_ok=True)
        return token_path, image_hash, forwards, elapsed
    except BaseException:
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        elapsed = time.perf_counter() - start
        entry = {
            "agent": "S4_ONLINE", "utc": utc_now(),
            "purpose": f"layer12_P encode failed {series_id}",
            "n_forward": int(forwards), "gpu_seconds": round(elapsed, 3),
            "device": torch.cuda.get_device_name(0), "code_sha256": code_sha,
            "inputs_sha256": image_hash, "status": "failed",
        }
        jsonl_append(REMOTE_LEDGER, entry)
        jsonl_append(AGENT_LEDGER, entry)
        raise


def fit_pcw(tokens: np.ndarray, ids: list[int], weights: np.ndarray, torch):
    """Weighted per-position centring plus pooled shrinkage-ZCA."""
    raw_np = np.asarray(tokens[ids], dtype=np.float32)
    raw = torch.from_numpy(raw_np).to(DEVICE)
    w = torch.as_tensor(weights, dtype=torch.float32, device=DEVICE)
    wsum = w.sum().clamp_min(1e-12)
    pos_mean = (raw * w[:, None, None]).sum(dim=0) / wsum
    centered = raw - pos_mean[None, :, :]
    flat = centered.reshape(-1, centered.shape[-1])
    expanded_w = w.repeat_interleave(centered.shape[1])
    cov = flat.T @ (flat * expanded_w[:, None])
    cov = cov / (centered.shape[1] * wsum)
    trace = torch.trace(cov)
    shrunk = (1.0 - LAMBDA) * cov
    shrunk.diagonal().add_(LAMBDA * trace / cov.shape[0])
    vals, vecs = torch.linalg.eigh(shrunk.double())
    floor = max(1e-12, float(vals[-1].item()) * 1e-8)
    invsqrt = ((vecs * vals.clamp_min(floor).rsqrt()[None, :]) @ vecs.T).float()
    del raw, centered, flat, expanded_w, cov, shrunk, vals, vecs
    return pos_mean, invsqrt


def transform_views(tokens: np.ndarray, ids: list[int], pos_mean, invsqrt, torch):
    out: dict[int, np.ndarray] = {}
    for i in range(0, len(ids), 8):
        chunk_ids = ids[i:i + 8]
        raw = torch.from_numpy(np.asarray(tokens[chunk_ids], dtype=np.float32)).to(DEVICE)
        transformed = (raw - pos_mean[None, :, :]) @ invsqrt
        arr = transformed.detach().cpu().numpy().astype(np.float16)
        for j, wid in enumerate(chunk_ids):
            out[int(wid)] = arr[j]
        del raw, transformed
    return out


def offline_pcw(tokens: np.ndarray, torch):
    ids = list(range(len(tokens)))
    return fit_pcw(tokens, ids, np.ones(len(ids), dtype=np.float32), torch)


def dist_grid(
    query, ref_tokens, ref_ids: list[int], q_start: int, starts: np.ndarray,
    ref_weights: np.ndarray, mode: str, torch,
):
    """One query view: one minimum distance per patch/reference window."""
    import torch.nn.functional as F

    if not ref_ids:
        return None
    q = F.normalize(query.float(), dim=-1)
    r = F.normalize(ref_tokens.float(), dim=-1)
    sim = (q @ r.reshape(-1, r.shape[-1]).T).reshape(
        q.shape[0], len(ref_ids), r.shape[1]
    ).amax(dim=-1)
    d = 0.5 * (1.0 - sim)
    allowed = torch.as_tensor(
        np.abs(starts[np.asarray(ref_ids)] - int(q_start)) >= W,
        dtype=torch.bool, device=DEVICE,
    )
    d = d.masked_fill(~allowed[None, :], float("inf"))
    valid = int(allowed.sum().item())
    if valid == 0:
        return None
    if mode == "k3":
        if valid < 3:
            return None
        return torch.topk(d, k=3, dim=1, largest=False).values[:, -1]
    if mode != "x30":
        raise ValueError(mode)
    order, idx = torch.sort(d, dim=1)
    w = torch.as_tensor(ref_weights, dtype=torch.float32, device=DEVICE)
    w = w[None, :].expand(d.shape[0], -1).gather(1, idx)
    w = w.masked_fill(~allowed[None, :], 0.0)
    total = w.sum(dim=1).clamp_min(1e-12)
    target = X_RARITY * total
    before = w.cumsum(dim=1) - w
    take = (target[:, None] - before).clamp(min=0.0)
    take = torch.minimum(take, w)
    score = (order.nan_to_num(posinf=0.0) * take).sum(dim=1) / target
    return score


def readout_lab(grid: np.ndarray, torch) -> np.ndarray:
    """Match S4_MAIN/lab.py i96_core grid_to_window_vectors readout."""
    import torch.nn.functional as F

    values = torch.as_tensor(np.asarray(grid).reshape(1, 15, 15), dtype=torch.float64, device=DEVICE)
    rows = F.interpolate(
        values.unsqueeze(1), size=(240, 15), mode="bilinear", align_corners=False
    ).squeeze(1)
    centres = np.arange(15, dtype=float) * 16.0 + 7.5
    pos = np.clip(np.interp(np.arange(240, dtype=float), centres, np.arange(15)), 0, 14)
    i0 = np.floor(pos).astype(np.int64)
    i1 = np.minimum(i0 + 1, 14)
    weight = torch.as_tensor(pos - i0, dtype=rows.dtype, device=DEVICE).view(1, 1, -1)
    full = rows[:, :, i0] * (1.0 - weight) + rows[:, :, i1] * weight
    vector = torch.topk(full, k=60, dim=1).values.mean(dim=1)[0]
    return vector.detach().cpu().numpy()


def stitch(
    window_vectors: list[np.ndarray | None], starts: np.ndarray, length: int,
) -> tuple[np.ndarray, np.ndarray]:
    total = np.zeros(length, dtype=np.float64)
    count = np.zeros(length, dtype=np.int32)
    for vec, start in zip(window_vectors, starts):
        if vec is None:
            continue
        total[start:start + W] += vec
        count[start:start + W] += 1
    score = np.full(length, np.nan, dtype=np.float64)
    valid = count > 0
    score[valid] = total[valid] / count[valid]
    finite = np.isfinite(score)
    if finite.any():
        score[~finite] = float(np.median(score[finite]))
    else:
        score[:] = 0.0
    return score.astype(np.float32), count


class OnlineArm:
    def __init__(
        self, name: str, tokens: np.ndarray, starts: np.ndarray,
        train_ids: list[int], score_start: int, torch,
    ):
        self.name = name
        self.tokens = tokens
        self.starts = starts
        self.score_start = score_start
        self.torch = torch
        self.decayed = name in {"ON_M1", "ON_FULL", "ON_FULL_raw"}
        self.gated = name in {"ON_M23", "ON_FULL", "ON_FULL_raw"}
        self.pc_whiten = name in {"ON_K1", "ON_M1", "ON_M23", "ON_FULL"}
        self.raw_metric = name in {"ON_K0", "ON_K1_raw", "ON_FULL_raw"}
        self.memory = list(train_ids)
        cap = DECAY_CAP if self.decayed else HARD_CAP
        if self.decayed:
            self.memory = self._prune_by_weight(self.memory, score_start, cap)
        else:
            self.memory = self.memory[-cap:]
        self.cache: dict[int, np.ndarray] = {}
        self.pos_mean = None
        self.invsqrt = None
        self.last_whiten_refresh = None
        self.r_history: list[float] = []
        self.recent_blocked: deque[bool] = deque(maxlen=GATE_HISTORY)
        self.isolated: list[int] = []
        self.n_blocked = 0
        self.n_m3_admitted = 0
        self.n_expired = 0
        self.n_scored = 0
        self.n_refresh = 0
        self.r_values = np.full(len(starts), np.nan, dtype=np.float32)
        self.blocked = np.zeros(len(starts), dtype=np.uint8)
        self.m3_admitted = np.zeros(len(starts), dtype=np.uint8)
        self.memory_size = np.zeros(len(starts), dtype=np.int16)
        self.windows: list[np.ndarray | None] = [None] * len(starts)

    def _weights(self, ids: list[int], t: int) -> np.ndarray:
        if self.decayed:
            return np.power(0.5, (t - np.asarray(ids, dtype=float)) / HALF_LIFE).astype(np.float32)
        return np.ones(len(ids), dtype=np.float32)

    def _prune_by_weight(self, ids: list[int], t: int, cap: int) -> list[int]:
        if len(ids) <= cap:
            return ids
        weights = self._weights(ids, t)
        order = np.argsort(weights, kind="stable")[-cap:]
        return [ids[int(i)] for i in sorted(order)]

    def refresh_whitening(self, t: int) -> None:
        if not self.pc_whiten or not self.memory:
            return
        weights = self._weights(self.memory, t)
        self.pos_mean, self.invsqrt = fit_pcw(self.tokens, self.memory, weights, self.torch)
        self.cache = transform_views(
            self.tokens, self.memory, self.pos_mean, self.invsqrt, self.torch
        )
        self.last_whiten_refresh = int(t)
        self.n_refresh += 1

    def _transform_new(self, ids: list[int]) -> None:
        if not self.pc_whiten or not ids or self.pos_mean is None:
            return
        transformed = transform_views(
            self.tokens, ids, self.pos_mean, self.invsqrt, self.torch
        )
        self.cache.update(transformed)

    def _query_tensor(self, qid: int):
        raw = self.torch.from_numpy(np.asarray(self.tokens[qid], dtype=np.float32)).to(DEVICE)
        if self.pc_whiten:
            raw = (raw - self.pos_mean) @ self.invsqrt
        return raw

    def _ref_matrix(self, ref_ids: list[int]):
        if self.pc_whiten:
            return self.torch.from_numpy(
                np.stack([self.cache[i] for i in ref_ids]).astype(np.float32)
            ).to(DEVICE)
        return self.torch.from_numpy(
            np.asarray(self.tokens[ref_ids], dtype=np.float32)
        ).to(DEVICE)

    def _write(self, ids: list[int], t: int, *, admitted_by_m3=False) -> None:
        if not ids:
            return
        new_ids = [i for i in ids if i not in self.memory]
        if not new_ids:
            return
        self.memory.extend(new_ids)
        self._transform_new(new_ids)
        cap = DECAY_CAP if self.decayed else HARD_CAP
        if self.decayed:
            kept = self._prune_by_weight(self.memory, t, cap)
        else:
            kept = self.memory[-cap:]
        removed = set(self.memory) - set(kept)
        self.memory = kept
        for i in removed:
            self.cache.pop(i, None)
        if admitted_by_m3:
            for i in new_ids:
                self.m3_admitted[i] = 1
                self.n_m3_admitted += 1

    def query(self, qid: int) -> np.ndarray | None:
        if self.pc_whiten and (
            self.last_whiten_refresh is None
            or (qid - self.score_start) % 16 == 0
        ):
            self.refresh_whitening(qid)
        ref_ids = [i for i in self.memory if abs(int(self.starts[i]) - int(self.starts[qid])) >= W]
        ref_weights = self._weights(ref_ids, qid)
        q = self._query_tensor(qid)
        refs = self._ref_matrix(ref_ids) if ref_ids else None
        mode = "k3" if self.name == "ON_K0" else "x30"
        rarity = (
            dist_grid(q, refs, ref_ids, int(self.starts[qid]), self.starts,
                      ref_weights, mode, self.torch)
            if refs is not None else None
        )
        del q, refs
        if rarity is None:
            self.memory_size[qid] = len(self.memory)
            # With no score, an observation is admitted to form a causal bank.
            self._write([qid], qid)
            return None
        rarity_np = rarity.detach().cpu().numpy().astype(np.float32)
        view_r = float(np.quantile(rarity_np, GATE_R_QUANTILE))
        self.r_values[qid] = view_r
        self.n_scored += 1
        self.windows[qid] = readout_lab(rarity_np, self.torch)
        blocked = False
        threshold = None
        if self.gated and len(self.r_history) >= GATE_MIN_HISTORY:
            threshold = float(np.quantile(self.r_history, GATE_THRESHOLD_QUANTILE))
            blocked = view_r > threshold
        self.blocked[qid] = int(blocked)
        self.r_history.append(view_r)
        if blocked:
            self.n_blocked += 1
            self.isolated.append(qid)
        else:
            self._write([qid], qid)
        self.recent_blocked.append(blocked)

        still_isolated = []
        for old in self.isolated:
            if qid - old > GATE_HISTORY:
                self.n_expired += 1
            else:
                still_isolated.append(old)
        self.isolated = still_isolated
        triggered = (
            self.gated and len(self.recent_blocked) == GATE_HISTORY
            and sum(self.recent_blocked) / GATE_HISTORY >= GATE_Q
        )
        if triggered:
            admitted = list(self.isolated)
            self._write(admitted, qid, admitted_by_m3=True)
            self.isolated = []
        self.memory_size[qid] = len(self.memory)
        return rarity

    def diagnostics(self) -> dict:
        return {
            "blocked": int(self.n_blocked),
            "m3_admitted": int(self.n_m3_admitted),
            "isolated_expired": int(self.n_expired),
            "scored_windows": int(self.n_scored),
            "pcw_refreshes": int(self.n_refresh),
            "remaining_isolated": int(len(self.isolated)),
            "final_memory_size": int(len(self.memory)),
        }


def full_normalize(x: np.ndarray) -> np.ndarray:
    from scipy.signal import detrend
    y = detrend(np.asarray(x, dtype=float))
    lo, hi = float(np.min(y)), float(np.max(y))
    if hi - lo <= 1e-9 * (float(np.max(np.abs(x))) + 1e-300):
        return np.zeros_like(y)
    return (y - lo) / (hi - lo)


def compute_drift(tokens: np.ndarray) -> tuple[float, bool]:
    t = np.asarray(tokens, dtype=np.float32)
    norm = np.linalg.norm(t, axis=-1, keepdims=True)
    unit = t / np.maximum(norm, 1e-12)
    mid = max(1, len(t) // 2)
    a = unit[:mid].reshape(-1, unit.shape[-1]).mean(axis=0)
    b = unit[mid:].reshape(-1, unit.shape[-1]).mean(axis=0)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    cosine = float(np.dot(a, b) / denom) if denom > 0 else 0.0
    distance = float(1.0 - np.clip(cosine, -1.0, 1.0))
    return distance, distance > DRIFT_THRESHOLD


def online_score(
    tokens: np.ndarray, starts: np.ndarray, train_end: int, length: int, torch,
):
    train_ids = np.flatnonzero(starts + W <= train_end).astype(int).tolist()
    if len(train_ids) >= 4:
        score_start = max(train_ids) + 1
        warm_ids = train_ids
    else:
        warm_ids = list(train_ids)
        warm_ids.extend(i for i in range(min(4, len(starts))) if i not in warm_ids)
        score_start = min(4, len(starts))

    # Apply the same warm-up writes to the four gated/weighted memory banks.
    arm_names = ("ON_K1", "ON_M1", "ON_M23", "ON_FULL", "ON_K1_raw", "ON_FULL_raw")
    arms = {
        name: OnlineArm(name, tokens, starts, warm_ids, score_start, torch)
        for name in arm_names
    }
    # ON_K0 is scored separately against every earlier view (no memory cap).
    k0_vectors: list[np.ndarray | None] = [None] * len(starts)
    k0_r = np.full(len(starts), np.nan, dtype=np.float32)
    k0_scored = 0
    for i in range(score_start, len(starts)):
        for arm in arms.values():
            arm.query(i)

        ref_ids = list(range(i))
        ref_ids = [
            j for j in ref_ids
            if abs(int(starts[j]) - int(starts[i])) >= W
        ]
        if len(ref_ids) >= 3:
            q = torch.from_numpy(np.asarray(tokens[i], dtype=np.float32)).to(DEVICE)
            refs = torch.from_numpy(np.asarray(tokens[ref_ids], dtype=np.float32)).to(DEVICE)
            rarity = dist_grid(
                q, refs, ref_ids, int(starts[i]), starts,
                np.ones(len(ref_ids), dtype=np.float32), "k3", torch,
            )
            if rarity is not None:
                vals = rarity.detach().cpu().numpy().astype(np.float32)
                k0_r[i] = float(np.quantile(vals, GATE_R_QUANTILE))
                k0_vectors[i] = readout_lab(vals, torch)
                k0_scored += 1
            del q, refs
    out: dict[str, dict] = {}
    windows = {}
    state = {}
    windows["ON_K0"] = k0_vectors
    state["ON_K0"] = {
        "r": k0_r, "blocked": np.zeros(len(starts), dtype=np.uint8),
        "m3_admitted": np.zeros(len(starts), dtype=np.uint8),
        "memory_size": np.arange(len(starts), dtype=np.int16),
        **{"diagnostics": {"scored_windows": k0_scored, "blocked": 0,
                           "m3_admitted": 0, "isolated_expired": 0,
                           "pcw_refreshes": 0, "remaining_isolated": 0,
                           "final_memory_size": len(starts)}},
    }
    for name, arm in arms.items():
        windows[name] = arm.windows
        state[name] = {
            "r": arm.r_values, "blocked": arm.blocked,
            "m3_admitted": arm.m3_admitted, "memory_size": arm.memory_size,
            "diagnostics": arm.diagnostics(),
        }
    for name in ("ON_K0",) + arm_names:
        points, counts = stitch(windows[name], starts, length)
        out[name] = {
            "score": points, "window_r": state[name]["r"],
            "blocked": state[name]["blocked"],
            "m3_admitted": state[name]["m3_admitted"],
            "memory_size": state[name]["memory_size"],
            "stitch_count": counts,
            "diagnostics": state[name]["diagnostics"],
        }
    return out, train_ids, score_start


def offline_score(tokens: np.ndarray, starts: np.ndarray, length: int, torch):
    import torch.nn.functional as F

    out = {}
    n = len(starts)
    token_gpu = torch.from_numpy(np.asarray(tokens, dtype=np.float32)).to(DEVICE)
    pc_pos_mean, pc_invsqrt = offline_pcw(tokens, torch)
    pc_tokens = (token_gpu - pc_pos_mean[None, :, :]) @ pc_invsqrt

    def score_all(features, mode):
        normalized = F.normalize(features.float(), dim=-1)
        flat = normalized.reshape(n * 225, normalized.shape[-1]).T.contiguous()
        vectors: list[np.ndarray | None] = [None] * n
        block_size = 4
        for q0 in range(0, n, block_size):
            q1 = min(n, q0 + block_size)
            q = normalized[q0:q1]
            sim = (q.reshape(-1, q.shape[-1]) @ flat).reshape(
                q1 - q0, 225, n, 225
            ).amax(dim=-1)
            distances = 0.5 * (1.0 - sim)
            overlaps = torch.as_tensor(
                np.abs(starts[q0:q1, None] - starts[None, :]) < W,
                dtype=torch.bool, device=DEVICE,
            )
            distances = distances.masked_fill(overlaps[:, None, :], float("inf"))
            if mode == "k3":
                valid_count = (~overlaps).sum(dim=1)
                order = torch.topk(
                    distances, k=min(3, n), dim=-1, largest=False, sorted=True
                ).values
                rarity = order[:, :, 2]
                rarity = torch.where(valid_count[:, None] >= 3, rarity, float("nan"))
            else:
                order = torch.sort(distances, dim=-1).values
                valid_count = (~overlaps).sum(dim=1)
                k = torch.ceil(valid_count.float() * X_RARITY).long().clamp(min=1)
                ranks = torch.arange(n, device=DEVICE)[None, None, :]
                selected = ranks < k[:, None, None]
                rarity = (
                    torch.where(selected, order.nan_to_num(posinf=0.0), 0.0).sum(dim=-1)
                    / k[:, None].float()
                )
                rarity = torch.where(valid_count[:, None] > 0, rarity, float("nan"))
            for local, idx in enumerate(range(q0, q1)):
                if torch.isfinite(rarity[local]).all():
                    vectors[idx] = readout_lab(
                        rarity[local].detach().cpu().numpy(), torch
                    )
            del q, sim, distances, overlaps, order, rarity
        del normalized, flat
        points, _ = stitch(vectors, starts, length)
        return points

    out["OFF_X_k3"] = {"score": score_all(token_gpu, "k3")}
    out["OFF_PCW_k3"] = {"score": score_all(pc_tokens, "k3")}
    out["OFF_PCW_x30"] = {"score": score_all(pc_tokens, "x30")}
    del token_gpu, pc_tokens, pc_pos_mean, pc_invsqrt
    return out


def lab_metrics(score: np.ndarray, y: np.ndarray) -> dict:
    from sklearn.metrics import average_precision_score
    y = np.asarray(y, dtype=np.int8)
    score = np.asarray(score, dtype=np.float64)
    if not np.isfinite(score).all():
        raise FloatingPointError("score must be finite after warm-up median fill")
    if not np.any(y):
        return {"VUS_PR_sw100": np.nan, "AUC_PR": np.nan, "top1_hit_pm100": np.nan,
                "TSBAD_VUS_PR_sw100": np.nan}
    from TSB_AD.evaluation.basic_metrics import basic_metricor
    scaled = (score - score.min()) / (score.max() - score.min() + 1e-12)
    vus = float(basic_metricor().RangeAUC_volume_opt(
        labels_original=y, score=scaled, windowSize=100
    )[-1])
    auc = float(average_precision_score(y, score))
    indices = np.flatnonzero(y > 0)
    peak = int(np.argmax(score))
    top1 = float(indices.min() - 100 <= peak <= indices.max() + 100)
    try:
        from TSB_AD.evaluation.metrics import get_metrics
        official = get_metrics(
            score, y.astype(np.int64), slidingWindow=100,
            pred=score > (score.mean() + 3.0 * score.std()),
        )
        tsb_vus = float(official.get("VUS-PR", np.nan))
    except Exception:
        tsb_vus = np.nan
    return {
        "VUS_PR_sw100": vus, "AUC_PR": auc,
        "top1_hit_pm100": top1, "TSBAD_VUS_PR_sw100": tsb_vus,
    }


def prepare_toys(source_rows: pd.DataFrame, torch_data: dict[str, dict]):
    output = []
    for row in source_rows.to_dict("records"):
        name = str(row["series"])
        rec = torch_data[name]
        cut = int(row["train_end"])
        x = np.asarray(rec["x"], dtype=np.float64)[:cut]
        y = np.asarray(rec["label"], dtype=np.uint8)[:cut]
        if len(x) < 10000 or np.any(y):
            raise RuntimeError(f"toy source is not a 10k normal train prefix: {name}")
        base = x[:10000].copy()
        scale = float(np.std(base))
        if scale <= 1e-12:
            raise RuntimeError(f"degenerate toy base: {name}")
        seed = int(row["seed"])
        rng = np.random.default_rng(seed)
        raw_pattern = rng.normal(size=60)
        pattern = np.convolve(raw_pattern, np.ones(7) / 7, mode="same")
        pattern -= pattern.mean()
        pattern *= (3.0 * scale) / (np.std(pattern) + 1e-12)
        repeat_x = base.copy()
        repeat_y = np.zeros(len(base), dtype=np.uint8)
        event_starts = (3300, 4500, 5700, 6900, 8100)
        for start in event_starts:
            repeat_x[start:start + 60] += pattern
            repeat_y[start:start + 60] = 1
        shifted_x = base.copy()
        shifted_x[5000:] += 1.5 * scale
        zero_y = np.zeros(len(base), dtype=np.uint8)
        for scenario, xx, yy in (
            ("repeat5", repeat_x, repeat_y),
            ("new_normal_step", shifted_x, zero_y),
        ):
            sid = f"TOY::ONLINE::{record_key(name)}::{scenario}"
            output.append({
                "id": sid, "source_name": name, "group": str(row["group"]),
                "family": "TOY", "cohort": f"toy_{scenario}",
                "x": xx, "label": yy, "train_end": 1200,
                "source_dataset": "S4:TOY:ONLINE",
                "seed": seed,
            })
    return output


def series_runner(
    item: dict, preprocess, draw_image, model, torch, code_sha: str,
    version_info: dict, runtime: dict,
) -> tuple[list[dict], dict]:
    series_id = str(item["id"])
    x = np.asarray(item["x"], dtype=np.float64)
    y = np.asarray(item["label"], dtype=np.uint8)
    length = len(x)
    starts = starts_of(length)
    if len(starts) < 4:
        raise ValueError(f"too few views for {series_id}")
    token_path, image_hash, forwards, encode_sec = render_and_encode_one(
        item, series_id, x, starts, preprocess, draw_image, model, torch, code_sha
    )
    tokens = np.load(token_path, mmap_mode="r")
    if tokens.shape != (len(starts), 225, 896):
        raise RuntimeError(f"unexpected token shape for {series_id}: {tokens.shape}")
    drift_distance, drift = compute_drift(tokens)

    online, train_ids, score_start = online_score(tokens, starts, int(item["train_end"]), length, torch)
    offline = offline_score(tokens, starts, length, torch)
    results = {**offline, **online}
    score_arrays = {}
    metric_rows = []
    base_meta = {
        "id": series_id, "cohort": item["cohort"], "family": item["family"],
        "group": item["group"], "T": length, "train_end": int(item["train_end"]),
        "n_windows": len(starts), "n_train_windows": len(train_ids),
        "online_score_start_window": int(score_start),
        "drift_distance": drift_distance, "drift": bool(drift),
        "image_sha256": image_hash, "token_file_sha256": file_sha256(token_path),
        "token_dtype": str(tokens.dtype), "n_forward": forwards,
        "encode_gpu_seconds": encode_sec, "upstream_commit": "0be0fc5",
        "weights_sha256": file_sha256(WEIGHTS),
        "code_sha256": code_sha, "package_versions": version_info,
        "runtime": runtime, "Own_normalization": "whole-series linear detrend + min-max",
        "readout": "S4_MAIN lab i96_core.grid_to_window_vectors exact bilinear/top-25% contract",
        "warmup_fill": "per-series median of scored points",
        "seed": item.get("seed", 202712070101),
    }
    for method in METHODS:
        score = np.asarray(results[method]["score"], dtype=np.float32)
        metrics = lab_metrics(score, y)
        diagnostics = results[method].get("diagnostics", {})
        row = {
            **base_meta, "method": method, **metrics,
            **{f"state_{k}": v for k, v in diagnostics.items()},
        }
        metric_rows.append(row)
        score_arrays[f"score_{method}"] = score
        if method.startswith("ON_"):
            for key in ("window_r", "blocked", "m3_admitted", "memory_size", "stitch_count"):
                if key in results[method]:
                    score_arrays[f"{key}_{method}"] = np.asarray(results[method][key])
    score_arrays["label"] = y
    score_arrays["starts"] = starts
    score_arrays["meta_json"] = np.asarray(json.dumps(base_meta, sort_keys=True, default=str))
    SCORE_DIR.mkdir(parents=True, exist_ok=True)
    target = SCORE_DIR / f"{record_key(series_id)}.npz"
    np.savez_compressed(target, **score_arrays)
    result_meta = {
        **base_meta, "score_file": str(target),
        "score_sha256": file_sha256(target),
        "methods": list(METHODS),
        "online_diagnostics": {
            method: results[method]["diagnostics"]
            for method in results if method.startswith("ON_")
        },
    }
    print(json.dumps({
        "series": series_id, "windows": len(starts), "forwards": forwards,
        "drift_distance": round(drift_distance, 5), "drift": drift,
        "online": result_meta["online_diagnostics"],
    }, sort_keys=True), flush=True)
    return metric_rows, result_meta


def bootstrap_summaries(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metric_names = ("VUS_PR_sw100", "AUC_PR", "top1_hit_pm100", "TSBAD_VUS_PR_sw100")
    summary = (
        frame[frame.cohort.isin(["multi_event", "single_event_ucr"])]
        .groupby(["cohort", "family", "drift", "method"], dropna=False)
        .agg(
            n_series=("id", "nunique"),
            n_groups=("group", "nunique"),
            **{m: (m, "mean") for m in metric_names},
        ).reset_index()
    )
    group_rows = []
    for (cohort, group, drift, method), sub in frame.groupby(
        ["cohort", "group", "drift", "method"], dropna=False
    ):
        if cohort not in ("multi_event", "single_event_ucr"):
            continue
        row = {"cohort": cohort, "group": group, "drift": bool(drift), "method": method}
        for metric in metric_names:
            values = pd.to_numeric(sub[metric], errors="coerce").dropna()
            row[metric] = float(values.mean()) if len(values) else np.nan
        group_rows.append(row)
    groups = pd.DataFrame(group_rows)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boot_rows = []
    for cohort in ("multi_event", "single_event_ucr", "primary_all"):
        sub = groups.copy()
        if cohort != "primary_all":
            sub = sub[sub.cohort == cohort]
        for drift_value in (None, False, True):
            st = sub if drift_value is None else sub[sub.drift == drift_value]
            scope = "all" if drift_value is None else ("drift" if drift_value else "non_drift")
            for metric in metric_names:
                wide = st.pivot_table(
                    index=["cohort", "group"], columns="method", values=metric, aggfunc="mean"
                )
                for left, right in COMPARISONS:
                    if left not in wide or right not in wide:
                        continue
                    pair = wide[[left, right]].dropna()
                    if pair.empty:
                        continue
                    diff = (pair[left] - pair[right]).to_numpy(dtype=float)
                    n = len(diff)
                    samples = rng.integers(0, n, size=(BOOTSTRAP_REPS, n))
                    means = diff[samples].mean(axis=1)
                    lo, hi = np.quantile(means, [0.025, 0.975])
                    p = 2.0 * min(float(np.mean(means <= 0)), float(np.mean(means >= 0)))
                    boot_rows.append({
                        "cohort": cohort, "stratum": scope, "metric": metric,
                        "comparison": f"{left} - {right}", "n_groups": n,
                        "mean_difference": float(diff.mean()),
                        "ci95_low": float(lo), "ci95_high": float(hi),
                        "paired_bootstrap_p_two_sided": min(1.0, p),
                        "bootstrap_reps": BOOTSTRAP_REPS,
                        "bootstrap_seed": BOOTSTRAP_SEED,
                    })
    return summary, groups, pd.DataFrame(boot_rows)


def main() -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("S4_ONLINE requires CUDA")
    runtime = start_gpu_runtime(torch)
    if not WEIGHTS.exists() or file_sha256(WEIGHTS) != (
        "8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba"
    ):
        raise RuntimeError("pinned ViT-B-16-plus-240 checkpoint missing or hash mismatch")
    manifest = pd.read_csv(MANIFEST).set_index("id", drop=False)
    sample = pd.read_csv(SAMPLE_FILE)
    toy_sources = pd.read_csv(TOY_FILE)
    for _, row in sample.iterrows():
        sid = f"TSBADU::{row['series']}"
        if sid not in manifest.index:
            raise RuntimeError(f"not in staged DEV manifest: {sid}")
        if str(manifest.loc[sid].dataset) != "TSB-AD-U":
            raise RuntimeError(f"unexpected dataset for {sid}")
    expected_primary = sum(len(starts_of(int(t))) for t in sample["T"])
    expected_toys = len(toy_sources) * 2 * len(starts_of(10000))
    planned = expected_primary + expected_toys
    if planned > FORWARD_CAP:
        raise RuntimeError(f"planned forward count {planned} exceeds cap {FORWARD_CAP}")

    mu, ClipAD, preprocess, draw_image, head = vit.load_source(UPSTREAM, "0be0fc5")
    if not head.startswith("0be0fc5"):
        raise RuntimeError(f"unexpected upstream source {head}")
    import open_clip
    create = open_clip.create_model_and_transforms

    def create_pinned(model_name, *args, **kwargs):
        if model_name == "ViT-B-16-plus-240" and kwargs.get("pretrained") == "laion400m_e31":
            kwargs["pretrained"] = str(WEIGHTS)
        return create(model_name, *args, **kwargs)

    open_clip.create_model_and_transforms = create_pinned
    model = ClipAD(model_name="ViT-B-16-plus-240", device=torch.device(DEVICE), image_size=(240, 240))
    model.eval()
    code_sha = file_sha256(Path(__file__).resolve())
    version_info = vit.package_versions()
    version_info["python"] = sys.version.split()[0]
    dependency_sha = {
        "s4_vit4ts.py": file_sha256(Path(vit.__file__).resolve()),
        "s4_nuisance.py": file_sha256(
            Path(vit.__file__).resolve().with_name("s4_nuisance.py")
        ),
    }
    run_meta = {
        "agent": "S4_ONLINE", "started_utc": utc_now(),
        "sample_sha256": file_sha256(SAMPLE_FILE),
        "toy_source_sha256": file_sha256(TOY_FILE),
        "code_sha256": code_sha, "upstream_commit": head,
        "weights_sha256": file_sha256(WEIGHTS),
        "helper_dependency_sha256": dependency_sha,
        "package_versions": version_info, "runtime": runtime,
        "planned_forwards": planned, "forward_cap": FORWARD_CAP,
        "method_order": list(METHODS),
        "drift_rule": (
            "cosine distance between normalized layer12 token centroids of first/second "
            "window halves >0.05"
        ),
        "parameters": {
            "window": W, "stride": STRIDE, "marker": MARKER, "X": X_RARITY,
            "lambda": LAMBDA, "half_life": HALF_LIFE,
            "hard_cap": HARD_CAP, "decay_cap": DECAY_CAP,
            "gate_min_history": GATE_MIN_HISTORY,
            "gate_quantile": GATE_THRESHOLD_QUANTILE,
            "window_r_quantile": GATE_R_QUANTILE,
            "isolation_L": GATE_HISTORY, "isolation_ratio": GATE_Q,
            "pcw_refresh_every": 16,
        },
    }
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "run_manifest.json").write_text(
        json.dumps(run_meta, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps({
        "planned_forwards": planned, "cap": FORWARD_CAP,
        "runtime": runtime, "versions": version_info,
        "upstream": head, "code_sha256": code_sha,
    }, sort_keys=True), flush=True)

    metric_rows = []
    result_metas = []
    loaded_toy_sources: dict[str, dict] = {}
    for _, row in sample.iterrows():
        name = str(row["series"])
        series_id = f"TSBADU::{name}"
        rec = tsbad_record(series_id)
        x = np.asarray(rec["x"], dtype=np.float64)
        y = np.asarray(rec["label"], dtype=np.uint8)
        if bool(row["crop40k"]):
            x, y = x[:40000], y[:40000]
        if len(x) != int(row["T"]) or len(y) != len(x):
            raise RuntimeError(
                f"sample length mismatch for {series_id}: {len(x)} != {row['T']}"
            )
        train_end = min(int(row["train_end"]), len(x))
        item = {
            "id": series_id, "cohort": str(row["cohort"]),
            "family": str(row["family"]), "group": str(row["group"]),
            "train_end": train_end, "x": x, "label": y,
        }
        loaded_toy_sources[name] = rec
        rows, meta = series_runner(
            item, preprocess, draw_image, model, torch, code_sha, version_info, runtime
        )
        metric_rows.extend(rows)
        result_metas.append(meta)
        rss = int(Path("/proc/self/status").read_text().split("VmRSS:")[1].split()[0])
        if rss > 8 * 1024 * 1024:
            raise RuntimeError(f"process RSS exceeds 8 GiB: {rss} kB")
        del rec, x, y, item

    toys = prepare_toys(toy_sources, loaded_toy_sources)
    for item in toys:
        rows, meta = series_runner(
            item, preprocess, draw_image, model, torch, code_sha, version_info, runtime
        )
        metric_rows.extend(rows)
        result_metas.append(meta)
        del item

    frame = pd.DataFrame(metric_rows)
    frame.to_csv(ROOT / "per_series_metrics.csv", index=False)
    summary, groups, bootstrap = bootstrap_summaries(frame)
    summary.to_csv(ROOT / "summary_by_family_drift.csv", index=False)
    groups.to_csv(ROOT / "per_group_metrics.csv", index=False)
    bootstrap.to_csv(ROOT / "paired_group_bootstrap.csv", index=False)
    pd.DataFrame(result_metas).to_json(
        ROOT / "series_run_manifest.json", orient="records", force_ascii=False, indent=2
    )
    (ROOT / "actual_run.json").write_text(json.dumps({
        **run_meta,
        "completed_utc": utc_now(),
        "n_series": len(result_metas),
        "actual_forwards": int(sum(m["n_forward"] for m in result_metas)),
        "metric_rows": len(frame),
        "output_sha256": {
            p.name: file_sha256(p)
            for p in (
                ROOT / "per_series_metrics.csv",
                ROOT / "summary_by_family_drift.csv",
                ROOT / "per_group_metrics.csv",
                ROOT / "paired_group_bootstrap.csv",
                ROOT / "series_run_manifest.json",
            )
        },
    }, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({
        "completed_series": len(result_metas),
        "actual_forwards": int(sum(m["n_forward"] for m in result_metas)),
        "metric_rows": len(frame),
        "output_dir": str(ROOT),
    }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
