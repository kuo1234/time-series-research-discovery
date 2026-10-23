"""Bounded, CPU-only P1 data and representation preflight helpers.

This module never imports a model package. Label files are fetched only by the
explicit audit command, after the frozen manifest's SHA-256 is supplied.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REVISION = "7fb0e0acf89ea49908896bcc9f9e80fcfff6baf4"
BASE_URL = f"https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/{REVISION}/ServerMachineDataset"
MACHINE = "machine-1-1"
WINDOW = 224
STRIDE = 56
FIT_FRACTION = 0.8
REFERENCE_LIMIT = 32
CALIBRATION_COUNT = 20
DOWNLOAD_CAP = 25 * 1024 * 1024
IMAGE_CAP = 64
EXPECTED = {
    "train": (9_739_818, "01303e82d3033210d1bfd6272199fc42f2cf82d1"),
    "test": (9_739_818, "0c48ff71d3d72128731b7045f49a33d9383a969e"),
    "test_label": (56_958, "2b1063d42ba0fa3db0fd9296e4686cb4bca50260"),
    "interpretation_label": (311, "d61a908e062bd383f968dabe416ff521269cb220"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_blob_hash(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()


def window_starts(length: int, stride: int = STRIDE, window: int = WINDOW) -> list[int]:
    if length < window:
        return []
    return list(range(0, length - window + 1, stride))


def window_support(start: int, window: int = WINDOW) -> tuple[int, int]:
    return start, start + window


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    if int(mask.sum()) < 2:
        return float("nan")
    aa, bb = a[mask], b[mask]
    if np.ptp(aa) == 0 or np.ptp(bb) == 0:
        return float("nan")
    return float(np.corrcoef(aa, bb)[0, 1])


def stable_pair(fit: np.ndarray, min_abs_r: float = 0.5) -> tuple[tuple[int, int] | None, dict]:
    """Select by max(min(|r_first|, |r_second|)); ties use lower indexes."""
    if fit.ndim != 2 or len(fit) < 4:
        raise ValueError("fit must be a 2D matrix with at least four rows")
    block_count = len(fit) // WINDOW
    split_block = block_count // 2
    if split_block == 0 or split_block == block_count:
        raise ValueError("fit must contain at least two complete non-overlapping windows")
    first = fit[:split_block * WINDOW].reshape(-1, fit.shape[1])
    second = fit[split_block * WINDOW:block_count * WINDOW].reshape(-1, fit.shape[1])
    candidates = []
    excluded = []
    for c in range(fit.shape[1]):
        col = fit[:, c]
        if not np.isfinite(col).all() or np.ptp(col) == 0:
            excluded.append(c)
    eligible = [c for c in range(fit.shape[1]) if c not in excluded]
    for ai, a in enumerate(eligible):
        for b in eligible[ai + 1:]:
            r1, r2 = _corr(first[:, a], first[:, b]), _corr(second[:, a], second[:, b])
            if not (math.isfinite(r1) and math.isfinite(r2)):
                continue
            score = min(abs(r1), abs(r2))
            if score >= min_abs_r and (r1 == 0 or r2 == 0 or np.sign(r1) == np.sign(r2)):
                candidates.append(( -score, a, b, r1, r2))
    candidates.sort(key=lambda x: (x[0], x[1], x[2]))
    if not candidates:
        return None, {"excluded_channels": excluded, "eligible_channels": eligible, "candidates": 0}
    neg_score, a, b, r1, r2 = candidates[0]
    return (a, b), {
        "excluded_channels": excluded,
        "eligible_channels": eligible,
        "pair_selection_nonoverlap_blocks": block_count,
        "candidate_count": len(candidates),
        "r_fit_half_1": r1,
        "r_fit_half_2": r2,
        "min_abs_r": -neg_score,
    }


def _draw_series(draw: ImageDraw.ImageDraw, values: np.ndarray, panel_top: int,
                 panel_height: int, x0: int = 0, width: int = 224) -> dict:
    clipped = int(np.count_nonzero(np.isfinite(values) & ((values < -4) | (values > 4))))
    missing = int(np.count_nonzero(~np.isfinite(values)))
    prev = None
    for i, value in enumerate(values):
        if not np.isfinite(value):
            prev = None
            continue
        x = x0 + round(i * (width - 1) / max(1, len(values) - 1))
        clipped_value = min(4.0, max(-4.0, float(value)))
        y = panel_top + round((4.0 - clipped_value) * (panel_height - 1) / 8.0)
        point = (x, y)
        if prev is not None:
            draw.line((prev[0], prev[1], point[0], point[1]), fill=(20, 20, 20), width=1)
        prev = point
    return {"missing_samples": missing, "clipped_samples": clipped}


def _normalize(values: np.ndarray, mean: float, std: float) -> np.ndarray:
    if not math.isfinite(std) or std <= 0:
        raise ValueError("scaler std must be positive finite")
    return (np.asarray(values, dtype=float) - mean) / std


def render_joint(a: np.ndarray, b: np.ndarray, channel_a: str = "A", channel_b: str = "B"):
    if len(a) != WINDOW or len(b) != WINDOW:
        raise ValueError(f"each panel must contain exactly {WINDOW} samples")
    image = Image.new("RGB", (224, 224), "white")
    draw = ImageDraw.Draw(image)
    stats_a = _draw_series(draw, np.asarray(a), 0, 112)
    stats_b = _draw_series(draw, np.asarray(b), 112, 112)
    return image, {
        "width": 224, "height": 224, "scaler": "caller-supplied fit mean/std then fixed clip [-4,4]", "clip_domain": [-4.0, 4.0],
        "panels": [{"channel": channel_a, "y0": 0, "y1": 112}, {"channel": channel_b, "y0": 112, "y1": 224}],
        "panel_time_map": {"x0": 0, "x1": 223, "time_start_inclusive": 0, "time_end_exclusive": WINDOW, "linear": True},
        "pixel_to_time": "t = start + round(x * 223 / 223), x in [0,223]",
        "missing_interpolation": False, "panel_stats": [stats_a, stats_b],
    }


def render_single(values: np.ndarray, channel: str = "A", half_height: bool = False, panel: int = 0):
    if len(values) != WINDOW:
        raise ValueError(f"single panel must contain exactly {WINDOW} samples")
    image = Image.new("RGB", (224, 224), "white")
    draw = ImageDraw.Draw(image)
    height = 112 if half_height else 224
    top = 112 * panel if half_height else 0
    if panel not in (0, 1):
        raise ValueError('panel must be 0 or 1')
    stats = _draw_series(draw, np.asarray(values), top, height)
    return image, {
        "width": 224, "height": 224, "scaler": "caller-supplied fit mean/std then fixed clip [-4,4]", "clip_domain": [-4.0, 4.0],
        "channel": channel, "signal_rows": 7 if half_height else 14,
        "panel_rows": [top, top + height], "signal_rows_bounds": [top, top + height], "missing_interpolation": False,
        "pixel_to_time": "t = start + round(x * 223 / 223), x in [0,223]",
        "stats": stats,
    }


def transformation_cases(a: np.ndarray, b: np.ndarray, lag: int = 16) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Analytic, label-free transform inputs; lag uses non-wrapping NaN support."""
    if not 0 < lag < WINDOW:
        raise ValueError("lag must be between 1 and window-1")
    shifted = np.full_like(np.asarray(b, dtype=float), np.nan)
    shifted[lag:] = np.asarray(b, dtype=float)[:-lag]
    return {
        "equal": (np.asarray(a).copy(), np.asarray(a).copy()),
        "prescribed_lag_16": (np.asarray(a).copy(), shifted),
        "phase_order": (np.asarray(a).copy(), np.asarray(b)[::-1].copy()),
        "label_swap": (np.asarray(a).copy(), np.asarray(b).copy()),
        "channel_duplication": (np.asarray(a).copy(), np.asarray(a).copy()),
    }


def _write_json(path: Path, obj: dict):
    path.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class Downloader:
    def __init__(self, cap: int = DOWNLOAD_CAP, prior_bytes: int = 0, ledger: Path | None = None):
        self.ledger = ledger
        self.cap, self.total = cap, prior_bytes
        if ledger and ledger.exists():
            self.total = max(self.total, json.loads(ledger.read_text())['streamed_bytes'])

    def fetch(self, name: str, dest: Path, retries: int = 2) -> dict:
        size, expected_blob = EXPECTED[name]
        url = f"{BASE_URL}/{name}/{MACHINE}.txt"
        last = None
        for attempt in range(retries + 1):
            if self.total >= self.cap:
                raise RuntimeError('cumulative streamed download cap exceeded')
            data = bytearray()
            try:
                with urllib.request.urlopen(url, timeout=45) as response:
                    while True:
                        remaining = self.cap - self.total
                        if remaining <= 0:
                            raise RuntimeError("cumulative streamed download cap exceeded")
                        block = response.read(min(64 * 1024, remaining))
                        if not block:
                            break
                        self.total += len(block)
                        if self.ledger:
                            _write_json(self.ledger, {'streamed_bytes': self.total, 'cap': self.cap})
                        data.extend(block)
                if len(data) != size:
                    raise ValueError(f"{name}: expected {size} bytes, got {len(data)}")
                actual_blob = git_blob_hash(bytes(data))
                if actual_blob != expected_blob:
                    raise ValueError(f"{name}: Git blob mismatch {actual_blob}")
                dest.write_bytes(data)
                return {"url": url, "bytes": len(data), "git_blob_sha1": actual_blob,
                        "sha256": hashlib.sha256(data).hexdigest(), "attempts": attempt + 1}
            except Exception as exc:
                last = exc
                if "download cap exceeded" in str(exc) or attempt == retries:
                    raise
        raise RuntimeError(str(last))


def _new_output(path: Path):
    path.mkdir(parents=True, exist_ok=False)


def acquire(out: Path):
    _new_output(out)
    try:
        download = Downloader(ledger=out / 'download_ledger.json')
        files = {name: download.fetch(name, out / f"{name}.txt") for name in ("train", "test")}
        _write_json(out / "acquisition.json", {
            "revision": REVISION, "machine": MACHINE, "files": files,
            "streamed_bytes_including_retries": download.total,
            "download_cap_bytes": DOWNLOAD_CAP, "cpu_only": True,
            "model_calls": 0, "training_calls": 0,
        })
    except Exception as exc:
        _write_json(out / "acquisition_failure.json", {"error": str(exc), "streamed_bytes": download.total})
        raise


def _load_numeric(path: Path) -> np.ndarray:
    try:
        arr = np.loadtxt(path, delimiter=",", dtype=np.float64, ndmin=2)
    except Exception as exc:
        raise ValueError(f"cannot parse numeric CSV {path.name}: {exc}") from exc
    if arr.ndim != 2 or arr.shape[1] == 0:
        raise ValueError(f"invalid matrix shape for {path.name}: {arr.shape}")
    return arr


def _uniform_indices(n: int, count: int) -> list[int]:
    if n <= 0 or count <= 0:
        return []
    if count >= n:
        return list(range(n))
    return [int(i * (n - 1) / (count - 1)) if count > 1 else 0 for i in range(count)]


def lock(out: Path):
    if (out / "frozen_manifest.json").exists() or (out / "lock.json").exists():
        raise FileExistsError("frozen manifest exists; refusing to overwrite")
    if not out.is_dir() or not (out / "train.txt").exists() or not (out / "test.txt").exists():
        raise FileNotFoundError("acquire numeric train/test first")
    for name in ('train', 'test'):
        source = out / f'{name}.txt'
        size, blob = EXPECTED[name]
        if source.stat().st_size != size or git_blob_hash(source.read_bytes()) != blob:
            raise ValueError(f'{name} source verification failed before parsing')
    train = _load_numeric(out / "train.txt")
    test = _load_numeric(out / "test.txt")
    if train.shape[1] != test.shape[1]:
        raise ValueError("train/test channel count differs")
    fit_n = int(len(train) * FIT_FRACTION)
    fit = train[:fit_n]
    pair, pair_info = stable_pair(fit)
    if pair is None:
        raise ValueError("no stable same-sign pair at abs(Pearson)>=0.5")
    fit_starts_all = window_starts(len(fit))
    cal_starts_all = window_starts(len(train) - fit_n)
    if not fit_starts_all or len(cal_starts_all) < CALIBRATION_COUNT:
        raise ValueError("insufficient complete fit or calibration windows")
    ref_starts = [fit_starts_all[i] for i in _uniform_indices(len(fit_starts_all), min(REFERENCE_LIMIT, len(fit_starts_all)))]
    cal_starts = [fit_n + cal_starts_all[i] for i in _uniform_indices(len(cal_starts_all), CALIBRATION_COUNT)]
    for name in ("train", "test"):
        size, expected_blob = EXPECTED[name]
        data = (out / f"{name}.txt").read_bytes()
        if len(data) != size or git_blob_hash(data) != expected_blob:
            raise ValueError(f"{name} source verification failed; refusing to lock")
    train_hash = sha256_file(out / "train.txt")
    test_hash = sha256_file(out / "test.txt")
    pair_values = fit[:, list(pair)]
    scaler_mean = np.mean(pair_values, axis=0)
    scaler_std = np.std(pair_values, axis=0)
    if not np.isfinite(scaler_std).all() or (scaler_std == 0).any():
        raise ValueError("selected pair has invalid scaler")
    # Audit the predetermined fixed clipping domain using per-channel fit-only
    # z-scaling; test data are numeric only and remain label-blind.
    channel_mu = np.nanmean(fit, axis=0)
    channel_sd = np.nanstd(fit, axis=0)
    channel_sd[channel_sd == 0] = np.nan
    train_z = (train - channel_mu) / channel_sd
    test_z = (test - channel_mu) / channel_sd
    clip_report = {}
    for name, values in (("train", train_z), ("test", test_z)):
        finite = np.isfinite(values)
        n = finite.sum(axis=0)
        clipped = (finite & (np.abs(values) > 4.0)).sum(axis=0)
        clip_report[name] = {"finite_counts": n.tolist(), "clipped_counts": clipped.tolist(),
            "clipped_fraction": np.divide(clipped, n, out=np.zeros_like(clipped, dtype=float), where=n > 0).tolist()}
    manifest = {
        "protocol": "issue13-p1-cpu-preflight-v1", "revision": REVISION, "machine": MACHINE,
        "inputs": {"train_sha256": train_hash, "test_sha256": test_hash,
                   "train_shape": list(train.shape), "test_shape": list(test.shape)},
        "split": {"fit_rows": [0, fit_n], "calibration_rows": [fit_n, len(train)], "fraction": "80/20"},
        "channels": {"fit_nonfinite_counts": np.count_nonzero(~np.isfinite(fit), axis=0).tolist(),
                     "fit_constant_channels": np.flatnonzero(np.nanmax(fit, axis=0) == np.nanmin(fit, axis=0)).tolist(),
                     "fixed_domain_clipping_audit": clip_report},
        "pair": {"indices_zero_based": list(pair), **pair_info},
        "scaler": {"pair_mean": scaler_mean.tolist(), "pair_std": scaler_std.tolist(),
                   "fit_rows_only": True, "clip_domain_after_normalization": [-4.0, 4.0]},
        "code_protocol_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "review_protocol_sha256": sha256_file(Path(__file__).resolve().parents[1] / 'research/frozen_clip_multivariate_review.md'),
        "p1_protocol_sha256": sha256_file(Path(__file__).resolve().parents[1] / 'research/P1_data_representation_preflight.md'),
        "versions": {'python': sys.version, 'numpy': np.__version__, 'Pillow': Image.__version__},
        "interpretation_policy": 'NOT_PROVEN: no guessed conversion; coverage unknown; P1 BLOCKED',
        "stop_rules": {'clipping_fraction_gt': 0.01, 'no_events': 'PILOT_INCONCLUSIVE_NO_EVENTS', 'model_authorized': False},
        "window_grid": {"window": WINDOW, "stride": STRIDE, "support": "[start,start+224)", "cross_split_windows": False},
        "reference_starts": ref_starts, "reference_limit": REFERENCE_LIMIT,
        "calibration_starts": cal_starts, "calibration_count": CALIBRATION_COUNT,
        "renderer": {"size": [224, 224], "joint_panels": [[0, 112], [112, 224]], "half_height_rows": 7,
                     "missing_interpolation": False, "max_diagnostic_images": IMAGE_CAP},
        "selection_rules": {"pair": "max min(abs(r_fit_half1),abs(r_fit_half2)); same sign; abs(r)>=0.5; lower channel indices break ties",
                            "test_labels_used_for_selection": False},
        "evaluation_rules": {"q": CALIBRATION_COUNT, "threshold_quantile": 0.99,
            "event_iou_primary": 0.1, "event_iou_sensitivity": 0.3,
            "window_ap": "all valid grid windows; label IoU>=0.1; ties grouped; no point adjustment",
            "relation_recall": "NOT OBSERVABLE without mechanism labels",
            "full_event_and_eligible_denominators": "required in label audit"},
        "runtime_caps": {"download_bytes": DOWNLOAD_CAP, "wall_seconds": 1800, "rss_bytes": 2 * 1024**3,
                         "diagnostic_images": IMAGE_CAP, "model_calls": 0, "training_calls": 0},
    }
    raw = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    manifest["manifest_sha256"] = digest
    _write_json(out / "frozen_manifest.json", manifest)
    _write_json(out / "lock.json", {"manifest_sha256": digest, "locked_before_label_access": True})
    # Deterministic fit-only inspection set: up to four references, each with
    # joint, two independent, and two half-height controls, plus six transforms.
    image_dir = out / "diagnostics"
    image_dir.mkdir(exist_ok=False)
    images = []
    for idx, start in enumerate(ref_starts[:4]):
        xa, xb = pair
        a = _normalize(train[start:start + WINDOW, xa], scaler_mean[0], scaler_std[0])
        b = _normalize(train[start:start + WINDOW, xb], scaler_mean[1], scaler_std[1])
        products = [("joint", render_joint(a, b, str(xa), str(xb))),
                    ("independent_a", render_single(a, str(xa))),
                    ("independent_b", render_single(b, str(xb))),
                    ("half_a", render_single(a, str(xa), True)),
                    ("half_b", render_single(b, str(xb), True, panel=1))]
        for name, (image, meta) in products:
            fname = f"ref{idx:02d}_{name}.png"
            image.save(image_dir / fname)
            images.append({"file": fname, "start": start, "metadata": meta})
    # Analytic geometry-only signals, already in standardized chart units.
    first = np.sin(np.arange(WINDOW) * 2 * np.pi / 64)
    second = np.cos(np.arange(WINDOW) * 2 * np.pi / 64)
    for idx, (name, (a, b)) in enumerate(transformation_cases(first, second).items()):
        if idx >= 6:
            break
        panel_a, panel_b = (str(pair[1]), str(pair[0])) if name == "label_swap" else (str(pair[0]), str(pair[1]))
        image, meta = render_joint(a, b, panel_a, panel_b)
        fname = f"transform_{name}.png"
        image.save(image_dir / fname)
        images.append({"file": fname, "start": 0, "source": 'analytic geometry only; no SMD event', "metadata": meta,
                       "semantics_only": True, "missing_support": int(np.count_nonzero(~np.isfinite(a)) + np.count_nonzero(~np.isfinite(b)))})
    if len(images) > IMAGE_CAP:
        raise RuntimeError("diagnostic image cap exceeded")
    _write_json(image_dir / "index.json", {"images": images, "count": len(images), "cap": IMAGE_CAP,
        "encoder_sensitivity_proven": False, "model_calls": 0})
    _write_json(out / 'diagnostics_complete.json', {'manifest_sha256': digest,
        'index_sha256': sha256_file(image_dir / 'index.json'),
        'image_sha256': {p.name: sha256_file(p) for p in sorted(image_dir.glob('*.png'))}})
    return digest


def audit(out: Path, manifest_hash: str, label_index_base: int | None = None):
    if any((out/name).exists() for name in ('audit.json', 'audit_failure.json', 'audit_started.json')):
        raise FileExistsError('Audit already attempted; preserve outcome, no rerun')
    manifest_path = out / "frozen_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError("frozen manifest missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    claimed = manifest.pop("manifest_sha256", None)
    raw = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    actual = hashlib.sha256(raw).hexdigest()
    if claimed != actual or manifest_hash != actual:
        raise ValueError("manifest hash missing or mismatch; label access denied")
    if sha256_file(Path(__file__)) != manifest['code_protocol_sha256']:
        raise ValueError('code changed since lock; label access denied')
    complete = json.loads((out/'diagnostics_complete.json').read_text())
    if complete['manifest_sha256'] != actual or complete['index_sha256'] != sha256_file(out/'diagnostics/index.json'):
        raise ValueError('diagnostics incomplete or changed')
    for name, digest in complete['image_sha256'].items():
        if sha256_file(out/'diagnostics'/name) != digest:
            raise ValueError('diagnostic image changed')
    for name in ("train", "test"):
        expected_size, expected_blob = EXPECTED[name]
        source = out / f"{name}.txt"
        data = source.read_bytes()
        if len(data) != expected_size or git_blob_hash(data) != expected_blob:
            raise ValueError(f"locked {name} input changed; label access denied")
        if sha256_file(source) != manifest["inputs"][f"{name}_sha256"]:
            raise ValueError(f"locked {name} SHA-256 changed; label access denied")
    lock_data = json.loads((out / "lock.json").read_text(encoding="utf-8"))
    if lock_data.get("manifest_sha256") != actual or not lock_data.get("locked_before_label_access"):
        raise ValueError("lock record mismatch; label access denied")
    prior_bytes = 0
    acquisition_path = out / "acquisition.json"
    if acquisition_path.exists():
        prior_bytes = json.loads(acquisition_path.read_text(encoding="utf-8"))["streamed_bytes_including_retries"]
    downloader = Downloader(prior_bytes=prior_bytes, ledger=out/'download_ledger.json')
    with (out/'audit_started.json').open('x', encoding='utf-8') as marker:
        json.dump({'manifest_sha256': actual, 'started_unix': time.time(), 'retry_permitted': False}, marker)
    try:
        files = {name: downloader.fetch(name, out / f"{name}.txt") for name in ("test_label", "interpretation_label")}
        labels = np.loadtxt(out / "test_label.txt", delimiter=",", dtype=np.int64, ndmin=1).reshape(-1)
        test = _load_numeric(out / "test.txt")
        if len(labels) != len(test) or not np.isin(labels, [0, 1]).all():
            raise ValueError("point label shape/value alignment not established")
        def events(indices):
            if not indices:
                return []
            spans, start, prev = [], indices[0], indices[0]
            for idx in indices[1:]:
                if idx != prev + 1:
                    spans.append([start, prev + 1])
                    start = idx
                prev = idx
            spans.append([start, prev + 1])
            return spans
        all_spans = events(np.flatnonzero(labels == 1).tolist())
        horizon = min(len(labels), 4096)
        pilot_spans = [span for span in all_spans if span[0] < horizon and span[1] > 0]
        starts = window_starts(horizon)
        eligible = [span for span in pilot_spans if any(max(0, min(e, span[1]) - max(s, span[0])) / (e - s + span[1] - span[0] - max(0, min(e, span[1]) - max(s, span[0]))) >= 0.1 for s in starts for e in (s + WINDOW,))]
        result = {"status": "P1_CPU_PREFLIGHT_BLOCKED", "point_label_file": files["test_label"],
            "manifest_sha256": actual,
            "blocking_reasons": ['Interpretation interval/channel indexing NOT_PROVEN'],
            "point_label_row_alignment": "verified by row alignment source; parsed length matches test rows",
            "interpretation_file": files["interpretation_label"],
            "interpretation_index_base_and_interval_inclusivity": "NOT_PROVEN",
            "interpretation_coverage": "NOT_PROVEN", "full_test_event_count": len(all_spans),
            "first_4096_point_event_count": len(pilot_spans), "first_4096_full_window_count": len(starts),
            "first_4096_eligible_event_count_iou_0_1": len(eligible),
            "full_event_spans_point_index_half_open": all_spans,
            "pilot_event_spans_point_index_half_open": pilot_spans,
            "model_calls": 0, "training_calls": 0, "streamed_bytes_total": downloader.total,
            "download_cap_bytes": DOWNLOAD_CAP}
        clip = manifest['channels']['fixed_domain_clipping_audit']
        result['clipping_stop_channels'] = {k: [i for i, v in enumerate(values['clipped_fraction']) if v > .01] for k, values in clip.items()}
        if any(result['clipping_stop_channels'].values()):
            result['blocking_reasons'].append('Fixed clipping >1% in one or more channels; no retuning')
        result['pilot_event_feasibility'] = 'PILOT_INCONCLUSIVE_NO_EVENTS' if not eligible else 'EVENTS_PRESENT_NOT_MODEL_EVIDENCE'
        result['all_channel_interpretation_coverage'] = 'NOT_PROVEN'
        result['pair_interpretation_coverage'] = 'NOT_PROVEN'
        _write_json(out / "audit.json", result)
    except Exception as exc:
        _write_json(out / "audit_failure.json", {"error": str(exc), "manifest_sha256": actual,
            "label_download_streamed_bytes": downloader.total, "model_calls": 0, "training_calls": 0})
        raise


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="phase", required=True)
    for phase in ("acquire", "lock"):
        sp = sub.add_parser(phase); sp.add_argument("--out", type=Path, required=True)
    ap = sub.add_parser("audit"); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--manifest-sha256", required=True)
    args = p.parse_args(argv)
    if args.phase == "acquire":
        acquire(args.out)
    elif args.phase == "lock":
        print(lock(args.out))
    else:
        audit(args.out, args.manifest_sha256)


if __name__ == "__main__":
    main()
