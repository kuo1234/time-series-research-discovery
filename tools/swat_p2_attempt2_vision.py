"""Frozen SWaT P2 visual scorer.

Imports for torch/open_clip are intentionally local to ``encode_arms`` so that
case design, rendering tests, and module import never initialize a model/GPU.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

IMAGE_EQUIVALENT_CAP = 800
BATCH_SIZE = 20
IMAGE_SIZE = 224
PATCH_GRID = 14
EXPECTED_CHECKPOINT_SHA256 = "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f"


def _line_pixels(values, center, half_width, top, panel_height):
    """Return integer renderer coordinates for one 224-value channel."""
    vals = np.asarray(values, dtype=np.float64)
    if vals.shape != (IMAGE_SIZE,) or not np.isfinite(vals).all():
        raise ValueError("each rendered signal must contain 224 finite values")
    if not math.isfinite(float(center)) or not math.isfinite(float(half_width)) or half_width <= 0:
        raise ValueError("invalid frozen scaler")
    standardized = np.tanh((vals - center) / half_width)
    x = np.arange(IMAGE_SIZE, dtype=np.int32)
    y = int(top) + np.rint((1.0 - standardized) * (int(panel_height) - 1) / 2.0).astype(np.int32)
    return x, y


def render_pair(pair, center, half_width, *, layout="joint", channel=None):
    """Render FIT101/LIT101 as an RGB PIL image using the frozen geometry."""
    from PIL import Image, ImageDraw

    values = np.asarray(pair)
    if values.shape == (IMAGE_SIZE, 1) and layout == "independent_full" and channel in (0, 1):
        values = np.asarray(values)
    elif values.shape != (IMAGE_SIZE, 2):
        raise ValueError("pair must have shape (224,2), or one channel for independent_full")
    if not np.isfinite(values).all():
        raise ValueError("nonfinite pair values are not renderable")
    if layout not in {"joint", "independent_full", "independent_half"}:
        raise ValueError("unknown renderer layout")
    canvas = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), "white")
    draw = ImageDraw.Draw(canvas)
    channels = [int(channel)] if values.shape[1] == 1 or (layout == "independent_half" and channel in (0, 1)) else range(2)
    for channel in channels:
        if layout == "joint":
            top, height = channel * 112, 112
        elif layout == "independent_half":
            top, height = channel * 112, 112
        else:
            top, height = 0, 224
        source_channel = 0 if values.shape[1] == 1 else channel
        scaler_channel = 0 if values.shape[1] == 1 else channel
        x, y = _line_pixels(values[:, source_channel], center[scaler_channel], half_width[scaler_channel], top, height)
        draw.line(list(zip(x.tolist(), y.tolist())), fill=(20, 20, 20), width=1)
    return canvas


def tensor_from_image(image):
    """Apply the frozen RGB -> float32 [0,1] tensor conversion only."""
    from PIL import Image

    if not isinstance(image, Image.Image) or image.mode != "RGB" or image.size != (224, 224):
        raise ValueError("expected a 224x224 RGB PIL image")
    return np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / np.float32(255.0)


def normalize_feature(feature):
    """Normalize a finite nonzero descriptor, rejecting invalid features."""
    value = np.asarray(feature, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(value))
    if not np.isfinite(value).all() or not math.isfinite(norm) or norm == 0:
        raise ValueError("zero or nonfinite descriptor")
    return value / norm


def pool_patch_tokens(tokens, *, layout):
    """Pool CLS-free (196,D) tokens into normalized FIT101/LIT101 descriptors."""
    tokens = np.asarray(tokens, dtype=np.float32)
    if tokens.ndim != 2 or tokens.shape[0] != PATCH_GRID * PATCH_GRID:
        raise ValueError("encoder must return exactly 196 CLS-free patch tokens")
    grid = tokens.reshape(PATCH_GRID, PATCH_GRID, tokens.shape[-1])
    if layout == "independent_full":
        descriptors = (grid.mean(axis=(0, 1)),)
    elif layout in {"joint", "independent_half"}:
        descriptors = (grid[:7].mean(axis=(0, 1)), grid[7:].mean(axis=(0, 1)))
    else:
        raise ValueError("unknown token layout")
    return tuple(normalize_feature(item) for item in descriptors)


def pool_single_image(tokens, *, layout, channel=0):
    """Pool one image's patch tokens into one normalized channel descriptor."""
    tokens = np.asarray(tokens, dtype=np.float32)
    if tokens.ndim != 2 or tokens.shape[0] != PATCH_GRID * PATCH_GRID:
        raise ValueError("encoder must return exactly 196 CLS-free patch tokens")
    grid = tokens.reshape(PATCH_GRID, PATCH_GRID, tokens.shape[-1])
    if layout == "independent_full":
        pooled = grid.mean(axis=(0, 1))
    elif layout == "independent_half" and channel in (0, 1):
        pooled = grid[channel * 7:(channel + 1) * 7].mean(axis=(0, 1))
    else:
        raise ValueError("invalid single-image pooling request")
    return normalize_feature(pooled)


def score_joint(query, references, *, independent=False):
    """Score normalized (FIT101,LIT101) descriptors against paired references."""
    q = tuple(normalize_feature(x) for x in query)
    refs = [tuple(normalize_feature(x) for x in row) for row in references]
    if len(q) != 2 or not refs or any(len(row) != 2 for row in refs):
        raise ValueError("paired scoring requires nonempty two-channel descriptors")
    distances = np.asarray([[(1.0 - float(np.dot(q[k], row[k]))) for k in range(2)]
                            for row in refs], dtype=np.float64)
    if independent:
        return float((distances[:, 0].min() + distances[:, 1].min()) / 2.0)
    return float(np.min(distances.mean(axis=1)))


class _Ledger:
    """Write-ahead encode accounting; failed attempts remain charged."""

    def __init__(self, path, cap=IMAGE_EQUIVALENT_CAP):
        self.path = Path(path)
        if self.path.exists():
            raise FileExistsError("encode ledger already exists; this runner is one-shot")
        self.cap = int(cap)
        self.image_equivalents = 0
        self.forward_invocations = 0
        self.attempts = []

    def before_attempt(self, arm, count, batch_size):
        count = int(count)
        if count <= 0 or self.image_equivalents + count > self.cap:
            raise RuntimeError("image-equivalent cap reached")
        if count > batch_size:
            raise ValueError("attempt exceeds fixed batch size; no fallback batching")
        self.image_equivalents += count
        self.forward_invocations += 1
        self.attempts.append({"arm": arm, "image_equivalents": count,
                              "forward_invocation": self.forward_invocations,
                              "status": "attempt_started"})
        self._write()

    def finish_attempt(self, status):
        self.attempts[-1]["status"] = status
        self._write()

    def _write(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps({"image_equivalents": self.image_equivalents,
                                   "forward_invocations": self.forward_invocations,
                                   "cap": self.cap, "attempts": self.attempts},
                                  indent=2, allow_nan=False), encoding="utf-8")
        tmp.replace(self.path)


def encode_arms(normal_pair, attack_pair, manifest, checkpoint, output_dir):
    """Run the frozen I-full, J-joint, I-half, and joint independent scorer.

    This entry point performs inference when called. It loads no source data;
    callers must provide already validated arrays and an externally authorized
    invocation. Features are written only under ``output_dir``.
    """
    import hashlib
    import resource
    import torch
    import open_clip

    started = time.perf_counter()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    normal = np.asarray(normal_pair)
    attack = np.asarray(attack_pair)
    if normal.ndim != 2 or normal.shape[1] != 2 or attack.ndim != 2 or attack.shape[1] != 2:
        raise ValueError("normal_pair and attack_pair must have shape (n,2)")
    scaler = manifest["scaler"]
    center, half_width = np.asarray(scaler["center"]), np.asarray(scaler["half_width"])
    refs = list(map(int, manifest["reference_starts"]))
    calibration = list(map(int, manifest["calibration_starts"]))
    cases = manifest["case_index"]["cases"]
    if len(refs) != 32 or len(calibration) != 20 or len(cases) != 48:
        raise ValueError("manifest cohort must contain R32, Q20, and 48 cases")
    if not Path(checkpoint).is_file():
        raise FileNotFoundError("local OpenAI ViT-B-16 checkpoint is required")
    digest = hashlib.sha256()
    with Path(checkpoint).open("rb") as checkpoint_file:
        for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
            digest.update(chunk)
    checkpoint_sha = digest.hexdigest()
    if checkpoint_sha != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError("checkpoint SHA256 differs from the frozen OpenAI ViT-B-16 file")
    ledger = _Ledger(output_dir / "encode_ledger.json")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; no CPU fallback is permitted")
    device = torch.device("cuda")
    load_started = time.perf_counter()
    from tools.swat_openai_jit_loader import load_verified_openai
    model, loader_evidence = load_verified_openai(checkpoint)
    model = model.to(device).eval()
    if hasattr(model, "visual") and hasattr(model.visual, "output_tokens"):
        model.visual.output_tokens = True
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    cold_load_seconds = time.perf_counter() - load_started
    arm_peaks = {}

    stages = ("render", "transfer", "encode", "pooling", "reference_build", "memory_nn", "cache_write")
    arm_timings = {arm: {key: 0.0 for key in stages} for arm in ("I-full", "J-joint", "I-half")}
    memory = {arm: {} for arm in ("I-full", "J-joint", "I-half")}
    all_items = [("reference", i, start) for i, start in enumerate(refs)]
    all_items += [("calibration", i, start) for i, start in enumerate(calibration)]
    all_items += [("case", item["case_id"], int(item["start"])) for item in cases]

    def source_for(kind):
        return normal if kind in {"reference", "calibration"} else attack

    def render_item(source, start, layout):
        pair = source[start:start + IMAGE_SIZE]
        if pair.shape != (IMAGE_SIZE, 2) or not np.isfinite(pair).all():
            raise ValueError("manifest start is outside finite paired source support")
        if layout == "I-full":
            return [render_pair(pair[:, [channel]], center[channel:channel+1],
                                half_width[channel:channel+1], layout="independent_full", channel=channel)
                    for channel in (0, 1)]
        if layout == "I-half":
            return [render_pair(pair, center, half_width, layout="independent_half", channel=channel)
                    for channel in (0, 1)]
        return [render_pair(pair, center, half_width, layout="joint")]

    # Two extra images per arm are charged as warmup; their first output is also
    # the 196-token API check. The formal cohort is subsequently encoded once.
    for arm in ("I-full", "J-joint", "I-half"):
        arm_started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        warm_source = normal
        warm_images = []
        for warm_start in refs[:2]:
            t0 = time.perf_counter()
            warm_images.extend(render_item(warm_source, warm_start, arm))
            arm_timings[arm]["render"] += time.perf_counter() - t0
        # Each visual arm has exactly two warmup image-equivalents.
        warm_images = warm_images[:2]
        ledger.before_attempt(arm, 2, BATCH_SIZE)
        try:
            t0 = time.perf_counter()
            tensor = torch.from_numpy(np.stack([tensor_from_image(image) for image in warm_images])).to(device=device, dtype=torch.float32)
            torch.cuda.synchronize()
            arm_timings[arm]["transfer"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            with torch.inference_mode():
                warm_result = model.encode_image(tensor)
            torch.cuda.synchronize()
            arm_timings[arm]["encode"] += time.perf_counter() - t0
            if (not isinstance(warm_result, (tuple, list)) or len(warm_result) != 2
                    or warm_result[1].shape[1:] != (196, 768)
                    or not torch.isfinite(warm_result[1]).all()):
                raise ValueError("first warmup failed the exact 196 patch-token check")
            del warm_result, tensor
            torch.cuda.synchronize()
            ledger.finish_attempt("success")
        except BaseException:
            ledger.finish_attempt("failed")
            raise
        expanded = []
        for kind, key, start in all_items:
            source = source_for(kind)
            t0 = time.perf_counter()
            images = render_item(source, start, arm)
            arm_timings[arm]["render"] += time.perf_counter() - t0
            for channel, image in enumerate(images):
                expanded.append((kind, key, channel, image))
        embeddings = []
        for offset in range(0, len(expanded), BATCH_SIZE):
            batch = expanded[offset:offset + BATCH_SIZE]
            ledger.before_attempt(arm, len(batch), BATCH_SIZE)
            try:
                t0 = time.perf_counter()
                array = np.stack([tensor_from_image(row[3]) for row in batch])
                tensor = torch.from_numpy(array).to(device=device, dtype=torch.float32)
                torch.cuda.synchronize()
                arm_timings[arm]["transfer"] += time.perf_counter() - t0
                t0 = time.perf_counter()
                with torch.inference_mode():
                    result = model.encode_image(tensor)
                torch.cuda.synchronize()
                arm_timings[arm]["encode"] += time.perf_counter() - t0
                if not isinstance(result, (tuple, list)) or len(result) != 2:
                    raise ValueError("encoder did not return pooled and patch-token outputs")
                _, patch_tokens = result
                if patch_tokens.ndim != 3 or patch_tokens.shape[1:] != (196, 768) or not torch.isfinite(patch_tokens).all():
                    raise ValueError("encoder output must have shape (batch,196,768) and be finite")
                t0 = time.perf_counter()
                for token_row, item in zip(patch_tokens.detach().float().cpu().numpy(), batch):
                    embeddings.append((item[:3], token_row))
                arm_timings[arm]["pooling"] += time.perf_counter() - t0
                del patch_tokens, result, tensor, _
                torch.cuda.synchronize()
                ledger.finish_attempt("success")
            except BaseException:
                ledger.finish_attempt("failed")
                raise

        by_item = {}
        for (kind, key, channel), token_row in embeddings:
            t0 = time.perf_counter()
            if arm == "J-joint":
                desc = pool_patch_tokens(token_row, layout="joint")
            else:
                desc = (pool_single_image(token_row, layout="independent_full" if arm == "I-full" else "independent_half", channel=channel),)
            arm_timings[arm]["pooling"] += time.perf_counter() - t0
            by_item.setdefault((kind, key), {})[channel] = desc
        t0 = time.perf_counter()
        for (kind, key), channel_map in by_item.items():
            if arm == "J-joint":
                memory[arm][(kind, key)] = channel_map[0]
            else:
                memory[arm][(kind, key)] = (channel_map[0][0], channel_map[1][0])
        arm_timings[arm]["reference_build"] += time.perf_counter() - t0
        cache_started=time.perf_counter()
        cache_arrays={f'{i}_{c}':memory[arm][(row[0],row[1])][c] for i,row in enumerate(all_items) for c in (0,1)}
        np.savez_compressed(output_dir/(arm+'_features.npz'),**cache_arrays)
        arm_timings[arm]['cache_write']=time.perf_counter()-cache_started
        torch.cuda.synchronize()
        arm_peaks[arm] = {"allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
                          "reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
                          "wall_seconds": time.perf_counter() - arm_started}

    score_rows = {}
    for arm in ("I-full", "J-joint", "I-half"):
        reference = [memory[arm][("reference", i)] for i in range(len(refs))]
        for kind, key, _ in all_items:
            if kind not in {"calibration", "case"}:
                continue
            t0 = time.perf_counter()
            query = memory[arm][(kind, key)]
            score = score_joint(query, reference)
            independent_score = score_joint(query, reference, independent=True) if arm == "J-joint" else None
            arm_timings[arm]["memory_nn"] += time.perf_counter() - t0
            score_rows[(arm, kind, key)] = {"score": score, "independent_score": independent_score}

    feature_path = output_dir / "features.npz"
    arrays = {}
    for arm in memory:
        for idx, row in enumerate(all_items):
            item = memory[arm][(row[0], row[1])]
            arrays[f"{arm}_{idx}_0"] = item[0]
            arrays[f"{arm}_{idx}_1"] = item[1]
    t0 = time.perf_counter()
    np.savez_compressed(feature_path, **arrays)
    cache_write_seconds = time.perf_counter() - t0
    encoded_scores = {
        "case_scores": {arm: {str(item["case_id"]): score_rows[(arm, "case", item["case_id"])]["score"]
                              for item in cases} for arm in memory},
        "calibration_scores": {arm: [score_rows[(arm, "calibration", i)]["score"] for i in range(20)]
                                for arm in memory},
        "joint_independent_calibration_scores": [
            score_rows[("J-joint", "calibration", i)]["independent_score"] for i in range(20)],
        "joint_independent_scorer": {str(item["case_id"]): score_rows[("J-joint", "case", item["case_id"])]["independent_score"] for item in cases},
    }
    result = {"status": "ENCODED", "checkpoint_sha256": checkpoint_sha,
              "loader_evidence":loader_evidence, "open_clip_version": getattr(open_clip, "__version__", "unknown"),
              "torch_version": torch.__version__, "model_cold_load_seconds": cold_load_seconds,
              "device": str(device), "batch_size": BATCH_SIZE,
              "image_equivalents": ledger.image_equivalents,
              "forward_invocations": ledger.forward_invocations,
              "counts_by_arm": {arm: sum(x["image_equivalents"] for x in ledger.attempts if x["arm"] == arm) for arm in memory},
              "forward_invocations_by_arm": {arm: sum(x["arm"] == arm for x in ledger.attempts) for arm in memory},
              "arm_resource_and_wall": arm_peaks,
              "timings_seconds_by_arm": arm_timings,
              "feature_cache_write_seconds": cache_write_seconds,
              "timings_seconds": {"end_to_end": time.perf_counter() - started},
              "process_peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
              "feature_cache": str(feature_path), "scores": encoded_scores}
    (output_dir / "scores.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    return result
