#!/usr/bin/env python3
"""Pinned ARM64 S4 image caches for the x86_64 S7-P2-A2 encoder."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import shutil
import socket
import sys
import tempfile
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

import numpy as np


CACHE_SCHEMA = "s7-p2-a2-s4-arm64-png-render-cache-v1"
CACHE_FORMAT = "zip/png/rgb8"
CACHE_HOST = "spark-3994"
CACHE_ARCH = "aarch64"
S4_MANIFEST_SHA256 = (
    "de903a2401803bdf563e8d38f574643cb755dff75157c301568f8d643111e62f"
)
S4_UPSTREAM_COMMIT = "0be0fc5"
S4_WEIGHTS_SHA256 = (
    "8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba"
)
IMAGE_SHAPE = (3, 240, 240)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    digest = hashlib.sha256()
    array = np.asarray(value)
    if array.ndim == 0:
        digest.update(np.ascontiguousarray(array).view(np.uint8))
    else:
        for start in range(0, array.shape[0], 64):
            digest.update(
                np.ascontiguousarray(array[start:start + 64]).view(np.uint8)
            )
    return digest.hexdigest()


def id_file_stem(series_id: str) -> str:
    return hashlib.sha256(str(series_id).encode("utf-8")).hexdigest()[:24]


def render_cache_paths(cache_dir: Path, series_id: str) -> tuple[Path, Path]:
    stem = id_file_stem(series_id)
    cache_dir = Path(cache_dir)
    return cache_dir / f"{stem}.zip", cache_dir / f"{stem}.json"


def _image_entry_name(index: int) -> str:
    return f"images/{index:08d}.png"


def _png_for_image(image: np.ndarray) -> bytes:
    from PIL import Image

    image = np.asarray(image, dtype=np.float32)
    if image.shape != IMAGE_SHAPE or not np.isfinite(image).all():
        raise ValueError(f"expected finite float32 image with shape {IMAGE_SHAPE}")
    rgb = np.rint(np.moveaxis(image, 0, -1) * 255.0)
    if np.any(rgb < 0) or np.any(rgb > 255):
        raise ValueError("rendered pixels fall outside uint8 RGB range")
    rgb = rgb.astype(np.uint8)
    restored = np.moveaxis(
        rgb.astype(np.float32) / np.float32(255.0), -1, 0
    )
    if not np.array_equal(restored, image):
        raise ValueError("float32 renderer pixels do not round-trip through RGB8")
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG", optimize=False)
    payload = buffer.getvalue()
    with Image.open(io.BytesIO(payload)) as decoded:
        decoded_rgb = np.asarray(decoded.convert("RGB"), dtype=np.uint8)
    if not np.array_equal(decoded_rgb, rgb):
        raise ValueError("PNG cache encoding changed rendered RGB pixels")
    return payload


def write_render_cache(
    cache_dir: Path,
    series_id: str,
    images: np.ndarray,
    *,
    expected_image_sha256: str,
    raw_series_sha256: str,
    normalized_series_sha256: str,
    s4_artifact_code_sha256: str,
    upstream_commit: str,
    provenance: Mapping,
) -> dict:
    """Write a lossless per-window PNG cache and an integrity-bound sidecar."""
    cache_dir = Path(cache_dir)
    archive_path, metadata_path = render_cache_paths(cache_dir, series_id)
    n_views = len(images)
    if images.ndim != 4 or tuple(images.shape[1:]) != IMAGE_SHAPE:
        raise ValueError(
            f"{series_id}: invalid renderer image shape {tuple(images.shape)}"
        )
    if images.dtype != np.float32:
        raise ValueError(
            f"{series_id}: renderer images must be float32, got {images.dtype}"
        )
    if not expected_image_sha256 or len(expected_image_sha256) != 64:
        raise ValueError(f"{series_id}: invalid pinned image SHA-256")
    if upstream_commit[:7] != S4_UPSTREAM_COMMIT:
        raise ValueError(f"{series_id}: render cache upstream commit mismatch")
    if (
        socket.gethostname().split(".")[0] != CACHE_HOST
        or platform.machine().lower() not in {"aarch64", "arm64"}
    ):
        raise RuntimeError(
            f"render caches must be produced on {CACHE_HOST} ({CACHE_ARCH}); "
            f"observed {socket.gethostname()} / {platform.machine()}"
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    if archive_path.exists() or metadata_path.exists():
        if archive_path.is_file() and metadata_path.is_file():
            try:
                existing = json.loads(
                    metadata_path.read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError):
                existing = {}
            expected_existing = {
                "schema": CACHE_SCHEMA,
                "id": str(series_id),
                "n_views": int(n_views),
                "image_sha256": str(expected_image_sha256),
                "raw_series_sha256": str(raw_series_sha256),
                "normalized_series_sha256": str(normalized_series_sha256),
                "s4_artifact_code_sha256": str(s4_artifact_code_sha256),
                "upstream_commit": str(upstream_commit),
                "render_host": CACHE_HOST,
                "render_arch": CACHE_ARCH,
            }
            if (
                all(existing.get(k) == v for k, v in expected_existing.items())
                and existing.get("cache_file_sha256") == sha256_file(archive_path)
            ):
                return existing
        raise FileExistsError(
            f"{series_id}: refusing to overwrite incomplete or invalid render cache"
        )

    staged_archive = archive_path.with_name(
        f".{archive_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    staged_metadata = metadata_path.with_name(
        f".{metadata_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    image_digest = hashlib.sha256()
    try:
        with zipfile.ZipFile(
            staged_archive, mode="w", compression=zipfile.ZIP_STORED
        ) as archive:
            for index in range(n_views):
                image = np.ascontiguousarray(images[index], dtype=np.float32)
                image_digest.update(image.view(np.uint8))
                archive.writestr(_image_entry_name(index), _png_for_image(image))
        observed_image_sha256 = image_digest.hexdigest()
        if observed_image_sha256 != expected_image_sha256:
            raise ValueError(
                f"{series_id}: ARM64 render does not match pinned S4 image SHA "
                f"({observed_image_sha256} != {expected_image_sha256})"
            )

        metadata = {
            "schema": CACHE_SCHEMA,
            "id": str(series_id),
            "cache_format": CACHE_FORMAT,
            "n_views": int(n_views),
            "image_shape": [int(n_views), *IMAGE_SHAPE],
            "image_dtype": "float32",
            "cached_pixel_dtype": "uint8",
            "image_sha256": observed_image_sha256,
            "raw_series_sha256": str(raw_series_sha256),
            "normalized_series_sha256": str(normalized_series_sha256),
            "s4_artifact_code_sha256": str(s4_artifact_code_sha256),
            "upstream_commit": str(upstream_commit),
            "render_host": socket.gethostname(),
            "render_arch": platform.machine().lower(),
            "python_version": platform.python_version(),
            "provenance": dict(provenance),
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        metadata["cache_file_sha256"] = sha256_file(staged_archive)
        with staged_metadata.open("w", encoding="utf-8") as stream:
            json.dump(metadata, stream, sort_keys=True, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(staged_archive, archive_path)
        os.replace(staged_metadata, metadata_path)
        return metadata
    finally:
        for staged in (staged_archive, staged_metadata):
            try:
                staged.unlink()
            except FileNotFoundError:
                pass


def _allocate_images(
    n_views: int, scratch_dir: Path
) -> np.ndarray:
    shape = (n_views, *IMAGE_SHAPE)
    if n_views > 512:
        scratch_dir.mkdir(parents=True, exist_ok=True)
        return np.lib.format.open_memmap(
            scratch_dir / f"render_cache_{os.getpid()}.npy",
            mode="w+",
            dtype=np.float32,
            shape=shape,
        )
    return np.empty(shape, dtype=np.float32)


def load_render_cache(
    cache_dir: Path,
    series_id: str,
    *,
    expected_image_sha256: str,
    raw_series_sha256: str,
    normalized_series_sha256: str,
    s4_artifact_code_sha256: str,
    upstream_commit: str,
    n_views: int,
    scratch_dir: Path,
) -> tuple[np.ndarray, dict] | None:
    """Load and validate an ARM64 cache; missing files return None, bad files fail."""
    archive_path, metadata_path = render_cache_paths(cache_dir, series_id)
    if not archive_path.exists() and not metadata_path.exists():
        return None
    if not archive_path.is_file() or not metadata_path.is_file():
        raise ValueError(f"{series_id}: incomplete S4 render cache pair")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{series_id}: unreadable S4 render-cache receipt") from exc

    expected_values = {
        "schema": CACHE_SCHEMA,
        "id": str(series_id),
        "cache_format": CACHE_FORMAT,
        "n_views": int(n_views),
        "image_shape": [int(n_views), *IMAGE_SHAPE],
        "image_dtype": "float32",
        "cached_pixel_dtype": "uint8",
        "image_sha256": str(expected_image_sha256),
        "raw_series_sha256": str(raw_series_sha256),
        "normalized_series_sha256": str(normalized_series_sha256),
        "s4_artifact_code_sha256": str(s4_artifact_code_sha256),
        "upstream_commit": str(upstream_commit),
        "render_host": CACHE_HOST,
        "render_arch": CACHE_ARCH,
    }
    for key, expected in expected_values.items():
        if metadata.get(key) != expected:
            raise ValueError(
                f"{series_id}: render-cache receipt {key} mismatch "
                f"({metadata.get(key)!r} != {expected!r})"
            )
    provenance = metadata.get("provenance")
    if (
        not isinstance(provenance, dict)
        or provenance.get("render_method") not in {
            "pinned_harness_render_views",
            "pinned_upstream_draw_image_reference",
        }
        or not isinstance(provenance.get("renderer_program_sha256"), str)
        or len(provenance["renderer_program_sha256"]) != 64
    ):
        raise ValueError(f"{series_id}: invalid render-cache provenance")
    cache_sha256 = metadata.get("cache_file_sha256")
    if (
        not isinstance(cache_sha256, str)
        or len(cache_sha256) != 64
        or sha256_file(archive_path) != cache_sha256
    ):
        raise ValueError(f"{series_id}: render-cache archive SHA-256 mismatch")

    images = _allocate_images(n_views, Path(scratch_dir))
    expected_names = [_image_entry_name(i) for i in range(n_views)]
    from PIL import Image

    png_sha256_by_view = []
    try:
        with zipfile.ZipFile(archive_path, mode="r") as archive:
            names = archive.namelist()
            if names != expected_names:
                raise ValueError(
                    f"{series_id}: render-cache members are missing, reordered, "
                    "or unexpected"
                )
            for index, name in enumerate(expected_names):
                payload = archive.read(name)
                png_sha256_by_view.append(hashlib.sha256(payload).hexdigest())
                with Image.open(io.BytesIO(payload)) as image:
                    image.load()
                    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
                if rgb.shape != (240, 240, 3):
                    raise ValueError(
                        f"{series_id}: cache frame {index} has shape {rgb.shape}"
                    )
                images[index] = np.moveaxis(
                    rgb.astype(np.float32) / np.float32(255.0), -1, 0
                )
    except (OSError, zipfile.BadZipFile, KeyError) as exc:
        raise ValueError(f"{series_id}: unreadable S4 render-cache archive") from exc

    if isinstance(images, np.memmap):
        images.flush()
    observed_image_sha256 = array_sha256(images)
    if observed_image_sha256 != expected_image_sha256:
        raise ValueError(
            f"{series_id}: decoded render-cache image SHA mismatch "
            f"({observed_image_sha256} != {expected_image_sha256})"
        )
    metadata["png_bytes_sha256_by_view"] = png_sha256_by_view
    metadata["png_bytes_sha256"] = hashlib.sha256(
        "".join(png_sha256_by_view).encode("ascii")
    ).hexdigest()
    metadata["decoded_image_sha256"] = observed_image_sha256
    return images, metadata


def _read_s7_hashes(path: Path) -> dict[str, dict[str, str]]:
    hashes = {}
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"id", "sha256", "z_sha256"}
        if not required.issubset(set(reader.fieldnames or ())):
            raise ValueError(f"{path}: missing S7 series hash columns")
        for row in reader:
            sid = str(row.get("id", ""))
            if sid:
                hashes[sid] = {
                    "raw_series_sha256": str(row.get("sha256", "")).lower(),
                    "normalized_series_sha256": str(row.get("z_sha256", "")).lower(),
                }
    return hashes


def _load_s4_metadata(artifact_path: Path, series_id: str) -> dict:
    with np.load(artifact_path, allow_pickle=False) as archive:
        if "meta_json" not in archive.files:
            raise ValueError(f"{series_id}: S4 artifact has no meta_json")
        metadata = json.loads(str(archive["meta_json"].item()))
    if str(metadata.get("id", "")) != str(series_id):
        raise ValueError(f"{series_id}: S4 artifact metadata ID mismatch")
    if str(metadata.get("upstream_commit", ""))[:7] != S4_UPSTREAM_COMMIT:
        raise ValueError(f"{series_id}: S4 artifact upstream commit mismatch")
    if metadata.get("weights_sha256") != S4_WEIGHTS_SHA256:
        raise ValueError(f"{series_id}: S4 artifact weight SHA mismatch")
    image_sha = metadata.get("render_settings", {}).get("image_sha256")
    if not isinstance(image_sha, str) or len(image_sha) != 64:
        raise ValueError(f"{series_id}: S4 artifact has no valid image SHA")
    return metadata


def require_renderable_manifest_status(series_id: str, status: str) -> None:
    """Accept successful artifacts, including de-duplicated S4 alias rows."""
    if str(status) not in {"ok", "aliased"}:
        raise ValueError(
            f"{series_id}: S4 manifest status is not renderable ({status!r})"
        )


def _render_upstream_reference(
    x: np.ndarray,
    preprocess,
    draw_image,
    *,
    scratch_dir: Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce the pre-optimization S4 renderer's upstream draw_image loop."""
    from s4_vit4ts import STEP, W

    z = np.asarray(preprocess(np.asarray(x, dtype=float)), dtype=np.float64)
    starts = np.arange(0, len(z) - W + 1, STEP, dtype=np.int64)
    shape = (len(starts), 3, W, W)
    if len(starts) > 512:
        scratch_dir.mkdir(parents=True, exist_ok=True)
        images = np.lib.format.open_memmap(
            scratch_dir / "upstream_reference_images.npy",
            mode="w+",
            dtype=np.float32,
            shape=shape,
        )
    else:
        images = np.empty(shape, dtype=np.float32)
    params = ("-", 1, "*", 0.1, "black", (0, 1))
    for index, start in enumerate(starts):
        image, _ = draw_image(
            series_id="s4",
            save_path=".",
            time_series=z[start:start + W],
            time_points=np.arange(start, start + W, dtype=np.float64),
            override=True,
            save_image=False,
            image_size=(W, W),
            dpi=100,
            plot_params=params,
            transform_type="line",
        )
        if image.shape != (3, W, W):
            raise ValueError(f"unexpected upstream image shape: {image.shape}")
        images[index] = np.asarray(image, dtype=np.float32)
    if isinstance(images, np.memmap):
        images.flush()
    return z, images


def _render_one(
    *,
    sid: str,
    args,
    s4_vit4ts,
    preprocess,
    draw_image,
    x: np.ndarray,
    expected_image_sha256: str,
) -> tuple[np.ndarray, str, Path]:
    scratch = Path(tempfile.mkdtemp(
        prefix=f"{id_file_stem(sid)}.",
        dir=args.scratch_dir,
    ))
    try:
        z, images = s4_vit4ts.render_views(
            x, preprocess, draw_image, 0.1, scratch / "fast"
        )
        observed = s4_vit4ts.array_sha256(images)
        if observed == expected_image_sha256:
            return images, "pinned_harness_render_views", scratch
        if isinstance(images, np.memmap):
            images.flush()
            images._mmap.close()
        del images, z

        z, images = _render_upstream_reference(
            x, preprocess, draw_image, scratch_dir=scratch / "upstream"
        )
        observed = s4_vit4ts.array_sha256(images)
        if observed != expected_image_sha256:
            raise RuntimeError(
                f"{sid}: neither ARM64 renderer path matches pinned S4 image SHA "
                f"(upstream={observed}, expected={expected_image_sha256})"
            )
        return images, "pinned_upstream_draw_image_reference", scratch
    except Exception:
        shutil.rmtree(scratch, ignore_errors=True)
        raise


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Render selected S4 images on the original ARM64 host for exact "
            "x86_64 GPU token encoding. This command never runs a GPU forward."
        )
    )
    parser.add_argument("--ids", nargs="+", required=True)
    parser.add_argument(
        "--s4-artifact-manifest",
        type=Path,
        default=(
            Path.home()
            / "core2612/S4_BENCH/out/dev_full_plus_rarity_v1/"
            "dev_core_v1/dev_core_manifest.json"
        ),
    )
    parser.add_argument(
        "--s7-series-manifest",
        type=Path,
        default=Path.home() / "core2612/S7/inputs/dev_series_v1.csv",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path.home() / "core2612/S4_BENCH/data/series",
    )
    parser.add_argument(
        "--harness-dir",
        type=Path,
        default=(
            Path.home()
            / "core2612/S4_BENCH/code/dev_full_plus_rarity_v1"
        ),
    )
    parser.add_argument(
        "--upstream-src",
        type=Path,
        default=Path.home() / "core2612/S4_BENCH/code/upstream/src",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--scratch-dir",
        type=Path,
        default=Path.home() / "core2612/S7_P2_A2_render_scratch",
    )
    parser.add_argument("--expected-host", default=CACHE_HOST)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    host = socket.gethostname().split(".")[0]
    if host != args.expected_host or platform.machine().lower() not in {
        "aarch64", "arm64",
    }:
        raise RuntimeError(
            "S4 render cache generation is restricted to the original ARM64 "
            f"host {args.expected_host}; observed {host}/{platform.machine()}"
        )
    if len(set(map(str, args.ids))) != len(args.ids):
        raise ValueError("--ids must not contain duplicates")

    manifest_sha = sha256_file(args.s4_artifact_manifest)
    if manifest_sha != S4_MANIFEST_SHA256:
        raise RuntimeError(
            "S4 artifact manifest is not the pinned DEV manifest "
            f"({manifest_sha} != {S4_MANIFEST_SHA256})"
        )
    with args.s4_artifact_manifest.open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    series_rows = manifest.get("series")
    if not isinstance(series_rows, list):
        raise ValueError("S4 manifest has no series array")
    rows_by_id = {
        str(row.get("id", "")): row for row in series_rows
        if isinstance(row, dict) and row.get("id")
    }
    s7_hashes = _read_s7_hashes(args.s7_series_manifest)
    missing = set(map(str, args.ids)) - set(rows_by_id)
    if missing:
        raise ValueError(f"IDs absent from pinned S4 manifest: {sorted(missing)}")
    missing = set(map(str, args.ids)) - set(s7_hashes)
    if missing:
        raise ValueError(f"IDs absent from S7 series manifest: {sorted(missing)}")

    sys.path.insert(0, str(args.harness_dir.resolve()))
    import s4_vit4ts

    torch = __import__("torch")
    if torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is visible despite the CPU-only render-cache environment"
        )
    if s4_vit4ts.sha256_file(args.harness_dir / "s4_vit4ts.py") != (
        "a775695c02a523eee2b13f1a552d5b1d7a4c631bd88739be11ebd3c7261115fc"
    ):
        raise RuntimeError("unexpected ARM64 S4 harness source")
    _, _, preprocess, draw_image, upstream_commit = s4_vit4ts.load_source(
        args.upstream_src, S4_UPSTREAM_COMMIT
    )
    package_versions = s4_vit4ts.package_versions()
    args.scratch_dir.mkdir(parents=True, exist_ok=True)

    for sid in map(str, args.ids):
        manifest_row = rows_by_id[sid]
        require_renderable_manifest_status(sid, manifest_row.get("status"))
        artifact_path = Path(str(manifest_row["path"]))
        artifact_file_sha = str(manifest_row.get("output_sha256", ""))
        if not artifact_path.is_file() or sha256_file(artifact_path) != artifact_file_sha:
            raise ValueError(f"{sid}: S4 artifact file SHA does not match manifest")
        artifact_meta = _load_s4_metadata(artifact_path, sid)
        expected_image_sha = str(
            artifact_meta["render_settings"]["image_sha256"]
        ).lower()
        artifact_code_sha = str(artifact_meta.get("code_sha256", ""))
        if len(artifact_code_sha) != 64:
            raise ValueError(f"{sid}: S4 artifact code SHA is invalid")
        if artifact_meta.get("package_versions") != package_versions:
            raise RuntimeError(
                f"{sid}: ARM64 render package versions differ from S4 artifact"
            )
        render_settings = artifact_meta["render_settings"]
        if (
            int(render_settings.get("window", -1)) != 240
            or int(render_settings.get("stride", -1)) != 60
            or render_settings.get("canvas") != [240, 240]
            or int(render_settings.get("dpi", -1)) != 100
            or float(render_settings.get("marker_size", -1)) != 0.1
        ):
            raise ValueError(f"{sid}: unsupported pinned S4 render settings")

        input_path = (
            args.data_dir
            / f"{hashlib.sha256(sid.encode('utf-8')).hexdigest()[:24]}.npz"
        )
        with np.load(input_path, allow_pickle=False) as record:
            required = {"id", "x", "sha256", "z_sha256"}
            if not required.issubset(record.files):
                raise ValueError(f"{sid}: S4 raw-series record lacks hash fields")
            record_id = str(record["id"].item())
            x = np.asarray(record["x"], dtype=np.float64)
            raw_sha = str(record["sha256"].item()).lower()
            normalized_sha = str(record["z_sha256"].item()).lower()
        if record_id != sid:
            raise ValueError(f"{sid}: raw-series record ID mismatch")
        if (
            raw_sha != s7_hashes[sid]["raw_series_sha256"]
            or normalized_sha != s7_hashes[sid]["normalized_series_sha256"]
            or raw_sha != str(artifact_meta.get("raw_sha256", "")).lower()
            or normalized_sha != str(artifact_meta.get("z_sha256", "")).lower()
        ):
            raise ValueError(f"{sid}: S4 raw/normalized series SHA mismatch")

        images, render_method, render_scratch = _render_one(
            sid=sid,
            args=args,
            s4_vit4ts=s4_vit4ts,
            preprocess=preprocess,
            draw_image=draw_image,
            x=x,
            expected_image_sha256=expected_image_sha,
        )
        provenance = {
            "render_method": render_method,
            "renderer_program_sha256": sha256_file(Path(__file__)),
            "harness_sha256": s4_vit4ts.sha256_file(
                args.harness_dir / "s4_vit4ts.py"
            ),
            "upstream_source_sha256": s4_vit4ts.source_sha(args.upstream_src),
            "package_versions": package_versions,
            "python_version": platform.python_version(),
            "host": socket.gethostname(),
            "architecture": platform.machine().lower(),
            "s4_artifact_file_sha256": artifact_file_sha,
            "s4_artifact_code_sha256": artifact_code_sha,
            "s4_artifact_manifest_sha256": manifest_sha,
            "s4_manifest_status": manifest_row["status"],
            "s4_source_id": manifest_row.get("source_id"),
        }
        try:
            metadata = write_render_cache(
                args.cache_dir,
                sid,
                images,
                expected_image_sha256=expected_image_sha,
                raw_series_sha256=raw_sha,
                normalized_series_sha256=normalized_sha,
                s4_artifact_code_sha256=artifact_code_sha,
                upstream_commit=str(artifact_meta["upstream_commit"]),
                provenance=provenance,
            )
        finally:
            if isinstance(images, np.memmap):
                images.flush()
                images._mmap.close()
            del images
            shutil.rmtree(render_scratch, ignore_errors=True)
        print(json.dumps({
            "id": sid,
            "status": "render_cache_ready",
            "n_views": metadata["n_views"],
            "image_sha256": metadata["image_sha256"],
            "cache_file_sha256": metadata["cache_file_sha256"],
            "cache_file_bytes": render_cache_paths(args.cache_dir, sid)[0].stat().st_size,
            "render_host": metadata["render_host"],
            "render_arch": metadata["render_arch"],
            "render_method": render_method,
        }, sort_keys=True), flush=True)
        del x
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
