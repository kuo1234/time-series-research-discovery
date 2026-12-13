#!/usr/bin/env python3
"""Lossless byte-shuffled zlib container for large float32 Stage 7 tokens."""
from __future__ import annotations

import hashlib
import json
import os
import struct
import zlib
from pathlib import Path

import numpy as np

MAGIC = b"S7TOKN1\0"
HEADER_LENGTH = struct.Struct("<I")
CHUNK_LENGTHS = struct.Struct("<II")
CHUNK_FLOATS = 4 * 1024 * 1024
CODEC = "byte-shuffle+zlib-level1"


def _shuffle_bytes(values: np.ndarray) -> bytes:
    raw = np.ascontiguousarray(values, dtype=np.float32).view(np.uint8)
    words = raw.reshape(-1, 4)
    return words.T.copy().reshape(-1).tobytes()


def _unshuffle_bytes(payload: bytes, n_floats: int) -> np.ndarray:
    shuffled = np.frombuffer(payload, dtype=np.uint8)
    if len(shuffled) != n_floats * 4:
        raise ValueError("token chunk has invalid decoded byte length")
    words = shuffled.reshape(4, n_floats).T.copy()
    return words.reshape(-1).view(np.float32)


def write_token_cache(path: Path, tokens: np.ndarray) -> str:
    """Write exact float32 values in bounded, independently decodable chunks."""
    path = Path(path)
    values = np.asarray(tokens, dtype=np.float32)
    if values.ndim != 3:
        raise ValueError("token cache accepts [views,patches,dim] float32 only")
    header = json.dumps({
        "shape": list(values.shape),
        "dtype": "<f4",
        "codec": CODEC,
    }, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256()
    flat = values.reshape(-1)
    with path.open("wb") as stream:
        stream.write(MAGIC)
        stream.write(HEADER_LENGTH.pack(len(header)))
        stream.write(header)
        for start in range(0, len(flat), CHUNK_FLOATS):
            chunk = np.ascontiguousarray(
                flat[start:start + CHUNK_FLOATS], dtype=np.float32
            )
            if not np.isfinite(chunk).all():
                raise ValueError("token cache contains non-finite float32 values")
            digest.update(chunk.view(np.uint8))
            shuffled = _shuffle_bytes(chunk)
            compressed = zlib.compress(shuffled, level=1)
            stream.write(CHUNK_LENGTHS.pack(len(shuffled), len(compressed)))
            stream.write(compressed)
        stream.write(CHUNK_LENGTHS.pack(0, 0))
        stream.flush()
        os.fsync(stream.fileno())
    return digest.hexdigest()


def read_token_cache(path: Path) -> np.ndarray:
    """Decode a token cache to a native float32 ndarray."""
    with Path(path).open("rb") as stream:
        if stream.read(len(MAGIC)) != MAGIC:
            raise ValueError(f"{path}: invalid Stage 7 token-cache magic")
        raw_header_len = stream.read(HEADER_LENGTH.size)
        if len(raw_header_len) != HEADER_LENGTH.size:
            raise ValueError(f"{path}: truncated Stage 7 token-cache header")
        (header_len,) = HEADER_LENGTH.unpack(raw_header_len)
        header = json.loads(stream.read(header_len))
        if header.get("dtype") != "<f4" or header.get("codec") != CODEC:
            raise ValueError(f"{path}: unsupported token-cache dtype/codec")
        shape = tuple(int(dim) for dim in header["shape"])
        if len(shape) != 3 or any(dim < 1 for dim in shape):
            raise ValueError(f"{path}: invalid token-cache shape {shape}")
        count = int(np.prod(shape, dtype=np.int64))
        output = np.empty(count, dtype=np.float32)
        cursor = 0
        while True:
            raw_lengths = stream.read(CHUNK_LENGTHS.size)
            if len(raw_lengths) != CHUNK_LENGTHS.size:
                raise ValueError(f"{path}: truncated token-cache chunk table")
            raw_len, compressed_len = CHUNK_LENGTHS.unpack(raw_lengths)
            if raw_len == 0 and compressed_len == 0:
                break
            if (
                raw_len % 4
                or compressed_len < 1
                or cursor + raw_len // 4 > count
            ):
                raise ValueError(f"{path}: invalid token-cache chunk lengths")
            compressed = stream.read(compressed_len)
            if len(compressed) != compressed_len:
                raise ValueError(f"{path}: truncated compressed token chunk")
            shuffled = zlib.decompress(compressed)
            if len(shuffled) != raw_len:
                raise ValueError(f"{path}: decompressed token chunk length mismatch")
            chunk = _unshuffle_bytes(shuffled, raw_len // 4)
            output[cursor:cursor + len(chunk)] = chunk
            cursor += len(chunk)
        if cursor != count or stream.read(1):
            raise ValueError(
                f"{path}: token-cache element/trailing-data mismatch "
                f"({cursor} != {count})"
            )
    return output.reshape(shape)


def read_token_cache_memmap(
    path: Path, output_path: Path,
) -> tuple[np.memmap, str]:
    """Stream-decode and hash a cache into a disk-backed float32 array."""
    path = Path(path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    staged_path = output_path.with_name(
        f"{output_path.name}.{os.getpid()}.tmp"
    )
    try:
        with path.open("rb") as stream:
            if stream.read(len(MAGIC)) != MAGIC:
                raise ValueError(f"{path}: invalid Stage 7 token-cache magic")
            raw_header_len = stream.read(HEADER_LENGTH.size)
            if len(raw_header_len) != HEADER_LENGTH.size:
                raise ValueError(f"{path}: truncated Stage 7 token-cache header")
            (header_len,) = HEADER_LENGTH.unpack(raw_header_len)
            raw_header = stream.read(header_len)
            if len(raw_header) != header_len:
                raise ValueError(f"{path}: truncated Stage 7 token-cache header")
            header = json.loads(raw_header)
            if header.get("dtype") != "<f4" or header.get("codec") != CODEC:
                raise ValueError(f"{path}: unsupported Stage 7 token-cache dtype/codec")
            shape = tuple(int(dim) for dim in header["shape"])
            if len(shape) != 3 or any(dim < 1 for dim in shape):
                raise ValueError(f"{path}: invalid token-cache shape {shape}")
            count = int(np.prod(shape, dtype=np.int64))
            output = np.lib.format.open_memmap(
                staged_path, mode="w+", dtype=np.float32, shape=shape
            )
            flat = output.reshape(-1)
            digest = hashlib.sha256()
            cursor = 0
            while True:
                raw_lengths = stream.read(CHUNK_LENGTHS.size)
                if len(raw_lengths) != CHUNK_LENGTHS.size:
                    raise ValueError(f"{path}: truncated Stage 7 token-cache chunk table")
                raw_len, compressed_len = CHUNK_LENGTHS.unpack(raw_lengths)
                if raw_len == 0 and compressed_len == 0:
                    break
                if (
                    raw_len % 4
                    or compressed_len < 1
                    or cursor + raw_len // 4 > count
                ):
                    raise ValueError(f"{path}: invalid token-cache chunk lengths")
                compressed = stream.read(compressed_len)
                if len(compressed) != compressed_len:
                    raise ValueError(f"{path}: truncated compressed token chunk")
                shuffled = zlib.decompress(compressed)
                if len(shuffled) != raw_len:
                    raise ValueError(f"{path}: decompressed token chunk length mismatch")
                chunk = _unshuffle_bytes(shuffled, raw_len // 4)
                if not np.isfinite(chunk).all():
                    raise ValueError(f"{path}: token cache contains non-finite values")
                digest.update(chunk.view(np.uint8))
                flat[cursor:cursor + len(chunk)] = chunk
                cursor += len(chunk)
            if cursor != count or stream.read(1):
                raise ValueError(
                    f"{path}: token-cache element/trailing-data mismatch "
                    f"({cursor} != {count})"
                )
            output.flush()
        del flat, output
        os.replace(staged_path, output_path)
        return np.load(output_path, mmap_mode="r", allow_pickle=False), digest.hexdigest()
    except Exception:
        staged_path.unlink(missing_ok=True)
        raise

