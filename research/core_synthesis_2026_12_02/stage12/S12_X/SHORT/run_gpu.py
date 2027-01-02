"""Encode and score W120/S30 and W60/S15 branches one E=1 series at a time."""
import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
S12 = HERE.parents[1]
SYN = HERE.parents[2]
XDIR = S12 / "S12_X"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(XDIR / "A"))
sys.path.insert(0, str(SYN / "stage4/harness"))

import run_cpu as cpu

ENCODER = "ViT-B-16-plus-240 laion400m_e31 sha 8fb26589, upstream 0be0fc5, layer12 P, FP32, batch 32"
WEIGHTS = "8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba"
FAMILIES = (("G120", 120, 30), ("G60", 60, 15))
DISK_LIMIT = 80 * 2**30
MEMORY_FRACTION = .15


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(sid, width, starts, z):
    return {
        "id": sid,
        "W": int(width),
        "starts_sha256": sha_bytes(np.asarray(starts, dtype=np.int64).tobytes()),
        "input_sha256": sha_bytes(np.ascontiguousarray(z).tobytes()),
        "n_starts": int(len(starts)),
        "encoder": ENCODER,
        "weights_sha256": WEIGHTS,
        "dtype": "float32",
    }


def cache_matches(path, meta_path, expected):
    try:
        meta = json.loads(meta_path.read_text())
        if any(meta.get(k) != v for k, v in expected.items()):
            return None
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        shape = [expected["n_starts"], 225, 896]
        if list(array.shape) != shape or array.dtype != np.float32:
            return None
        if meta.get("shape") != shape or meta.get("cache_sha256") != sha_file(path):
            return None
        return array, meta
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None


def disk_bytes(root):
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def available_memory():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("MemAvailable unavailable")


def assert_limits(root, projected=0):
    if available_memory() < 6 * 2**30:
        raise RuntimeError("MemAvailable fell below 6 GiB")
    if disk_bytes(root) + projected > DISK_LIMIT:
        raise RuntimeError("private GPU work directory would exceed 80 GiB")


def load_or_encode(path, meta_path, sid, width, starts, z, model, L, torch):
    expected = fingerprint(sid, width, starts, z)
    if path.is_file() and meta_path.is_file():
        cached = cache_matches(path, meta_path, expected)
        if cached is not None:
            return cached
    # All paths are under this run's uniquely-owned private directory.
    path.unlink(missing_ok=True)
    meta_path.unlink(missing_ok=True)
    tmp = path.with_name(path.stem + ".partial.npy")
    tmp.unlink(missing_ok=True)
    token_array = np.lib.format.open_memmap(
        tmp, mode="w+", dtype=np.float32, shape=(len(starts), 225, 896)
    )
    t0 = time.monotonic()
    for j, images in L.render(z, width, starts):
        with torch.no_grad():
            tokens = model.encode_image(
                torch.from_numpy(images).cuda(), 16, use_mask=False
            )[2].squeeze(2).float().cpu().numpy()
        token_array[j:j + len(images)] = tokens
    token_array.flush()
    encode_seconds = time.monotonic() - t0
    del token_array
    tmp.replace(path)
    meta = {
        **expected,
        "shape": [len(starts), 225, 896],
        "encode_seconds": encode_seconds,
        "bytes": path.stat().st_size,
        "cache_sha256": sha_file(path),
    }
    meta_tmp = meta_path.with_suffix(".tmp.json")
    meta_tmp.write_text(json.dumps(meta, indent=2) + "\n")
    meta_tmp.replace(meta_path)
    cached = cache_matches(path, meta_path, expected)
    if cached is None:
        raise RuntimeError(f"new token cache failed verification: {path.name}")
    return cached


def valid_point_output(path, expected):
    try:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta_json"].item()))
            points = z["points"]
            if any(meta.get(k) != v for k, v in expected.items()):
                return None
            if points.ndim != 1 or len(points) != meta["T"]:
                return None
            if sha_bytes(np.ascontiguousarray(points).tobytes()) != meta["points_sha256"]:
                return None
            return meta
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None


def save_stats(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    tmp = path.with_name(path.stem + ".tmp.csv")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def run(args):
    if args.work.exists():
        if not (args.work / ".short_gpu_owner").is_file():
            raise RuntimeError(f"refusing existing unowned work dir: {args.work}")
        if (args.work / ".short_gpu_owner").read_text().strip() != "S12-X-SHORT":
            raise RuntimeError("private work directory owner marker mismatch")
    else:
        args.work.mkdir(parents=True)
        (args.work / ".short_gpu_owner").write_text("S12-X-SHORT\n")
    points_dir, cache_dir, tmp_dir = (
        args.work / "points", args.work / "token_cache", args.work / "tmp"
    )
    for path in (points_dir, cache_dir, tmp_dir):
        path.mkdir(exist_ok=True)

    import torch
    import encode_s7_tokens as enc
    import s4_vit4ts as s4
    import s7_p1 as b0
    import xlib as L

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    enc.MEMORY_FRACTION = MEMORY_FRACTION
    torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    free_gpu, total_gpu = torch.cuda.mem_get_info()
    if free_gpu < 6 * 2**30:
        raise RuntimeError(f"GPU free memory below 6 GiB: {free_gpu / 2**30:.1f} GiB")

    harness = Path(s4.__file__).parent
    encoder_args = SimpleNamespace(
        harness_dir=harness,
        expected_commit="0be0fc5",
        upstream_src=L.DATA / "S4_BENCH/code/upstream/src",
        weights=Path.home() / ".claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt",
    )
    _, _, _, model, preprocess, *_ = enc.load_encoder(encoder_args)
    model.eval()
    fuse_rows, metadata = cpu.read_pool(args.fuse_series, args.period_series)
    old_stats = {}
    if args.stats.is_file():
        with args.stats.open(newline="") as f:
            old_stats = {
                (r["id"], r["system"]): r for r in csv.DictReader(f)
            }
    stats_rows = dict(old_stats)
    start_all = time.monotonic()

    ids = sorted(fuse_rows, key=lambda sid: metadata[sid]["T"]) if args.smoke else sorted(fuse_rows)
    if args.smoke:
        ids = ids[:1]
    for index, sid in enumerate(ids, 1):
        row = fuse_rows[sid]
        key = hashlib.sha256(sid.encode()).hexdigest()[:24]
        x, _labels = L.load(sid)  # E=1 ids only; labels are not used by this encoder.
        T, cut = metadata[sid]["T"], metadata[sid]["cut"]
        if len(x) != T:
            raise ValueError(f"raw length mismatch for E=1 key={key}")
        z = np.asarray(preprocess(x), dtype=np.float64)
        input_sha = sha_bytes(np.ascontiguousarray(z).tobytes())
        output_dir = points_dir / key
        output_dir.mkdir(exist_ok=True)

        for name, width, stride in FAMILIES:
            if width > T:
                on, extra, starts = np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.int64)
            else:
                on, extra = L.grid(T, width, stride, 0)
                starts = np.union1d(on, extra)
            expected = fingerprint(sid, width, starts, z)
            output_path = output_dir / f"{name}.npz"
            reused = valid_point_output(output_path, {**expected, "T": T})
            if reused is not None:
                stats_rows[(sid, name)] = reused
                continue
            if width > T or len(on) == 0:
                meta = {
                    **expected, "T": T, "system": name, "usable_ref": 0,
                    "n_views": 0, "n_on": 0, "n_extra": 0,
                    "encode_seconds": 0., "pcw_seconds": 0., "knn_seconds": 0.,
                "coverage_test": 0., "legal_test_lt3": 0,
                "cache_bytes": 0, "cache_sha256": "",
                "peak_reserved_bytes": 0,
                    "points_sha256": sha_bytes(np.full(T, np.nan, np.float32).tobytes()),
                    "input_sha256": input_sha,
                }
                points = np.full(T, np.nan, np.float32)
                cov = np.zeros(T, bool)
            else:
                refs_on = b0.reference_ids(len(on))
                refs = np.searchsorted(starts, on[refs_on])
                cache_subdir = cache_dir / key / name
                cache_subdir.mkdir(parents=True, exist_ok=True)
                token_path = cache_subdir / "tokens.npy"
                cache_meta = cache_subdir / "meta.json"
                token_bytes = len(starts) * 225 * 896 * 4
                # PCW creates centered and projected temporary arrays as well.
                peak_reserved = 3 * token_bytes + 2**30
                assert_limits(args.work, projected=peak_reserved)
                tokens, cache_info = load_or_encode(
                    token_path, cache_meta, sid, width, starts, z,
                    model, L, torch,
                )
                t_score = time.monotonic()
                with tempfile.TemporaryDirectory(dir=tmp_dir) as tmp:
                    feats = b0.fit_pcw_official(
                        tokens, harness_dir=harness, scratch_dir=Path(tmp)
                    )
                    pcw_seconds = time.monotonic() - t_score
                    grids, nlegal = L.knn_unrestricted(
                        feats, starts, refs, width, b0
                    )
                    knn_seconds = time.monotonic() - t_score - pcw_seconds
                    qtest = starts + width > cut
                    legal_test_lt3 = int((nlegal[qtest] < 3).sum()) if len(qtest) else 0
                    points, cov = L.stitch(grids, starts, T, width, s4)
                    del feats, grids, nlegal
                points = np.asarray(points, dtype=np.float32)
                usable_ref = int(legal_test_lt3 == 0 and np.isfinite(points[cut:]).any())
                coverage_test = float(np.asarray(cov[cut:], dtype=bool).mean())
                meta = {
                    **expected,
                    "T": T,
                    "system": name,
                    "usable_ref": usable_ref,
                    "n_views": int(len(starts)),
                    "n_on": int(len(on)),
                    "n_extra": int(len(extra)),
                    "encode_seconds": float(cache_info["encode_seconds"]),
                    "pcw_seconds": float(pcw_seconds),
                    "knn_seconds": float(knn_seconds),
                    "coverage_test": coverage_test,
                    "legal_test_lt3": legal_test_lt3,
                    "cache_bytes": int(cache_info["bytes"]),
                    "cache_sha256": cache_info["cache_sha256"],
                    "peak_reserved_bytes": int(peak_reserved),
                    "points_sha256": sha_bytes(np.ascontiguousarray(points).tobytes()),
                    "input_sha256": input_sha,
                    "gpu_memory_fraction": MEMORY_FRACTION,
                }
            tmp_out = output_path.with_name(output_path.stem + ".tmp.npz")
            np.savez_compressed(
                tmp_out, points=points, coverage=cov,
                meta_json=json.dumps(meta, sort_keys=True),
            )
            tmp_out.replace(output_path)
            stats_rows[(sid, name)] = meta
            save_stats(args.stats, list(stats_rows.values()))
            # Keep tokens only until a matching point output is safely written.
            if width <= T:
                token_path.unlink(missing_ok=True)
                cache_meta.unlink(missing_ok=True)
                try:
                    cache_subdir.rmdir()
                    cache_subdir.parent.rmdir()
                except OSError:
                    pass
            assert_limits(args.work)
            print(
                f"{index}/{len(ids)} {name} views={meta['n_views']} "
                f"encode={meta['encode_seconds']:.1f}s "
                f"score={meta['pcw_seconds'] + meta['knn_seconds']:.1f}s "
                f"usable={meta['usable_ref']}",
                flush=True,
            )

    summary = {
        "n_series": len(fuse_rows),
        "processed_series": len(ids),
        "n_groups": len({r["group"] for r in fuse_rows.values()}),
        "systems": [x[0] for x in FAMILIES],
        "encoder": ENCODER,
        "weights_sha256": WEIGHTS,
        "dtype": "float32",
        "GPU_memory_fraction": MEMORY_FRACTION,
        "work_dir_bytes": disk_bytes(args.work),
        "estimated_peak_working_bytes": max(
            (int(r.get("peak_reserved_bytes", 0)) for r in stats_rows.values()),
            default=0,
        ),
        "disk_limit_bytes": DISK_LIMIT,
        "elapsed_seconds": time.monotonic() - start_all,
        "tokens_persisted_after_success": False,
        "work_dir": str(args.work),
    }
    args.summary.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def self_test():
    starts = np.array([0, 15, 30], dtype=np.int64)
    z = np.array([.1, .2], dtype=np.float64)
    a = fingerprint("synthetic::short", 60, starts, z)
    b = fingerprint("synthetic::short", 60, starts.copy(), z.copy())
    assert a == b and a["starts_sha256"] == sha_bytes(starts.tobytes())
    assert a["input_sha256"] == sha_bytes(z.tobytes())
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tokens_path, meta_path = root / "tokens.npy", root / "meta.json"
        tokens = np.lib.format.open_memmap(
            tokens_path, mode="w+", dtype=np.float32, shape=(3, 225, 896)
        )
        tokens[:] = 0
        tokens.flush()
        del tokens
        meta = {
            **a, "shape": [3, 225, 896], "cache_sha256": sha_file(tokens_path)
        }
        meta_path.write_text(json.dumps(meta))
        assert cache_matches(tokens_path, meta_path, a) is not None
        assert cache_matches(tokens_path, meta_path, {**a, "W": 120}) is None
    print("synthetic GPU-cache fingerprint checks passed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path,
                        default=Path.home() / "short_gpu_20261217")
    parser.add_argument("--stats", type=Path, default=HERE / "gpu_stats.csv")
    parser.add_argument("--summary", type=Path, default=HERE / "gpu_summary.json")
    parser.add_argument("--fuse-series", type=Path, default=cpu.FUSE_SERIES)
    parser.add_argument("--period-series", type=Path, default=cpu.PERIOD_SERIES)
    parser.add_argument("--smoke", action="store_true",
                        help="score the shortest E=1 series only; no labeled metrics")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        run(args)


if __name__ == "__main__":
    main()
