"""Unlabelled W240 Part V cost sample: FP32 L12/L6 tokens and required readouts."""

import argparse
import csv
import hashlib
import json
import resource
import shutil
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
STAGE12 = HERE.parents[1]
XDIR = STAGE12 / "S12_X"
COST_METADATA = HERE / "cost_metadata.csv"
WEIGHTS_SHA = "8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba"
TOKEN_SHAPE = (225, 896)
WINDOW, STRIDE = 240, 60
GPU_FRACTION = 0.25


def select_longest(path, n=5):
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        if header != ["id", "T", "train_end"]:
            raise ValueError("cost metadata must contain only id, T, train_end")
        ix = {name: header.index(name) for name in ("id", "T", "train_end")}
        by_id = {}
        for row in reader:
            sid = row[ix["id"]]
            metadata = (int(row[ix["T"]]), int(row[ix["train_end"]]))
            if sid in by_id and by_id[sid] != metadata:
                raise ValueError(f"inconsistent metadata for {sid}")
            by_id[sid] = metadata
    return [
        (sid, length, cut)
        for sid, (length, cut) in sorted(
            by_id.items(), key=lambda item: (-item[1][0], item[0])
        )[:n]
    ]


def available_bytes():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("cannot read MemAvailable")


def output_path(path):
    return Path(path).expanduser().resolve()


def load_x_only(L, sid):
    path = L.DATA / "S4_BENCH" / "data" / "series" / f"{L.key(sid)}.npz"
    import numpy as np

    with np.load(path) as archive:
        if str(archive["id"].item()) != sid:
            raise ValueError(f"series ID mismatch: {sid}")
        x = archive["x"].reshape(-1).astype(float)
    return x, hashlib.sha256(x.tobytes()).hexdigest()


def encode_l12_l6(model, preprocess, x, starts, L, torch):
    import numpy as np

    z = np.asarray(preprocess(x), dtype=np.float64)
    shape = (len(starts), *TOKEN_SHAPE)
    l12 = np.empty(shape, dtype=np.float32)
    l6 = np.empty(shape, dtype=np.float32)
    middle = []
    handle = model.model.visual.transformer.resblocks[5].register_forward_hook(
        lambda _module, _inputs, output: middle.append(output.detach())
    )
    try:
        with torch.no_grad():
            for j, images in L.render(z, WINDOW, starts):
                middle.clear()
                tokens = model.encode_image(
                    torch.from_numpy(images).cuda(), 16, use_mask=False
                )[2]
                if len(middle) != 1:
                    raise RuntimeError("L6 hook did not capture exactly one tensor")
                layer6 = middle.pop()
                if layer6.shape[0] == 226:
                    layer6 = layer6.transpose(0, 1)
                if layer6.shape[1:] != (226, TOKEN_SHAPE[-1]):
                    raise RuntimeError(f"unexpected L6 output shape {tuple(layer6.shape)}")
                l6[j:j + len(images)] = layer6[:, 1:].float().cpu().numpy()
                l12[j:j + len(images)] = tokens.squeeze(2).float().cpu().numpy()
    finally:
        handle.remove()
        middle.clear()
    torch.cuda.synchronize()
    return l12, l6


def om_perm_grids(features, starts, refs, L, torch, b_run):
    import numpy as np

    n, _, dim = features.shape
    columns = np.empty((n, 15, dim), dtype=np.float32)
    for i in range(0, n, 256):
        columns[i:i + 256] = np.asarray(features[i:i + 256]).reshape(
            -1, 15, 15, dim
        ).mean(axis=1)
    bank = L.normalize(torch.as_tensor(
        np.ascontiguousarray(columns[refs]), device="cuda"
    ))
    reference_starts = torch.as_tensor(starts[refs], device="cuda")
    grids = np.empty((n, 225), dtype=np.float32)
    patch_columns = np.arange(225) % 15
    with torch.no_grad():
        for q0 in range(0, n, b_run.QB):
            ids = np.arange(q0, min(q0 + b_run.QB, n))
            query_starts = torch.as_tensor(starts[ids], device="cuda")
            query = L.normalize(torch.as_tensor(
                np.ascontiguousarray(columns[ids]), device="cuda"
            ))
            distance = (
                0.5 * (1 - torch.einsum("qjd,rkd->qrjk", query, bank))
            ).contiguous()
            legal_np = np.abs(starts[refs][None, :] - starts[ids][:, None]) >= WINDOW
            legal = torch.as_tensor(legal_np, device="cuda")
            costs = b_run.sinkhorn_cost(distance)
            totals = costs.mean(-1).masked_fill(~legal, float("inf"))
            nlegal = legal.sum(-1)
            if (nlegal == 0).any():
                raise RuntimeError("W240 query has no legal reference")
            k = torch.ceil(nlegal.float() * 0.30).long().clamp(min=1)
            order = totals.argsort(-1)
            ranks = order.argsort(-1)
            selected = (ranks < k[:, None]) & legal
            col_scores = torch.where(
                selected[..., None], costs, 0.0
            ).sum(1) / selected.sum(1).clamp(min=1)[:, None]
            grids[ids] = col_scores.cpu().numpy()[:, patch_columns]
    torch.cuda.synchronize()
    return grids


def points_from_grids(grids, starts, length, harness, b0, torch):
    b0.W = WINDOW
    points = b0.patch_grids_to_official_points(
        grids, starts, length, harness, device="cuda"
    )
    torch.cuda.synchronize()
    return points


def robust_prefix(scores, cut):
    import numpy as np

    prefix = np.asarray(scores[:cut], dtype=np.float64)
    prefix = prefix[np.isfinite(prefix)]
    if not len(prefix) or np.ptp(prefix) == 0:
        return None
    median = np.median(prefix)
    q1, q3 = np.quantile(prefix, [0.25, 0.75])
    scale = q3 - q1
    if not scale > 0:
        scale = prefix.std()
    if not scale > 0:
        return None
    return (np.asarray(scores, dtype=np.float64) - median) / scale


def run_sample(sid, length, cut, model, preprocess, L, b0, b_run, torch):
    import numpy as np
    from s4_vit4ts import __file__ as s4_file

    started = time.monotonic()
    t = time.monotonic()
    x, x_sha = load_x_only(L, sid)
    load_x_seconds = time.monotonic() - t
    if len(x) != length or not 0 < cut < length:
        raise ValueError(f"metadata mismatch for {sid}")
    starts = np.arange(0, length - WINDOW + 1, STRIDE, dtype=np.int64)
    refs = b0.reference_ids(len(starts))
    token_bytes = int(len(starts) * 2 * np.prod(TOKEN_SHAPE) * 4)
    scratch_required = int(len(starts) * np.prod(TOKEN_SHAPE) * 4 * 2.2)
    if available_bytes() < token_bytes + scratch_required + 8 * 2**30:
        raise RuntimeError(f"insufficient host memory for {sid}")
    if shutil.disk_usage("/dev/shm").free < scratch_required:
        raise RuntimeError(f"insufficient /dev/shm for PCW scratch on {sid}")

    torch.cuda.reset_peak_memory_stats()
    t = time.monotonic()
    l12, l6 = encode_l12_l6(model, preprocess, x, starts, L, torch)
    encoding_seconds = time.monotonic() - t
    del x

    outputs = {}
    stages = {}
    harness = Path(s4_file).parent
    for layer, raw in (("L12", l12), ("L6", l6)):
        t = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="s12v-pcw-", dir="/dev/shm") as tmp:
            features = b0.fit_pcw_official(
                raw, harness_dir=harness, scratch_dir=Path(tmp)
            )
            torch.cuda.synchronize()
            stages[f"pcw_{layer.lower()}_seconds"] = time.monotonic() - t

            t = time.monotonic()
            b0_grids, _ = L.knn_unrestricted(
                features, starts, refs, WINDOW, b0
            )
            outputs[f"{layer}_B0"] = points_from_grids(
                b0_grids, starts, length, harness, b0, torch
            )
            stages[f"score_{layer.lower()}_b0_seconds"] = time.monotonic() - t

            t = time.monotonic()
            om_grids = om_perm_grids(features, starts, refs, L, torch, b_run)
            outputs[f"{layer}_OM-PERM"] = points_from_grids(
                om_grids, starts, length, harness, b0, torch
            )
            stages[f"score_{layer.lower()}_omperm_seconds"] = time.monotonic() - t
            del features, b0_grids, om_grids
        del raw

    stored_b0 = np.load(L.STORE / L.key(sid) / "B0.npy", mmap_mode="r")
    fresh_b0 = outputs["L12_B0"]
    same_nan = np.array_equal(np.isnan(stored_b0), np.isnan(fresh_b0))
    same_finite = np.array_equal(np.isfinite(stored_b0), np.isfinite(fresh_b0))
    finite = np.isfinite(stored_b0) & np.isfinite(fresh_b0)
    if not finite.any():
        raise RuntimeError(f"{sid}: no finite B0 parity values")
    maxdiff = float(np.max(np.abs(stored_b0[finite] - fresh_b0[finite])))
    if not same_nan or not same_finite or maxdiff != 0:
        raise RuntimeError(f"{sid}: L12 B0 parity failed, maxdiff={maxdiff}")

    t = time.monotonic()
    z_b0 = robust_prefix(outputs["L12_B0"], cut)
    z_w6 = robust_prefix(outputs["L6_OM-PERM"], cut)
    if z_b0 is None or z_w6 is None:
        raise RuntimeError(f"{sid}: calibration branch unavailable in timing sample")
    _mean_fusion = (z_b0 + z_w6) / 2
    _max_fusion = np.maximum(z_b0, z_w6)
    candidate_starts = np.arange(cut, length - WINDOW + 1, STRIDE, dtype=np.int64)
    prefix_sum = np.r_[0.0, np.cumsum(outputs["L12_B0"], dtype=np.float64)]
    _mean_windows = (
        prefix_sum[candidate_starts + WINDOW] - prefix_sum[candidate_starts]
    ) / WINDOW
    _max_windows = np.lib.stride_tricks.sliding_window_view(
        outputs["L12_B0"], WINDOW
    )[candidate_starts].max(axis=1)
    fused_sum = np.r_[0.0, np.cumsum(_mean_fusion, dtype=np.float64)]
    _fused_mean_windows = (
        fused_sum[candidate_starts + WINDOW] - fused_sum[candidate_starts]
    ) / WINDOW
    max_fusion_sum = np.r_[0.0, np.cumsum(_max_fusion, dtype=np.float64)]
    _max_fusion_windows = (
        max_fusion_sum[candidate_starts + WINDOW]
        - max_fusion_sum[candidate_starts]
    ) / WINDOW
    stages["calibration_fusion_pool_seconds"] = time.monotonic() - t

    stages.update(
        load_x_seconds=load_x_seconds,
        encode_seconds=encoding_seconds,
        series_id=sid,
        T=length,
        train_end=cut,
        n_views=len(starts),
        n_references=len(refs),
        encoded_token_bytes=token_bytes,
        x_sha256=x_sha,
        l12_b0_sha256=hashlib.sha256(outputs["L12_B0"].tobytes()).hexdigest(),
        l6_omperm_sha256=hashlib.sha256(
            outputs["L6_OM-PERM"].tobytes()
        ).hexdigest(),
        l12_b0_max_abs_diff_vs_s7=maxdiff,
        candidate_windows=len(candidate_starts),
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        elapsed_seconds=time.monotonic() - started,
    )
    return stages


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=HERE / "cost-output")
    args = parser.parse_args()
    args.output = output_path(args.output)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")

    selected = select_longest(COST_METADATA)
    args.output.mkdir(parents=True)
    with (args.output / "samples.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("id", "T", "train_end"))
        writer.writerows(selected)

    sys.path[:0] = [str(XDIR / "A"), str(XDIR / "B")]
    import torch
    import encode_s7_tokens as enc
    import s4_vit4ts as s4
    import s7_p1 as b0
    import xlib as L
    import b_run

    available, total = torch.cuda.mem_get_info()
    if available < 6 * 2**30:
        raise RuntimeError(f"GPU free memory below 6 GiB: {available / 2**30:.2f}")
    if available_bytes() < 6 * 2**30:
        raise RuntimeError("MemAvailable below 6 GiB")
    enc.MEMORY_FRACTION = GPU_FRACTION
    torch.cuda.set_per_process_memory_fraction(GPU_FRACTION, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    harness = Path(s4.__file__).parent
    encoder_args = SimpleNamespace(
        harness_dir=harness,
        expected_commit="0be0fc5",
        upstream_src=L.DATA / "S4_BENCH/code/upstream/src",
        weights=Path.home()
        / ".claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt",
    )
    _, _, _, model, preprocess, *_ = enc.load_encoder(encoder_args)
    model.eval()
    if s4.WEIGHTS_SHA256 != WEIGHTS_SHA:
        raise RuntimeError(f"unexpected model weights: {s4.WEIGHTS_SHA256}")

    fields = None
    for sid, length, cut in selected:
        row = run_sample(
            sid, length, cut, model, preprocess, L, b0, b_run, torch
        )
        if fields is None:
            fields = list(row)
            with (args.output / "timings.csv").open("w", newline="") as stream:
                csv.DictWriter(
                    stream, fieldnames=fields, lineterminator="\n"
                ).writeheader()
        with (args.output / "timings.csv").open("a", newline="") as stream:
            csv.DictWriter(
                stream, fieldnames=fields, lineterminator="\n"
            ).writerow(row)
            stream.flush()
        print(sid, row["elapsed_seconds"], "sec", flush=True)

    torch.cuda.synchronize()
    manifest = {
        "sample_ids": [sid for sid, _, _ in selected],
        "gpu_memory_fraction": GPU_FRACTION,
        "weights_sha256": s4.WEIGHTS_SHA256,
        "dtype": "float32",
        "labels_loaded": False,
        "encoder_code_sha256": hashlib.sha256(Path(enc.__file__).read_bytes()).hexdigest(),
        "cost_trial_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "cost_metadata_sha256": hashlib.sha256(COST_METADATA.read_bytes()).hexdigest(),
        "timings_sha256": hashlib.sha256(
            (args.output / "timings.csv").read_bytes()
        ).hexdigest(),
        "samples_sha256": hashlib.sha256(
            (args.output / "samples.csv").read_bytes()
        ).hexdigest(),
        "host_memory_available_bytes_at_end": available_bytes(),
        "gpu_free_bytes_at_end": torch.cuda.mem_get_info()[0],
        "gpu_total_bytes": total,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"PASS: {len(selected)} unlabelled E0 samples", flush=True)


if __name__ == "__main__":
    main()
