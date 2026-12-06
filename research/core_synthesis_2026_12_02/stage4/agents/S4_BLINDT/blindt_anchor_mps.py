#!/usr/bin/env python3
"""Run the pinned ViT4TS anchors on local Apple MPS; keep scores remote.

Series NPZ files are streamed from the read-only remote BENCH tree, rendered
views/tokens are transient, and compressed score archives plus ledger rows are
streamed back to the S4_BLINDT-owned remote tree. No labels are read.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd

W, STEP, PATCH = 240, 60, 16
SEED = 202712060001
EXPECTED = "0be0fc57112debc488b646202884547465d4a0fa"
WEIGHTS_SHA256 = "8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba"
SSH = [
    "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=60",
    "-o", "ControlMaster=auto", "-o", "ControlPersist=120",
    "-o", "ControlPath=~/.ssh/s4-%C",
    "kuo",
]
REMOTE_SERIES = "$HOME/core2612/S4_BENCH/data/series"
REMOTE_OUTPUT = "$HOME/core2612/S4_BLINDT/out/vit4ts"
REMOTE_LEDGER = "$HOME/core2612/S4_LEDGER/stage4_ledger.jsonl"
LOCAL_STAGE4 = Path(__file__).resolve().parents[2]
LOCAL_LEDGER = LOCAL_STAGE4 / "ledger/stage4_ledger.jsonl"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def versions() -> dict[str, str]:
    result = {}
    for name in ("torch", "open_clip_torch", "numpy", "scipy", "pandas", "matplotlib", "Pillow"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = "not-installed"
    return result


def remote_run(command: str, payload: bytes | None = None) -> bytes:
    result = subprocess.run(
        [*SSH, command],
        input=payload,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(
            f"remote command failed ({result.returncode}): "
            f"{result.stderr.decode(errors='replace')[-2000:]}"
        )
    return result.stdout


def remote_record(sid: str) -> dict:
    key = hashlib.sha256(sid.encode()).hexdigest()[:24]
    command = (
        f'if test -f "{REMOTE_SERIES}/{key}.npz"; then '
        f'cat "{REMOTE_SERIES}/{key}.npz"; else '
        f'cat "{REMOTE_SERIES}/{key}/series.npz"; fi'
    )
    payload = remote_run(command)
    with np.load(io.BytesIO(payload), allow_pickle=False) as record:
        if str(record["id"].item()) != sid:
            raise RuntimeError(f"remote input ID mismatch: {sid}")
        # Deliberately do not request/read the label array.
        return {
            "x": np.asarray(record["x"], dtype=np.float64),
            "sha256": str(record["sha256"].item()),
        }


def remote_output(key: str) -> tuple[str, bytes]:
    path = f"{REMOTE_OUTPUT}/{key}/vit4ts.npz"
    data = remote_run(f'test -f "{path}" && cat "{path}"')
    return path, data


def remote_existing_output_keys() -> set[str]:
    result = remote_run(
        f'find "{REMOTE_OUTPUT}" -mindepth 2 -maxdepth 2 -type f '
        '-name "vit4ts.npz" -print 2>/dev/null'
    )
    return {
        Path(line.decode()).parent.name
        for line in result.splitlines()
        if line.strip()
    }


def encode_mps(model, imgs: np.ndarray, batch_size: int, torch, device,
               forward_counter: list[int]):
    from models.clip_vision import multi_scale_aggregation

    n = len(imgs)
    tokens = {
        "L": np.empty((n, 169, 896), dtype=np.float32),
        "M": np.empty((n, 196, 896), dtype=np.float32),
        "P": np.empty((n, 225, 896), dtype=np.float32),
    }
    masks = None
    with torch.no_grad():
        for i in range(0, n, batch_size):
            pix = np.asarray(imgs[i:i + batch_size], dtype=np.float32)
            batch = torch.from_numpy(np.ascontiguousarray(pix)).to(device, dtype=torch.float32)
            # Current open_clip strips token sidecars in CLIP.encode_image;
            # call the same configured visual tower directly to recover them.
            # Count before the call so a backend error cannot undercount an attempted batch.
            forward_counter[0] += len(batch)
            visual_output = model.model.visual(batch)
            if isinstance(visual_output, dict):
                patch_tokens = visual_output["tokens"]
            elif isinstance(visual_output, (tuple, list)) and len(visual_output) >= 2:
                _, patch_tokens = visual_output[:2]
            else:
                raise RuntimeError("configured visual tower did not return patch-token sidecars")
            if tuple(patch_tokens.shape[1:]) != (225, 896):
                raise RuntimeError(
                    f"unexpected patch tokens {tuple(patch_tokens.shape)}; expected [B,225,896]"
                )
            L, M, Lmask, Mmask = multi_scale_aggregation(
                patch_tokens, PATCH, model.mask
            )
            P = patch_tokens.unsqueeze(2)
            tokens["L"][i:i + len(batch)] = L.detach().float().cpu().numpy()
            tokens["M"][i:i + len(batch)] = M.detach().float().cpu().numpy()
            tokens["P"][i:i + len(batch)] = P.squeeze(2).detach().float().cpu().numpy()
            masks = (Lmask, Mmask)
    torch.mps.synchronize()
    return tokens, masks


def harmonic_mps_cpu(similarity, mask, one_based: bool, torch):
    """Preserve double-precision harmonic sums where MPS lacks float64 support."""
    sim = np.asarray(similarity.detach().cpu().numpy(), dtype=np.float64)
    mask_array = mask.detach().cpu().numpy() if hasattr(mask, "detach") else np.asarray(mask)
    members_by_group = np.asarray(mask_array, dtype=np.int64).T
    batch = sim.shape[0]
    out = np.zeros((batch, 225), dtype=np.float64)
    offset = 1 if one_based else 0
    for idx in range(225):
        selected = np.any(members_by_group == idx + offset, axis=1)
        count = int(selected.sum())
        if count:
            with np.errstate(divide="ignore", invalid="ignore"):
                out[:, idx] = count / np.sum(1.0 / sim[:, selected], axis=1)
    return torch.from_numpy(out.reshape(batch, 15, 15).astype(np.float32)).to(similarity.device)


def load_remote_ledger() -> list[dict]:
    content = remote_run(f'cat "{REMOTE_LEDGER}"').decode()
    rows = []
    seen = set()

    def add_lines(lines):
        for line in lines:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = tuple(row.get(field) for field in (
                "agent", "utc", "purpose", "n_forward", "code_sha256", "inputs_sha256"
            ))
            if key not in seen:
                rows.append(row)
                seen.add(key)

    add_lines(content.splitlines())
    if LOCAL_LEDGER.exists():
        add_lines(LOCAL_LEDGER.read_text().splitlines())
    return rows


def append_ledgers(row: dict) -> None:
    line = (json.dumps(row, sort_keys=True, default=str) + "\n").encode()
    # Durably mirror locally first; remote errors leave a local pending row that
    # the next run unions into the forward-cap accounting.
    LOCAL_LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LOCAL_LEDGER.open("ab") as stream:
        stream.write(line)
        stream.flush()
    remote_run(f'cat >> "{REMOTE_LEDGER}"', line)


def align_score(shared, mu, score, T: int, n_views: int) -> np.ndarray:
    return shared.align_upstream(mu, score, T, n_views)


def main() -> None:
    agent_dir = Path(__file__).resolve().parent
    scratch_root = Path(
        "/private/var/folders/zy/ns3pgk4n6cx4gd97sxt8w77h0000gn/T/opencode"
    )
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", type=Path, default=agent_dir / "selected_dev_a.csv")
    ap.add_argument("--upstream-src", type=Path, default=agent_dir / "upstream_snapshot/src")
    ap.add_argument("--weights", type=Path, default=Path(
        "/private/tmp/claude-501/-Users-kuo-Desktop-code-time-series-research-discovery/"
        "5fb41114-37c0-41ee-8ecd-4fa51445ddbd/scratchpad/assets/weights/"
        "vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
    ))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--exact-max-windows", type=int, default=768)
    ap.add_argument("--sample-refs", type=int, default=128)
    ap.add_argument("--max-forwards", type=int, default=40_000)
    ap.add_argument("--limit", type=int, default=0,
                    help="optional prefix of the fixed selection for a counted smoke run")
    args = ap.parse_args()
    if not 1 <= args.batch_size <= 128:
        raise ValueError("batch-size must be in [1,128]")
    if not scratch_root.is_dir():
        raise RuntimeError(f"approved temporary scratch directory is unavailable: {scratch_root}")
    if not args.weights.exists() or sha256_file(args.weights) != WEIGHTS_SHA256:
        raise RuntimeError("pinned public CLIP checkpoint is missing or has wrong SHA-256")

    selection = pd.read_csv(args.selection)
    if not selection["split"].eq("DEV-A").all() or not selection["group_id"].is_unique:
        raise RuntimeError("refusing rows outside DEV-A or repeated group_id")
    if args.limit:
        selection = selection.head(args.limit).copy()

    sys.path.insert(0, str(LOCAL_STAGE4 / "harness"))
    import torch
    import open_clip
    import s4_vit4ts as shared

    if not torch.backends.mps.is_available():
        raise RuntimeError("local Apple MPS is unavailable")
    # Exact upstream/CUDA harmonic aggregation accumulates in float64. MPS has
    # no float64 tensors, so retain the double sum on CPU and return float32 maps.
    shared.harmonic_orig = lambda mu, score_size, sim, mask: harmonic_mps_cpu(
        sim, mask, one_based=True, torch=torch
    )
    shared.fixed_harmonic = lambda mu, sim, mask: harmonic_mps_cpu(
        sim, mask, one_based=False, torch=torch
    )
    shared.fixed_harmonic_from_distance = lambda sim, mask: harmonic_mps_cpu(
        sim, mask, one_based=False, torch=torch
    )
    torch.manual_seed(SEED)
    np.random.seed(SEED % (2**32))
    torch.set_num_threads(2)

    src = args.upstream_src.resolve()
    mu, ClipAD, preprocess, draw_image, upstream_head = shared.load_source(src, EXPECTED)
    upstream_sha = shared.source_sha(src)
    original_create = open_clip.create_model_and_transforms

    def create_pinned(model_name, *pos, **kw):
        if model_name == "ViT-B-16-plus-240":
            kw["pretrained"] = str(args.weights)
            model_cfg = open_clip.get_model_config(model_name)
            vision_cfg = dict(model_cfg["vision_cfg"])
            vision_cfg.update(kw.get("vision_cfg", {}))
            kw["vision_cfg"] = vision_cfg
        return original_create(model_name, *pos, **kw)

    open_clip.create_model_and_transforms = create_pinned
    device = torch.device("mps")
    model = ClipAD(
        model_name="ViT-B-16-plus-240",
        device=device,
        image_size=(240, 240),
    )
    if int(model.model.visual.conv1.weight.shape[0]) != 896:
        raise RuntimeError("loaded CLIP visual width is not the pinned 896 dimensions")
    model.eval()

    code_sha = sha256_file(Path(__file__).resolve())
    weight_sha = sha256_file(args.weights)
    package_versions = versions()
    remote_rows = load_remote_ledger()
    prior = sum(
        int(row.get("n_forward", 0))
        + int(row.get("forward_count_uncertain_upper_bound", 0))
        + int(row.get("forward_count_uncertain_correction", 0))
        for row in remote_rows
        if row.get("agent") == "S4_BLINDT"
        and row.get("status") in ("ok", "failed", "interrupted")
    )
    existing = {}
    to_run = []
    present_output_keys = remote_existing_output_keys()
    for row in selection.itertuples(index=False):
        sid = str(row.id)
        key = hashlib.sha256(sid.encode()).hexdigest()[:24]
        if key in present_output_keys:
            target, payload = remote_output(key)
            with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
                meta = json.loads(str(archive["meta_json"].item()))
            if (
                meta.get("id") != sid
                or int(meta.get("n_views", -1)) != int(row.views)
                or int(meta.get("forward_count", -1)) != int(row.views)
                or meta.get("weights_sha256") != WEIGHTS_SHA256
                or meta.get("upstream_commit") != EXPECTED
            ):
                raise RuntimeError(f"existing remote output failed provenance check: {sid}")
            existing[sid] = {
                "target": target,
                "output_sha256": hashlib.sha256(payload).hexdigest(),
                "forward_count": int(meta["forward_count"]),
            }
        else:
            to_run.append(row)

    # Existing score files without ledger rows still count against the global cap.
    purpose_prefixes = (
        "DEV-A ViT4TS MPS anchor: ",
        "DEV-A ViT4TS M0/OEWK anchor: ",
    )
    prior_output_hashes: dict[str, set[str]] = {}
    for row in remote_rows:
        if row.get("agent") != "S4_BLINDT":
            continue
        purpose = row.get("purpose", "")
        for prefix in purpose_prefixes:
            if purpose.startswith(prefix):
                sid = purpose.removeprefix(prefix)
                if row.get("status") == "ok" and row.get("output_sha256"):
                    prior_output_hashes.setdefault(sid, set()).add(row["output_sha256"])
    unledgered_forwards = 0
    for sid, output in existing.items():
        if output["output_sha256"] not in prior_output_hashes.get(sid, set()):
            unledgered_forwards += output["forward_count"]
    planned = sum(int(row.views) for row in to_run)
    if prior + unledgered_forwards + planned > args.max_forwards:
        raise RuntimeError(
            f"forward cap exceeded: prior={prior}, unledgered_outputs={unledgered_forwards}, "
            f"planned={planned}, cap={args.max_forwards}"
        )
    print(json.dumps({
        "agent": "S4_BLINDT", "device": "Apple MPS", "groups": int(selection.group_id.nunique()),
        "series_to_run": len(to_run), "skipped_existing": len(existing),
        "planned_forwards": planned, "prior_forwards": prior,
        "unledgered_output_forwards": unledgered_forwards,
        "memory_fraction": "not applicable to MPS",
        "upstream_commit": upstream_head, "upstream_source_sha256": upstream_sha,
        "weights_sha256": weight_sha, "code_sha256": code_sha,
        "package_versions": package_versions,
    }, sort_keys=True), flush=True)

    for i, row in enumerate(to_run, start=1):
        sid = str(row.id)
        key = hashlib.sha256(sid.encode()).hexdigest()[:24]
        record = remote_record(sid)
        x = record["x"]
        if len(x) != int(row.T):
            raise RuntimeError(f"length mismatch for {sid}: {len(x)} != {row.T}")
        n_views = max(0, (len(x) - W) // STEP + 1)
        if n_views != int(row.views):
            raise RuntimeError(f"view-count mismatch for {sid}: {n_views} != {row.views}")

        forward_counter = [0]
        mps_started = None
        mps_seconds = 0.0
        status, error, output_sha = "ok", None, ""
        try:
            with tempfile.TemporaryDirectory(prefix="s4-blindt-mps-", dir=scratch_root) as temp:
                scratch = Path(temp)
                z, images = shared.render_views(
                    x, preprocess, draw_image, 2.0, scratch / "render"
                )
                mps_started = time.perf_counter()
                tokens, masks = encode_mps(
                    model, images, args.batch_size, torch, device, forward_counter
                )
                starts = np.arange(0, len(z) - W + 1, STEP, dtype=np.int64)
                m0 = shared.score_m0(
                    mu, tokens, masks, Path(sid).name, args.batch_size, device="mps"
                )
                if n_views <= args.exact_max_windows:
                    refs = np.arange(n_views, dtype=np.int64)
                    memory_policy = "exact_all_refs"
                else:
                    refs = np.unique(np.linspace(
                        0, n_views - 1, min(args.sample_refs, n_views), dtype=np.int64
                    ))
                    memory_policy = f"uniform_{len(refs)}_refs"
                grids, vectors = shared.score_memory_arm(
                    tokens, masks, starts, len(x), 3, refs,
                    args.batch_size, 32, device="mps",
                )
                torch.mps.synchronize()
                mps_seconds = time.perf_counter() - mps_started

                arrays = {}
                view_scores = {
                    "ORIG": m0["score_views"]["ORIG"],
                    "FIXED": m0["score_views"]["FIXED"],
                    "PONLY": m0["score_views"]["PONLY"],
                    "AP_k3_ovl": vectors["LMP"],
                    "AP_k3_ovl_PONLY": vectors["PONLY"],
                }
                for arm, values in view_scores.items():
                    arrays[f"view_{arm}"] = np.asarray(values, dtype=np.float16)
                    arrays[f"score_{arm}"] = align_score(
                        shared, mu, shared.stitch_vectors(values, starts, len(x)),
                        len(x), n_views,
                    ).astype(np.float32)
                for arm, by_layer in m0["grid"].items():
                    for layer, value in by_layer.items():
                        arrays[f"grid_{arm}_{layer}"] = value.astype(np.float16)
                for layer, value in grids.items():
                    arrays[f"grid_AP_k3_ovl_{layer}"] = value.detach().cpu().numpy().astype(np.float16)
                metadata = {
                    "id": sid, "dataset": str(row.dataset), "group_id": str(row.group_id),
                    "group_family": str(row.group_family), "raw_sha256": record["sha256"],
                    "device": "Apple MPS", "upstream_commit": upstream_head,
                    "upstream_source_sha256": upstream_sha, "weights_sha256": weight_sha,
                    "code_sha256": code_sha, "package_versions": package_versions,
                    "window": W, "stride": STEP, "n_views": n_views,
                    "view_starts": starts.tolist(), "memory_policy": memory_policy,
                    "reference_ids": refs.tolist(), "OEWK_k": 3,
                    "overlap_exclusion": "abs(start_i-start_j) >= 240",
                    "forward_count": forward_counter[0],
                    "arms": ["ORIG", "FIXED", "PONLY", "AP_k3_ovl", "AP_k3_ovl_PONLY"],
                    "normalization": "upstream full-series detrend+minmax; line render",
                    "tail": "historical E-EXPAND interpolation+slope extrapolation",
                }
                arrays["meta_json"] = np.asarray(json.dumps(metadata, sort_keys=True))
                buffer = io.BytesIO()
                np.savez_compressed(buffer, **arrays)
                payload = buffer.getvalue()
                target = f"{REMOTE_OUTPUT}/{key}/vit4ts.npz"
                command = f'mkdir -p "$HOME/core2612/S4_BLINDT/out/vit4ts/{key}" && cat > "$HOME/core2612/S4_BLINDT/out/vit4ts/{key}/vit4ts.npz"'
                remote_run(command, payload)
                output_sha = hashlib.sha256(payload).hexdigest()
        except Exception as exc:
            status, error = "failed", repr(exc)
            if mps_started is not None:
                mps_seconds = time.perf_counter() - mps_started
        ledger = {
            "agent": "S4_BLINDT", "utc": datetime.now(timezone.utc).isoformat(),
            "purpose": f"DEV-A ViT4TS MPS anchor: {sid}",
            "n_forward": forward_counter[0], "gpu_seconds": mps_seconds,
            "device": "Apple MPS", "code_sha256": code_sha,
            "inputs_sha256": record["sha256"], "status": status,
            "output_sha256": output_sha, "error": error,
        }
        append_ledgers(ledger)
        print(json.dumps({
            "completed": i, "total_to_run": len(to_run), "id": sid, "status": status,
            "n_forward": forward_counter[0], "gpu_seconds": mps_seconds,
            "output_sha256": output_sha, "error": error,
        }, sort_keys=True), flush=True)
        if status == "failed":
            raise RuntimeError(f"failed without retry: {error}")
        del tokens, images, grids, m0
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()
