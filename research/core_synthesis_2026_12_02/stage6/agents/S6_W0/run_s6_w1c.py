#!/usr/bin/env python3
"""Run the frozen W1c descriptive scoring protocol (not run in this review pass)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
STAGE4 = REPO / "research/core_synthesis_2026_12_02/stage4/agents/S4_MAIN"
STAGE2 = REPO / "research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc"
for source in (STAGE4, STAGE2):
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))

from clearclip import clearclip_visual_tokens
from s6_evaluation import summarize_w1c
from s6_scoring import encode_unique_images
from s6_w1c_scoring import (
    REFERENCE_COUNT,
    fixed_reference_starts,
    score_w1c_replays,
    score_w1c_view,
)
from s6_runtime import kuo_gpu_slot_guard
from w1_probes import denoise_reference_patch_mask
from hydra_adapter import require_official_hydra_repo


def _sha(values: np.ndarray, dtype: str) -> str:
    array = np.ascontiguousarray(np.asarray(values, dtype=dtype))
    return hashlib.sha256(array.view(np.uint8)).hexdigest()


def _sync_cuda() -> None:
    import torch

    torch.cuda.synchronize()


def _ledger_encode(
    result,
    images: np.ndarray,
    *,
    ledger: Path,
    purpose: str,
    started: float,
) -> np.ndarray:
    _sync_cuda()
    elapsed = time.perf_counter() - started
    tokens = result.detach().float().cpu().numpy().reshape(len(images), 225, -1)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a") as stream:
        stream.write(
            json.dumps(
                {
                    "agent": "S6_W1C",
                    "utc": dt.datetime.now(dt.timezone.utc).strftime(
                        "%Y-%m-%dT%H:%M:%SZ"
                    ),
                    "purpose": purpose,
                    "n_forward": int(len(images)),
                    "gpu_seconds": round(float(elapsed), 6),
                    "device": "cuda",
                    "code_sha256": hashlib.sha256(
                        Path(__file__).read_bytes()
                    ).hexdigest(),
                    "inputs_sha256": _sha(images, "|u1")[:16],
                    "status": "ok",
                },
                sort_keys=True,
            )
            + "\n"
        )
    return tokens


def _encode_standard(
    encoder, images: np.ndarray, *, ledger: Path, purpose: str
) -> np.ndarray:
    import torch

    _sync_cuda()
    started = time.perf_counter()
    with torch.inference_mode():
        result = encoder.tokens(images, layers=(12,))[12]
    return _ledger_encode(
        result, images, ledger=ledger, purpose=purpose, started=started
    )


def _encode_clear(
    encoder, images: np.ndarray, *, ledger: Path, purpose: str
) -> np.ndarray:
    import torch

    device = str(getattr(encoder, "device", os.environ.get("S4LAB_DEVICE", "cuda")))
    _sync_cuda()
    started = time.perf_counter()
    with torch.inference_mode():
        result = clearclip_visual_tokens(
            encoder.visual, images, device=device, clear_last=True
        )
    return _ledger_encode(
        result, images, ledger=ledger, purpose=purpose, started=started
    )


def _load_group(data_dir: Path, group: dict) -> tuple[np.ndarray, np.ndarray]:
    path = data_dir / f"{str(group['series_id']).removesuffix('.csv')}.csv"
    frame = pd.read_csv(path, usecols=["Data", "Label"])
    values = frame["Data"].to_numpy(dtype=np.float64)
    labels = frame["Label"].to_numpy(dtype=np.uint8)
    if (
        _sha(values, "<f8") != group["source_data_sha256_le_f64"]
        or _sha(labels, "u1") != group["source_label_sha256_u8"]
    ):
        raise RuntimeError(f"{group['series_id']}: W1c source differs from frozen manifest")
    start, end = group["w1_clean_interval"]
    if end - start != 1740 or np.any(labels[start:end] != 0):
        raise RuntimeError(f"{group['series_id']}: W1c PCW calibration interval is not clean")
    return values, labels


def _event_required_starts(group: dict) -> set[int]:
    candidates = group["window_starts"]
    needed = set()
    for event in group["events"]:
        query_starts = [
            int(view["start"]) for view in event["covering_views"]
        ] + [int(event["query_start"])]
        for query_start in query_starts:
            needed.add(query_start)
            needed.update(
                fixed_reference_starts(query_start, candidates)
            )
            needed.update(
                fixed_reference_starts(query_start, candidates, left_only=True)
            )
        for field in (
            "random_normal_replacement_starts",
            "other_event_replacement_starts",
            "left_random_normal_replacement_starts",
            "left_other_event_replacement_starts",
        ):
            needed.update(map(int, event[field]))
    return needed


def _render_required_views(lab, normalized: np.ndarray, starts: set[int]) -> dict[str, np.ndarray]:
    output = {}
    for start in sorted(starts):
        window = normalized[start : start + 240]
        if window.shape != (240,):
            raise ValueError(f"invalid W1c view start {start}")
        image = np.asarray(lab.draw(lab.resample(window)))
        if image.shape != (240, 240) or image.dtype != np.uint8:
            raise ValueError("Stage 4 renderer must return 240x240 uint8 images")
        output[str(start)] = image
    return output


def _score_group(
    group: dict,
    values: np.ndarray,
    labels: np.ndarray,
    *,
    lab,
    encoder,
    hydra_repo: Path | None,
    ledger: Path,
) -> dict:
    hydra_repo = require_official_hydra_repo(hydra_repo)
    normalized = lab.own(values)
    required_starts = _event_required_starts(group)
    clean_begin, clean_end = group["w1_clean_interval"]
    clean_fit_starts = {
        int(start)
        for start in group["window_starts"]
        if int(start) >= int(clean_begin)
        and int(start) + 240 <= int(clean_end)
    }
    if len(clean_fit_starts) < 3:
        raise RuntimeError(f"{group['series_id']}: too few clean windows for PCW")
    required_starts.update(clean_fit_starts)
    images = _render_required_views(lab, normalized, required_starts)
    standard_tokens, image_audit = encode_unique_images(
        images,
        lambda batch: _encode_standard(
            encoder,
            batch,
            ledger=ledger,
            purpose=f"W1c standard tokens {group['group_id']}",
        ).reshape(len(batch), 15, 15, -1),
    )
    clear_tokens, _clear_audit = encode_unique_images(
        images,
        lambda batch: _encode_clear(
            encoder,
            batch,
            ledger=ledger,
            purpose=f"W1c CLEAR tokens {group['group_id']}",
        ).reshape(len(batch), 15, 15, -1),
    )
    standard_by_start = {
        int(start): tokens.reshape(225, -1)
        for start, tokens in standard_tokens.items()
    }
    clear_by_start = {
        int(start): tokens.reshape(225, -1)
        for start, tokens in clear_tokens.items()
    }
    clean_tokens = {
        "pcw": np.stack([standard_by_start[start] for start in sorted(clean_fit_starts)]),
        "left": np.stack([standard_by_start[start] for start in sorted(clean_fit_starts)]),
        "denoise": np.stack([standard_by_start[start] for start in sorted(clean_fit_starts)]),
        "clear": np.stack([clear_by_start[start] for start in sorted(clean_fit_starts)]),
    }
    method_tokens = {
        "pcw": standard_by_start,
        "left": standard_by_start,
        "denoise": standard_by_start,
        "clear": clear_by_start,
    }

    events = []
    for event in group["events"]:
        event_point = int(event["event_point"])
        covering_scores = []
        for view in event["covering_views"]:
            start = int(view["start"])
            for method in ("pcw", "left", "denoise", "clear"):
                scored = score_w1c_view(
                    tokens_by_start=method_tokens[method],
                    clean_reference_tokens=clean_tokens[method],
                    query_start=start,
                    event_point=event_point,
                    candidate_starts=group["window_starts"],
                    readout=lab.readout,
                    method=method,
                    device="cuda",
                )
                if scored["status"] == "SCORED":
                    covering_scores.append(
                        {
                            "start": start,
                            "contains_other_event": bool(
                                view["contains_other_event"]
                            ),
                            "method": method,
                            "score": scored["score"],
                            "reference_count": scored["reference_count"],
                            "pcw_state_sha256": scored["pcw_state_sha256"],
                        }
                    )
                else:
                    covering_scores.append(
                        {
                            "start": start,
                            "contains_other_event": bool(
                                view["contains_other_event"]
                            ),
                            "method": method,
                            "score": None,
                            "status": scored["status"],
                            "reason": scored["reason"],
                        }
                    )

        normal = event["random_normal_replacement_starts"]
        other = event["other_event_replacement_starts"]
        left_normal = event["left_random_normal_replacement_starts"]
        left_other = event["left_other_event_replacement_starts"]
        replay = score_w1c_replays(
            tokens_by_method=method_tokens,
            clean_reference_tokens_by_method=clean_tokens,
            query_start=int(event["query_start"]),
            event_point=event_point,
            candidate_starts=group["window_starts"],
            readout=lab.readout,
            normal_replacements={
                "pcw": normal if event["normal_replay_available"] else None,
                "denoise": normal if event["normal_replay_available"] else None,
                "clear": normal if event["normal_replay_available"] else None,
                "left": left_normal if event["left_normal_replay_available"] else None,
            },
            other_event_replacements={
                "pcw": other if event["other_event_replay_available"] else None,
                "denoise": other if event["other_event_replay_available"] else None,
                "clear": other if event["other_event_replay_available"] else None,
                "left": left_other if event["left_other_event_replay_available"] else None,
            },
            device="cuda",
        )
        event_result = {
            "event_index": int(event["event_index"]),
            "event_span": event["event_span"],
            "event_point": event_point,
            "query_start": int(event["query_start"]),
            "covering_view_scores": covering_scores,
            "replay_scores": replay,
            "frozen_material": event,
        }
        events.append(event_result)

    repo = require_official_hydra_repo(hydra_repo)
    hydra_result = {
        "status": "INFEASIBLE",
        "reason": None,
        "repository": str(repo),
    }
    try:
        from hydra_adapter import run_official_hydra

        hydra_scores = run_official_hydra(values, repo_root=repo)
        hydra_result = {
            "status": "CALLED",
            "point_count": int(len(hydra_scores)),
            "point_scores_sha256": _sha(hydra_scores, "<f4"),
            "repository": str(repo),
        }
        for event in events:
            point = event["event_point"]
            score = float(hydra_scores[point])
            for view in event["frozen_material"]["covering_views"]:
                event["covering_view_scores"].append(
                    {
                        "start": int(view["start"]),
                        "contains_other_event": bool(
                            view["contains_other_event"]
                        ),
                        "method": "hydra",
                        "score": score,
                    }
                )
            event["replay_scores"]["hydra"] = {
                "baseline": score,
                "random_normal": score
                if event["frozen_material"]["normal_replay_available"]
                else None,
                "other_event": score
                if event["frozen_material"]["other_event_replay_available"]
                else None,
                "normal_replay_available": bool(
                    event["frozen_material"]["normal_replay_available"]
                ),
                "other_event_replay_available": bool(
                    event["frozen_material"]["other_event_replay_available"]
                ),
                "reference_independent": True,
            }
    except Exception as exc:
        hydra_result = {
            "status": "INFEASIBLE",
            "reason": f"{type(exc).__name__}: {exc}",
            "repository": str(repo),
        }
    return {
        "group_id": str(group["group_id"]),
        "series_id": str(group["series_id"]),
        "sequence_length": int(len(values)),
        "event_count": int(len(events)),
        "image_dedup": image_audit,
        "hydra": hydra_result,
        "events": events,
    }


def _run_unlocked(args) -> dict:
    require_official_hydra_repo(args.hydra_repo)
    manifest = json.loads(args.materials.read_text())
    if manifest.get("status") != "FROZEN_BEFORE_SCORING":
        raise RuntimeError("W1c manifest is not frozen")
    if int(manifest.get("group_count", -1)) != 24:
        raise RuntimeError("W1c requires 24 frozen MULTI groups")
    import lab

    if os.environ.get("S4LAB_DEVICE") != "cuda":
        raise RuntimeError("real W1c scoring requires S4LAB_DEVICE=cuda")
    encoder = lab.enc()
    encoder.bs = min(int(encoder.bs), 8)
    ledger = Path(
        os.environ.get(
            "S4LAB_LEDGER",
            str(Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl"),
        )
    )
    results = []
    for group in manifest["groups"]:
        values, labels = _load_group(args.data_dir, group)
        results.append(
            _score_group(
                group,
                values,
                labels,
                lab=lab,
                encoder=encoder,
                hydra_repo=args.hydra_repo,
                ledger=ledger,
            )
        )
    descriptive = summarize_w1c(results)
    output = {
        "status": "DESCRIPTIVE_ONLY",
        "manifest_sha256": hashlib.sha256(args.materials.read_bytes()).hexdigest(),
        "manifest_seed": manifest["seed"],
        "group_count": len(results),
        "hydra_status_counts": {
            status: sum(group["hydra"]["status"] == status for group in results)
            for status in ("CALLED", "INFEASIBLE")
        },
        "groups": results,
        "analysis": descriptive,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return output


def run(args) -> dict:
    with kuo_gpu_slot_guard(
        agent="S6_W1C",
        purpose="W1c descriptive scoring and official HYDRA",
    ):
        return _run_unlocked(args)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--materials", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--hydra-repo",
        type=Path,
        default=(
            Path(os.environ["HYDRA_REPO"])
            if os.environ.get("HYDRA_REPO")
            else None
        ),
    )
    args = parser.parse_args()
    print(json.dumps(run(args)["analysis"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
