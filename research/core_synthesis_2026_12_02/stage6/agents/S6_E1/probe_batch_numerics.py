#!/usr/bin/env python3
"""Diagnostic (not a test): how per-image tokens depend on the batch size / batch mates.

Used to choose the E1 batching rule.  Synthetic series only; no study material.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from e1_env import get_draw  # noqa: E402
from e1_probes import audit_group  # noqa: E402
from e1_scoring import prepare_group_images  # noqa: E402
from e1_variants import encode_variants  # noqa: E402
from test_e1_torch import pulse_series  # noqa: E402


def main() -> None:
    import lab
    import torch

    encoder = lab.enc()
    visual = encoder.visual
    draw = get_draw()
    clean = pulse_series(80, 1)
    audit = audit_group(clean, draw)
    named, _, _ = prepare_group_images(clean, 2, draw, audit if audit["pixel_check_pass"] else None)
    seen, unique = set(), []
    for key in sorted(named):
        raw = np.ascontiguousarray(named[key]).tobytes()
        if raw not in seen:
            seen.add(raw)
            unique.append(named[key])
    images = np.stack(unique)[:48]
    out = {
        "flags": {
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "torch": torch.__version__,
            "device": torch.cuda.get_device_name(0),
        }
    }
    for variant in ("a", "d", "e"):
        ref = encode_variants(visual, images, [variant], device="cuda", batch_size=8)[variant].numpy()
        rows = {}
        for bs in (1, 2, 3, 4, 8, 16, 32, 48):
            tok = encode_variants(visual, images, [variant], device="cuda", batch_size=bs)[variant].numpy()
            rows[f"bs{bs}"] = float(np.abs(tok - ref).max())
        rng = np.random.default_rng(0)
        perm = rng.permutation(48)
        tok = encode_variants(visual, images[perm], [variant], device="cuda", batch_size=8)[variant].numpy()
        rows["bs8_permuted_mates"] = float(np.abs(tok[np.argsort(perm)] - ref).max())
        # single image alone vs inside a batch of 8 (padding rule candidate): pad 1 -> 8
        padded = np.concatenate([images[:1], np.repeat(images[:1], 7, axis=0)])
        one = encode_variants(visual, padded, [variant], device="cuda", batch_size=8)[variant].numpy()[0]
        rows["bs8_padded_with_copies_vs_bs8"] = float(np.abs(one - ref[0]).max())
        out[variant] = rows
    with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
        ref = encode_variants(visual, images, ["a"], device="cuda", batch_size=8)["a"].numpy()
        alt = encode_variants(visual, images, ["a"], device="cuda", batch_size=1)["a"].numpy()
        out["a_tf32_conv_off_bs1_vs_bs8"] = float(np.abs(alt - ref).max())
    # score-level consequence: the 11 clean common anchors from tokens encoded at other batch sizes
    from e1_scoring import clean_reference_keys, group_anchors
    from s6_scoring import fit_pcw_state

    _n, arm_keys, _ = prepare_group_images(clean, 2, draw, None)
    ref_images = np.stack([named[k] for k in clean_reference_keys(arm_keys)])
    out["anchor_score_sensitivity"] = {}
    for variant in ("a", "d"):
        base = None
        for bs in (8, 4, 1, 32):
            tok = encode_variants(visual, ref_images, [variant], device="cuda", batch_size=bs)[variant]
            tok = tok.numpy().reshape(len(ref_images), 225, -1)
            anchors = np.asarray(group_anchors(tok, fit_pcw_state(tok), lab.readout, device="cuda"))
            if base is None:
                base = anchors
                out["anchor_score_sensitivity"][f"{variant}_bs8_anchor_iqr"] = float(
                    np.quantile(anchors, 0.75) - np.quantile(anchors, 0.25)
                )
            else:
                out["anchor_score_sensitivity"][f"{variant}_bs{bs}_vs_bs8_max_abs_anchor_diff"] = float(
                    np.abs(anchors - base).max()
                )
    print(json.dumps(out, indent=2))
    Path(os.environ.get("E1_PROBE_OUT", "batch_numerics.json")).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
