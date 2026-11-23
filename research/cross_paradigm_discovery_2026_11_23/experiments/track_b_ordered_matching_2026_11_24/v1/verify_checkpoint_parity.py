#!/usr/bin/env python3
"""Verify the official OpenCLIP .pt and pinned HF safetensors contain identical tensors."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--official-pt", type=Path, required=True)
    ap.add_argument("--pinned-safetensors", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    pt = torch.load(a.official_pt, map_location="cpu", weights_only=True)
    sf = load_file(str(a.pinned_safetensors), device="cpu")
    keys = sorted(set(pt) | set(sf))
    bad = []
    compared = 0
    total_values = 0
    max_abs = 0.0
    for k in keys:
        if k not in pt or k not in sf:
            bad.append({"key": k, "reason": "missing"})
            continue
        x, y = pt[k], sf[k]
        if not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor):
            bad.append({"key": k, "reason": "nontensor"})
            continue
        if x.shape != y.shape or x.dtype != y.dtype:
            bad.append({"key": k, "reason": "shape_or_dtype"})
            continue
        compared += 1
        total_values += x.numel()
        d = (x - y).abs()
        max_abs = max(max_abs, float(d.max()) if d.numel() else 0.0)
        if not torch.equal(x, y):
            bad.append({"key": k, "reason": "value_mismatch", "max_abs": float(d.max())})
    result = {
        "official_pt": {"path": str(a.official_pt), "bytes": a.official_pt.stat().st_size, "sha256": file_sha(a.official_pt)},
        "pinned_safetensors": {"path": str(a.pinned_safetensors), "bytes": a.pinned_safetensors.stat().st_size, "sha256": file_sha(a.pinned_safetensors)},
        "pt_key_count": len(pt), "safetensors_key_count": len(sf),
        "exact_shape_dtype_value_comparisons": compared,
        "scalar_values_compared": total_values,
        "mismatch_count": len(bad), "max_abs_difference": max_abs,
        "mismatches": bad,
        "result": "PASS" if not bad and compared == len(keys) else "FAIL",
    }
    a.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
