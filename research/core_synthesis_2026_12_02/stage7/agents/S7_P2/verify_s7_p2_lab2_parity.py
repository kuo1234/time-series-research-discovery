#!/usr/bin/env python3
"""Check lab2 fp16 column tokens against cached S4_BENCH layer-12 tokens."""
from __future__ import annotations

import argparse
import json
import socket
from pathlib import Path

import numpy as np

import encode_s7_p2_tokens as encoder
from p2_data import array_sha256, id_file_stem


PARITY_RECEIPT_SCHEMA = "s7-p2-a2-lab2-parity-receipt-v1"


def _column_mean_from_s4(token12: np.ndarray) -> np.ndarray:
    values = np.asarray(token12, dtype=np.float32)
    if values.ndim == 4 and values.shape[1:] == (15, 15, 896):
        values = values.reshape(len(values), 225, 896)
    if values.ndim != 3 or values.shape[1:] != (225, 896):
        raise ValueError(
            f"expected S4_BENCH token12 [N,225,896], got {values.shape}"
        )
    return encoder.column_average_layer12(values)


def verify(
    *,
    ids: list[str],
    output_dir: Path,
    reference_dir: Path,
    artifact_manifest: Path,
    tolerance: float = 1e-3,
) -> dict:
    if len(ids) != 3 or len(set(ids)) != 3:
        raise ValueError("A2 parity requires exactly three distinct eligible IDs")
    encoder.assert_a2_lab2_host()
    s4 = encoder.common.load_s4_artifact_manifest(
        artifact_manifest,
        expected_sha256=encoder.common.S4_ARTIFACT_MANIFEST_SHA256,
        expected_series_count=600,
    )
    comparisons = []
    for sid in ids:
        artifact_row = s4["rows_by_id"].get(sid)
        if artifact_row is None:
            raise ValueError(f"{sid}: absent from the frozen S4_BENCH manifest")
        reference_path = Path(reference_dir) / f"{id_file_stem(sid)}.npz"
        if encoder.file_sha256(reference_path) != str(
            artifact_row.get("output_sha256", "")
        ).lower():
            raise ValueError(f"{sid}: copied S4_BENCH reference SHA mismatch")
        with np.load(reference_path, allow_pickle=False) as archive:
            if "token12" not in archive.files or "meta_json" not in archive.files:
                raise ValueError(f"{sid}: S4_BENCH reference lacks token12 metadata")
            ref_meta = json.loads(str(archive["meta_json"].item()))
            if str(ref_meta.get("id", "")) != sid:
                raise ValueError(f"{sid}: reference artifact ID mismatch")
            reference_token_dtype = str(archive["token12"].dtype)
            reference = _column_mean_from_s4(archive["token12"])

        token_path, metadata_path = encoder._token_paths(output_dir, sid)
        actual = np.load(token_path, allow_pickle=False)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (
            actual.dtype != np.float16
            or metadata.get("token_dtype") != "float16"
            or metadata.get("status") != "complete"
            or metadata.get("id") != sid
            or metadata.get("host", "").lower() != encoder.LAB2_HOST_SHORTNAME
            or metadata.get("encoder_version", "").split("@", 1)[0]
                != "ViT-B-16-plus-240"
            or actual.shape != reference.shape
            or list(actual.shape) != metadata.get("token_shape")
        ):
            raise ValueError(f"{sid}: encoded token contract/provenance mismatch")
        if array_sha256(actual) != metadata.get("token_sha256"):
            raise ValueError(f"{sid}: encoded token array SHA mismatch")
        reference_norm = float(np.linalg.norm(reference.ravel()))
        if not np.isfinite(reference_norm) or reference_norm <= 0:
            raise ValueError(f"{sid}: invalid S4_BENCH reference norm")
        error = float(
            np.linalg.norm(
                actual.astype(np.float32, copy=False).ravel() - reference.ravel()
            ) / reference_norm
        )
        comparisons.append({
            "id": sid,
            "n_windows": int(actual.shape[0]),
            "shape": list(actual.shape),
            "reference_artifact_sha256": str(artifact_row["output_sha256"]),
            "reference_token12_dtype": reference_token_dtype,
            "reference_column_mean_sha256": array_sha256(reference),
            "encoded_token_sha256": metadata["token_sha256"],
            "encoded_token_file_sha256": metadata["token_file_sha256"],
            "relative_l2_error": error,
            "tolerance": float(tolerance),
            "pass": bool(error <= tolerance),
        })
    return {
        "schema": PARITY_RECEIPT_SCHEMA,
        "status": (
            "pass"
            if all(row["pass"] for row in comparisons)
            else "fail"
        ),
        "host": socket.gethostname(),
        "reference_host": "kuo (read-only S4_BENCH cached token12)",
        "reference_kind": "S4_BENCH layer-12 token12 embedded in frozen artifacts",
        "s4_artifact_manifest_sha256": s4["sha256"],
        "n_ids": len(comparisons),
        "tolerance_relative_l2": float(tolerance),
        "comparisons": comparisons,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", nargs=3, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--s4-artifact-manifest", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=1e-3)
    args = parser.parse_args(argv)
    receipt = verify(
        ids=args.ids,
        output_dir=args.output_dir,
        reference_dir=args.reference_dir,
        artifact_manifest=args.s4_artifact_manifest,
        tolerance=args.tolerance,
    )
    receipt_path = args.output_dir / "parity_receipt.json"
    encoder.atomic_json(receipt_path, receipt)
    print(json.dumps(receipt, sort_keys=True))
    return 0 if receipt["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
