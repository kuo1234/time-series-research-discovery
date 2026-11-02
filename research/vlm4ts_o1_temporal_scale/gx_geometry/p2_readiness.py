"""Metadata-only GX readiness and paid-work mocks. No model/data loader exists.

A consistent metadata receipt is not verification of underlying data bytes and
never authorizes execution. The CLI only emits an exclusive readiness report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Callable

import numpy as np

HERE = Path(__file__).resolve().parent
UPSTREAM = "0be0fc57112debc488b646202884547465d4a0fa"
CHECKPOINT = "f65b63daa30d38e9c4afe87ebd40140cee700cf0a1091711248f512f48706840"
G = ("FULL", "PAD_CENTER", "PARTIAL_CENTER")
SERIES = {"A3Benchmark-TS2": 1680, "A3Benchmark-TS4": 1680, "art_daily_flatmiddle": 4032}
STAGES = ("large", "mid", "patch", "fused_sanitized", "bilinear", "column_top25", "gx_time")
FORBIDDEN = {"labels", "label", "anomaly", "anomaly_intervals", "targets", "y_true", "values", "tokens", "embeddings", "raw_series", "scores"}


def digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_hash(value) -> str:
    return digest_bytes(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def is_hash(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def preprocessing_fingerprint() -> str:
    return canonical_hash({"source_sha256": "ea28f2da6a2722de4b4f5841ad959c719177f1b6dba5f9dc5aa80cc66085c6b3",
                           "scope": "ENTIRE_SERIES", "detrend": "linear", "normalization": "global_minmax", "ylim": [0,1]})


def renderer_fingerprint() -> str:
    return canonical_hash({n: digest_bytes((HERE / n).read_bytes()) for n in
                           ("renderer.py", "geometry.py", "requirements-cpu.lock.txt")})


def reject_payloads(value) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if key.lower() in FORBIDDEN:
                raise ValueError("raw/GT/embedding/score payload fields are forbidden")
            reject_payloads(item)
    elif isinstance(value, list):
        for item in value:
            reject_payloads(item)


def window_indices(length: int) -> tuple[list[int], list[int]]:
    if type(length) is not int or length < 960:
        raise ValueError("source length cannot support the fixed context/query geometry")
    queries = [math.floor((j + 0.5) * length / 4) - 14 for j in range(4)]
    contexts = [(q - 106, q + 134) for q in queries]
    if any(a < 0 or b > length for a, b in contexts) or any(contexts[j][1] > contexts[j+1][0] for j in range(3)):
        raise ValueError("query context overlap/bounds are NOT_COMPARABLE")
    pool = [s for s in range(0, length - 27, 7) if s >= 106 and s + 134 <= length
            and all(s + 134 <= q or s - 106 >= q + 28 for q in queries)]
    if len(pool) < 12:
        raise ValueError("insufficient no-query-content reference context candidates")
    refs = [pool[math.floor(j * (len(pool) - 1) / 11)] for j in range(12)]
    if len(set(refs)) != 12:
        raise ValueError("reference selection produced duplicate work")
    return queries, refs


def build_matrix() -> dict:
    images, banks, pairs, units = [], {}, [], {}
    for unit, length in SERIES.items():
        queries, refs = window_indices(length)
        units[unit] = {"declared_length": length, "length_status": "HISTORICAL_METADATA_NOT_DATA_VERIFIED",
                       "query_starts": queries, "reference_starts": refs}

        def image(role, slot, start, geometry, intervention="FORWARD"):
            identifier = f"{unit}/{role}{slot}/{geometry}/{intervention}"
            context = geometry == "TRUE_CONTEXT"
            images.append({"id": identifier, "unit": unit, "role": role,
                           "central28_start": start, "source_start": start - 106 if context else start,
                           "source_length": 240 if context else 28, "geometry": geometry,
                           "intervention": intervention})
            return identifier

        query_ids = {}
        for geometry in (*G, "TRUE_CONTEXT"):
            bank = f"{unit}/M12/{geometry}"
            banks[bank] = [image("ref", i, s, geometry) for i, s in enumerate(refs)]
            selected = range(4) if geometry in G else (0, 3)
            for i in selected:
                query_ids[i, geometry] = image("query", i, queries[i], geometry)

        def pair(query, bank_geometry, family):
            bank = f"{unit}/M12/{bank_geometry}"
            pairs.append({"id": f"{query}=>{bank}", "query": query, "reference_bank": bank, "family": family})

        for i in range(4):
            for qg in G:
                for mg in G:
                    pair(query_ids[i, qg], mg, "G_M")
        for position in ("PAD_LEFT", "PAD_RIGHT"):
            qid = image("query", 0, queries[0], position)
            for mg in ("FULL", "PAD_CENTER"):
                pair(qid, mg, "POSITION")
        for i in (0, 3):
            pair(image("query", i, queries[i], "FULL", "REVERSED"), "FULL", "SHAPE_FULL_ONLY")
            for mg in ("TRUE_CONTEXT", "PAD_CENTER"):
                pair(query_ids[i, "TRUE_CONTEXT"], mg, "CONTEXT")
            pair(query_ids[i, "PAD_CENTER"], "TRUE_CONTEXT", "CONTEXT")
    matrix = {"schema": "o1-gx-p2-matrix-v1", "units": units, "images": images,
              "reference_banks": banks, "scoring_pairs": pairs,
              "estimand": "GEOMETRY_REFERENCE_POSITION; SHAPE_FULL_ONLY_SECONDARY; SHAPE_X_GEOMETRY_NOT_ASSESSED",
              "caps": {"image_attempts": 198, "scoring_attempts": 144, "wall_seconds": 900, "kill_grace_seconds": 10},
              "accounting": {"paired_evaluations": 144, "native_paths_per_pair": 2, "native_path_call_cap": 288, "counts_include_failures": True}}
    validate_matrix(matrix)
    return matrix


def validate_matrix(matrix: dict) -> None:
    images, pairs, banks = matrix["images"], matrix["scoring_pairs"], matrix["reference_banks"]
    ids = [r["id"] for r in images]
    pids = [r["id"] for r in pairs]
    if any(type(v) is not int for v in matrix.get("caps", {}).values()) or matrix.get("caps") != {"image_attempts": 198, "scoring_attempts": 144, "wall_seconds": 900, "kill_grace_seconds": 10}:
        raise ValueError("watchdog/caps differ from the fixed plan")
    if len(images) != 198 or len(pairs) != 144 or len(set(ids)) != len(ids) or len(set(pids)) != len(pids):
        raise ValueError("matrix counts or paid-work identities differ from the fixed plan")
    by_id = {r["id"]: r for r in images}
    for bank, members in banks.items():
        if len(members) != 12 or len(set(members)) != 12 or any(m not in by_id or by_id[m]["role"] != "ref" for m in members):
            raise ValueError("M12 ownership is incomplete")
        if any(m.split('/')[0] != bank.split('/')[0] for m in members):
            raise ValueError("reference bank crosses source units")
    for row in pairs:
        if row["query"] not in by_id or row["reference_bank"] not in banks or by_id[row["query"]]["role"] != "query":
            raise ValueError("scoring pair does not own an exact query/reference bank")
        if row["query"].split('/')[0] != row["reference_bank"].split('/')[0]:
            raise ValueError("scoring pair crosses source units")


def verify_public_checkout(root: Path) -> list[str]:
    """Read ONLY the five hash-pinned public .py source files; never execute them."""
    manifest = json.loads((HERE / "sources/SOURCE_MANIFEST.json").read_text())
    blockers = []
    for item in manifest["files"]:
        path = root / item["upstream_path"]
        if path.is_symlink() or not path.is_file() or path.stat().st_size != item["bytes"]:
            blockers.append("PUBLIC_SOURCE_ABSENT:" + item["upstream_path"])
            continue
        raw = path.read_bytes()
        blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
        if digest_bytes(raw) != item["sha256"] or blob != item["git_blob_sha1"]:
            blockers.append("PUBLIC_SOURCE_HASH_MISMATCH:" + item["upstream_path"])
    return blockers


def assess(metadata: dict, *, source_blockers: list[str]) -> dict:
    """Check receipt consistency only. Never touch receipt-subject files."""
    reject_payloads(metadata)
    matrix = build_matrix()
    blockers = list(source_blockers)
    if json.loads((HERE / "GX_P2_MATRIX.json").read_text()) != matrix:
        raise ValueError("stored query/reference matrix differs from frozen generation rule")
    required = {"schema", "upstream_commit", "matrix_sha256", "renderer_sha256", "checkpoint_sha256",
                "transform_sha256", "checkpoint_audit_receipt_sha256", "units", "no_gt"}
    if set(metadata) != required or metadata.get("schema") != "o1-gx-metadata-only-v1":
        raise ValueError("metadata schema must contain the exact no-GT receipt fields")
    for field, expected in (("upstream_commit", UPSTREAM), ("matrix_sha256", canonical_hash(matrix)),
                            ("renderer_sha256", renderer_fingerprint()), ("checkpoint_sha256", CHECKPOINT)):
        if metadata.get(field) != expected:
            blockers.append("BINDING_ABSENT_OR_MISMATCH:" + field)
    for field in ("transform_sha256", "checkpoint_audit_receipt_sha256"):
        if not is_hash(metadata.get(field)):
            blockers.append("UNVERIFIED:" + field)
    if metadata.get("no_gt") is not True:
        blockers.append("NO_GT_ATTESTATION_ABSENT")
    if not isinstance(metadata["units"], dict) or set(metadata["units"]) != set(SERIES):
        raise ValueError("unit receipts must name exactly the three source units")
    fields = {"data_sha256", "normalized_series_sha256", "preprocessing_sha256", "source_url",
              "lawful_basis", "audit_receipt_sha256", "window_indices_sha256", "observed_length", "no_gt"}
    for unit, receipt in metadata["units"].items():
        if not isinstance(receipt, dict) or set(receipt) != fields:
            raise ValueError("unit receipt has unknown or missing fields")
        for field in ("data_sha256", "normalized_series_sha256", "preprocessing_sha256", "audit_receipt_sha256"):
            if not is_hash(receipt[field]):
                blockers.append("UNVERIFIED:" + unit + ":" + field)
        if receipt["preprocessing_sha256"] != preprocessing_fingerprint():
            blockers.append("GLOBAL_PREPROCESS_BINDING_MISMATCH:" + unit)
        if type(receipt["observed_length"]) is not int or receipt["observed_length"] != SERIES[unit]:
            blockers.append("LENGTH_UNVERIFIED_OR_MISMATCH:" + unit)
        for field in ("source_url", "lawful_basis"):
            if not isinstance(receipt[field], str) or not receipt[field].strip():
                blockers.append("UNVERIFIED:" + unit + ":" + field)
        if receipt["no_gt"] is not True:
            blockers.append("NO_GT_ATTESTATION_ABSENT:" + unit)
        if receipt["window_indices_sha256"] != canonical_hash(matrix["units"][unit]):
            blockers.append("WINDOW_INDEX_BINDING_MISMATCH:" + unit)
    return {"schema": "o1-gx-readiness-report-v1", "status": "BLOCKED_PROVENANCE" if blockers else "METADATA_CONSISTENT_ONLY",
            "blockers": blockers, "underlying_private_bytes_verified": False, "model_execution_authorized": False,
            "grant_created": False, "claim_created": False, "model_forwards": 0,
            "matrix_sha256": canonical_hash(matrix), "image_attempt_cap": 198, "scoring_attempt_cap": 144,
            "native_path_call_cap_including_parity": 288}


class PaidWork:
    """In-memory mock ownership. Pay BEFORE callback; failed work cannot retry."""
    def __init__(self, matrix: dict, kind: str, *, clock: Callable[[], float] = time.monotonic, image_owner=None):
        # Exact canonical equality prevents repacking ownership under the same cap.
        if canonical_hash(matrix) != canonical_hash(build_matrix()) or kind not in ("images", "scoring_pairs"):
            raise ValueError("paid-work owner requires the exact sealed matrix/kind")
        if kind == "scoring_pairs" and (not isinstance(image_owner, PaidWork) or image_owner.kind != "images"):
            raise ValueError("scoring requires paid completed query/reference image ownership")
        if kind == "images" and image_owner is not None:
            raise ValueError("image owner cannot depend on another owner")
        self.kind = kind
        self.image_owner = image_owner
        self.rows = {r["id"]: r for r in matrix[kind]}
        self.banks = matrix["reference_banks"]
        self.allowed = set(self.rows)
        self.stopped = False
        self.events: list[dict] = []
        self.spent: set[str] = set()
        self.clock = image_owner.clock if image_owner else clock
        self.deadline = image_owner.deadline if image_owner else clock() + 900

    def acquire(self, identity: str, callback: Callable):
        if self.stopped or (self.image_owner and self.image_owner.stopped):
            raise ValueError("terminal STOP; no further paid work permitted")
        if self.clock() >= self.deadline:
            self.stopped = True
            raise TimeoutError("fixed probe wall deadline reached; preserve ledger and stop")
        if identity not in self.allowed or identity in self.spent:
            raise ValueError("work is unowned or already paid; retry forbidden")
        if self.image_owner:
            row = self.rows[identity]
            dependencies = {row["query"], *self.banks[row["reference_bank"]]}
            complete = {e["id"] for e in self.image_owner.events if e["status"] == "COMPLETE"}
            if not dependencies.issubset(complete):
                raise ValueError("scoring dependency is unpaid or incomplete")
        self.spent.add(identity)
        event = {"id": identity, "attempt": len(self.events) + 1, "status": "PAID", "retry_allowed": False}
        self.events.append(event)
        try:
            output = callback(identity)
            if self.clock() >= self.deadline:
                raise TimeoutError("work finished past fixed wall deadline")
        except BaseException as exc:
            self.stopped = True
            if self.image_owner:
                self.image_owner.stopped = True
            event.update(status="FAILED", error_type=type(exc).__name__)
            raise
        event["status"] = "COMPLETE"
        return output


def compare_parity(reference: dict, candidate: dict, raw_support: dict) -> dict:
    """Pure array parity mock; reference is independently produced source output.

    Native source fused->sanitize->bilinear->top25 stages precede the same GX
    mask/projector in BOTH paths. Expected raw branch NaNs must match exactly.
    """
    if set(reference) != set(STAGES) or set(candidate) != set(STAGES) or set(raw_support) != {"large", "mid", "patch"}:
        raise ValueError("parity requires all seven fixed stages and three raw support masks")
    checks = {}
    for stage in STAGES:
        a, b = np.asarray(reference[stage]), np.asarray(candidate[stage])
        shapes = {"large": (1,15,15), "mid": (1,15,15), "patch": (1,15,15),
                  "fused_sanitized": (1,1,15,15), "bilinear": (1,240,240),
                  "column_top25": (1,240), "gx_time": (28,)}
        shape_dtype = a.shape == b.shape == shapes[stage] and a.dtype == b.dtype and a.dtype.kind == "f"
        support = np.asarray(raw_support[stage], dtype=bool) if stage in raw_support else np.ones(a.shape, dtype=bool)
        if stage == "gx_time":
            support = np.isfinite(a)
        support_ok = shape_dtype and support.shape == a.shape and not np.isinf(a).any() and not np.isinf(b).any()
        if support_ok:
            support_ok = np.array_equal(np.isfinite(a), support) and np.array_equal(np.isfinite(b), support)
        if stage == "gx_time" and not support.any():
            support_ok = False
        if support_ok:
            delta = float(np.max(np.abs(a[support].astype(np.float64) - b[support].astype(np.float64)))) if support.any() else 0.0
        else:
            delta = None
        checks[stage] = {"pass": bool(support_ok and delta is not None and delta <= 1e-6),
                         "max_abs": delta, "supported_count": int(support.sum()),
                         "support_sha256": digest_bytes(support.tobytes())}
    return {"pass": all(row["pass"] for row in checks.values()), "checks": checks,
            "native_before_gx": True, "numeric_payloads_exported": False}


def write_exclusive(path: Path, report: dict) -> None:
    """Preserve reports: do not overwrite a prior readiness/failure artifact."""
    payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True, help="metadata JSON only, never data/weights/tokens")
    parser.add_argument("--public-checkout", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    # Metadata is structurally isolated: max64KiB and no raw/label payload fields.
    try:
        if args.metadata.stat().st_size > 65536:
            raise ValueError("metadata receipt exceeds64KiB")
        metadata = json.loads(args.metadata.read_text())
        blockers = verify_public_checkout(args.public_checkout) if args.public_checkout else ["PUBLIC_SOURCE_NOT_CHECKED"]
        report = assess(metadata, source_blockers=blockers)
    except Exception as exc:
        report = {"status": "READINESS_REJECTED", "blockers": ["INVALID_METADATA_OR_SOURCE"],
                  "error_type": type(exc).__name__, "model_execution_authorized": False,
                  "model_forwards": 0, "grant_created": False, "claim_created": False}
    write_exclusive(args.out, report)
    print(json.dumps({"status": report["status"], "blocker_count": len(report["blockers"]), "model_forwards": 0}))
    return 4 if report["blockers"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
