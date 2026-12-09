#!/usr/bin/env python3
"""Authorized E1-B format/unit decode and signal0-channel validation.

Reads each record privately and emits only HMAC-keyed pass/fail metadata. No
waveform samples, signal descriptions, record IDs, or annotation positions are
written. The command is gated by Owner authorization and the P5 development
gate; it was not run in this task.
"""
from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path
import sys

from edb_owner_authorization import require_owner_authorization
from wfdb_st_episode_labels import (
    Annotation,
    Signature,
    is_potential_st_t,
    load_codebook_object,
    signature_for,
)


ROOT = Path.home() / "core2612/S5_DATA/edb_custody"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def record_hmac(key: bytes, record_id: str) -> str:
    return hmac.new(
        key,
        b"edb-record\x00" + record_id.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def validate_record(
    root: Path,
    record_id: str,
    wfdb_module: object,
    *,
    expected_fs_hz: float = 250.0,
    expected_length: int = 1_800_000,
) -> dict[str, object]:
    base = root / "records" / record_id
    header = wfdb_module.rdheader(str(base))
    if (
        not getattr(header, "sig_name", None)
        or not getattr(header, "fmt", None)
        or not getattr(header, "units", None)
    ):
        raise ValueError("signal0 header schema is incomplete")
    if (
        len(header.sig_name) < 1
        or len(header.fmt) < 1
        or len(header.units) < 1
        or not str(header.fmt[0]).strip()
        or not str(header.units[0]).strip()
    ):
        raise ValueError("signal0 format or physical unit is absent")

    record = wfdb_module.rdrecord(
        str(base),
        physical=True,
        channels=[0],
        m2s=True,
    )
    signal = record.p_signal
    if (
        signal is None
        or signal.ndim != 2
        or signal.shape[1] != 1
        or signal.shape[0] != int(header.sig_len)
    ):
        raise ValueError("signal0 physical decode shape mismatch")
    try:
        import numpy as np

        finite = bool(np.isfinite(signal).all())
    except Exception as exc:
        raise ValueError("signal0 physical decode validity check failed") from exc
    if not finite:
        raise ValueError("signal0 physical decode contains non-finite values")

    fs_hz = float(header.fs)
    sig_len = int(header.sig_len)
    if fs_hz != expected_fs_hz or sig_len != expected_length:
        raise ValueError("signal0 sampling rate or length mismatch")
    return {
        "signal0_format_decoded": True,
        "physical_units_decoded": True,
        "sampling_rate_hz": fs_hz,
        "signal_length_samples": sig_len,
    }


def validate_vocabulary_scan(
    scan: dict[str, object],
    codebook: object,
) -> set[Signature]:
    signatures = scan.get("signatures")
    if (
        scan.get("schema_version") != "EDB_ST_T_VOCABULARY_SCAN_V1"
        or scan.get("contract_status") != "COVERAGE_COMPLETE"
        or not isinstance(signatures, list)
    ):
        raise ValueError("LABEL_CONTRACT_BLOCKED")
    parsed: set[Signature] = set()
    for row in signatures:
        if (
            not isinstance(row, dict)
            or set(row) != {"symbol", "aux_style", "channel", "whitelist_status"}
            or not isinstance(row["symbol"], str)
            or not row["symbol"]
            or not isinstance(row["aux_style"], str)
            or not row["aux_style"]
            or not isinstance(row["channel"], int)
            or isinstance(row["channel"], bool)
            or row["channel"] < 0
            or row["whitelist_status"] != "COVERED_TARGET"
        ):
            raise ValueError("LABEL_CONTRACT_BLOCKED")
        signature = Signature(
            row["symbol"],
            row["aux_style"],
            row["channel"],
        )
        if signature not in codebook.target_rules or signature in parsed:
            raise ValueError("LABEL_CONTRACT_BLOCKED")
        parsed.add(signature)
    if not parsed:
        raise ValueError("LABEL_CONTRACT_BLOCKED")
    return parsed


def validate_annotation_channel(
    root: Path,
    record_id: str,
    wfdb_module: object,
    codebook: object,
) -> tuple[bool, set[Signature]]:
    parsed = wfdb_module.rdann(str(root / "records" / record_id), "atr")
    channel_matches = True
    observed_targets: set[Signature] = set()
    for sample, symbol, channel, aux in zip(
        parsed.sample,
        parsed.symbol,
        parsed.chan,
        parsed.aux_note,
        strict=True,
    ):
        annotation = Annotation(
            sample=int(sample),
            symbol=str(symbol),
            chan=int(channel),
            aux_note=None if aux is None else str(aux),
        )
        if not is_potential_st_t(annotation):
            continue
        signature, has_redacted_words = signature_for(annotation)
        rule = codebook.target_rules.get(signature)
        if rule is not None:
            if has_redacted_words and not rule.allow_redacted_words:
                raise ValueError("LABEL_CONTRACT_BLOCKED")
            observed_targets.add(signature)
            if annotation.chan != 0:
                channel_matches = False
        elif signature not in codebook.reviewed_non_target:
            raise ValueError("LABEL_CONTRACT_BLOCKED")
    return channel_matches, observed_targets


def main() -> None:
    require_owner_authorization(ROOT / "metadata")
    metadata = ROOT / "metadata"
    codebook_path = metadata / "edb_st_t_codebook_v1.json"
    scan_path = metadata / "edb_st_t_vocabulary_scan_v1.json"
    key_path = ROOT / "private/e1a_hmac.key"
    records_path = metadata / "RECORDS"
    if not all(path.is_file() for path in (codebook_path, scan_path, key_path, records_path)):
        raise SystemExit("E1-B validation prerequisites missing")

    codebook_value = json.loads(codebook_path.read_text(encoding="utf-8"))
    scan = json.loads(scan_path.read_text(encoding="utf-8"))
    try:
        codebook = load_codebook_object(codebook_value)
    except ValueError as exc:
        raise SystemExit("LABEL_CONTRACT_BLOCKED") from exc
    if not codebook.frozen:
        raise SystemExit("LABEL_CONTRACT_BLOCKED")
    try:
        scanned_target_signatures = validate_vocabulary_scan(scan, codebook)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    vendor = ROOT / "vendor"
    if vendor.is_dir() and str(vendor) not in sys.path:
        sys.path.insert(0, str(vendor))
    import wfdb

    key = key_path.read_bytes()
    if len(key) < 32:
        raise SystemExit("custodian HMAC key invalid")
    record_ids = [
        row.strip()
        for row in records_path.read_text(encoding="ascii").splitlines()
        if row.strip()
    ]
    hashes_path = metadata / "annotation_hashes.sha256.json"
    try:
        hash_rows = json.loads(hashes_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SystemExit("EDB annotation hash inventory invalid") from exc
    if not isinstance(hash_rows, list) or len(hash_rows) != len(record_ids):
        raise SystemExit("EDB annotation hash inventory invalid")
    annotation_hashes = {
        row.get("record_id"): row.get("sha256")
        for row in hash_rows
        if isinstance(row, dict)
    }
    if len(annotation_hashes) != len(record_ids):
        raise SystemExit("EDB annotation hash inventory invalid")
    results = []
    observed_target_signatures: set[Signature] = set()
    for record_id in record_ids:
        base = ROOT / "records" / record_id
        annotation_path = base.with_suffix(".atr")
        expected_annotation_hash = annotation_hashes.get(record_id)
        try:
            actual_annotation_hash = sha256_file(annotation_path)
        except OSError:
            raise SystemExit("LABEL_CONTRACT_BLOCKED: annotation inventory changed")
        if not isinstance(expected_annotation_hash, str) or (
            actual_annotation_hash != expected_annotation_hash
        ):
            raise SystemExit("LABEL_CONTRACT_BLOCKED: annotation inventory changed")
        record_result: dict[str, object] = {
            "signal0_format_decoded": False,
            "physical_units_decoded": False,
            "sampling_rate_hz": None,
            "signal_length_samples": None,
            "episode_channel_matches_signal0": False,
        }
        try:
            record_result.update(validate_record(ROOT, record_id, wfdb))
        except Exception:
            pass
        try:
            channel_matches, record_targets = validate_annotation_channel(
                ROOT, record_id, wfdb, codebook
            )
            record_result["episode_channel_matches_signal0"] = channel_matches
            observed_target_signatures.update(record_targets)
        except ValueError as exc:
            if str(exc) == "LABEL_CONTRACT_BLOCKED":
                raise SystemExit("LABEL_CONTRACT_BLOCKED") from exc
        except Exception:
            record_result["episode_channel_matches_signal0"] = False
        try:
            final_annotation_hash = sha256_file(annotation_path)
        except OSError:
            raise SystemExit("LABEL_CONTRACT_BLOCKED: annotation inventory changed")
        if final_annotation_hash != expected_annotation_hash:
            raise SystemExit("LABEL_CONTRACT_BLOCKED: annotation inventory changed")
        results.append({
            "record_hmac": "EDB-HMAC-SHA256:" + record_hmac(key, record_id),
            **record_result,
        })

    if observed_target_signatures != scanned_target_signatures:
        raise SystemExit("LABEL_CONTRACT_BLOCKED: vocabulary scan mismatch")

    output = {
        "schema_version": "EDB_E1B_SIGNAL_VALIDATION_V1",
        "signal_index": 0,
        "records": results,
        "codebook_sha256": sha256_file(codebook_path),
        "vocabulary_scan_sha256": sha256_file(scan_path),
        "raw_signal_samples_exported": False,
        "raw_signal_descriptions_exported": False,
        "raw_record_ids_exported": False,
        "annotation_positions_exported": False,
    }
    destination = metadata / "e1b_signal_validation_v1.json"
    destination.write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": "E1B_VALIDATED",
        "record_rows": len(results),
        "receipt_sha256": sha256_file(destination),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
