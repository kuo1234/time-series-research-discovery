#!/usr/bin/env python3
"""Privacy-preserving, authorized in-custody WFDB ST/T vocabulary scan.

Output is a deduplicated list of (symbol, normalized aux style, channel) and
whitelist status only. It never emits record identifiers, sample positions,
raw aux strings, or occurrence counts.
"""
from __future__ import annotations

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


def classify_signature(
    signature: Signature,
    has_redacted_words: bool,
    codebook: object,
) -> str:
    target_rules = codebook.target_rules
    reviewed_non_target = codebook.reviewed_non_target
    rule = target_rules.get(signature)
    if rule is not None:
        if has_redacted_words and not rule.allow_redacted_words:
            return "REVIEW_REDACTED_STYLE"
        return "COVERED_TARGET"
    if signature in reviewed_non_target:
        return "REVIEWED_NON_TARGET"
    return "UNMAPPED_OR_AUX_SEMANTICS_UNRESOLVED"


def scan_annotation_objects(
    annotations: list[Annotation],
    codebook: object,
) -> tuple[list[dict[str, object]], str]:
    signatures: dict[Signature, bool] = {}
    for annotation in annotations:
        if not is_potential_st_t(annotation):
            continue
        signature, has_redacted_words = signature_for(annotation)
        signatures[signature] = signatures.get(signature, False) or has_redacted_words

    rows = []
    blocked = False
    for signature in sorted(
        signatures,
        key=lambda item: (item.symbol, item.aux_style, item.channel),
    ):
        redacted = signatures[signature]
        status = classify_signature(signature, redacted, codebook)
        if status == "REVIEWED_NON_TARGET":
            continue
        if status in {
            "REVIEW_REDACTED_STYLE",
            "UNMAPPED_OR_AUX_SEMANTICS_UNRESOLVED",
        }:
            blocked = True
        rows.append(
            {
                "symbol": signature.symbol,
                "aux_style": signature.aux_style,
                "channel": signature.channel,
                "whitelist_status": status,
            }
        )
    return rows, "LABEL_CONTRACT_BLOCKED" if blocked else "COVERAGE_COMPLETE"


def _read_annotations(record_base: Path) -> list[Annotation]:
    vendor = ROOT / "private/vendor"
    if vendor.is_dir() and str(vendor) not in sys.path:
        sys.path.insert(0, str(vendor))
    import wfdb

    parsed = wfdb.rdann(str(record_base), "atr")
    result = []
    for sample, symbol, channel, aux in zip(
        parsed.sample,
        parsed.symbol,
        parsed.chan,
        parsed.aux_note,
        strict=True,
    ):
        result.append(
            Annotation(
                sample=int(sample),
                symbol=str(symbol),
                chan=int(channel),
                aux_note=None if aux is None else str(aux),
            )
        )
    return result


def main() -> None:
    metadata = ROOT / "metadata"
    require_owner_authorization(metadata, require_p5_gate=False)
    codebook_path = Path(__file__).with_name("wfdb_st_t_codebook_v1.json")
    codebook_value = json.loads(codebook_path.read_text(encoding="utf-8"))
    codebook = load_codebook_object(codebook_value)
    records_path = metadata / "RECORDS"
    records = [
        row.strip()
        for row in records_path.read_text(encoding="ascii").splitlines()
        if row.strip()
    ]
    unique: dict[Signature, bool] = {}
    for record_id in records:
        try:
            annotations = _read_annotations(ROOT / "records" / record_id)
        except Exception:
            raise SystemExit(
                "vocabulary scan failed closed; no record-level details emitted"
            ) from None
        for annotation in annotations:
            if not is_potential_st_t(annotation):
                continue
            signature, has_redacted_words = signature_for(annotation)
            unique[signature] = unique.get(signature, False) or has_redacted_words

    rows = []
    blocked = False
    for signature in sorted(
        unique, key=lambda item: (item.symbol, item.aux_style, item.channel)
    ):
        status = classify_signature(signature, unique[signature], codebook)
        if status == "REVIEWED_NON_TARGET":
            continue
        if status in {
            "REVIEW_REDACTED_STYLE",
            "UNMAPPED_OR_AUX_SEMANTICS_UNRESOLVED",
        }:
            blocked = True
        rows.append(
            {
                "symbol": signature.symbol,
                "aux_style": signature.aux_style,
                "channel": signature.channel,
                "whitelist_status": status,
            }
        )
    output = {
        "schema_version": "EDB_ST_T_VOCABULARY_SCAN_V1",
        "scope": (
            "DISTINCT_POSSIBLE_ST_T_SIGNATURES_ONLY_NO_COUNTS_IDS_OR_POSITIONS"
        ),
        "contract_status": (
            "LABEL_CONTRACT_BLOCKED" if blocked else "COVERAGE_COMPLETE"
        ),
        "signatures": rows,
    }
    destination = metadata / "edb_st_t_vocabulary_scan_v1.json"
    destination.write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "contract_status": output["contract_status"],
        "output": destination.name,
        "scope": output["scope"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
