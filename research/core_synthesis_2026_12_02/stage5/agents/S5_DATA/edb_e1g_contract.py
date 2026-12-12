"""Raw-aux E1-G classification and record-level pairing audit.

This module never opens WFDB files and never creates pointwise labels.  The
custody runner supplies annotations and receives only record dispositions and
aggregate decision inputs.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import re
from typing import Iterable

from wfdb_st_episode_labels import Annotation, Signature, signature_for


TARGET_SYMBOLS = {'"', "s", "T"}
RHYTHM_SYMBOL = "+"
SCAN_SCOPE = "DISTINCT_POSSIBLE_ST_T_SIGNATURES_ONLY_NO_COUNTS_IDS_OR_POSITIONS"


@dataclass(frozen=True)
class E1GCodebook:
    status: str
    source_vocabulary_scan_sha256: str
    start_re: re.Pattern[str]
    end_re: re.Pattern[str]
    info_re: re.Pattern[str]
    other_lead_start_re: re.Pattern[str]
    other_lead_end_re: re.Pattern[str]
    ambiguous_prefix_re: re.Pattern[str]
    ambiguous_contains: str
    max_excluded_fraction: float
    minimum_effective_groups: int


@dataclass(frozen=True)
class AnnotationClass:
    category: str
    episode_type: str | None = None
    direction: str | None = None


def load_e1g_codebook(value: object) -> E1GCodebook:
    if not isinstance(value, dict) or set(value) != {
        "schema_version",
        "status",
        "amendment_commit",
        "source_vocabulary_scan_sha256",
        "scope",
        "rules",
        "pairing",
        "ignored",
        "fail_closed",
    }:
        raise ValueError("E1-G codebook schema mismatch")
    if (
        value["schema_version"] != "EDB_E1G_RAW_AUX_CODEBOOK_V1"
        or value["status"] not in {"PENDING", "FROZEN"}
        or value["amendment_commit"] != "cb2fa39"
    ):
        raise ValueError("unsupported E1-G codebook")

    scope = value["scope"]
    rules = value["rules"]
    pairing = value["pairing"]
    ignored = value["ignored"]
    fail_closed = value["fail_closed"]
    if not all(isinstance(item, dict) for item in (
        scope, rules, pairing, ignored, fail_closed
    )):
        raise ValueError("invalid E1-G codebook sections")
    if (
        scope.get("symbols") != ['"', "s", "T"]
        or scope.get("channel") != 0
        or scope.get("classification_input") != "ORIGINAL_AUX_STRING"
        or scope.get("style_comparison_input")
        != "PRIOR_NORMALIZED_SCAN_SIGNATURE"
        or pairing.get("counter_key") != ["type", "direction"]
        or pairing.get("start_delta") != 1
        or pairing.get("end_delta") != -1
        or pairing.get("direction") != "FIRST_SIGN"
        or pairing.get("unpaired_conditions")
        != [
            "COUNTER_BELOW_ZERO",
            "COUNTER_ABOVE_ZERO_AT_RECORD_END",
        ]
        or pairing.get("ambiguous_precedence")
        != "RECORD_EXCLUSION_REASON_TAKES_PRECEDENCE"
        or ignored.get("rhythm_symbol") != "+"
        or ignored.get("symbols_outside_scope") is not True
        or ignored.get("classes") != ["INFO", "OTHER_LEAD"]
        or not isinstance(value["source_vocabulary_scan_sha256"], str)
        or not re.fullmatch(
            r"[0-9a-f]{64}", value["source_vocabulary_scan_sha256"]
        )
    ):
        raise ValueError("E1-G codebook scope or pairing mismatch")

    expected_rules = {
        "start",
        "end",
        "info",
        "other_lead_start",
        "other_lead_end",
        "ambiguous_contains",
        "ambiguous_prefix",
    }
    if set(rules) != expected_rules:
        raise ValueError("E1-G rule schema mismatch")
    if (
        rules["start"] != r"^\((ST|T)0?([+-]{1,2})$"
        or rules["end"] != r"^(ST|T)0?([+-]{1,2})\)$"
        or rules["info"] != r"^[A-Za-z]+[ ]?[+-]?[0-9]+.*$"
        or rules["other_lead_start"]
        != r"^\((?P<type>ST|T)(?P<lead>[0-9]+)(?P<direction>[+-]{1,2})$"
        or rules["other_lead_end"]
        != r"^(?P<type>ST|T)(?P<lead>[0-9]+)(?P<direction>[+-]{1,2})\)$"
        or rules["ambiguous_contains"] != "ST"
        or rules["ambiguous_prefix"] != r"^(?:\(T|T[+-])"
    ):
        raise ValueError("E1-G regex differs from the preregistered rules")
    if (
        fail_closed.get("max_excluded_qualified_record_fraction") != 0.2
        or fail_closed.get("minimum_effective_subject_groups") != 30
        or fail_closed.get("block_on_new_normalized_style") is not True
    ):
        raise ValueError("E1-G fail-closed thresholds mismatch")

    try:
        return E1GCodebook(
            status=value["status"],
            source_vocabulary_scan_sha256=value[
                "source_vocabulary_scan_sha256"
            ],
            start_re=re.compile(rules["start"]),
            end_re=re.compile(rules["end"]),
            info_re=re.compile(rules["info"]),
            other_lead_start_re=re.compile(rules["other_lead_start"]),
            other_lead_end_re=re.compile(rules["other_lead_end"]),
            ambiguous_prefix_re=re.compile(rules["ambiguous_prefix"]),
            ambiguous_contains=rules["ambiguous_contains"],
            max_excluded_fraction=float(
                fail_closed["max_excluded_qualified_record_fraction"]
            ),
            minimum_effective_groups=int(
                fail_closed["minimum_effective_subject_groups"]
            ),
        )
    except (TypeError, re.error) as exc:
        raise ValueError("invalid E1-G regular expression or threshold") from exc


def _direction(signs: str) -> str:
    return signs[0]


def classify_annotation(
    annotation: Annotation,
    codebook: E1GCodebook,
) -> AnnotationClass:
    """Classify a single annotation from its original aux string."""
    if annotation.symbol == RHYTHM_SYMBOL:
        return AnnotationClass("RHYTHM_IGNORED")
    if annotation.symbol not in TARGET_SYMBOLS:
        return AnnotationClass("OTHER_SYMBOL_IGNORED")
    if annotation.chan != 0:
        return AnnotationClass("OUT_OF_SCOPE_IGNORED")

    aux = annotation.aux_note or ""
    start = codebook.start_re.fullmatch(aux)
    if start is not None:
        return AnnotationClass("START", start.group(1), _direction(start.group(2)))

    end = codebook.end_re.fullmatch(aux)
    if end is not None:
        return AnnotationClass("END", end.group(1), _direction(end.group(2)))

    other_start = codebook.other_lead_start_re.fullmatch(aux)
    if other_start is not None and int(other_start.group(2)) != 0:
        return AnnotationClass("OTHER_LEAD")
    other_end = codebook.other_lead_end_re.fullmatch(aux)
    if other_end is not None and int(other_end.group(2)) != 0:
        return AnnotationClass("OTHER_LEAD")

    if codebook.info_re.fullmatch(aux) is not None:
        return AnnotationClass("INFO")

    if (
        codebook.ambiguous_contains in aux
        or codebook.ambiguous_prefix_re.match(aux) is not None
    ):
        return AnnotationClass("AMBIGUOUS")
    return AnnotationClass("IGNORE")


def audit_record(
    annotations: Iterable[Annotation],
    codebook: E1GCodebook,
) -> str:
    """Return VALID, AMBIGUOUS, or UNPAIRED without making pointwise labels."""
    ordered = sorted(enumerate(annotations), key=lambda item: (item[1].sample, item[0]))
    counters: dict[tuple[str, str], int] = defaultdict(int)
    ambiguous = False
    unpaired = False

    for _, annotation in ordered:
        if (
            not isinstance(annotation.sample, int)
            or isinstance(annotation.sample, bool)
            or not isinstance(annotation.chan, int)
            or isinstance(annotation.chan, bool)
        ):
            raise ValueError("invalid annotation structure")
        classification = classify_annotation(annotation, codebook)
        if classification.category == "AMBIGUOUS":
            ambiguous = True
        elif classification.category == "START":
            assert classification.episode_type is not None
            assert classification.direction is not None
            key = (classification.episode_type, classification.direction)
            counters[key] += 1
        elif classification.category == "END":
            assert classification.episode_type is not None
            assert classification.direction is not None
            key = (classification.episode_type, classification.direction)
            counters[key] -= 1
            if counters[key] < 0:
                unpaired = True

    if any(count > 0 for count in counters.values()):
        unpaired = True
    if ambiguous:
        return "AMBIGUOUS"
    if unpaired:
        return "UNPAIRED"
    return "VALID"


def has_new_normalized_style(
    annotations: Iterable[Annotation],
    scanned_signatures: set[Signature],
) -> bool:
    """Return only a boolean; never return or print the new signature."""
    for annotation in annotations:
        if annotation.symbol not in TARGET_SYMBOLS or annotation.chan != 0:
            continue
        signature, _ = signature_for(annotation)
        if signature not in scanned_signatures:
            return True
    return False


def contract_status(
    *,
    qualified_records: int,
    ambiguous_excluded_records: int,
    unpaired_excluded_records: int,
    effective_subject_groups: int,
    new_normalized_style_observed: bool,
    codebook: E1GCodebook,
) -> str:
    excluded = ambiguous_excluded_records + unpaired_excluded_records
    counts = (
        qualified_records,
        ambiguous_excluded_records,
        unpaired_excluded_records,
        effective_subject_groups,
    )
    if (
        any(not isinstance(count, int) or isinstance(count, bool) for count in counts)
        or not isinstance(new_normalized_style_observed, bool)
        or qualified_records <= 0
        or min(
            ambiguous_excluded_records,
            unpaired_excluded_records,
            effective_subject_groups,
        ) < 0
        or excluded > qualified_records
    ):
        raise ValueError("invalid E1-G aggregate counts")
    excluded_fraction = excluded / qualified_records
    if (
        excluded_fraction > codebook.max_excluded_fraction
        or effective_subject_groups < codebook.minimum_effective_groups
        or new_normalized_style_observed
    ):
        return "LABEL_CONTRACT_BLOCKED"
    return "PASS"
