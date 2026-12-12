"""Shared, JSON-ruled EDB annotation parser for audit and conversion.

The module accepts annotation objects supplied by its caller and never opens
WFDB files.  Both custody audit and formal conversion use ``parse_record``.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re
import unicodedata
from typing import Iterable, Mapping


DEFAULT_CODEBOOK_PATH = Path(__file__).with_name("edb_s7_codebook_v1.json")
EXPECTED_SCHEMA = "EDB_S7_ST_T_CODEBOOK_V3"
EXPECTED_CODEBOOK_ID = "WFDB-GENERIC-ST-T-ANNOTATIONS-V3"
STATUS = "SHA_PRECOMMIT_AUDIT_ONCE_OUTCOME_IN_RECEIPT"
EXPECTED_CLASS_BEHAVIOR = {
    "NOTE_COMMENT": "IGNORE",
    "NOTE_SHADOW_BOUNDARY": "MATCH_SAME_SAMPLE_RAW_AUX_SHADOW_OR_EXCLUDE",
    "RHYTHM_NON_TARGET": "IGNORE",
    "ST_START": "PAIR_ST_COUNTER",
    "ST_END": "PAIR_ST_COUNTER",
    "ST_EXTREMUM": "VALIDATE_IN_CLOSED_SIGNAL_ZERO_ST_INTERVAL",
    "T_START": "PAIR_T_COUNTER",
    "T_END": "PAIR_T_COUNTER",
    "T_INFO": "IGNORE_IF_REGEX_MATCHES; OTHERWISE_AMBIGUOUS_AUX",
    "T_UNPARSEABLE_BOUNDARY": "SIGNAL_1_DESCRIPTIVE_ONLY_OTHERWISE_AMBIGUOUS_AUX_NO_POINT_FALLBACK",
}
EXPECTED_ERROR_GATE = {
    "overall_block_categories": ("NEW_STYLE", "AMBIGUOUS_CHANNEL"),
    "ambiguous_exclusion_categories": (
        "AMBIGUOUS_AUX",
        "AMBIGUOUS_NOTE_EPISODE",
        "AMBIGUOUS_STRUCTURE",
        "EXTREMUM_OUTSIDE_EPISODE",
    ),
    "unpaired_exclusion_categories": (
        "UNPAIRED_ST_START",
        "UNPAIRED_ST_END",
        "UNPAIRED_T_START",
        "UNPAIRED_T_END",
    ),
}
SAFE_AUX_WORDS = {
    "abnormal", "begin", "change", "depress", "depression", "end",
    "episode", "elevate", "elevation", "intermediate", "mid", "note",
    "normal", "offset", "onset", "rhythm", "start", "st", "stch",
    "stop", "t", "tch", "twave", "wave",
}
NUMBER_RE = re.compile(r"(?<![A-Z])[-+]?\d+(?:[.,:/-]\d+)*(?![A-Z])", re.I)
IDENTIFIER_RE = re.compile(r"(?i)\be[0-9]{3,}\b")
WORD_OR_PUNCT_RE = re.compile(r"<[A-Z_]+>|[A-Za-z]+|[^A-Za-z0-9\s]")
T_INFO_AUX_PATTERN = r"^[A-Za-z]{1,4}[01]?[+-]?[0-9]+$"
T_INFO_AUX_RE = re.compile(T_INFO_AUX_PATTERN)
ASCII_OUTER_WHITESPACE = " \t\r\n\f\v"


@dataclass(frozen=True)
class Signature:
    symbol: str
    aux_style: str
    channel: int


@dataclass(frozen=True)
class Annotation:
    sample: int
    symbol: str
    chan: int
    aux_note: str | None = None


@dataclass(frozen=True)
class SignatureRule:
    class_name: str
    basis: tuple[str, ...]


@dataclass(frozen=True)
class EpisodeInterval:
    family: str
    signal: int
    key: str
    start_sample: int
    end_sample: int


@dataclass(frozen=True)
class EDBCodebook:
    codebook_id: str
    locked: bool
    allowed_signatures: Mapping[Signature, SignatureRule]
    class_behavior: Mapping[str, str]
    rules: Mapping[str, Mapping[str, object]]
    regexes: Mapping[str, re.Pattern[str]]
    record_gate: Mapping[str, object]
    error_gate: Mapping[str, object]


@dataclass(frozen=True)
class EDBParseResult:
    intervals: tuple[EpisodeInterval, ...]
    target_marker_count: int
    target_symbol_count: int
    signal_one_marker_count: int
    t_info_count: int
    note_comment_count: int
    rhythm_non_target_count: int
    note_shadow_all: bool
    note_shadow_nonshadow: bool
    note_shadow_count: int


class EDBRecordError(RuntimeError):
    """Fail-closed parse disposition with aggregate-safe diagnostics only."""

    def __init__(
        self,
        category: str,
        *,
        categories: Iterable[str] = (),
        target_marker_count: int = 0,
        target_symbol_count: int = 0,
        signal_one_marker_count: int = 0,
        t_info_count: int = 0,
        note_comment_count: int = 0,
        rhythm_non_target_count: int = 0,
        note_shadow_all: bool = False,
        note_shadow_nonshadow: bool = False,
        note_shadow_count: int = 0,
    ):
        super().__init__(category)
        self.category = category
        self.categories = frozenset(categories) | {category}
        self.target_marker_count = target_marker_count
        self.target_symbol_count = target_symbol_count
        self.signal_one_marker_count = signal_one_marker_count
        self.t_info_count = t_info_count
        self.note_comment_count = note_comment_count
        self.rhythm_non_target_count = rhythm_non_target_count
        self.note_shadow_all = note_shadow_all
        self.note_shadow_nonshadow = note_shadow_nonshadow
        self.note_shadow_count = note_shadow_count


def _raw_aux(value: object) -> str:
    aux = getattr(value, "aux_note", None)
    if aux is None:
        return ""
    if not isinstance(aux, str):
        raise EDBRecordError("AMBIGUOUS_STRUCTURE")
    return aux.split("\x00", 1)[0]


def normalize_aux_style(value: str | None) -> str:
    """Apply one NUL policy, then the privacy-preserving scan normalizer."""
    text = unicodedata.normalize(
        "NFKC", (value or "").split("\x00", 1)[0]
    ).strip(ASCII_OUTER_WHITESPACE)
    if not text:
        return "<EMPTY>"
    # Keep regex-matching T_INFO forms such as T250 in the already-scanned
    # <WORD> <NUM> signature. Their digits are not parsed as a signal index.
    if T_INFO_AUX_RE.fullmatch(text):
        return "<WORD> <NUM>"
    text = IDENTIFIER_RE.sub("<ID>", text)
    text = re.sub(r"(?i)\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b", "<DATE>", text)
    text = re.sub(r"(?i)\b\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?\b", "<TIME>", text)
    text = NUMBER_RE.sub("<NUM>", text)
    text = re.sub(r"\S*[/\\]\S*", "<PATH>", text)

    pieces: list[str] = []
    for token in WORD_OR_PUNCT_RE.findall(text):
        if token.startswith("<") and token.endswith(">"):
            pieces.append(token.upper())
        elif token.isalpha():
            folded = token.casefold()
            pieces.append(folded.upper() if folded in SAFE_AUX_WORDS else "<WORD>")
        elif token in {"_", "-", ":", "+", "="}:
            pieces.append(token)
        else:
            pieces.append("<PUNCT>")
    return " ".join(pieces) or "<EMPTY>"


def signature_for(annotation: object) -> Signature:
    symbol = getattr(annotation, "symbol", None)
    channel = getattr(annotation, "chan", None)
    return Signature(
        symbol=symbol,
        aux_style=normalize_aux_style(getattr(annotation, "aux_note", None)),
        channel=channel,
    )


def _require_basis(value: object, where: str) -> tuple[str, ...]:
    if (
        not isinstance(value, list)
        or not value
        or any(not isinstance(item, str) or not item for item in value)
    ):
        raise ValueError(f"missing rule basis at {where}")
    return tuple(value)


def load_codebook_object(value: object) -> EDBCodebook:
    if not isinstance(value, dict):
        raise ValueError("codebook must be a JSON object")
    if (
        value.get("schema_version") != EXPECTED_SCHEMA
        or value.get("codebook_id") != EXPECTED_CODEBOOK_ID
        or value.get("status") != STATUS
        or value.get("status_semantics")
        != "RULES_LOCKED_BY_PRECOMMITTED_SHA; ONE_AUDIT_PER_SHA; PASS_OR_BLOCKED_RECORDED_IN_AUDIT_RECEIPT"
    ):
        raise ValueError("unsupported or unlocked EDB codebook")

    vocabulary = value.get("vocabulary")
    rules = value.get("rules")
    gate = value.get("record_gate")
    error_gate = value.get("error_gate")
    class_behavior = vocabulary.get("class_behavior") if isinstance(vocabulary, dict) else None
    if not all(
        isinstance(section, dict)
        for section in (vocabulary, rules, gate, error_gate, class_behavior)
    ):
        raise ValueError("required codebook section missing or malformed")
    if (
        not isinstance(vocabulary.get("scan_sha256"), str)
        or not re.fullmatch(r"[0-9a-f]{64}", vocabulary["scan_sha256"])
        or class_behavior != EXPECTED_CLASS_BEHAVIOR
    ):
        raise ValueError("vocabulary metadata or behavior table invalid")
    _require_basis(vocabulary.get("basis"), "vocabulary")
    _require_basis(vocabulary.get("class_behavior_basis"), "class_behavior")

    signature_rows = vocabulary.get("allowed_signatures")
    if not isinstance(signature_rows, list) or len(signature_rows) != 34:
        raise ValueError("codebook must preserve the 34 scanned signatures")
    allowed: dict[Signature, SignatureRule] = {}
    for index, row in enumerate(signature_rows):
        if (
            not isinstance(row, dict)
            or set(row) != {"symbol", "aux_style", "channel", "class", "basis"}
            or not isinstance(row["symbol"], str)
            or not isinstance(row["aux_style"], str)
            or not isinstance(row["channel"], int)
            or isinstance(row["channel"], bool)
            or not isinstance(row["class"], str)
            or row["class"] not in class_behavior
        ):
            raise ValueError(f"invalid vocabulary row {index}")
        basis = _require_basis(row["basis"], f"allowed_signatures[{index}]")
        signature = Signature(row["symbol"], row["aux_style"], row["channel"])
        if signature in allowed:
            raise ValueError("duplicate vocabulary signature")
        allowed[signature] = SignatureRule(row["class"], basis)

    for section_name in (
        "scope", "semantics", "pairing", "ambiguous_policy", "record_gate",
        "error_gate", "t_unparseable_risk", "segmentation",
    ):
        section = value.get(section_name)
        if not isinstance(section, dict):
            raise ValueError(f"missing {section_name}")
        _require_basis(section.get("basis"), section_name)
    for name, spec in rules.items():
        if not isinstance(spec, dict):
            raise ValueError(f"rule {name} must be an object")
        _require_basis(spec.get("basis"), f"rules.{name}")
    regexes: dict[str, re.Pattern[str]] = {}
    for name, spec in rules.items():
        for regex_field in ("regex", "signal_regex"):
            expression = spec.get(regex_field)
            if expression is None:
                continue
            if not isinstance(expression, str):
                raise ValueError(f"rules.{name}.{regex_field} must be a string")
            try:
                regexes[f"{name}.{regex_field}"] = re.compile(expression)
            except re.error as exc:
                raise ValueError(f"invalid expression in rules.{name}") from exc

    for required in (
        "aux_nul", "aux_whitespace", "st_start_aux", "st_end_aux",
        "st_extremum_aux", "t_start_aux", "t_end_aux", "t_info_aux",
        "t_unparseable_boundary", "note_shadow", "n_one", "st_pair_key",
        "t_pair_key", "extremum_boundary",
    ):
        if required not in rules:
            raise ValueError(f"missing parser rule {required}")
    for rule_name in (
        "st_start_aux", "st_end_aux", "st_extremum_aux",
        "t_unparseable_boundary",
    ):
        if f"{rule_name}.signal_regex" not in regexes:
            raise ValueError(f"missing signal prefix expression in {rule_name}")
    if (
        value["scope"].get("label_signal_index") != 0
        or value["scope"].get("supported_st_signal_numbers") != [0, 1]
        or value["scope"].get("supported_t_signal_numbers") != [0, 1]
        or value["scope"].get("omitted_st_signal_number") != "AMBIGUOUS_AUX"
        or value["scope"].get("omitted_t_signal_number") != "AMBIGUOUS_AUX"
        or value["scope"].get("explicit_aux_signal_must_equal_chan") is not False
        or value["scope"].get("signal_one_policy")
        != "DESCRIPTIVE_ONLY; NEVER_AFFECT_SIGNAL_ZERO_MASK_OR_RECORD_DISPOSITION_FOR_PAIRING"
        or value["scope"].get("chan_disagreement_record_diagnostic")
        != "COUNT_RECORDS_WITH_ANY_SIGNAL_1_ST_OR_T_MARKER_AS_PROXY_BECAUSE_ALL_SCANNED_CHAN_VALUES_ARE_ZERO; DO_NOT_COMPARE_CHAN"
        or value["semantics"].get("positive_interval") != "[start_sample,end_sample)"
        or value["semantics"].get("abnormal_interval")
        != "UNION_OF_SIGNAL_ZERO_ST_AND_T_INTERVALS"
        or value["semantics"].get("signal_one")
        != "DESCRIPTIVE_COUNTER_ONLY; NOT_EMITTED_IN_SIGNAL_ZERO_MASK"
        or value["pairing"].get("st_counter_key") != ["signal_number"]
        or value["pairing"].get("t_counter_key") != ["signal_number", "first_sign"]
        or value["pairing"].get("start_delta") != 1
        or value["pairing"].get("end_delta") != -1
        or value["pairing"].get("signal_one_pair_errors")
        != "DESCRIPTIVE_ONLY; DO_NOT_EXCLUDE"
        or value["pairing"].get("error_precedence")
        != "GLOBAL_BLOCK_NEW_STYLE_OR_AMBIGUOUS_CHANNEL; OTHERWISE_AMBIGUOUS_EXCLUSION_BEFORE_UNPAIRED_EXCLUSION"
        or value["segmentation"].get("segment_length_samples") != 40000
        or value["segmentation"].get("label_full_record_before_slicing") is not True
    ):
        raise ValueError("scope, interval, pairing, or segmentation contract mismatch")
    if (
        rules["aux_nul"].get("behavior")
        != "TRUNCATE_AT_FIRST_NUL_BEFORE_SIGNATURE_COMPARISON_RAW_PARSING_AND_NOTE_SHADOW_COMPARISON"
        or rules["aux_whitespace"].get("behavior")
        != "TRIM_OUTER_ASCII_WHITESPACE_FOR_SIGNATURE_GRAMMAR_AND_NOTE_SHADOW_EQUALITY; INTERNAL_WHITESPACE_REMAINS_SIGNIFICANT"
        or rules["t_unparseable_boundary"].get("behavior")
        != "SIGNAL_1_DESCRIPTIVE_ONLY; SIGNAL_0_OR_MISSING_OR_GE_2_AMBIGUOUS_AUX; NEVER_FALL_BACK_TO_POINT_LABEL"
        or rules["n_one"].get("behavior")
        != "COUNT_DESCRIPTIVELY_ONLY; PAIRING_OR_EXTREMUM_ERRORS_FOR_SIGNAL_1_DO_NOT_EXCLUDE; SIGNAL_1_DOES_NOT_LABEL_SIGNAL_0"
        or rules["t_double_sign"].get("behavior")
        != "ONLY_++_AND_--;_DIRECTION_IS_FIRST_SIGN; SIGNS_MUST_MATCH; SECOND_SIGN_IS_INTENSITY_MODIFIER; START_END_PAIR_KEY_USES_FIRST_SIGN"
        or rules["t_info_aux"].get("behavior")
        != "REGEX_MATCH_IGNORE_WITHOUT_SIGNAL_EXTRACTION"
        or rules["t_info_aux"].get("regex") != T_INFO_AUX_PATTERN
        or rules["t_info_aux"].get("normalization_behavior")
        != "ANY_RAW_AUX_MATCHING_T_INFO_REGEX_MAPS_TO_SCANNED_WORD_NUM_STYLE_WITHOUT_EXTRACTING_SIGNAL_N"
        or rules["note_shadow"].get("behavior")
        != "SAME_SAMPLE_AND_EQUAL_NUL_TRUNCATED_ASCII_OUTER_TRIMMED_RAW_AUX_MATCH_WITH_S_OR_T_IS_SHADOW; OTHERWISE_AMBIGUOUS_NOTE_EPISODE"
        or rules["st_pair_key"].get("key") != ["signal"]
        or rules["t_pair_key"].get("key") != ["signal", "first_sign"]
        or rules["st_pair_key"].get("direction_role") != "DIAGNOSTIC_ONLY"
        or rules["extremum_boundary"].get("behavior")
        != "CLOSED_INTERVAL_START_LE_SAMPLE_LE_END; START_AND_END_SAMPLES_ARE_ALLOWED"
        or rules["n_one"].get("aggregate_record_diagnostic")
        != "COUNT_RECORDS_WITH_ANY_SIGNAL_1_ST_OR_T_MARKER; AGGREGATE_ONLY; PROXY_FOR_AUX_N_VS_CHAN_DISAGREEMENT_BECAUSE_SCANNED_CHAN_IS_ZERO; DO_NOT_COMPARE_CHAN_OR_CHANGE_ROUTING"
    ):
        raise ValueError("parser behavior differs from the frozen codebook contract")
    if (
        gate.get("max_excluded_qualified_record_fraction") != 0.2
        or gate.get("minimum_effective_subject_groups") != 30
        or gate.get("block_if_new_normalized_style") is not True
    ):
        raise ValueError("fail-closed threshold differs from preregistration")
    for category_group, expected in EXPECTED_ERROR_GATE.items():
        if error_gate.get(category_group) != list(expected):
            raise ValueError(f"invalid category gate: {category_group}")
    flattened_gate = [
        category
        for categories in EXPECTED_ERROR_GATE.values()
        for category in categories
    ]
    if len(flattened_gate) != len(set(flattened_gate)):
        raise ValueError("error gate categories must be disjoint")
    legend = value.get("rule_basis_legend")
    if not isinstance(legend, dict) or not legend:
        raise ValueError("rule basis legend missing")
    basis_identifiers = {
        item
        for row in signature_rows
        for item in row["basis"]
    }
    basis_identifiers.update(vocabulary["class_behavior_basis"])
    for section_name in (
        "scope", "semantics", "pairing", "ambiguous_policy", "error_gate",
        "record_gate", "t_unparseable_risk", "segmentation",
    ):
        basis_identifiers.update(value[section_name]["basis"])
    for spec in rules.values():
        basis_identifiers.update(spec["basis"])
    if not basis_identifiers.issubset(legend):
        raise ValueError("one or more rule-basis identifiers lack a legend entry")
    return EDBCodebook(
        codebook_id=value["codebook_id"],
        locked=True,
        allowed_signatures=allowed,
        class_behavior=dict(class_behavior),
        rules=dict(rules),
        regexes=regexes,
        record_gate=dict(gate),
        error_gate=dict(error_gate),
    )


def load_codebook(path: Path | None = None) -> EDBCodebook:
    source = path or DEFAULT_CODEBOOK_PATH
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("codebook file unavailable or invalid") from exc
    return load_codebook_object(value)


def _validate_annotation(annotation: object) -> tuple[int, str, int]:
    sample = getattr(annotation, "sample", None)
    symbol = getattr(annotation, "symbol", None)
    channel = getattr(annotation, "chan", None)
    if (
        not isinstance(sample, int) or isinstance(sample, bool)
        or not isinstance(symbol, str)
        or not isinstance(channel, int) or isinstance(channel, bool)
        or channel < 0
    ):
        raise EDBRecordError("AMBIGUOUS_STRUCTURE")
    aux = getattr(annotation, "aux_note", None)
    if aux is not None and not isinstance(aux, str):
        raise EDBRecordError("AMBIGUOUS_STRUCTURE")
    return sample, symbol, channel


def _fullmatch(codebook: EDBCodebook, rule_name: str, raw_aux: str) -> re.Match[str] | None:
    return codebook.regexes[f"{rule_name}.regex"].fullmatch(
        raw_aux.strip(ASCII_OUTER_WHITESPACE)
    )


def _has_signal_one_marker(symbol: str, raw_aux: str, codebook: EDBCodebook) -> bool:
    """Descriptive n=1 diagnostic; T_INFO is deliberately excluded."""
    raw = raw_aux.strip(ASCII_OUTER_WHITESPACE)
    if symbol == "s":
        rule_names = ("st_start_aux", "st_end_aux", "st_extremum_aux")
    elif symbol == "T":
        if codebook.regexes["t_info_aux.regex"].fullmatch(raw):
            return False
        rule_names = ("t_unparseable_boundary",)
    else:
        return False
    for rule_name in rule_names:
        signal_regex = codebook.regexes.get(f"{rule_name}.signal_regex")
        if signal_regex is None:
            continue
        match = signal_regex.match(raw)
        if match and match["signal"] == "1":
            return True
    return False


def _make_error(
    category: str,
    categories: set[str],
    diag: dict[str, int | bool],
) -> EDBRecordError:
    return EDBRecordError(
        category,
        categories=categories,
        target_marker_count=int(diag["target_marker_count"]),
        target_symbol_count=int(diag["target_symbol_count"]),
        signal_one_marker_count=int(diag["signal_one_marker_count"]),
        t_info_count=int(diag["t_info_count"]),
        note_comment_count=int(diag["note_comment_count"]),
        rhythm_non_target_count=int(diag["rhythm_non_target_count"]),
        note_shadow_all=bool(diag["note_shadow_all"]),
        note_shadow_nonshadow=bool(diag["note_shadow_nonshadow"]),
        note_shadow_count=int(diag["note_shadow_count"]),
    )


def parse_record(
    annotations: Iterable[object],
    codebook: EDBCodebook,
    *,
    record_length: int,
) -> EDBParseResult:
    if not codebook.locked:
        raise EDBRecordError("CODEBOOK_NOT_LOCKED")
    if (
        not isinstance(record_length, int)
        or isinstance(record_length, bool)
        or record_length <= 0
    ):
        raise ValueError("record_length must be a positive integer")

    # Keep only the in-memory annotations needed for parsing.  Nothing is
    # returned or logged except record-safe aggregate diagnostics.
    rows = list(annotations)
    global_errors: set[str] = set()
    ambiguous_errors: set[str] = set()
    unpaired_errors: set[str] = set()
    note_rows: list[tuple[int, str, str]] = []
    target_rows: list[tuple[int, int, str, str, str]] = []
    pairing_rows: list[tuple[int, int, str, str, str]] = []
    diag: dict[str, int | bool] = {
        "target_marker_count": 0,
        "target_symbol_count": 0,
        "signal_one_marker_count": 0,
        "t_info_count": 0,
        "note_comment_count": 0,
        "rhythm_non_target_count": 0,
        "note_shadow_all": False,
        "note_shadow_nonshadow": False,
        "note_shadow_count": 0,
    }

    for order, annotation in enumerate(rows):
        try:
            sample, symbol, channel = _validate_annotation(annotation)
        except EDBRecordError as exc:
            ambiguous_errors.add(exc.category)
            continue
        if sample < 0 or sample >= record_length:
            ambiguous_errors.add("AMBIGUOUS_STRUCTURE")
            continue
        if symbol not in {'"', "s", "T", "+"}:
            continue
        if symbol in {"s", "T"}:
            diag["target_symbol_count"] += 1

        raw = _raw_aux(annotation)
        if symbol in {"s", "T"} and _has_signal_one_marker(symbol, raw, codebook):
            diag["signal_one_marker_count"] += 1
        signature = Signature(symbol, normalize_aux_style(raw), channel)
        signature_rule = codebook.allowed_signatures.get(signature)
        if symbol in {"s", "T"} and channel != 0:
            global_errors.add("AMBIGUOUS_CHANNEL")
        if signature_rule is None:
            global_errors.add("NEW_STYLE")
            # Still remember target raw values to check NOTE shadows, but never
            # infer a label from an unlisted signature.
            if symbol in {"s", "T"}:
                target_rows.append((sample, order, raw, symbol, ""))
            continue
        behavior = codebook.class_behavior[signature_rule.class_name]

        if symbol in {"s", "T"}:
            target_rows.append((sample, order, raw, symbol, signature_rule.class_name))
        if symbol in {"s", "T"} and channel != 0:
            continue
        if symbol == '"':
            if behavior == "IGNORE":
                diag["note_comment_count"] += 1
            elif behavior == "MATCH_SAME_SAMPLE_RAW_AUX_SHADOW_OR_EXCLUDE":
                note_rows.append((sample, raw, signature_rule.class_name))
            else:
                ambiguous_errors.add("AMBIGUOUS_AUX")
            continue
        if symbol == "+":
            if behavior != "IGNORE":
                ambiguous_errors.add("AMBIGUOUS_AUX")
            else:
                diag["rhythm_non_target_count"] += 1
            continue
        if behavior == "SIGNAL_1_DESCRIPTIVE_ONLY_OTHERWISE_AMBIGUOUS_AUX_NO_POINT_FALLBACK":
            # The n=1 diagnostic was counted before signature dispatch.
            signal_match = codebook.regexes[
                "t_unparseable_boundary.signal_regex"
            ].match(raw.strip(ASCII_OUTER_WHITESPACE))
            signal = int(signal_match["signal"]) if signal_match else None
            if signal == 1:
                continue
            ambiguous_errors.add("AMBIGUOUS_AUX")
            continue

        raw_for_grammar = raw.strip(ASCII_OUTER_WHITESPACE)
        parsed_marker: tuple[str, int, str] | tuple[str, int, str, int] | None = None
        if signature_rule.class_name == "ST_START":
            match = _fullmatch(codebook, "st_start_aux", raw_for_grammar)
            if match:
                parsed_marker = ("ST_START", int(match["signal"]), match["direction"])
        elif signature_rule.class_name == "ST_END":
            match = _fullmatch(codebook, "st_end_aux", raw_for_grammar)
            if match:
                parsed_marker = ("ST_END", int(match["signal"]), match["direction"])
        elif signature_rule.class_name == "ST_EXTREMUM":
            match = _fullmatch(codebook, "st_extremum_aux", raw_for_grammar)
            if match:
                parsed_marker = (
                    "ST_EXTREMUM", int(match["signal"]), match["direction"],
                    int(match["magnitude_uv"]),
                )
        elif signature_rule.class_name == "T_START":
            match = _fullmatch(codebook, "t_start_aux", raw_for_grammar)
            if match:
                signs = match["sign"]
                if len(signs) == 1 or signs[0] == signs[1]:
                    parsed_marker = ("T_START", int(match["signal"]), signs[0])
        elif signature_rule.class_name == "T_END":
            match = _fullmatch(codebook, "t_end_aux", raw_for_grammar)
            if match:
                signs = match["sign"]
                if len(signs) == 1 or signs[0] == signs[1]:
                    parsed_marker = ("T_END", int(match["signal"]), signs[0])
        elif signature_rule.class_name == "T_INFO":
            info_match = _fullmatch(codebook, "t_info_aux", raw_for_grammar)
            if info_match:
                parsed_marker = ("T_INFO", -1, "")
        if parsed_marker is None:
            ambiguous_errors.add("AMBIGUOUS_AUX")
            continue

        marker_type, signal, key = parsed_marker[:3]
        if marker_type == "T_INFO":
            diag["t_info_count"] += 1
            continue
        if signal not in (0, 1):
            ambiguous_errors.add("AMBIGUOUS_AUX")
            continue
        if signal == 1:
            continue

        diag["target_marker_count"] += 1
        pairing_rows.append((sample, order, raw, symbol, signature_rule.class_name))

    # NOTE shadow matching uses NUL-truncated, ASCII-outer-trimmed raw aux.
    target_raw_by_sample: dict[int, set[str]] = defaultdict(set)
    for sample, _, raw, symbol, _ in target_rows:
        if symbol in {"s", "T"}:
            target_raw_by_sample[sample].add(raw)
    shadow_count = nonshadow_count = 0
    for sample, raw, _ in note_rows:
        shadow_count += 1
        shadow_key = raw.strip(ASCII_OUTER_WHITESPACE)
        target_keys = {
            candidate.strip(ASCII_OUTER_WHITESPACE)
            for candidate in target_raw_by_sample.get(sample, set())
        }
        if shadow_key not in target_keys:
            nonshadow_count += 1
    if shadow_count:
        diag["note_shadow_count"] = shadow_count
        diag["note_shadow_all"] = nonshadow_count == 0
        diag["note_shadow_nonshadow"] = nonshadow_count > 0
        if nonshadow_count:
            ambiguous_errors.add("AMBIGUOUS_NOTE_EPISODE")

    # Pair only signal-zero events. Signal-one annotations are descriptive
    # and cannot contaminate labels or disposition through pair errors.
    counters: dict[tuple[str, int, str], int] = defaultdict(int)
    open_start: dict[tuple[str, int, str], tuple[int, str]] = {}
    intervals: list[EpisodeInterval] = []
    extrema: list[int] = []
    for sample, _, raw, symbol, class_name in sorted(pairing_rows, key=lambda item: (item[0], item[1])):
        if class_name not in {"ST_START", "ST_END", "ST_EXTREMUM", "T_START", "T_END"}:
            continue
        raw_for_grammar = raw.strip(ASCII_OUTER_WHITESPACE)
        if class_name == "ST_START":
            match = _fullmatch(codebook, "st_start_aux", raw_for_grammar)
            if not match or int(match["signal"]) != 0:
                continue
            key = ("ST", 0, "")
            if counters[key] == 0:
                open_start[key] = (sample, match["direction"])
            counters[key] += 1
        elif class_name == "ST_END":
            match = _fullmatch(codebook, "st_end_aux", raw_for_grammar)
            if not match or int(match["signal"]) != 0:
                continue
            key = ("ST", 0, "")
            counters[key] -= 1
            if counters[key] < 0:
                unpaired_errors.add("UNPAIRED_ST_END")
                counters[key] = 0
                continue
            if counters[key] == 0:
                start, direction = open_start.pop(key)
                if sample <= start:
                    ambiguous_errors.add("AMBIGUOUS_STRUCTURE")
                else:
                    intervals.append(EpisodeInterval("ST", 0, "", start, sample))
        elif class_name == "ST_EXTREMUM":
            match = _fullmatch(codebook, "st_extremum_aux", raw_for_grammar)
            if match and int(match["signal"]) == 0:
                extrema.append(sample)
        elif class_name in {"T_START", "T_END"}:
            rule_name = "t_start_aux" if class_name == "T_START" else "t_end_aux"
            match = _fullmatch(codebook, rule_name, raw_for_grammar)
            if not match or int(match["signal"]) != 0:
                continue
            signs = match["sign"]
            direction = signs[0]
            key = ("T", 0, direction)
            if class_name == "T_START":
                if counters[key] == 0:
                    open_start[key] = (sample, direction)
                counters[key] += 1
            else:
                counters[key] -= 1
                if counters[key] < 0:
                    unpaired_errors.add("UNPAIRED_T_END")
                    counters[key] = 0
                    continue
                if counters[key] == 0:
                    start, _ = open_start.pop(key)
                    if sample <= start:
                        ambiguous_errors.add("AMBIGUOUS_STRUCTURE")
                    else:
                        intervals.append(EpisodeInterval("T", 0, direction, start, sample))

    for (family, signal, _), count in counters.items():
        if count <= 0:
            continue
        if family == "ST":
            unpaired_errors.add("UNPAIRED_ST_START")
        else:
            unpaired_errors.add("UNPAIRED_T_START")
    for sample in extrema:
        if not any(
            interval.family == "ST"
            and interval.signal == 0
            and interval.start_sample <= sample <= interval.end_sample
            for interval in intervals
        ):
            ambiguous_errors.add("EXTREMUM_OUTSIDE_EPISODE")

    categories = global_errors | ambiguous_errors | unpaired_errors
    if global_errors:
        category = (
            "AMBIGUOUS_CHANNEL"
            if "AMBIGUOUS_CHANNEL" in global_errors
            else "NEW_STYLE"
        )
        raise _make_error(category, categories, diag)
    if ambiguous_errors:
        priority = (
            "AMBIGUOUS_NOTE_EPISODE", "AMBIGUOUS_AUX",
            "EXTREMUM_OUTSIDE_EPISODE", "AMBIGUOUS_STRUCTURE",
        )
        category = next((item for item in priority if item in ambiguous_errors), sorted(ambiguous_errors)[0])
        raise _make_error(category, categories, diag)
    if unpaired_errors:
        category = sorted(unpaired_errors)[0]
        raise _make_error(category, categories, diag)

    return EDBParseResult(
        intervals=tuple(sorted(intervals, key=lambda item: (item.start_sample, item.end_sample, item.family))),
        target_marker_count=int(diag["target_marker_count"]),
        target_symbol_count=int(diag["target_symbol_count"]),
        signal_one_marker_count=int(diag["signal_one_marker_count"]),
        t_info_count=int(diag["t_info_count"]),
        note_comment_count=int(diag["note_comment_count"]),
        rhythm_non_target_count=int(diag["rhythm_non_target_count"]),
        note_shadow_all=bool(diag["note_shadow_all"]),
        note_shadow_nonshadow=bool(diag["note_shadow_nonshadow"]),
        note_shadow_count=int(diag["note_shadow_count"]),
    )


def audit_record(
    annotations: Iterable[object],
    codebook: EDBCodebook,
    *,
    record_length: int,
) -> EDBParseResult:
    """Audit and conversion share the identical raw parser and disposition."""
    return parse_record(annotations, codebook, record_length=record_length)


def point_labels_by_signal(
    record_length: int,
    parsed: EDBParseResult,
) -> dict[int, bytearray]:
    if record_length <= 0:
        raise ValueError("record_length must be positive")
    labels = {0: bytearray(record_length), 1: bytearray(record_length)}
    for interval in parsed.intervals:
        if interval.signal != 0:
            continue
        labels[0][interval.start_sample : interval.end_sample] = (
            b"\x01" * (interval.end_sample - interval.start_sample)
        )
    return labels


def error_gate(codebook: EDBCodebook, category: str) -> str:
    if category in codebook.error_gate["overall_block_categories"]:
        return "OVERALL_BLOCK"
    if category in codebook.error_gate["ambiguous_exclusion_categories"]:
        return "AMBIGUOUS_EXCLUSION"
    if category in codebook.error_gate["unpaired_exclusion_categories"]:
        return "UNPAIRED_EXCLUSION"
    raise ValueError(f"no gate behavior declared for category {category}")


def contract_status(
    codebook: EDBCodebook,
    *,
    qualified_records: int,
    ambiguous_excluded_records: int,
    unpaired_excluded_records: int,
    effective_subject_groups: int,
    overall_block_categories: Iterable[str] = (),
) -> str:
    values = (
        qualified_records, ambiguous_excluded_records,
        unpaired_excluded_records, effective_subject_groups,
    )
    if any(not isinstance(item, int) or isinstance(item, bool) for item in values):
        raise ValueError("aggregate counts must be integers")
    if qualified_records <= 0 or min(values[1:]) < 0:
        raise ValueError("invalid aggregate counts")
    if ambiguous_excluded_records + unpaired_excluded_records > qualified_records:
        raise ValueError("excluded records exceed qualified denominator")
    if any(error_gate(codebook, category) == "OVERALL_BLOCK" for category in overall_block_categories):
        return "LABEL_CONTRACT_BLOCKED"
    fraction = (ambiguous_excluded_records + unpaired_excluded_records) / qualified_records
    if (
        fraction > float(codebook.record_gate["max_excluded_qualified_record_fraction"])
        or effective_subject_groups < int(codebook.record_gate["minimum_effective_subject_groups"])
    ):
        return "LABEL_CONTRACT_BLOCKED"
    return "PASS"
