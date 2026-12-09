"""Fail-closed WFDB ST/T label conversion by complete annotation signature.

Rules are keyed by (symbol, privacy-normalized aux style, channel).  This
module never reads WFDB files.  Unknown potential ST/T signatures are blocked,
not silently skipped.  Real EDB use additionally requires an authorized,
custodian-frozen codebook generated after the in-custody vocabulary audit.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata
from typing import Iterable, Mapping


EMPTY_AUX_STYLE = "<EMPTY>"
SAFE_AUX_WORDS = {
    "abnormal",
    "begin",
    "change",
    "depress",
    "depression",
    "end",
    "episode",
    "elevate",
    "elevation",
    "intermediate",
    "mid",
    "note",
    "normal",
    "offset",
    "onset",
    "rhythm",
    "start",
    "st",
    "stch",
    "stop",
    "t",
    "tch",
    "twave",
    "wave",
}
TARGET_SYMBOLS = {"s", "T"}
NOTE_SYMBOLS = {'"', "NOTE"}
RHYTHM_SYMBOLS = {"+", "RHYTHM"}
AUX_CARRIER_SYMBOLS = NOTE_SYMBOLS | RHYTHM_SYMBOLS
TARGET_WORD_RE = re.compile(
    r"(?i)(?<![A-Z0-9])(?:STCH|ST|TCH|T[\s_-]*WAVE)(?![A-Z0-9])"
)
TARGET_T_WORD_RE = re.compile(r"(?i)(?<![A-Z0-9])T(?![A-Z0-9])")
NUMBER_RE = re.compile(r"(?<![A-Z])[-+]?\d+(?:[.,:/-]\d+)*(?![A-Z])", re.I)
IDENTIFIER_RE = re.compile(r"(?i)\be[0-9]{3,}\b")
WORD_OR_PUNCT_RE = re.compile(r"<[A-Z_]+>|[A-Za-z]+|[^A-Za-z0-9\s]")


class LabelContractBlocked(RuntimeError):
    """Raised when a possible target annotation is not in the frozen contract."""

    category = "LABEL_CONTRACT_BLOCKED"

    def __init__(self, recognized_target_marker: bool = False):
        super().__init__(self.category)
        self.recognized_target_marker = recognized_target_marker


class EpisodeStructureError(RuntimeError):
    """A recognized target signature has invalid interval structure."""

    def __init__(
        self,
        category: str,
        *,
        recognized_target_marker: bool = False,
    ):
        super().__init__(category)
        self.category = category
        self.recognized_target_marker = recognized_target_marker


@dataclass(frozen=True)
class Annotation:
    sample: int
    symbol: str
    chan: int
    aux_note: str | None = None


@dataclass(frozen=True)
class Signature:
    symbol: str
    aux_style: str
    channel: int


@dataclass(frozen=True)
class SignatureRule:
    family: str
    action: str
    allow_redacted_words: bool = False


@dataclass(frozen=True)
class ConversionDiagnostics:
    recognized_target_marker: bool
    paired_episodes: int
    point_markers: int
    intermediate_markers: int


@dataclass(frozen=True)
class NormalizedAux:
    style: str
    has_redacted_words: bool


@dataclass(frozen=True)
class SignatureCodebook:
    target_rules: Mapping[Signature, SignatureRule]
    reviewed_non_target: frozenset[Signature]
    frozen: bool


def normalize_aux_style(value: str | None) -> NormalizedAux:
    """Return a safe, structural style; never return arbitrary source text."""
    text = unicodedata.normalize("NFKC", (value or "").replace("\x00", ""))
    text = text.strip()
    if not text:
        return NormalizedAux(EMPTY_AUX_STYLE, False)

    text = IDENTIFIER_RE.sub("<ID>", text)
    text = re.sub(
        r"(?i)\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b",
        "<DATE>",
        text,
    )
    text = re.sub(
        r"(?i)\b\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?\b",
        "<TIME>",
        text,
    )
    text = NUMBER_RE.sub("<NUM>", text)
    text, path_redactions = re.subn(r"\S*[/\\]\S*", "<PATH>", text)

    pieces: list[str] = []
    has_redacted_words = bool(path_redactions)
    for token in WORD_OR_PUNCT_RE.findall(text):
        if token.startswith("<") and token.endswith(">"):
            pieces.append(token.upper())
            continue
        if token.isalpha():
            folded = token.casefold()
            if folded in SAFE_AUX_WORDS:
                pieces.append(folded.upper())
            else:
                pieces.append("<WORD>")
                has_redacted_words = True
            continue
        if token in {"_", "-", ":", "+", "="}:
            pieces.append(token)
        else:
            pieces.append("<PUNCT>")
    return NormalizedAux(" ".join(pieces) or EMPTY_AUX_STYLE, has_redacted_words)


def signature_for(annotation: Annotation) -> tuple[Signature, bool]:
    normalized = normalize_aux_style(annotation.aux_note)
    return (
        Signature(
            symbol=annotation.symbol,
            aux_style=normalized.style,
            channel=annotation.chan,
        ),
        normalized.has_redacted_words,
    )


def is_potential_st_t(annotation: Annotation) -> bool:
    """Conservatively identify symbols and auxiliary carriers needing review."""
    if annotation.symbol in TARGET_SYMBOLS:
        return True
    aux = (annotation.aux_note or "").replace("\x00", "")
    aux_style = normalize_aux_style(aux).style
    if TARGET_WORD_RE.search(aux_style) or TARGET_T_WORD_RE.search(aux_style):
        return True
    if annotation.symbol in AUX_CARRIER_SYMBOLS:
        # NOTE/RHYTHM carriers need an explicit frozen target or
        # reviewed-nontarget signature before they can be ignored. Include
        # empty carriers too so they cannot bypass the complete code contract.
        return True
    return False


def load_codebook_object(value: object) -> SignatureCodebook:
    if not isinstance(value, dict) or set(value) != {
        "schema_version",
        "status",
        "target_rules",
        "reviewed_non_target",
    }:
        raise ValueError("ST/T codebook schema mismatch")
    if value["schema_version"] != "WFDB_ST_T_SIGNATURE_CODEBOOK_V1":
        raise ValueError("unsupported ST/T codebook version")
    if value["status"] not in {"FROZEN", "PENDING_EDB_VOCAB_SCAN"}:
        raise ValueError("invalid ST/T codebook status")

    target_rules: dict[Signature, SignatureRule] = {}
    rules = value["target_rules"]
    if not isinstance(rules, list):
        raise ValueError("ST/T target rules must be a list")
    for row in rules:
        if not isinstance(row, dict) or set(row) != {
            "symbol",
            "aux_style",
            "channel",
            "family",
            "action",
            "allow_redacted_words",
        }:
            raise ValueError("ST/T target rule schema mismatch")
        if (
            not isinstance(row["symbol"], str)
            or not row["symbol"]
            or not isinstance(row["aux_style"], str)
            or not row["aux_style"]
            or not isinstance(row["channel"], int)
            or isinstance(row["channel"], bool)
            or row["channel"] < 0
            or row["family"] not in {"ST", "T"}
            or row["action"] not in {"start", "end", "mid", "point"}
            or not isinstance(row["allow_redacted_words"], bool)
        ):
            raise ValueError("invalid ST/T target rule")
        signature = Signature(
            row["symbol"], row["aux_style"], row["channel"]
        )
        if signature in target_rules:
            raise ValueError("duplicate ST/T signature rule")
        target_rules[signature] = SignatureRule(
            row["family"], row["action"], row["allow_redacted_words"]
        )

    non_target_rows = value["reviewed_non_target"]
    if not isinstance(non_target_rows, list):
        raise ValueError("reviewed non-target signatures must be a list")
    reviewed_non_target: set[Signature] = set()
    for row in non_target_rows:
        if not isinstance(row, dict) or set(row) != {
            "symbol",
            "aux_style",
            "channel",
            "allow_redacted_words",
        }:
            raise ValueError("reviewed non-target signature schema mismatch")
        if (
            not isinstance(row["symbol"], str)
            or not row["symbol"]
            or not isinstance(row["aux_style"], str)
            or not row["aux_style"]
            or not isinstance(row["channel"], int)
            or isinstance(row["channel"], bool)
            or row["channel"] < 0
            or not isinstance(row["allow_redacted_words"], bool)
        ):
            raise ValueError("invalid reviewed non-target signature")
        signature = Signature(
            row["symbol"], row["aux_style"], row["channel"]
        )
        if (
            signature in reviewed_non_target
            or signature in target_rules
            or signature.symbol in TARGET_SYMBOLS
            or TARGET_WORD_RE.search(signature.aux_style)
            or TARGET_T_WORD_RE.search(signature.aux_style)
        ):
            raise ValueError("duplicate or conflicting codebook signature")
        reviewed_non_target.add(signature)

    if value["status"] == "FROZEN" and not target_rules:
        raise ValueError("frozen ST/T codebook has no target rules")
    return SignatureCodebook(
        target_rules=target_rules,
        reviewed_non_target=frozenset(reviewed_non_target),
        frozen=value["status"] == "FROZEN",
    )


def episode_labels(
    record_length: int,
    annotations: Iterable[Annotation],
    *,
    codebook: SignatureCodebook,
) -> tuple[list[int], ConversionDiagnostics]:
    """Convert recognized signatures; unknown candidates always block.

    Episode intervals are half-open.  Start/end state is record-local.  Nested
    intervals of the same family and unpaired markers fail closed.  ST and T
    intervals may overlap; their binary point labels are unioned.  Segment
    boundaries are applied only after this full-record conversion, so an
    episode crossing a segment boundary remains continuous across its slices.
    """
    if record_length <= 0:
        raise ValueError("record_length must be positive")
    if not codebook.frozen:
        raise LabelContractBlocked()

    labels = [0] * record_length
    active: dict[str, int] = {}
    paired = point_markers = intermediate = 0
    recognized = False
    ordered = sorted(enumerate(annotations), key=lambda pair: (pair[1].sample, pair[0]))

    for _, annotation in ordered:
        if (
            not isinstance(annotation.sample, int)
            or isinstance(annotation.sample, bool)
            or not isinstance(annotation.chan, int)
            or isinstance(annotation.chan, bool)
            or annotation.chan < 0
            or not isinstance(annotation.symbol, str)
        ):
            raise EpisodeStructureError(
                "ANNOTATION_STRUCTURE_FAILURE",
                recognized_target_marker=recognized,
            )

        signature, has_redacted_words = signature_for(annotation)
        rule = codebook.target_rules.get(signature)
        if rule is None:
            if not is_potential_st_t(annotation):
                continue
            if signature not in codebook.reviewed_non_target:
                raise LabelContractBlocked(recognized)
            continue

        if has_redacted_words and not rule.allow_redacted_words:
            raise LabelContractBlocked(recognized)
        recognized = True
        sample = annotation.sample
        if sample < 0 or sample >= record_length:
            raise EpisodeStructureError(
                "EPISODE_MARKER_OUT_OF_RANGE",
                recognized_target_marker=recognized,
            )

        if rule.action == "point":
            labels[sample] = 1
            point_markers += 1
        elif rule.action == "start":
            if rule.family in active:
                raise EpisodeStructureError(
                    "NESTED_EPISODE_START",
                    recognized_target_marker=recognized,
                )
            active[rule.family] = sample
        elif rule.action == "end":
            if rule.family not in active:
                raise EpisodeStructureError(
                    "UNPAIRED_EPISODE_END",
                    recognized_target_marker=recognized,
                )
            start = active.pop(rule.family)
            if sample <= start:
                raise EpisodeStructureError(
                    "NONPOSITIVE_EPISODE",
                    recognized_target_marker=recognized,
                )
            for point in range(start, sample):
                labels[point] = 1
            paired += 1
        else:  # mid
            if rule.family not in active:
                raise EpisodeStructureError(
                    "INTERMEDIATE_OUTSIDE_EPISODE",
                    recognized_target_marker=recognized,
                )
            intermediate += 1

    if active:
        raise EpisodeStructureError(
            "UNPAIRED_EPISODE_START",
            recognized_target_marker=recognized,
        )
    return labels, ConversionDiagnostics(
        recognized_target_marker=recognized,
        paired_episodes=paired,
        point_markers=point_markers,
        intermediate_markers=intermediate,
    )
