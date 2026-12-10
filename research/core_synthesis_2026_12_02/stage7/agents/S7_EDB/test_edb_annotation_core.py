from __future__ import annotations

from itertools import product
import json
from pathlib import Path
import re
import sys
import unittest

from edb_annotation_core import (
    EDBRecordError,
    Signature,
    audit_record,
    contract_status,
    error_gate,
    load_codebook,
    load_codebook_object,
    normalize_aux_style,
    parse_record,
    point_labels_by_signal,
)
from edb_s7_label_converter import convert_record, segment_mask
from run_s7_edb_audit import audit_receipt_hashes, has_signal_one_marker


CODEBOOK_PATH = Path(__file__).with_name("edb_s7_codebook_v1.json")
PLACEHOLDER_RE = re.compile(r"<(?:PUNCT|WORD|NUM)>")
PLACEHOLDER_REPLACEMENTS = {
    "<PUNCT>": ("!", "?", "[", "]", "{", "}", "."),
    "<WORD>": ("qzx", "ward"),
    "<NUM>": ("7", "12"),
}
NOTE_SHADOW_RAW = {
    "<PUNCT> ST +": "(ST0+",
    "<PUNCT> ST -": "(ST0-",
    "<PUNCT> T +": "(T0+",
    "<PUNCT> T -": "(T0-",
    "<PUNCT> T - -": "(T0--",
    "ST + <PUNCT>": "ST0+)",
    "ST - <PUNCT>": "ST0-)",
    "T + <PUNCT>": "T0+)",
    "T - <PUNCT>": "T0-)",
    "T - - <PUNCT>": "T0--)",
}
T_UNPARSEABLE_RAW = {
    "<PUNCT> T + <PUNCT>": "(T0+!",
    "<PUNCT> T - <PUNCT>": "(T0-!",
    "<PUNCT> T - <WORD>": "(T0- qzx",
    "T + <PUNCT> <PUNCT>": "T0+)!",
    "T - <PUNCT> <PUNCT>": "T0-)!",
    "T - <PUNCT> <WORD>": "T0-)qzx",
}


class Annotation:
    def __init__(self, sample: int, symbol: str, chan: int, aux_note: str | None = None):
        self.sample = sample
        self.symbol = symbol
        self.chan = chan
        self.aux_note = aux_note


def raw_aux_for_style(style: str) -> str:
    """Create artificial, privacy-safe text with exactly the requested style."""
    placeholders = list(PLACEHOLDER_RE.finditer(style))
    choices = [PLACEHOLDER_REPLACEMENTS[item.group()] for item in placeholders]
    for values in product(*choices):
        parts: list[str] = []
        cursor = 0
        for match, value in zip(placeholders, values):
            parts.append(style[cursor : match.start()])
            parts.append(value)
            cursor = match.end()
        parts.append(style[cursor:])
        candidate = "".join(parts)
        if normalize_aux_style(candidate) == style:
            return candidate
    raise AssertionError(f"cannot synthesize normalized style {style!r}")


def raw_for_signature(row: dict[str, object]) -> str:
    style = str(row["aux_style"])
    class_name = str(row["class"])
    if class_name == "NOTE_SHADOW_BOUNDARY":
        return NOTE_SHADOW_RAW[style]
    if class_name == "T_UNPARSEABLE_BOUNDARY":
        return T_UNPARSEABLE_RAW[style]
    if class_name == "ST_START":
        return "(ST0+" if style.endswith("ST +") else "(ST0-"
    if class_name == "ST_END":
        return "ST0+)" if "ST +" in style else "ST0-)"
    if class_name == "ST_EXTREMUM":
        return "AST0+250"
    if class_name == "T_START":
        if style.endswith("T +"):
            return "(T0+"
        if style.endswith("T -"):
            return "(T0-"
        if style.endswith("T + +"):
            return "(T0++"
        return "(T0--"
    if class_name == "T_END":
        if style.startswith("T + +"):
            return "T0++)"
        if style.startswith("T - -"):
            return "T0--)"
        if style.startswith("T + ") and " + <PUNCT>" in style:
            return "T0+)"
        if style.startswith("T - ") and " - <PUNCT>" in style:
            return "T0-)"
        return "T0-)"
    if class_name == "T_INFO":
        return "AB0+250"
    return raw_aux_for_style(style)


def pair_for_target(symbol: str, raw: str, class_name: str) -> list[Annotation]:
    if class_name in {"ST_START", "T_START"}:
        if symbol == "s":
            end_sign = "-" if raw.endswith("-") else "+"
            end_raw = f"ST0{end_sign})"
        else:
            sign = "-" if "-" in raw else "+"
            end_raw = f"T0{sign})"
        return [Annotation(3, symbol, 0, raw), Annotation(8, symbol, 0, end_raw)]
    if class_name in {"ST_END", "T_END"}:
        if symbol == "s":
            start_sign = "-" if raw == "ST0+)" else "+"
            start_raw = f"(ST0{start_sign}"
        else:
            sign = "-" if "-" in raw else "+"
            start_raw = f"(T0{sign}"
        return [Annotation(2, symbol, 0, start_raw), Annotation(7, symbol, 0, raw)]
    raise AssertionError(f"{class_name} is not a boundary class")


def legal_record_for_row(row: dict[str, object]) -> list[Annotation]:
    symbol = str(row["symbol"])
    class_name = str(row["class"])
    raw = raw_for_signature(row)
    if class_name == "NOTE_COMMENT":
        return [Annotation(3, '"', 0, raw)]
    if class_name == "NOTE_SHADOW_BOUNDARY":
        target_symbol = "s" if "ST" in str(row["aux_style"]) else "T"
        if raw.startswith("("):
            target = pair_for_target(
                target_symbol,
                raw,
                "ST_START" if target_symbol == "s" else "T_START",
            )
            target[0].sample = 4
            target[1].sample = 8
            return [Annotation(4, '"', 0, raw), *target]
        target = pair_for_target(
            target_symbol,
            raw,
            "ST_END" if target_symbol == "s" else "T_END",
        )
        target[1].sample = 4
        return [Annotation(4, '"', 0, raw), *target]
    if class_name == "RHYTHM_NON_TARGET":
        return [Annotation(3, "+", 0, raw)]
    if class_name in {"ST_START", "ST_END", "T_START", "T_END"}:
        return pair_for_target(symbol, raw, class_name)
    if class_name == "ST_EXTREMUM":
        return [
            Annotation(2, "s", 0, "(ST0+"),
            Annotation(4, "s", 0, raw),
            Annotation(8, "s", 0, "ST0+)"),
        ]
    if class_name == "T_INFO":
        return [Annotation(3, "T", 0, raw)]
    if class_name == "T_UNPARSEABLE_BOUNDARY":
        return [Annotation(3, "T", 0, raw)]
    raise AssertionError(f"unhandled class {class_name}")


def illegal_record_for_row(row: dict[str, object]) -> list[Annotation]:
    symbol = str(row["symbol"])
    class_name = str(row["class"])
    raw = raw_for_signature(row)
    if class_name == "NOTE_SHADOW_BOUNDARY":
        return [Annotation(4, '"', 0, raw)]
    if class_name in {"ST_START", "ST_END", "T_START", "T_END"}:
        return [Annotation(3, symbol, 0, raw.replace("0", "2", 1))]
    if class_name == "ST_EXTREMUM":
        return [
            Annotation(2, "s", 0, "(ST0+"),
            Annotation(4, "s", 0, raw_aux_for_style("<WORD> <NUM>")),
            Annotation(8, "s", 0, "ST0+)"),
        ]
    if class_name == "T_INFO":
        return [Annotation(3, "T", 0, "ABCDE250")]
    if class_name == "T_UNPARSEABLE_BOUNDARY":
        return [Annotation(3, "T", 0, raw + "z")]
    return [Annotation(3, symbol, 0, raw + "!")]


def outcome(record: list[Annotation], codebook):
    try:
        return parse_record(record, codebook, record_length=20)
    except EDBRecordError as exc:
        return exc.category


class CodebookRuleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.value = json.loads(CODEBOOK_PATH.read_text(encoding="utf-8"))
        cls.codebook = load_codebook(CODEBOOK_PATH)
        cls.rows = cls.value["vocabulary"]["allowed_signatures"]

    def test_all_34_styles_have_explicit_behavior_and_basis(self) -> None:
        self.assertEqual(len(self.rows), 34)
        self.assertEqual(len(self.codebook.allowed_signatures), 34)
        expected_counts = {
            "NOTE_COMMENT": 2,
            "NOTE_SHADOW_BOUNDARY": 10,
            "RHYTHM_NON_TARGET": 2,
            "ST_START": 2,
            "ST_END": 2,
            "ST_EXTREMUM": 1,
            "T_START": 4,
            "T_END": 4,
            "T_INFO": 1,
            "T_UNPARSEABLE_BOUNDARY": 6,
        }
        actual_counts: dict[str, int] = {}
        for row in self.rows:
            key = Signature(row["symbol"], row["aux_style"], row["channel"])
            self.assertIn(key, self.codebook.allowed_signatures)
            self.assertTrue(row["basis"])
            self.assertIn(row["class"], self.codebook.class_behavior)
            actual_counts[row["class"]] = actual_counts.get(row["class"], 0) + 1
        self.assertEqual(actual_counts, expected_counts)

    def test_every_scanned_style_runs_through_parse_record_valid_and_invalid(self) -> None:
        expected_invalid = {
            "NOTE_COMMENT": "NEW_STYLE",
            "NOTE_SHADOW_BOUNDARY": "AMBIGUOUS_NOTE_EPISODE",
            "RHYTHM_NON_TARGET": "NEW_STYLE",
            "ST_START": "AMBIGUOUS_AUX",
            "ST_END": "AMBIGUOUS_AUX",
            "ST_EXTREMUM": "AMBIGUOUS_AUX",
            "T_START": "AMBIGUOUS_AUX",
            "T_END": "AMBIGUOUS_AUX",
            "T_INFO": "AMBIGUOUS_AUX",
            "T_UNPARSEABLE_BOUNDARY": "AMBIGUOUS_AUX",
        }
        for row in self.rows:
            with self.subTest(symbol=row["symbol"], style=row["aux_style"], rule=row["class"]):
                valid = outcome(legal_record_for_row(row), self.codebook)
                invalid = outcome(illegal_record_for_row(row), self.codebook)
                if row["class"] == "T_UNPARSEABLE_BOUNDARY":
                    self.assertEqual(valid, "AMBIGUOUS_AUX")
                else:
                    self.assertNotIsInstance(valid, str)
                expected_error = expected_invalid[row["class"]]
                if row["class"] == "T_UNPARSEABLE_BOUNDARY" and "<WORD>" not in row["aux_style"]:
                    expected_error = "NEW_STYLE"
                self.assertEqual(invalid, expected_error)
                self.assertIn(
                    error_gate(self.codebook, invalid),
                    {"OVERALL_BLOCK", "AMBIGUOUS_EXCLUSION", "UNPAIRED_EXCLUSION"},
                )

    def test_no_allowed_signature_has_an_undeclared_behavior(self) -> None:
        legend = self.value["rule_basis_legend"]
        for row in self.rows:
            behavior = self.codebook.class_behavior[row["class"]]
            self.assertTrue(behavior)
            self.assertTrue(set(row["basis"]).issubset(legend))
        self.assertTrue(all(rule.basis for rule in self.codebook.allowed_signatures.values()))
        for section_name in (
            "scope", "semantics", "pairing", "ambiguous_policy", "error_gate",
            "record_gate", "t_unparseable_risk", "segmentation",
        ):
            with self.subTest(section=section_name):
                self.assertTrue(set(self.value[section_name]["basis"]).issubset(legend))
        for name, spec in self.value["rules"].items():
            with self.subTest(rule=name):
                self.assertTrue(set(spec["basis"]).issubset(legend))

    def test_new_status_means_locked_sha_not_prior_audit_pass(self) -> None:
        self.assertEqual(self.value["status"], "SHA_PRECOMMIT_AUDIT_ONCE_OUTCOME_IN_RECEIPT")
        self.assertTrue(self.codebook.locked)
        with self.assertRaises(ValueError):
            changed = dict(self.value, status="FROZEN")
            load_codebook_object(changed)
        changed = json.loads(json.dumps(self.value))
        changed["vocabulary"]["class_behavior"]["ST_START"] = "IGNORE"
        with self.assertRaises(ValueError):
            load_codebook_object(changed)

    def test_rule_basis_marks_the_exposure_affected_double_sign_inference(self) -> None:
        independent_format_basis = "FORMAT_REVIEW_S7_EDB_CODEBOOK_REVIEW_4_1_4_2"
        double_sign_rows = [
            row for row in self.rows
            if row["symbol"] == "T" and ("+ +" in row["aux_style"] or "- -" in row["aux_style"])
        ]
        self.assertEqual(len(double_sign_rows), 4)
        self.assertTrue(all("DOC_EXPOSURE_POSSIBLY_INFORMED" in row["basis"] for row in double_sign_rows))
        self.assertTrue(all(independent_format_basis in row["basis"] for row in double_sign_rows))
        t_info_rows = [row for row in self.rows if row["class"] == "T_INFO"]
        self.assertEqual(len(t_info_rows), 1)
        self.assertIn("DOC_EXPOSURE_POSSIBLY_INFORMED", t_info_rows[0]["basis"])
        self.assertIn(independent_format_basis, t_info_rows[0]["basis"])
        extrema = [row for row in self.rows if row["class"] == "ST_EXTREMUM"]
        self.assertEqual(len(extrema), 1)
        self.assertIn(independent_format_basis, extrema[0]["basis"])


class SyntheticParserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.value = json.loads(CODEBOOK_PATH.read_text(encoding="utf-8"))
        cls.codebook = load_codebook(CODEBOOK_PATH)

    def test_st_uses_signal_counter_not_direction_and_emits_half_open_mask(self) -> None:
        parsed = parse_record(
            [
                Annotation(1, "s", 0, "(ST0+"),
                Annotation(6, "s", 0, "ST0-)"),
            ],
            self.codebook,
            record_length=9,
        )
        mask = point_labels_by_signal(9, parsed)[0]
        self.assertEqual(mask[1:6], b"\x01" * 5)
        self.assertEqual(mask[6], 0)

    def test_t_intervals_include_single_and_double_sign_pairs(self) -> None:
        parsed = parse_record(
            [
                Annotation(1, "T", 0, "(T0++"),
                Annotation(5, "T", 0, "T0+)"),
                Annotation(7, "T", 0, "(T0-"),
                Annotation(9, "T", 0, "T0--)"),
            ],
            self.codebook,
            record_length=12,
        )
        mask = point_labels_by_signal(12, parsed)[0]
        self.assertEqual(mask[1:5], b"\x01" * 4)
        self.assertEqual(mask[7:9], b"\x01" * 2)
        self.assertEqual(len(parsed.intervals), 2)

    def test_nested_t_counter_and_mixed_double_sign_is_new_style(self) -> None:
        parsed = parse_record(
            [
                Annotation(1, "T", 0, "(T0+"),
                Annotation(2, "T", 0, "(T0++"),
                Annotation(4, "T", 0, "T0+)"),
                Annotation(7, "T", 0, "T0++)"),
            ],
            self.codebook,
            record_length=10,
        )
        self.assertEqual(point_labels_by_signal(10, parsed)[0][1:7], b"\x01" * 6)
        with self.assertRaises(EDBRecordError) as error:
            parse_record([Annotation(1, "T", 0, "(T0+-")], self.codebook, record_length=8)
        self.assertEqual(error.exception.category, "NEW_STYLE")

    def test_note_shadow_requires_exact_same_sample_raw_target(self) -> None:
        parsed = parse_record(
            [
                Annotation(2, '"', 0, "  (ST0+  \x00note-copy"),
                Annotation(2, "s", 0, " (ST0+\t \x00target-copy "),
                Annotation(6, "s", 0, "ST0+)"),
            ],
            self.codebook,
            record_length=8,
        )
        self.assertTrue(parsed.note_shadow_all)
        self.assertFalse(parsed.note_shadow_nonshadow)
        self.assertEqual(parsed.note_shadow_count, 1)

        with self.assertRaises(EDBRecordError) as error:
            parse_record(
                [
                    Annotation(2, '"', 0, "(ST0+"),
                    Annotation(2, "s", 0, "(ST0-"),
                    Annotation(6, "s", 0, "ST0-)"),
                ],
                self.codebook,
                record_length=8,
            )
        self.assertEqual(error.exception.category, "AMBIGUOUS_NOTE_EPISODE")
        self.assertTrue(error.exception.note_shadow_nonshadow)

        for note_sample, target_raw in ((3, "(ST0+"), (2, "(ST0 +")):
            with self.subTest(note_sample=note_sample, target_raw=target_raw):
                with self.assertRaises(EDBRecordError) as mismatch:
                    parse_record(
                        [
                            Annotation(note_sample, '"', 0, "(ST0+"),
                            Annotation(2, "s", 0, target_raw),
                            Annotation(6, "s", 0, "ST0+)"),
                        ],
                        self.codebook,
                        record_length=8,
                    )
                self.assertEqual(mismatch.exception.category, "AMBIGUOUS_NOTE_EPISODE")

    def test_note_comment_and_rhythm_are_non_target_but_still_signature_checked(self) -> None:
        parsed = parse_record(
            [
                Annotation(1, '"', 0, "qzx"),
                Annotation(2, "+", 0, "(T"),
            ],
            self.codebook,
            record_length=5,
        )
        self.assertEqual(parsed.note_comment_count, 1)
        self.assertEqual(parsed.rhythm_non_target_count, 1)
        self.assertEqual(sum(point_labels_by_signal(5, parsed)[0]), 0)
        for annotation in (
            Annotation(1, '"', 0, "(new style"),
            Annotation(1, "+", 0, "(new rhythm"),
        ):
            with self.subTest(symbol=annotation.symbol):
                with self.assertRaises(EDBRecordError) as error:
                    parse_record([annotation], self.codebook, record_length=5)
                self.assertEqual(error.exception.category, "NEW_STYLE")

    def test_nonzero_target_channel_and_out_of_range_block_as_declared(self) -> None:
        with self.assertRaises(EDBRecordError) as error:
            parse_record([Annotation(1, "s", 1, "(ST0+")], self.codebook, record_length=5)
        self.assertIn("AMBIGUOUS_CHANNEL", error.exception.categories)
        self.assertEqual(error_gate(self.codebook, "AMBIGUOUS_CHANNEL"), "OVERALL_BLOCK")
        for bad in (Annotation(5, "T", 0, "(T0+"), Annotation("1", "s", 0, "(ST0+")):
            with self.subTest(sample=bad.sample):
                with self.assertRaises(EDBRecordError) as structure:
                    parse_record([bad], self.codebook, record_length=5)
                self.assertEqual(structure.exception.category, "AMBIGUOUS_STRUCTURE")

    def test_n_missing_or_at_least_two_is_ambiguous_aux(self) -> None:
        cases = [
            Annotation(1, "s", 0, "(ST+"),
            Annotation(1, "s", 0, "(ST2+"),
            Annotation(1, "T", 0, "(T+"),
            Annotation(1, "T", 0, "(T2+"),
        ]
        for annotation in cases:
            with self.subTest(aux=annotation.aux_note):
                with self.assertRaises(EDBRecordError) as error:
                    parse_record([annotation], self.codebook, record_length=8)
                self.assertEqual(error.exception.category, "AMBIGUOUS_AUX")

    def test_signal_one_markers_are_diagnostic_only_and_never_label_signal_zero(self) -> None:
        parsed = parse_record(
            [
                Annotation(1, "s", 0, "ST1+)"),  # deliberately unpaired
                Annotation(3, "T", 0, "(T1+"),   # deliberately unpaired
            ],
            self.codebook,
            record_length=8,
        )
        self.assertEqual(parsed.signal_one_marker_count, 2)
        self.assertEqual(parsed.intervals, ())
        self.assertEqual(sum(point_labels_by_signal(8, parsed)[0]), 0)

    def test_signal_one_extremum_and_unparseable_t_are_descriptive_only(self) -> None:
        parsed = parse_record(
            [
                Annotation(1, "s", 0, "AST1+250"),  # outside any signal-1 ST episode
                Annotation(3, "T", 0, "(T1+!"),      # malformed boundary on signal 1
            ],
            self.codebook,
            record_length=8,
        )
        self.assertEqual(parsed.signal_one_marker_count, 2)
        self.assertEqual(parsed.target_marker_count, 0)
        self.assertEqual(parsed.intervals, ())
        self.assertEqual(sum(point_labels_by_signal(8, parsed)[0]), 0)

    def test_t_info_ignores_matching_raw_aux_without_extracting_signal_n(self) -> None:
        parsed = parse_record(
            [
                Annotation(1, "T", 0, "T250"),
                Annotation(2, "T", 0, "T1250"),
            ],
            self.codebook,
            record_length=8,
        )
        self.assertEqual(parsed.t_info_count, 2)
        self.assertEqual(parsed.signal_one_marker_count, 0)
        self.assertEqual(parsed.target_marker_count, 0)
        self.assertEqual(sum(point_labels_by_signal(8, parsed)[0]), 0)

        with self.assertRaises(EDBRecordError) as error:
            parse_record([Annotation(1, "T", 0, "ABCDE250")], self.codebook, record_length=8)
        self.assertEqual(error.exception.category, "AMBIGUOUS_AUX")

    def test_signal_one_aggregate_is_one_count_per_record(self) -> None:
        parsed = parse_record(
            [
                Annotation(1, "s", 0, "(ST1+"),
                Annotation(3, "T", 0, "(T1+"),
                Annotation(5, "T", 0, "T1+)"),
            ],
            self.codebook,
            record_length=8,
        )
        self.assertEqual(parsed.signal_one_marker_count, 3)
        self.assertTrue(has_signal_one_marker(parsed))
        with self.assertRaises(EDBRecordError) as rejected:
            parse_record(
                [
                    Annotation(1, "T", 0, "(T1+"),
                    Annotation(4, "s", 0, "(ST0+"),
                ],
                self.codebook,
                record_length=8,
            )
        self.assertTrue(has_signal_one_marker(rejected.exception))
        info_only = parse_record(
            [Annotation(1, "T", 0, "T250")],
            self.codebook,
            record_length=8,
        )
        self.assertFalse(has_signal_one_marker(info_only))
        self.assertEqual(
            sum(
                has_signal_one_marker(record)
                for record in (parsed, rejected.exception, info_only)
            ),
            2,
        )

    def test_unparseable_t_signal_zero_missing_and_ge_two_are_ambiguous(self) -> None:
        cases = [
            Annotation(1, "T", 0, "(T0+!"),
            Annotation(1, "T", 0, "(T+!"),
            Annotation(1, "T", 0, "(T2+!"),
        ]
        for annotation in cases:
            with self.subTest(aux=annotation.aux_note):
                with self.assertRaises(EDBRecordError) as error:
                    parse_record([annotation], self.codebook, record_length=8)
                self.assertEqual(error.exception.category, "AMBIGUOUS_AUX")

    def test_t_unpaired_zero_excludes_but_signal_one_pair_errors_do_not(self) -> None:
        with self.assertRaises(EDBRecordError) as error:
            parse_record([Annotation(4, "T", 0, "T0+)")], self.codebook, record_length=8)
        self.assertEqual(error.exception.category, "UNPAIRED_T_END")
        self.assertEqual(error_gate(self.codebook, error.exception.category), "UNPAIRED_EXCLUSION")

    def test_nul_and_outer_whitespace_share_one_normalization_and_raw_policy(self) -> None:
        parsed = parse_record(
            [
                Annotation(1, "s", 0, "  (ST0+  \x00ignored"),
                Annotation(5, "s", 0, "ST0+)  \x00ignored"),
            ],
            self.codebook,
            record_length=8,
        )
        self.assertEqual(point_labels_by_signal(8, parsed)[0][1:5], b"\x01" * 4)
        with self.assertRaises(EDBRecordError) as error:
            parse_record(
                [
                    Annotation(1, "s", 0, "(ST0 +"),
                    Annotation(5, "s", 0, "ST0+)"),
                ],
                self.codebook,
                record_length=8,
            )
        self.assertEqual(error.exception.category, "AMBIGUOUS_AUX")

    def test_extremum_closed_interval_interior_and_endpoints(self) -> None:
        def run(ext_sample: int) -> str | object:
            record = [
                Annotation(2, "s", 0, "(ST0+"),
                Annotation(ext_sample, "s", 0, "AST0+250"),
                Annotation(6, "s", 0, "ST0+)"),
            ]
            return outcome(record, self.codebook)

        self.assertNotIsInstance(run(4), str)
        for endpoint in (2, 6):
            self.assertNotIsInstance(run(endpoint), str)
        self.assertEqual(run(7), "EXTREMUM_OUTSIDE_EPISODE")
        self.assertEqual(
            outcome([Annotation(4, "s", 0, "AST0+250")], self.codebook),
            "EXTREMUM_OUTSIDE_EPISODE",
        )

    def test_end_equal_start_is_ambiguous_structure(self) -> None:
        with self.assertRaises(EDBRecordError) as error:
            parse_record(
                [
                    Annotation(3, "s", 0, "(ST0+"),
                    Annotation(3, "s", 0, "ST0+)"),
                ],
                self.codebook,
                record_length=8,
            )
        self.assertEqual(error.exception.category, "AMBIGUOUS_STRUCTURE")

    def test_ambiguity_precedes_unpaired_and_error_class_gate_is_complete(self) -> None:
        with self.assertRaises(EDBRecordError) as error:
            parse_record(
                [
                    Annotation(1, "s", 0, "(ST0+"),
                    Annotation(2, "T", 0, "unseen style"),
                ],
                self.codebook,
                record_length=8,
            )
        self.assertEqual(error_gate(self.codebook, error.exception.category), "OVERALL_BLOCK")
        self.assertEqual(error_gate(self.codebook, "AMBIGUOUS_AUX"), "AMBIGUOUS_EXCLUSION")
        self.assertEqual(error_gate(self.codebook, "EXTREMUM_OUTSIDE_EPISODE"), "AMBIGUOUS_EXCLUSION")
        self.assertEqual(error_gate(self.codebook, "UNPAIRED_ST_START"), "UNPAIRED_EXCLUSION")
        self.assertEqual(error_gate(self.codebook, "UNPAIRED_T_END"), "UNPAIRED_EXCLUSION")
        for category in self.codebook.error_gate["overall_block_categories"]:
            with self.subTest(category=category):
                self.assertEqual(error_gate(self.codebook, category), "OVERALL_BLOCK")
        for category in self.codebook.error_gate["ambiguous_exclusion_categories"]:
            with self.subTest(category=category):
                self.assertEqual(error_gate(self.codebook, category), "AMBIGUOUS_EXCLUSION")
        for category in self.codebook.error_gate["unpaired_exclusion_categories"]:
            with self.subTest(category=category):
                self.assertEqual(error_gate(self.codebook, category), "UNPAIRED_EXCLUSION")

    def test_gate_thresholds_are_encoded_and_not_relaxed(self) -> None:
        decide = lambda ambig, unpaired, groups, block=(): contract_status(
            self.codebook,
            qualified_records=10,
            ambiguous_excluded_records=ambig,
            unpaired_excluded_records=unpaired,
            effective_subject_groups=groups,
            overall_block_categories=block,
        )
        self.assertEqual(decide(2, 0, 30), "PASS")
        self.assertEqual(decide(3, 0, 30), "LABEL_CONTRACT_BLOCKED")
        self.assertEqual(decide(0, 0, 29), "LABEL_CONTRACT_BLOCKED")
        self.assertEqual(decide(0, 0, 30, ["NEW_STYLE"]), "LABEL_CONTRACT_BLOCKED")
        self.assertEqual(decide(0, 0, 30, ["AMBIGUOUS_CHANNEL"]), "LABEL_CONTRACT_BLOCKED")

    def test_audit_and_converter_share_core_and_segment_only_after_labeling(self) -> None:
        annotations = [
            Annotation(39_998, "T", 0, "(T0+"),
            Annotation(40_002, "T", 0, "T0+)"),
        ]
        audited = audit_record(annotations, self.codebook, record_length=40_005)
        converted, masks = convert_record(
            annotations,
            record_length=40_005,
            codebook=self.codebook,
        )
        self.assertEqual(audited, converted)
        parts = segment_mask(masks[0])
        self.assertEqual([len(part) for part in parts], [40_000, 5])
        self.assertEqual(parts[0][-2:], b"\x01\x01")
        self.assertEqual(parts[1][:2], b"\x01\x01")

    def test_audit_entry_uses_new_core_and_receipt_hashes_three_files(self) -> None:
        self.assertNotIn("edb_e1g_contract", sys.modules)
        audit_source = Path(__file__).with_name("run_s7_edb_audit.py").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("edb_e1g_contract", audit_source)
        self.assertNotIn("run_edb_e1g_custody", audit_source)
        self.assertIn("aux_n_vs_chan_disagreement_record_count_proxy", audit_source)
        self.assertIn("has_signal_one_marker", audit_source)
        hashes = audit_receipt_hashes()
        self.assertEqual(
            set(hashes),
            {"codebook_sha256", "annotation_core_sha256", "converter_sha256"},
        )
        self.assertTrue(all(len(digest) == 64 for digest in hashes.values()))
        self.assertNotIn("edb_e1g_contract", sys.modules)


if __name__ == "__main__":
    unittest.main()
