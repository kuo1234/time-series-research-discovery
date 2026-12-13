from __future__ import annotations

from itertools import product
import json
from pathlib import Path
import re
import unittest

from edb_e1g_contract import (
    audit_record,
    classify_annotation,
    contract_status,
    has_new_normalized_style,
    load_e1g_codebook,
)
from wfdb_st_episode_labels import Annotation, Signature, normalize_aux_style, signature_for


HERE = Path(__file__).resolve().parent
SCAN_FIXTURES = (
    ('"', "<PUNCT> ST +", 0),
    ('"', "<PUNCT> ST -", 0),
    ('"', "<PUNCT> T +", 0),
    ('"', "<PUNCT> T -", 0),
    ('"', "<PUNCT> T - -", 0),
    ('"', "<WORD>", 0),
    ('"', "<WORD> <NUM>", 0),
    ('"', "ST + <PUNCT>", 0),
    ('"', "ST - <PUNCT>", 0),
    ('"', "T + <PUNCT>", 0),
    ('"', "T - - <PUNCT>", 0),
    ('"', "T - <PUNCT>", 0),
    ("+", "<PUNCT> <WORD>", 0),
    ("+", "<PUNCT> T", 0),
    ("T", "<PUNCT> T +", 0),
    ("T", "<PUNCT> T + +", 0),
    ("T", "<PUNCT> T + <PUNCT>", 0),
    ("T", "<PUNCT> T -", 0),
    ("T", "<PUNCT> T - -", 0),
    ("T", "<PUNCT> T - <PUNCT>", 0),
    ("T", "<PUNCT> T - <WORD>", 0),
    ("T", "<WORD> <NUM>", 0),
    ("T", "T + + <PUNCT>", 0),
    ("T", "T + <PUNCT>", 0),
    ("T", "T + <PUNCT> <PUNCT>", 0),
    ("T", "T - - <PUNCT>", 0),
    ("T", "T - <PUNCT>", 0),
    ("T", "T - <PUNCT> <PUNCT>", 0),
    ("T", "T - <PUNCT> <WORD>", 0),
    ("s", "<PUNCT> ST +", 0),
    ("s", "<PUNCT> ST -", 0),
    ("s", "<WORD> <NUM>", 0),
    ("s", "ST + <PUNCT>", 0),
    ("s", "ST - <PUNCT>", 0),
)
PLACEHOLDER_RE = re.compile(r"<(?:PUNCT|WORD|NUM)>")
PUNCTUATION_CANDIDATES = ("(", ")", "!", "?", "[", "]", "{", "}", ".")


def _codebook():
    return load_e1g_codebook(
        json.loads((HERE / "edb_e1g_codebook_v1.json").read_text())
    )


def _raw_aux_for_style(style: str) -> str:
    placeholders = list(PLACEHOLDER_RE.finditer(style))
    choices = []
    for match in placeholders:
        if match.group() == "<PUNCT>":
            choices.append(PUNCTUATION_CANDIDATES)
        elif match.group() == "<WORD>":
            choices.append(("qzx", "ward"))
        else:
            choices.append(("7", "12"))
    for replacements in product(*choices):
        pieces = []
        previous = 0
        for match, replacement in zip(placeholders, replacements):
            pieces.append(style[previous : match.start()])
            pieces.append(replacement)
            previous = match.end()
        pieces.append(style[previous:])
        raw = "".join(pieces)
        if normalize_aux_style(raw).style == style:
            return raw
    raise AssertionError(f"could not construct raw aux for style: {style}")


class E1GRawAuxCodebookTests(unittest.TestCase):
    def setUp(self) -> None:
        self.codebook = _codebook()

    def test_every_prior_scan_signature_has_a_raw_aux_round_trip(self) -> None:
        self.assertEqual(len(SCAN_FIXTURES), 34)
        fixtures = []
        for symbol, style, channel in SCAN_FIXTURES:
            raw_aux = _raw_aux_for_style(style)
            annotation = Annotation(0, symbol, channel, raw_aux)
            signature, _ = signature_for(annotation)
            self.assertEqual(
                signature,
                Signature(symbol=symbol, aux_style=style, channel=channel),
            )
            self.assertIsInstance(classify_annotation(annotation, self.codebook).category, str)
            fixtures.append(annotation)
        scanned = {
            Signature(symbol=symbol, aux_style=style, channel=channel)
            for symbol, style, channel in SCAN_FIXTURES
        }
        self.assertFalse(has_new_normalized_style(fixtures, scanned))
        self.assertTrue(has_new_normalized_style(
            [Annotation(1, "T", 0, "novel aux")], scanned
        ))

    def test_each_e1g_category_and_ignore_scope(self) -> None:
        examples = (
            (Annotation(1, '"', 0, "(ST0+-"), ("START", "ST", "+")),
            (Annotation(2, "s", 0, "T0--)"), ("END", "T", "-")),
            (Annotation(3, "T", 0, "ST+12"), ("INFO", None, None)),
            (Annotation(4, '"', 0, "(ST12+"), ("OTHER_LEAD", None, None)),
            (Annotation(5, "T", 0, "(T+)"), ("AMBIGUOUS", None, None)),
            (Annotation(6, "T", 0, "T-words"), ("AMBIGUOUS", None, None)),
            (Annotation(7, "+", 0, "(T"), ("RHYTHM_IGNORED", None, None)),
            (Annotation(8, "N", 0, "ST"), ("OTHER_SYMBOL_IGNORED", None, None)),
            (Annotation(9, "T", 1, "(T+)"), ("OUT_OF_SCOPE_IGNORED", None, None)),
            (Annotation(10, '"', 0, "unrelated note"), ("IGNORE", None, None)),
        )
        for annotation, expected in examples:
            with self.subTest(expected=expected[0], aux=annotation.aux_note):
                actual = classify_annotation(annotation, self.codebook)
                self.assertEqual(
                    (actual.category, actual.episode_type, actual.direction),
                    expected,
                )

    def test_type_direction_counters_and_record_level_exclusion(self) -> None:
        balanced = [
            Annotation(1, '"', 0, "(ST+"),
            Annotation(2, "T", 0, "(T--"),
            Annotation(3, '"', 0, "ST+)"),
            Annotation(4, "T", 0, "T--)"),
            Annotation(5, '"', 0, "ST+12"),
            Annotation(6, '"', 0, "(ST1+"),
            Annotation(7, "+", 0, "(T"),
            Annotation(8, "N", 0, "T-"),
        ]
        self.assertEqual(audit_record(balanced, self.codebook), "VALID")
        self.assertEqual(
            audit_record([Annotation(1, '"', 0, "ST+)")], self.codebook),
            "UNPAIRED",
        )
        self.assertEqual(
            audit_record([Annotation(1, "T", 0, "(T-")], self.codebook),
            "UNPAIRED",
        )
        self.assertEqual(
            audit_record(
                [Annotation(1, '"', 0, "(ST+"), Annotation(2, "T", 0, "(T+)")],
                self.codebook,
            ),
            "AMBIGUOUS",
        )

    def test_fail_closed_thresholds(self) -> None:
        def decide(excluded: int, groups: int, new_style: bool = False) -> str:
            return contract_status(
                qualified_records=10,
                ambiguous_excluded_records=excluded,
                unpaired_excluded_records=0,
                effective_subject_groups=groups,
                new_normalized_style_observed=new_style,
                codebook=self.codebook,
            )

        self.assertEqual(decide(2, 30), "PASS")
        self.assertEqual(decide(3, 30), "LABEL_CONTRACT_BLOCKED")
        self.assertEqual(decide(0, 29), "LABEL_CONTRACT_BLOCKED")
        self.assertEqual(decide(0, 30, True), "LABEL_CONTRACT_BLOCKED")
        with self.assertRaises(ValueError):
            contract_status(
                qualified_records=10,
                ambiguous_excluded_records=1,
                unpaired_excluded_records=10,
                effective_subject_groups=30,
                new_normalized_style_observed=False,
                codebook=self.codebook,
            )


if __name__ == "__main__":
    unittest.main()
