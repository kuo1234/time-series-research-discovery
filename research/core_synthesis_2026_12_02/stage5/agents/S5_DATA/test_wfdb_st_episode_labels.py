from __future__ import annotations

import unittest

from wfdb_st_episode_labels import (
    Annotation,
    EpisodeStructureError,
    LabelContractBlocked,
    Signature,
    episode_labels,
    load_codebook_object,
    normalize_aux_style,
    signature_for,
)


def _signature(symbol: str, aux: str | None, channel: int) -> Signature:
    return signature_for(Annotation(0, symbol, channel, aux))[0]


def _rule(
    symbol: str,
    aux: str | None,
    channel: int,
    family: str,
    action: str,
) -> dict[str, object]:
    signature = _signature(symbol, aux, channel)
    return {
        "symbol": signature.symbol,
        "aux_style": signature.aux_style,
        "channel": signature.channel,
        "family": family,
        "action": action,
        "allow_redacted_words": False,
    }


def _ignore(symbol: str, aux: str | None, channel: int) -> dict[str, object]:
    signature = _signature(symbol, aux, channel)
    return {
        "symbol": signature.symbol,
        "aux_style": signature.aux_style,
        "channel": signature.channel,
        "allow_redacted_words": False,
    }


def _codebook():
    return load_codebook_object(
        {
            "schema_version": "WFDB_ST_T_SIGNATURE_CODEBOOK_V1",
            "status": "FROZEN",
            "target_rules": [
                _rule("s", None, 0, "ST", "point"),
                _rule("T", None, 0, "T", "point"),
                _rule('"', "ST EPISODE START", 0, "ST", "start"),
                _rule('"', "ST EPISODE END", 0, "ST", "end"),
                _rule('"', "ST EPISODE MID", 0, "ST", "mid"),
                _rule('"', "T EPISODE START", 0, "T", "start"),
                _rule('"', "T EPISODE END", 0, "T", "end"),
                _rule("+", "T RHYTHM START", 1, "T", "start"),
                _rule("+", "T RHYTHM END", 1, "T", "end"),
            ],
            "reviewed_non_target": [
                _ignore('"', "routine review note", 0),
                _ignore("+", "normal rhythm", 1),
            ],
        }
    )


class SignatureContractTests(unittest.TestCase):
    def test_wfdb_point_symbols_and_channel_specific_aux_contract(self) -> None:
        labels, diag = episode_labels(
            8,
            [
                Annotation(2, "s", 0),
                Annotation(5, "T", 0),
                Annotation(0, "+", 1, "normal rhythm"),
            ],
            codebook=_codebook(),
        )
        self.assertEqual(labels, [0, 0, 1, 0, 0, 1, 0, 0])
        self.assertTrue(diag.recognized_target_marker)
        self.assertEqual(diag.point_markers, 2)

    def test_note_and_rhythm_aux_styles_pair_on_the_declared_channels(self) -> None:
        labels, diag = episode_labels(
            10,
            [
                Annotation(1, '"', 0, "ST EPISODE START"),
                Annotation(4, '"', 0, "ST EPISODE MID"),
                Annotation(6, '"', 0, "ST EPISODE END"),
                Annotation(3, "+", 1, "T RHYTHM START"),
                Annotation(8, "+", 1, "T RHYTHM END"),
            ],
            codebook=_codebook(),
        )
        self.assertEqual(labels, [0, 1, 1, 1, 1, 1, 1, 1, 0, 0])
        self.assertTrue(diag.recognized_target_marker)
        self.assertEqual(diag.paired_episodes, 2)
        self.assertEqual(diag.intermediate_markers, 1)

    def test_distinct_st_and_t_intervals_may_overlap_and_union(self) -> None:
        labels, _ = episode_labels(
            9,
            [
                Annotation(1, '"', 0, "ST EPISODE START"),
                Annotation(3, '"', 0, "T EPISODE START"),
                Annotation(6, '"', 0, "ST EPISODE END"),
                Annotation(8, '"', 0, "T EPISODE END"),
            ],
            codebook=_codebook(),
        )
        self.assertEqual(labels, [0, 1, 1, 1, 1, 1, 1, 1, 0])

    def test_explicitly_reviewed_non_target_signature_is_ignored(self) -> None:
        labels, diag = episode_labels(
            5,
            [Annotation(2, '"', 0, "routine review note")],
            codebook=_codebook(),
        )
        self.assertEqual(labels, [0] * 5)
        self.assertFalse(diag.recognized_target_marker)

    def test_unlisted_standard_symbol_is_never_silently_skipped(self) -> None:
        for annotation in (
            Annotation(1, "s", 1),
            Annotation(1, "T", 2),
        ):
            with self.subTest(symbol=annotation.symbol, channel=annotation.chan):
                with self.assertRaises(LabelContractBlocked):
                    episode_labels(5, [annotation], codebook=_codebook())

    def test_unlisted_note_or_target_aux_style_blocks(self) -> None:
        for annotation in (
            Annotation(1, '"', 0, "ST UNKNOWN FORMAT"),
            Annotation(1, '"', 0, "unreviewed free text"),
            Annotation(1, "+", 0, "T wave changed"),
            Annotation(1, '"', 0, None),
        ):
            with self.subTest(annotation=annotation.symbol):
                with self.assertRaises(LabelContractBlocked):
                    episode_labels(5, [annotation], codebook=_codebook())

    def test_unpaired_start_does_not_tail_close(self) -> None:
        with self.assertRaises(EpisodeStructureError) as raised:
            episode_labels(
                8,
                [Annotation(3, '"', 0, "ST EPISODE START")],
                codebook=_codebook(),
            )
        self.assertEqual(raised.exception.category, "UNPAIRED_EPISODE_START")

    def test_unpaired_end_fails_closed(self) -> None:
        with self.assertRaises(EpisodeStructureError) as raised:
            episode_labels(
                8,
                [Annotation(3, '"', 0, "T EPISODE END")],
                codebook=_codebook(),
            )
        self.assertEqual(raised.exception.category, "UNPAIRED_EPISODE_END")

    def test_nested_same_family_interval_fails_closed(self) -> None:
        with self.assertRaises(EpisodeStructureError) as raised:
            episode_labels(
                9,
                [
                    Annotation(1, '"', 0, "ST EPISODE START"),
                    Annotation(3, '"', 0, "ST EPISODE START"),
                ],
                codebook=_codebook(),
            )
        self.assertEqual(raised.exception.category, "NESTED_EPISODE_START")

    def test_intermediate_marker_requires_an_open_episode(self) -> None:
        with self.assertRaises(EpisodeStructureError) as raised:
            episode_labels(
                9,
                [Annotation(3, '"', 0, "ST EPISODE MID")],
                codebook=_codebook(),
            )
        self.assertEqual(
            raised.exception.category, "INTERMEDIATE_OUTSIDE_EPISODE"
        )

    def test_out_of_range_target_marker_fails_closed(self) -> None:
        with self.assertRaises(EpisodeStructureError) as raised:
            episode_labels(5, [Annotation(5, "s", 0)], codebook=_codebook())
        self.assertEqual(
            raised.exception.category, "EPISODE_MARKER_OUT_OF_RANGE"
        )

    def test_full_record_interval_is_sliced_across_segment_boundaries(self) -> None:
        labels, _ = episode_labels(
            12,
            [
                Annotation(3, '"', 0, "ST EPISODE START"),
                Annotation(9, '"', 0, "ST EPISODE END"),
            ],
            codebook=_codebook(),
        )
        segments = [labels[i : i + 4] for i in range(0, 12, 4)]
        self.assertEqual(
            segments,
            [[0, 0, 0, 1], [1, 1, 1, 1], [1, 0, 0, 0]],
        )

    def test_aux_normalization_redacts_ids_times_numbers_and_unknown_words(self) -> None:
        normalized = normalize_aux_style(
            "ST EPISODE START e0104 2026-12-09 09:30 at ward-5"
        )
        self.assertIn("ST", normalized.style)
        self.assertIn("START", normalized.style)
        self.assertIn("<ID>", normalized.style)
        self.assertIn("<DATE>", normalized.style)
        self.assertIn("<TIME>", normalized.style)
        self.assertNotIn("e0104", normalized.style)
        self.assertNotIn("2026", normalized.style)
        self.assertNotIn("ward", normalized.style)
        self.assertTrue(normalized.has_redacted_words)

    def test_pending_codebook_blocks_conversion(self) -> None:
        pending = load_codebook_object(
            {
                "schema_version": "WFDB_ST_T_SIGNATURE_CODEBOOK_V1",
                "status": "PENDING_EDB_VOCAB_SCAN",
                "target_rules": [],
                "reviewed_non_target": [],
            }
        )
        with self.assertRaises(LabelContractBlocked):
            episode_labels(4, [Annotation(1, "s", 0)], codebook=pending)


if __name__ == "__main__":
    unittest.main()
