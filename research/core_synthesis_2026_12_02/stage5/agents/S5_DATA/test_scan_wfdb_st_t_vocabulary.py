from __future__ import annotations

import unittest

from scan_wfdb_st_t_vocabulary import scan_annotation_objects
from wfdb_st_episode_labels import Annotation, load_codebook_object


class PrivacyPreservingVocabularyScanTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pending_codebook = load_codebook_object(
            {
                "schema_version": "WFDB_ST_T_SIGNATURE_CODEBOOK_V1",
                "status": "PENDING_EDB_VOCAB_SCAN",
                "target_rules": [],
                "reviewed_non_target": [],
            }
        )

    def test_emits_only_unique_signature_shapes_and_whitelist_status(self) -> None:
        rows, status = scan_annotation_objects(
            [
                Annotation(101, "s", 0),
                Annotation(202, "s", 0),
                Annotation(303, '"', 0, "ST EPISODE START e0104 09:30"),
                Annotation(404, "N", 1, "T wave change at location 12"),
            ],
            self.pending_codebook,
        )
        self.assertEqual(status, "LABEL_CONTRACT_BLOCKED")
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertEqual(
                set(row),
                {"symbol", "aux_style", "channel", "whitelist_status"},
            )
        serialized = repr(rows)
        for forbidden in ("101", "202", "303", "404", "e0104", "09:30", "location"):
            self.assertNotIn(forbidden, serialized)
        self.assertIn("<NUM>", serialized)

    def test_target_symbols_and_aux_carriers_are_both_scanned(self) -> None:
        rows, _ = scan_annotation_objects(
            [
                Annotation(1, "T", 2),
                Annotation(3, "+", 1, "normal rhythm"),
                Annotation(4, "N", 0, "ST change"),
                Annotation(5, "N", 0, "T"),
            ],
            self.pending_codebook,
        )
        self.assertEqual(
            {(row["symbol"], row["channel"]) for row in rows},
            {("T", 2), ("+", 1), ("N", 0)},
        )
        self.assertIn(
            ("N", "T"),
            {(row["symbol"], row["aux_style"]) for row in rows},
        )


if __name__ == "__main__":
    unittest.main()
