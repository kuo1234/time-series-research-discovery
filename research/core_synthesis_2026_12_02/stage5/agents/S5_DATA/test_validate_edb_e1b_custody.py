from __future__ import annotations

from types import SimpleNamespace
from pathlib import Path
import unittest

import numpy as np

from validate_edb_e1b_custody import (
    validate_annotation_channel,
    validate_record,
    validate_vocabulary_scan,
)
from wfdb_st_episode_labels import load_codebook_object


class SyntheticWFDB:
    @staticmethod
    def rdheader(_base):
        return SimpleNamespace(
            sig_name=["synthetic"],
            fmt=["16"],
            units=["mV"],
            fs=250.0,
            sig_len=4,
        )

    @staticmethod
    def rdrecord(_base, *, physical, channels, m2s):
        assert physical is True
        assert channels == [0]
        assert m2s is True
        return SimpleNamespace(p_signal=np.asarray([[0.0], [1.0], [0.0], [-1.0]]))


class SyntheticWFDBChannelOne(SyntheticWFDB):
    @staticmethod
    def rdann(_base, _extension):
        return SimpleNamespace(
            sample=[1],
            symbol=["s"],
            chan=[1],
            aux_note=[None],
        )


class E1BSyntheticValidationTests(unittest.TestCase):
    def test_format_units_physical_decode_and_dimensions_pass(self) -> None:
        result = validate_record(
            root=Path("/synthetic-only"),
            record_id="synthetic-only",
            wfdb_module=SyntheticWFDB,
            expected_length=4,
        )
        self.assertEqual(result, {
            "signal0_format_decoded": True,
            "physical_units_decoded": True,
            "sampling_rate_hz": 250.0,
            "signal_length_samples": 4,
        })

    def test_episode_channel_must_map_to_signal_zero(self) -> None:
        passing = {
            "schema_version": "EDB_ST_T_VOCABULARY_SCAN_V1",
            "scope": (
                "DISTINCT_POSSIBLE_ST_T_SIGNATURES_ONLY_NO_COUNTS_IDS_OR_POSITIONS"
            ),
            "contract_status": "COVERAGE_COMPLETE",
            "signatures": [{
                "symbol": "s",
                "aux_style": "<EMPTY>",
                "channel": 1,
                "whitelist_status": "COVERED_TARGET",
            }],
        }
        codebook = load_codebook_object({
            "schema_version": "WFDB_ST_T_SIGNATURE_CODEBOOK_V1",
            "status": "FROZEN",
            "target_rules": [{
                "symbol": "s",
                "aux_style": "<EMPTY>",
                "channel": 1,
                "family": "ST",
                "action": "point",
                "allow_redacted_words": False,
            }],
            "reviewed_non_target": [],
        })
        scanned = validate_vocabulary_scan(passing, codebook)
        channel_matches, observed = validate_annotation_channel(
            Path("/synthetic-only"),
            "synthetic-only",
            SyntheticWFDBChannelOne,
            codebook,
        )
        self.assertEqual(scanned, observed)
        self.assertFalse(channel_matches)

    def test_scan_signature_must_match_frozen_codebook(self) -> None:
        codebook = load_codebook_object({
            "schema_version": "WFDB_ST_T_SIGNATURE_CODEBOOK_V1",
            "status": "FROZEN",
            "target_rules": [{
                "symbol": "s",
                "aux_style": "<EMPTY>",
                "channel": 0,
                "family": "ST",
                "action": "point",
                "allow_redacted_words": False,
            }],
            "reviewed_non_target": [],
        })
        with self.assertRaisesRegex(ValueError, "LABEL_CONTRACT_BLOCKED"):
            validate_vocabulary_scan({
                "schema_version": "EDB_ST_T_VOCABULARY_SCAN_V1",
                "scope": (
                    "DISTINCT_POSSIBLE_ST_T_SIGNATURES_ONLY_NO_COUNTS_IDS_OR_POSITIONS"
                ),
                "contract_status": "COVERAGE_COMPLETE",
                "signatures": [{
                    "symbol": "s",
                    "aux_style": "<EMPTY>",
                    "channel": 1,
                    "whitelist_status": "COVERED_TARGET",
                }],
            }, codebook)

    def test_pending_codebook_allows_metadata_channel_audit_but_stays_blocked(self) -> None:
        codebook = load_codebook_object({
            "schema_version": "WFDB_ST_T_SIGNATURE_CODEBOOK_V1",
            "status": "PENDING_EDB_VOCAB_SCAN",
            "target_rules": [],
            "reviewed_non_target": [],
        })

        class CandidateOnSignal0WFDB(SyntheticWFDBChannelOne):
            @staticmethod
            def rdann(_base, _extension):
                return SimpleNamespace(
                    sample=[1],
                    symbol=["s"],
                    chan=[0],
                    aux_note=[None],
                )

        scan = {
            "schema_version": "EDB_ST_T_VOCABULARY_SCAN_V1",
            "scope": (
                "DISTINCT_POSSIBLE_ST_T_SIGNATURES_ONLY_NO_COUNTS_IDS_OR_POSITIONS"
            ),
            "contract_status": "LABEL_CONTRACT_BLOCKED",
            "signatures": [{
                "symbol": "s",
                "aux_style": "<EMPTY>",
                "channel": 0,
                "whitelist_status": "UNMAPPED_OR_AUX_SEMANTICS_UNRESOLVED",
            }],
        }
        candidates = validate_vocabulary_scan(
            scan,
            codebook,
            allow_blocked=True,
        )
        channel_matches, observed = validate_annotation_channel(
            Path("/synthetic-only"),
            "synthetic-only",
            CandidateOnSignal0WFDB,
            codebook,
        )
        self.assertFalse(codebook.frozen)
        self.assertEqual(candidates, observed)
        self.assertTrue(channel_matches)

    def test_redacted_target_text_keeps_scan_contract_blocked(self) -> None:
        codebook = load_codebook_object({
            "schema_version": "WFDB_ST_T_SIGNATURE_CODEBOOK_V1",
            "status": "FROZEN",
            "target_rules": [{
                "symbol": "s",
                "aux_style": "<WORD>",
                "channel": 0,
                "family": "ST",
                "action": "point",
                "allow_redacted_words": False,
            }],
            "reviewed_non_target": [],
        })

        class RedactedTargetWFDB(SyntheticWFDBChannelOne):
            @staticmethod
            def rdann(_base, _extension):
                return SimpleNamespace(
                    sample=[1],
                    symbol=["s"],
                    chan=[0],
                    aux_note=["private"],
                )

        channel_matches, observed = validate_annotation_channel(
            Path("/synthetic-only"),
            "synthetic-only",
            RedactedTargetWFDB,
            codebook,
        )
        self.assertTrue(channel_matches)
        self.assertEqual(len(observed), 1)
        with self.assertRaisesRegex(ValueError, "LABEL_CONTRACT_BLOCKED"):
            validate_vocabulary_scan({
                "schema_version": "EDB_ST_T_VOCABULARY_SCAN_V1",
                "scope": (
                    "DISTINCT_POSSIBLE_ST_T_SIGNATURES_ONLY_NO_COUNTS_IDS_OR_POSITIONS"
                ),
                "contract_status": "COVERAGE_COMPLETE",
                "signatures": [{
                    "symbol": "s",
                    "aux_style": "<WORD>",
                    "channel": 0,
                    "whitelist_status": "REVIEW_REDACTED_STYLE",
                }],
            }, codebook)

    def test_unresolved_signature_blocks_e1b(self) -> None:
        with self.assertRaisesRegex(ValueError, "LABEL_CONTRACT_BLOCKED"):
            validate_vocabulary_scan({
                "schema_version": "EDB_ST_T_VOCABULARY_SCAN_V1",
                "scope": (
                    "DISTINCT_POSSIBLE_ST_T_SIGNATURES_ONLY_NO_COUNTS_IDS_OR_POSITIONS"
                ),
                "contract_status": "LABEL_CONTRACT_BLOCKED",
                "signatures": [],
            }, load_codebook_object({
                "schema_version": "WFDB_ST_T_SIGNATURE_CODEBOOK_V1",
                "status": "FROZEN",
                "target_rules": [{
                    "symbol": "s",
                    "aux_style": "<EMPTY>",
                    "channel": 0,
                    "family": "ST",
                    "action": "point",
                    "allow_redacted_words": False,
                }],
                "reviewed_non_target": [],
            }), allow_blocked=True)


if __name__ == "__main__":
    unittest.main()
