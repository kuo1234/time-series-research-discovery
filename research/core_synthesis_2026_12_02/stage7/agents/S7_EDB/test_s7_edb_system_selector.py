from __future__ import annotations

import hashlib
import unittest

import derive_s7_edb_dev_group_differences as dev_groups
import s7_edb_system_selector as selector


def _phase1(combination: str = "B0") -> dict:
    rows = [
        {
            "id": f"dev-{index}",
            "group_id": f"group-{index // 2}",
            "B0_VUS-PR": 0.40 + index * 0.01,
            "combo_VUS-PR": 0.42 + index * 0.01,
            "delta_VUS-PR": 0.02,
        }
        for index in range(4)
    ]
    return {
        "schema": selector.PHASE1_SCHEMA,
        "outer": {
            "summary": {"decision": "NO_ZERO_SHOT_GAIN"},
            "oof": rows,
        },
        "final": {"combination": combination},
    }


def _phase2(phase1: dict, *, effective: bool = True) -> dict:
    ids = [row["id"] for row in phase1["outer"]["oof"]]
    per_id = {
        method: {
            row["id"]: {"VUS-PR": row["B0_VUS-PR"]}
            for row in phase1["outer"]["oof"]
        }
        for method in ("P2", "APP", "gate-only", "P1", "B0")
    }
    for row in phase1["outer"]["oof"]:
        per_id["P1"][row["id"]]["VUS-PR"] = row["combo_VUS-PR"]
        per_id["P2"][row["id"]]["VUS-PR"] = row["B0_VUS-PR"] + 0.05

    readout = {
        "delta": 0.03 if effective else 0.0,
        "ci95_low": 0.01 if effective else -0.01,
        "ci95_high": 0.05 if effective else 0.01,
    }
    readout_strata = {
        "UCR": {"delta": -0.01, "ci95_low": -0.03, "ci95_high": 0.01},
        "TSB-MULTI": {"delta": 0.03, "ci95_low": 0.01, "ci95_high": 0.05},
        "TSB-SINGLE": {"delta": 0.01, "ci95_low": -0.01, "ci95_high": 0.03},
    }
    return {
        "schema": selector.PHASE2_SCHEMA,
        "cohort_n": len(ids),
        "primary_P2_minus_P1": {
            "decision": "READOUT_EFFECTIVE" if effective else "READOUT_NO_GAIN",
            "overall": readout,
            "strata": readout_strata,
        },
        "secondary_P2_minus_B0": {
            "left": "P2",
            "right": "B0",
            "overall": {"delta": 0.03, "ci95_low": 0.01, "ci95_high": 0.05},
            "strata": {
                "UCR": {"delta": -0.01, "ci95_low": -0.03, "ci95_high": 0.01},
                "TSB-MULTI": {"delta": 0.04, "ci95_low": 0.02, "ci95_high": 0.06},
                "TSB-SINGLE": {"delta": 0.02, "ci95_low": 0.0, "ci95_high": 0.04},
            },
        },
        "incart_transfer": {
            "schema": "s7-p2-incart-transfer-v1",
            "contrast": "P2 - P1",
            "unit": "patient",
            "p5_db_bootstrap": {
                "point_estimate": -0.01,
                "ci_low_2_5": -0.03,
                "ci_high_97_5": 0.01,
            },
            "custody_owner": "frozen S5-P5 D-B evaluator",
        },
        "per_id_metrics": per_id,
    }


def _first_complete(decision: str = "NO_ZERO_SHOT_GAIN") -> dict:
    return {
        "complete": True,
        "run_ordinal": 1,
        "all_expected_folds_complete": True,
        "classification": decision,
        "run_id": "synthetic-first-complete-run",
    }


def _selection(phase1: dict, phase2: dict, first: dict) -> dict:
    return selector.select_system(
        phase1_result=phase1,
        phase1_result_sha256="a" * 64,
        phase2_result=phase2,
        phase2_result_sha256="b" * 64,
        first_complete_dev_run=first,
    )


class SystemSelectorTests(unittest.TestCase):
    def test_p2_route_has_priority_and_allows_b0_phase1_component(self):
        phase1 = _phase1("B0")
        phase2 = _phase2(phase1)
        selection = _selection(phase1, phase2, _first_complete())
        self.assertEqual(selection["route"], "phase1_plus_phase2_readout")
        self.assertEqual(selection["system_id"], "PHASE1_PLUS_P2_READOUT")
        self.assertEqual(selection["contrast_arm"], "P2_FINAL")

    def test_failed_p2_guards_fall_back_only_to_eligible_p1(self):
        phase1 = _phase1("R1a")
        phase1["outer"]["summary"]["decision"] = "POSITIVE_SMALL"
        first = _first_complete("POSITIVE_SMALL")
        phase2 = _phase2(phase1, effective=False)
        selection = _selection(phase1, phase2, first)
        self.assertEqual(selection["route"], "phase1_eligible")
        self.assertEqual(selection["contrast_arm"], "R1a")

    def test_valid_results_but_no_eligible_route_are_blocked(self):
        phase1 = _phase1("B0")
        phase2 = _phase2(phase1, effective=False)
        selection = _selection(phase1, phase2, _first_complete())
        self.assertEqual(selection["status"], "BLOCKED")
        self.assertIsNone(selection["system_id"])

    def test_missing_or_malformed_p2_and_invalid_ci_stop_instead_of_fallback(self):
        phase1 = _phase1("R1a")
        phase1["outer"]["summary"]["decision"] = "POSITIVE_SMALL"
        first = _first_complete("POSITIVE_SMALL")
        with self.assertRaises(selector.SystemSelectionError):
            selector.select_system(
                phase1_result=phase1,
                phase1_result_sha256="a" * 64,
                phase2_result={},
                phase2_result_sha256="b" * 64,
                first_complete_dev_run=first,
            )
        phase2 = _phase2(phase1, effective=False)
        phase2["secondary_P2_minus_B0"]["strata"]["UCR"]["ci95_low"] = float("nan")
        with self.assertRaisesRegex(selector.SystemSelectionError, "finite"):
            _selection(phase1, phase2, first)

    def test_selected_p2_dev_differences_are_rederived_from_same_oof_rows(self):
        phase1 = _phase1("B0")
        phase2 = _phase2(phase1)
        first = _first_complete()
        selection = _selection(phase1, phase2, first)
        result = dev_groups.derive_selected_system_group_differences(
            phase1,
            phase1_result_sha256="a" * 64,
            phase2_result=phase2,
            phase2_result_sha256="b" * 64,
            selection=selection,
            selection_sha256="c" * 64,
            derivation_tool_sha256="d" * 64,
        )
        self.assertEqual(result["selected_system"], "PHASE1_PLUS_P2_READOUT")
        self.assertEqual(result["group_count"], 2)
        for value in result["group_differences"]:
            self.assertAlmostEqual(value, 0.05)

        phase2["per_id_metrics"]["P1"]["dev-0"]["VUS-PR"] += 0.1
        with self.assertRaisesRegex(ValueError, "do not match"):
            dev_groups.derive_selected_system_group_differences(
                phase1,
                phase1_result_sha256="a" * 64,
                phase2_result=phase2,
                phase2_result_sha256="b" * 64,
                selection=selection,
                selection_sha256="c" * 64,
                derivation_tool_sha256="d" * 64,
            )

    def test_selection_digest_wrapper_binds_actual_source_bytes(self):
        phase1 = _phase1("B0")
        phase2 = _phase2(phase1)
        one = b'{"phase":1}'
        two = b'{"phase":2}'
        selected = selector.select_from_bytes(
            phase1_result=phase1,
            phase1_bytes=one,
            phase2_result=phase2,
            phase2_bytes=two,
            first_complete_dev_run=_first_complete(),
        )
        self.assertEqual(selected["phase1_result_sha256"], hashlib.sha256(one).hexdigest())
        self.assertEqual(selected["phase2_result_sha256"], hashlib.sha256(two).hexdigest())


if __name__ == "__main__":
    unittest.main()
