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
            "custody_owner": "S7 INCART-only adaptation of frozen S5-P5 D-B evaluator",
        },
        "per_id_metrics": per_id,
    }


def _p3_summary(delta=0.03, low=0.01, high=0.05, n=4):
    return {
        "delta": delta,
        "ci95_low": low,
        "ci95_high": high,
        "n_series": n,
        "n_groups": n,
    }


def _phase4(per_id):
    def contrast(right):
        return dict(left="P4-ROUTE", right=right, metric="VUS-PR",
                    overall=_p3_summary(n=len(per_id["B0"])),
                    strata={k: _p3_summary() for k in selector.STRATA})
    metrics = {k: per_id[k] for k in ("P2", "B0")}
    metrics["P4-ROUTE"] = {sid: {"VUS-PR": row["VUS-PR"] + .03}
                           for sid, row in per_id["P2"].items()}
    return dict(schema=selector.PHASE4_SCHEMA, arm="P4-ROUTE", cohort_n=len(per_id["B0"]),
                per_id_metrics=metrics, secondary_P4_minus_B0=contrast("B0"),
                primary_P4_minus_P2=dict(contrast("P2"), decision="P4_EFFECTIVE"))


def _phase3(phase1: dict, *, effective=True, rank_delta=0.04, path_delta=0.03):
    arms = ("P3-RANK", "P3-PATH")
    raw_p = {
        "P3-RANK": 0.01 if effective else 0.2,
        "P3-PATH": 0.03 if effective else 0.3,
    }
    ordered = sorted(arms, key=lambda arm: raw_p[arm])
    holm = {}
    running = 0.0
    for rank, arm in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - rank) * raw_p[arm]))
        holm[arm] = {
            "raw_p": raw_p[arm],
            "holm_adjusted_p": running,
            "holm_reject_alpha_0_05": running <= 0.05,
            "holm_rank": rank + 1,
            "holm_family_size": 2,
        }
    p1 = phase1["outer"]["oof"]
    primary = {}
    secondary = {}
    per_id = {
        method: {} for method in ("P1", "B0", "P2", *arms)
    }
    for row in p1:
        sid = row["id"]
        base = row["B0_VUS-PR"]
        per_id["B0"][sid] = {"VUS-PR": base}
        per_id["P1"][sid] = {"VUS-PR": row["combo_VUS-PR"]}
        per_id["P2"][sid] = {"VUS-PR": base + 0.05}
        per_id["P3-RANK"][sid] = {"VUS-PR": base + rank_delta}
        per_id["P3-PATH"][sid] = {"VUS-PR": base + path_delta}
    for arm in arms:
        delta = 0.03 if effective else 0.01
        overall = _p3_summary(delta=delta, low=0.01, high=0.05)
        strata = {
            "UCR": _p3_summary(-0.01, -0.03, 0.01),
            "TSB-MULTI": _p3_summary(0.0, -0.01, 0.01),
            "TSB-SINGLE": _p3_summary(0.0, -0.01, 0.01),
        }
        primary[arm] = {
            "left": arm,
            "metric": "VUS-PR",
            "overall": overall,
            "strata": strata,
            "raw_p_centered_group_bootstrap": raw_p[arm],
            "holm": holm[arm],
            "decision": (
                "P3_EFFECTIVE"
                if effective
                else (
                    "P3_POSITIVE_SMALL"
                    if holm[arm]["holm_reject_alpha_0_05"]
                    else "P3_NO_GAIN"
                )
            ),
        }
        secondary[arm] = {
            "minus_B0": {
                "left": arm,
                "metric": "VUS-PR",
                "overall": _p3_summary(),
                "strata": {
                    "UCR": _p3_summary(-0.01, -0.03, 0.01),
                    "TSB-MULTI": _p3_summary(0.01, 0.0, 0.02),
                    "TSB-SINGLE": _p3_summary(0.0, -0.01, 0.01),
                },
            }
        }
    return {
        "schema": selector.PHASE3_SCHEMA,
        "phase4_result": _phase4(per_id),
        "cohort_n": len(p1),
        "primary_arm_minus_P2": primary,
        "holm_family": {
            "arms_in_fixed_order": list(arms),
            "alpha": 0.05,
            "adjusted_p_values": holm,
        },
        "secondary": secondary,
        "per_id_metrics": per_id,
    }


def _phase3_incart(*, rank_delta=-0.01, path_delta=-0.01):
    return {
        arm: {
            "schema": "s7-p3-incart-transfer-v1",
            "contrast": f"{arm} - P2",
            "unit": "patient",
            "p5_db_bootstrap": {
                "scope": "INCART",
                "left": arm,
                "right": "P2",
                "n_units": 3,
                "difference": delta,
                "ci_low_2_5": delta - 0.01,
                "ci_high_97_5": delta + 0.01,
            },
            "custody_owner": "S7 INCART-only adaptation of frozen S5-P5 D-B evaluator",
        }
        for arm, delta in (
            ("P3-RANK", rank_delta),
            ("P3-PATH", path_delta),
        )
    }


def _sha(value: dict) -> str:
    import json

    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _first_complete(decision: str = "NO_ZERO_SHOT_GAIN") -> dict:
    return {
        "complete": True,
        "run_ordinal": 1,
        "all_expected_folds_complete": True,
        "classification": decision,
        "run_id": "synthetic-first-complete-run",
    }


def _selection(phase1: dict, phase2: dict, first: dict) -> dict:
    phase3 = _phase3(phase1, effective=False)
    incart = _phase3_incart()
    return selector.select_system(
        phase1_result=phase1,
        phase1_result_sha256="a" * 64,
        phase2_result=phase2,
        phase2_result_sha256="b" * 64,
        phase3_result=phase3,
        phase3_result_sha256=_sha(phase3),
        phase3_incart_transfer=incart,
        phase3_incart_transfer_sha256=_sha(incart),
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
        phase3 = _phase3(phase1, effective=False)
        incart = _phase3_incart()
        with self.assertRaises(selector.SystemSelectionError):
            selector.select_system(
                phase1_result=phase1,
                phase1_result_sha256="a" * 64,
                phase2_result={},
                phase2_result_sha256="b" * 64,
                phase3_result=phase3,
                phase3_result_sha256=_sha(phase3),
                phase3_incart_transfer=incart,
                phase3_incart_transfer_sha256=_sha(incart),
                first_complete_dev_run=first,
            )
        phase2 = _phase2(phase1, effective=False)
        phase2["secondary_P2_minus_B0"]["strata"]["UCR"]["ci95_low"] = float("nan")
        with self.assertRaisesRegex(selector.SystemSelectionError, "finite"):
            _selection(phase1, phase2, first)

    def test_selected_p2_dev_differences_are_rederived_from_same_oof_rows(self):
        phase1 = _phase1("B0")
        phase2 = _phase2(phase1)
        phase3 = _phase3(phase1, effective=False)
        incart = _phase3_incart()
        first = _first_complete()
        selection = _selection(phase1, phase2, first)
        result = dev_groups.derive_selected_system_group_differences(
            phase1,
            phase1_result_sha256="a" * 64,
            phase2_result=phase2,
            phase2_result_sha256="b" * 64,
            phase3_result=phase3,
            phase3_result_sha256=_sha(phase3),
            phase3_incart_transfer=incart,
            phase3_incart_transfer_sha256=_sha(incart),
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
                phase3_result=phase3,
                phase3_result_sha256=_sha(phase3),
                phase3_incart_transfer=incart,
                phase3_incart_transfer_sha256=_sha(incart),
                selection=selection,
                selection_sha256="c" * 64,
                derivation_tool_sha256="d" * 64,
            )

    def test_selection_digest_wrapper_binds_actual_source_bytes(self):
        phase1 = _phase1("B0")
        phase2 = _phase2(phase1)
        phase3 = _phase3(phase1, effective=False)
        phase3_bytes = b'{"phase":3}'
        incart = _phase3_incart()
        incart_bytes = b'{"incart":3}'
        one = b'{"phase":1}'
        two = b'{"phase":2}'
        selected = selector.select_from_bytes(
            phase1_result=phase1,
            phase1_bytes=one,
            phase2_result=phase2,
            phase2_bytes=two,
            phase3_result=phase3,
            phase3_bytes=phase3_bytes,
            phase3_incart_transfer=incart,
            phase3_incart_transfer_bytes=incart_bytes,
            first_complete_dev_run=_first_complete(),
        )
        self.assertEqual(selected["phase1_result_sha256"], hashlib.sha256(one).hexdigest())
        self.assertEqual(selected["phase2_result_sha256"], hashlib.sha256(two).hexdigest())
        self.assertEqual(
            selected["phase3_result_sha256"],
            hashlib.sha256(phase3_bytes).hexdigest(),
        )
        self.assertEqual(
            selected["phase3_incart_transfer_sha256"],
            hashlib.sha256(incart_bytes).hexdigest(),
        )

    def test_p3_has_priority_over_p2_and_follows_rank_then_path_not_estimate(self):
        phase1 = _phase1("B0")
        phase2 = _phase2(phase1)
        phase3 = _phase3(phase1, rank_delta=0.025, path_delta=0.30)
        incart = _phase3_incart(rank_delta=-0.01, path_delta=0.01)
        selection = selector.select_system(
            phase1_result=phase1,
            phase1_result_sha256="a" * 64,
            phase2_result=phase2,
            phase2_result_sha256="b" * 64,
            phase3_result=phase3,
            phase3_result_sha256=_sha(phase3),
            phase3_incart_transfer=incart,
            phase3_incart_transfer_sha256=_sha(incart),
            first_complete_dev_run=_first_complete(),
        )
        self.assertEqual(selection["route"], "phase1_plus_phase3_readout")
        self.assertEqual(selection["system_id"], "PHASE1_PLUS_P3_READOUT")
        self.assertEqual(selection["selected_p3_arm"], "P3-RANK")
        self.assertEqual(selection["contrast_arm"], "P3-RANK_FINAL")
        self.assertTrue(selection["p3_route_guards"]["P3-RANK"]["eligible"])
        self.assertTrue(selection["p3_route_guards"]["P3-PATH"]["eligible"])

    def test_path_is_selected_only_when_rank_fails_its_registered_gate(self):
        phase1 = _phase1("B0")
        phase3 = _phase3(phase1)
        rank = phase3["primary_arm_minus_P2"]["P3-RANK"]
        rank["overall"] = _p3_summary(low=0.0)
        rank["decision"] = "P3_NO_GAIN"
        selection = selector.select_system(
            phase1_result=phase1,
            phase1_result_sha256="a" * 64,
            phase2_result=_phase2(phase1),
            phase2_result_sha256="b" * 64,
            phase3_result=phase3,
            phase3_result_sha256=_sha(phase3),
            phase3_incart_transfer=_phase3_incart(),
            phase3_incart_transfer_sha256=_sha(_phase3_incart()),
            first_complete_dev_run=_first_complete(),
        )
        self.assertFalse(selection["p3_route_guards"]["P3-RANK"]["eligible"])
        self.assertTrue(selection["p3_route_guards"]["P3-PATH"]["eligible"])
        self.assertEqual(selection["selected_p3_arm"], "P3-PATH")

    def test_each_p3_guard_failure_falls_through_without_selecting_by_estimate(self):
        cases = (
            (
                "P3_EFFECTIVE_with_Holm",
                lambda e, i: e["primary_arm_minus_P2"]["P3-RANK"].update(
                    overall=_p3_summary(delta=0.01),
                    decision="P3_POSITIVE_SMALL",
                ),
            ),
            (
                "P3 overall CI lower bound",
                lambda e, i: e["primary_arm_minus_P2"]["P3-RANK"].update(
                    overall=_p3_summary(low=0.0),
                    decision="P3_NO_GAIN",
                ),
            ),
            (
                "P3 UCR point guard",
                lambda e, i: e["primary_arm_minus_P2"]["P3-RANK"].update(
                    strata={
                        **e["primary_arm_minus_P2"]["P3-RANK"]["strata"],
                        "UCR": _p3_summary(-0.021, -0.03, 0.01),
                    },
                    decision="P3_POSITIVE_SMALL",
                ),
            ),
            (
                "P3 UCR CI guard",
                lambda e, i: e["primary_arm_minus_P2"]["P3-RANK"].update(
                    strata={
                        **e["primary_arm_minus_P2"]["P3-RANK"]["strata"],
                        "UCR": _p3_summary(-0.01, -0.05, 0.01),
                    },
                    decision="P3_POSITIVE_SMALL",
                ),
            ),
            (
                "P3 TSB-MULTI guard",
                lambda e, i: e["primary_arm_minus_P2"]["P3-RANK"].update(
                    strata={
                        **e["primary_arm_minus_P2"]["P3-RANK"]["strata"],
                        "TSB-MULTI": _p3_summary(-0.031, -0.04, 0.0),
                    },
                    decision="P3_POSITIVE_SMALL",
                ),
            ),
            (
                "P3 TSB-SINGLE guard",
                lambda e, i: e["primary_arm_minus_P2"]["P3-RANK"].update(
                    strata={
                        **e["primary_arm_minus_P2"]["P3-RANK"]["strata"],
                        "TSB-SINGLE": _p3_summary(-0.031, -0.04, 0.0),
                    },
                    decision="P3_POSITIVE_SMALL",
                ),
            ),
            ("Holm", lambda e, i: (
                e["primary_arm_minus_P2"]["P3-RANK"].update(
                    raw_p_centered_group_bootstrap=0.2
                ),
                e["primary_arm_minus_P2"]["P3-PATH"].update(
                    raw_p_centered_group_bootstrap=0.3
                ),
                e["holm_family"]["adjusted_p_values"].update({
                    "P3-RANK": {
                        "raw_p": 0.2, "holm_adjusted_p": 0.4,
                        "holm_reject_alpha_0_05": False,
                        "holm_rank": 1, "holm_family_size": 2,
                    },
                    "P3-PATH": {
                        "raw_p": 0.3, "holm_adjusted_p": 0.4,
                        "holm_reject_alpha_0_05": False,
                        "holm_rank": 2, "holm_family_size": 2,
                    },
                }),
                e["primary_arm_minus_P2"]["P3-RANK"].update(
                    holm=e["holm_family"]["adjusted_p_values"]["P3-RANK"],
                    decision="P3_NO_GAIN",
                ),
                e["primary_arm_minus_P2"]["P3-PATH"].update(
                    holm=e["holm_family"]["adjusted_p_values"]["P3-PATH"],
                    decision="P3_NO_GAIN",
                ),
            )),
            ("COMBINATION_EFFECTIVE_vs_B0", lambda e, i: e["secondary"]["P3-RANK"][
                "minus_B0"]["overall"].update(delta=0.01)),
            (
                "P3-B0 overall CI lower bound",
                lambda e, i: e["secondary"]["P3-RANK"]["minus_B0"][
                    "overall"
                ].update(ci95_low=0.0),
            ),
            (
                "P3-B0 TSB-MULTI guard",
                lambda e, i: e["secondary"]["P3-RANK"]["minus_B0"][
                    "strata"
                ]["TSB-MULTI"].update(delta=-0.031),
            ),
            (
                "P3-B0 TSB-SINGLE guard",
                lambda e, i: e["secondary"]["P3-RANK"]["minus_B0"][
                    "strata"
                ]["TSB-SINGLE"].update(delta=-0.031),
            ),
            ("UCR_vs_B0_guard", lambda e, i: e["secondary"]["P3-RANK"][
                "minus_B0"]["strata"]["UCR"].update(delta=-0.03)),
            (
                "P3-B0 UCR CI lower bound",
                lambda e, i: e["secondary"]["P3-RANK"]["minus_B0"][
                    "strata"
                ]["UCR"].update(ci95_low=-0.05),
            ),
            ("INCART_P3_minus_P2_guard", lambda e, i: i["P3-RANK"][
                "p5_db_bootstrap"].update(difference=-0.021)),
        )
        for name, mutate in cases:
            with self.subTest(condition=name):
                phase1 = _phase1("R1a")
                phase1["outer"]["summary"]["decision"] = "POSITIVE_SMALL"
                phase2 = _phase2(phase1, effective=False)
                phase3 = _phase3(phase1)
                incart = _phase3_incart(path_delta=-0.03)
                mutate(phase3, incart)
                selected = selector.select_system(
                    phase1_result=phase1,
                    phase1_result_sha256="a" * 64,
                    phase2_result=phase2,
                    phase2_result_sha256="b" * 64,
                    phase3_result=phase3,
                    phase3_result_sha256=_sha(phase3),
                    phase3_incart_transfer=incart,
                    phase3_incart_transfer_sha256=_sha(incart),
                    first_complete_dev_run=_first_complete("POSITIVE_SMALL"),
                )
                self.assertEqual(selected["route"], "phase1_eligible")
                self.assertIsNone(selected["selected_p3_arm"])
                self.assertFalse(selected["p3_route_guards"]["P3-RANK"]["eligible"])

    def test_p3_missing_fields_and_nonfinite_values_stop_instead_of_fallback(self):
        phase1 = _phase1("R1a")
        phase1["outer"]["summary"]["decision"] = "POSITIVE_SMALL"
        phase2 = _phase2(phase1, effective=False)
        for name, mutate in (
            (
                "unsupported P3 schema",
                lambda value, _incart: value.update(schema="unknown-p3-schema"),
            ),
            (
                "missing P3 arm",
                lambda value, _incart: value["primary_arm_minus_P2"].pop("P3-RANK"),
            ),
            (
                "missing P3 CI",
                lambda value, _incart: value["primary_arm_minus_P2"]["P3-RANK"][
                    "overall"
                ].pop("ci95_low"),
            ),
            (
                "missing P3 Holm family arm",
                lambda value, _incart: value["holm_family"][
                    "adjusted_p_values"
                ].pop("P3-RANK"),
            ),
            (
                "missing P3 versus-B0 stratum",
                lambda value, _incart: value["secondary"]["P3-RANK"][
                    "minus_B0"
                ]["strata"].pop("UCR"),
            ),
            (
                "missing P3 INCART estimate",
                lambda _value, incart: incart["P3-RANK"][
                    "p5_db_bootstrap"
                ].pop("difference"),
            ),
            (
                "nonfinite P3 estimate",
                lambda value, _incart: value["secondary"]["P3-RANK"]["minus_B0"][
                    "overall"
                ].update(delta=float("nan")),
            ),
            (
                "nonfinite P3 confidence endpoint",
                lambda value, _incart: value["primary_arm_minus_P2"]["P3-RANK"][
                    "overall"
                ].update(ci95_high=float("nan")),
            ),
            (
                "nonfinite Holm value",
                lambda value, _incart: value["holm_family"]["adjusted_p_values"][
                    "P3-RANK"
                ].update(holm_adjusted_p=float("nan")),
            ),
            (
                "nonfinite INCART estimate",
                lambda _value, incart: incart["P3-RANK"]["p5_db_bootstrap"].update(
                    difference=float("inf")
                ),
            ),
            (
                "nonfinite P3 raw p-value",
                lambda value, _incart: value["primary_arm_minus_P2"]["P3-RANK"].update(
                    raw_p_centered_group_bootstrap=float("inf")
                ),
            ),
            (
                "nonfinite P3 per-ID value",
                lambda value, _incart: value["per_id_metrics"]["P3-RANK"][
                    "dev-0"
                ].update(**{"VUS-PR": float("nan")}),
            ),
            (
                "missing P3 summary count",
                lambda value, _incart: value["primary_arm_minus_P2"]["P3-RANK"][
                    "overall"
                ].pop("n_groups"),
            ),
            (
                "nonfinite INCART confidence endpoint",
                lambda _value, incart: incart["P3-RANK"]["p5_db_bootstrap"].update(
                    ci_low_2_5=float("nan")
                ),
            ),
        ):
            with self.subTest(condition=name):
                phase3 = _phase3(phase1)
                incart = _phase3_incart()
                mutate(phase3, incart)
                with self.assertRaises(selector.SystemSelectionError):
                    selector.select_system(
                        phase1_result=phase1,
                        phase1_result_sha256="a" * 64,
                        phase2_result=phase2,
                        phase2_result_sha256="b" * 64,
                        phase3_result=phase3,
                        phase3_result_sha256=_sha(phase3),
                        phase3_incart_transfer=incart,
                        phase3_incart_transfer_sha256=_sha(incart),
                        first_complete_dev_run=_first_complete("POSITIVE_SMALL"),
                    )

    def test_selected_p3_dev_differences_are_rederived_from_p3_oof_minus_b0(self):
        phase1 = _phase1("B0")
        phase2 = _phase2(phase1)
        phase3 = _phase3(phase1)
        incart = _phase3_incart()
        first = _first_complete()
        selection = selector.select_system(
            phase1_result=phase1,
            phase1_result_sha256="a" * 64,
            phase2_result=phase2,
            phase2_result_sha256="b" * 64,
            phase3_result=phase3,
            phase3_result_sha256=_sha(phase3),
            phase3_incart_transfer=incart,
            phase3_incart_transfer_sha256=_sha(incart),
            first_complete_dev_run=first,
        )
        result = dev_groups.derive_selected_system_group_differences(
            phase1,
            phase1_result_sha256="a" * 64,
            phase2_result=phase2,
            phase2_result_sha256="b" * 64,
            phase3_result=phase3,
            phase3_result_sha256=_sha(phase3),
            phase3_incart_transfer=incart,
            phase3_incart_transfer_sha256=_sha(incart),
            selection=selection,
            selection_sha256="c" * 64,
            derivation_tool_sha256="d" * 64,
        )
        self.assertEqual(result["selected_system"], "PHASE1_PLUS_P3_READOUT")
        self.assertEqual(result["selected_contrast_arm"], "P3-RANK_FINAL")
        for difference in result["group_differences"]:
            self.assertAlmostEqual(difference, 0.04)


class A8Tests(unittest.TestCase):
    def setUp(self):
        p1 = _phase1()
        p3 = _phase3(p1, effective=False)
        p4 = p3.pop("phase4_result")
        transfer = _phase3_incart()["P3-RANK"]
        transfer.update(schema="s7-p4-incart-transfer-v1", contrast="P4-ROUTE - P2")
        transfer["p5_db_bootstrap"].update(left="P4-ROUTE", difference=.5 - .52)
        self.args = dict(phase1_result=p1, phase2_result=_phase2(p1), phase3_result=p3,
                         phase4_result=p4, phase3_incart_transfer=_phase3_incart(),
                         phase4_incart_transfer=transfer, first_complete_dev_run=_first_complete())

    def select(self):
        args = self.args.copy()
        for k, v in self.args.items():
            if k.startswith("phase"):
                args[k + "_sha256"] = _sha(v)
        return selector.select_system(**args)

    def test_priority(self):
        self.assertEqual(self.select()["contrast_arm"], "P4-ROUTE_FINAL")
        p3 = _phase3(self.args["phase1_result"])
        p3.pop("phase4_result")
        self.args["phase3_result"] = p3
        self.assertEqual(self.select()["selected_p3_arm"], "P3-RANK")
        self.args["phase3_incart_transfer"].pop("P3-RANK")
        self.assertEqual(self.select()["selected_p3_arm"], "P3-PATH")

    def test_missing_guard(self):
        self.args.pop("phase4_incart_transfer")
        self.assertEqual(self.select()["contrast_arm"], "P2_FINAL")
        self.args["phase2_result"].pop("incart_transfer")
        self.assertEqual(self.select()["status"], "BLOCKED")
        self.args.pop("phase4_result")
        with self.assertRaises(selector.SystemSelectionError):
            self.select()

    def test_alias_and_owner(self):
        for block in (self.args["phase2_result"]["incart_transfer"],
                      self.args["phase3_incart_transfer"]["P3-PATH"], self.args["phase4_incart_transfer"]):
            boot = block["p5_db_bootstrap"]
            boot.update(difference=-.01, point_estimate=.01)
            with self.assertRaisesRegex(selector.SystemSelectionError, "disagree"):
                self.select()
            boot.pop("point_estimate")
            self.assertEqual(self.select()["contrast_arm"], "P4-ROUTE_FINAL")
        block["custody_owner"] = "frozen S5-P5 D-B evaluator"
        with self.assertRaises(selector.SystemSelectionError):
            self.select()

    def test_dev_guards(self):
        p4 = self.args["phase4_result"]
        primary = p4["primary_P4_minus_P2"]
        primary["overall"]["ci95_low"] = 0
        with self.assertRaises(selector.SystemSelectionError):
            self.select()
        primary["decision"] = "P4_NO_GAIN"
        self.assertEqual(self.select()["contrast_arm"], "P2_FINAL")
        primary["overall"]["ci95_low"] = .01
        primary["decision"] = "P4_EFFECTIVE"
        secondary = p4["secondary_P4_minus_B0"]
        secondary["strata"]["UCR"]["ci95_low"] = -.05
        self.assertEqual(self.select()["contrast_arm"], "P2_FINAL")
        secondary["strata"]["UCR"]["ci95_low"] = -.04
        secondary["overall"]["delta"] = .019
        self.assertEqual(self.select()["contrast_arm"], "P2_FINAL")


if __name__ == "__main__":
    unittest.main()
