"""Review 5 §4.1 regression tests (CPU only, no labels, no GPU).

1. donor/query indices follow the actual concatenation (#780, K=16);
2. causal event accounting: in-event vs late vs miss, multi-event rule;
3. fixing an as-of time and replacing the future leaves emitted alerts unchanged.
"""

import csv
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import cells  # noqa: E402

from logic import (  # noqa: E402
    WINDOW,
    joint_reference_layout,
    online_event_outcomes,
    source_balanced_counts,
    window_layout,
)
from online_contracts import group_capacities, score_metrics  # noqa: E402
from run_preflight import reference_bank_ids  # noqa: E402
from run_online import score_target  # noqa: E402

FAKE_TORCH = SimpleNamespace(cuda=SimpleNamespace(
    empty_cache=lambda: None,
    max_memory_allocated=lambda: 1,
    max_memory_reserved=lambda: 1,
))
DONOR_TAG = 1_000_000.0


def _cohort():
    with (HERE / "cohort.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def _window_tokens(x, starts):
    """Deterministic stand-in for F1 encode: real F1 window slicing, 4x60 'patches'."""
    windows = cells.window_normalize(
        x, starts, lambda w: (w - w.min()) / (np.ptp(w) or 1.0)
    )
    return np.asarray(windows, dtype=np.float64).reshape(len(starts), 4, 60)


def _nn_score(features, joint_starts, refs, start, stop):
    """CPU stand-in for prefix.grid(...).mean(1) with the B0 legal-distance rule."""
    joint_starts = np.asarray(joint_starts)
    if not 0 <= start <= stop <= len(features) == len(joint_starts):
        raise ValueError("query range outside the joint array")
    refs = np.asarray(refs)
    if refs.min() < 0 or refs.max() >= len(features):
        raise ValueError("reference index outside the joint array")
    out = np.full(stop - start, np.nan)
    for i, q in enumerate(range(start, stop)):
        legal = refs[np.abs(joint_starts[refs] - joint_starts[q]) >= WINDOW]
        if not len(legal):
            continue
        d = np.linalg.norm(features[legal] - features[q][None], axis=2)  # (refs, patches)
        out[i] = d.min(axis=0).mean()
    return out


def _run_target(row, x, events, cross_k, cross_tokens, score_fn=_nn_score):
    selections = {k: None for k in (3, 16, 64, 256, 1500)}
    if cross_k is not None:
        selections[cross_k] = [{"row": {"id": "donor", "group": "donor-group"}}]
    cross_starts = len(x) + WINDOW + np.arange(len(cross_tokens)) * WINDOW
    visual = SimpleNamespace(
        prefix_pcw=lambda tokens, fit, _path, _device:
            np.asarray(tokens, dtype=np.float64) - np.asarray(tokens[:fit]).mean(axis=0)
    )
    with tempfile.TemporaryDirectory() as temp, patch(
        "run_online.encode_f1",
        side_effect=lambda xx, starts, *_: _window_tokens(xx, starts),
    ), patch(
        "run_online.donor_selections", return_value=(selections, {})
    ), patch(
        "run_online.score_query_range", side_effect=score_fn
    ), patch(
        "run_online.donor_bank",
        return_value=(cross_tokens, cross_starts, [{"id": "donor", "group": "donor-group"}]),
    ), patch.dict(sys.modules, {"torch": FAKE_TORCH}):
        return score_target(
            row, x, events, "label-sha", "E1", [row], {}, None, None, None,
            visual, Path(temp),
        )


class DonorIndexTests(unittest.TestCase):
    ROW_780 = {
        "id": "TSBADU::780_YAHOO_id_230_Synthetic_tr_500_1st_893",
        "group": "G01575ecc7273", "E": "1", "T": "1421", "train_end": "500",
    }

    def test_780_layout_counts(self):
        starts, prefix, _, test = window_layout(1421, 500)
        self.assertEqual((len(starts), len(prefix), len(test)), (20, 5, 11))

    def test_layout_without_self_bank_puts_cross_at_k_and_target_at_2k(self):
        cross = {"cross": (None, np.zeros(16))}
        ids, target = joint_reference_layout(16, cross)
        np.testing.assert_array_equal(ids["cross"], np.arange(16, 32))
        self.assertEqual(target, 32)
        old_ids, old_target = reference_bank_ids(16, include_cross=True)
        # The review-5 hazard: assuming a self bank shifts cross to 2K..3K.
        np.testing.assert_array_equal(old_ids["cross"], np.arange(32, 48))
        self.assertEqual(old_target, 48)
        fixed_ids, fixed_target = reference_bank_ids(16, include_cross=True, include_self=False)
        np.testing.assert_array_equal(fixed_ids["cross"], np.arange(16, 32))
        self.assertEqual(fixed_target, 32)

    def test_780_k16_cross_arm_reads_only_donor_refs_and_target_queries(self):
        x = np.sin(np.arange(1421) / 7.0) + 0.01 * np.arange(1421) % 3
        donor_tokens = np.full((16, 4, 60), DONOR_TAG) + np.arange(16)[:, None, None]
        seen = []

        def spy(features, joint_starts, refs, start, stop):
            seen.append((np.asarray(refs).copy(), start, stop, len(joint_starts)))
            return _nn_score(features, joint_starts, refs, start, stop)

        record, arrays = _run_target(
            self.ROW_780, x, np.array([[900, 960]]), 16, donor_tokens, spy
        )
        arm = record["arms"]["F1_Ccross_Rcross_K16"]
        self.assertEqual(arm["status"], "scored")
        ledger = arm["source_ledger"]
        names = [(seg["name"], seg["offset"], seg["length"]) for seg in ledger["segments"]]
        self.assertEqual(names, [("fit_cross", 0, 16), ("cross", 16, 16), ("target", 32, 20)])
        self.assertEqual(ledger["ref_cross_index_range"], [16, 32])
        self.assertEqual(ledger["query_index_range"], [32, 52])
        k16 = [call for call in seen if len(call[0]) == 16]
        self.assertEqual(len(k16), 2)  # prefix + test readout of Ccross/Rcross
        for refs, start, stop, total in k16:
            self.assertEqual(total, 52)
            np.testing.assert_array_equal(refs, np.arange(16, 32))
            self.assertGreaterEqual(start, 32)
            self.assertLessEqual(stop, 52)
        for c_name in ("self", "cross"):
            self_arm = record["arms"][f"F1_C{c_name}_Rself_K16"]
            self.assertEqual(self_arm["status"], "unavailable")
            self.assertIn("self_prefix_windows_5_lt_K_16", self_arm["reason"])
        np.testing.assert_array_equal(arrays["test_ready_at"], arrays["test_query_start"] + 239)
        np.testing.assert_array_equal(arrays["test_emitted_at"], arrays["test_ready_at"])

    def test_review5_reachable_counts_3_55_77(self):
        rows = _cohort()
        capacities = group_capacities(rows)
        counts = {}
        for k in (16, 64, 256):
            counts[k] = sum(
                1 for row in rows
                if len(window_layout(int(row["T"]), int(row["train_end"]))[1]) < k
                and len(window_layout(int(row["T"]), int(row["train_end"]))[3])
                and source_balanced_counts(
                    sorted(capacities), capacities, k, target_group=row["group"]
                ) is not None
            )
        self.assertEqual(counts, {16: 3, 64: 55, 256: 77})


class EventTimingTests(unittest.TestCase):
    def test_window_overlapping_but_emitted_after_event_is_late_not_hit(self):
        out = online_event_outcomes([0], [5.0], 1.0, [[100, 101]])
        event = out["events"][0]
        self.assertEqual(event["status"], "late")
        self.assertEqual(event["first_emitted_at"], 239)
        self.assertEqual(event["delay"], 139)
        self.assertEqual(event["after_end"], 139)
        self.assertEqual(out["alerts_late_overlap"], 1)
        self.assertEqual(out["alerts_normal"], 0)

    def test_in_event_alert_and_delay(self):
        out = online_event_outcomes([0, 60], [5.0, 0.0], 1.0, [[200, 300]])
        self.assertEqual(out["events"][0]["status"], "in_event")
        self.assertEqual(out["events"][0]["delay"], 39)
        self.assertEqual(out["alerts_in_event"], 1)

    def test_miss_and_false_alarm(self):
        out = online_event_outcomes([0, 600], [0.0, 5.0], 1.0, [[100, 200]])
        self.assertEqual(out["events"][0]["status"], "miss")
        self.assertEqual(out["alerts_normal"], 1)
        self.assertEqual(out["normal_alert_runs"], 1)
        self.assertEqual(out["normal_windows"], 1)

    def test_one_alert_two_events_counts_each_event_once_and_alert_once(self):
        out = online_event_outcomes([0], [5.0], 1.0, [[100, 101], [230, 250]])
        self.assertEqual([e["status"] for e in out["events"]], ["late", "in_event"])
        self.assertEqual(out["alerts"], 1)
        self.assertEqual(out["alerts_in_event"], 1)
        self.assertEqual(out["alerts_late_overlap"], 0)
        self.assertEqual(out["alerts_crediting_multiple_events"], 1)

    def test_emission_cannot_precede_window_completion(self):
        with self.assertRaises(ValueError):
            online_event_outcomes([0], [5.0], 1.0, [[100, 300]], emitted_at=[200])
        delayed = online_event_outcomes([0], [5.0], 1.0, [[100, 300]], emitted_at=[299])
        self.assertEqual(delayed["events"][0]["status"], "in_event")
        self.assertEqual(delayed["events"][0]["delay"], 199)

    def test_score_metrics_keeps_legacy_any_overlap_separate(self):
        cal = {"median": 0.0, "scale": 1.0, "threshold": 1.0, "n": 10}
        result = score_metrics(np.array([0, 60]), np.array([5.0, 0.0]), cal,
                               np.array([[100, 101]]))
        self.assertEqual(result["p99_event_hits"], 1)  # legacy: overlap counted
        self.assertEqual(result["online_in_event"], 0)  # causal: emitted at 239 > 100
        self.assertEqual(result["online_late"], 1)
        self.assertEqual(result["online_in_event_feasible_events"], 0)


class FutureReplacementTests(unittest.TestCase):
    def test_future_replacement_keeps_every_emitted_alert(self):
        row = {"id": "fixture", "group": "g", "E": "1", "T": "3000", "train_end": "1200"}
        t = np.arange(3000)
        x = np.sin(t / 11.0) + 0.3 * np.sin(t / 37.0)
        x[1900:1960] += 2.5
        events = np.array([[1900, 1960], [2500, 2520]])
        donor_tokens = np.random.default_rng(7).normal(size=(16, 4, 60))
        base, base_arrays = _run_target(row, x, events, 16, donor_tokens)
        for as_of in (1499, 1958, 2219, 2600):
            changed = x.copy()
            changed[as_of + 1:] = 50.0 + np.cos(t[as_of + 1:])  # arbitrary future
            other, other_arrays = _run_target(row, changed, events, 16, donor_tokens)
            emitted = base_arrays["test_emitted_at"] <= as_of
            np.testing.assert_array_equal(
                base_arrays["test_emitted_at"], other_arrays["test_emitted_at"]
            )
            self.assertTrue(emitted.any())
            scored = [key for key, arm in base["arms"].items() if arm["status"] == "scored"]
            self.assertEqual(len(scored), 6)
            for key in scored:
                self.assertEqual(
                    base["arms"][key]["calibration"], other["arms"][key]["calibration"], key
                )
                for suffix in ("test", "test_refs", "test_reason", "test_alert_class"):
                    a = base_arrays[f"{key}_{suffix}"][emitted]
                    b = other_arrays[f"{key}_{suffix}"][emitted]
                    np.testing.assert_array_equal(a, b, err_msg=f"{key} {suffix} t={as_of}")
            changed_any = any(
                not np.array_equal(
                    base_arrays[f"{key}_test"][~emitted], other_arrays[f"{key}_test"][~emitted]
                )
                for key in scored
            )
            self.assertTrue(changed_any, "future replacement must be able to change later windows")


if __name__ == "__main__":
    unittest.main()
