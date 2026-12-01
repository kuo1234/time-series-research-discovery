import json
from collections import Counter

import numpy as np

from frequency_fixture import BASE_SEEDS, EVENT_WIDTHS, SEED_NAMESPACE, T, cases


def test_cases_are_reproducible_and_grouped_by_independent_seed():
    records = list(cases())
    assert len(BASE_SEEDS) == len(set(BASE_SEEDS)) == 12
    assert len(records) == 60
    assert Counter(case["base"] for case in records) == {f"I98F_{seed}": 5 for seed in BASE_SEEDS}
    for case, replay in zip(records, cases(), strict=True):
        assert case["base"] == replay["base"]
        assert case["cond"] == replay["cond"]
        assert case["labels"] == replay["labels"]
        assert case["details"] == replay["details"]
        assert case["details"]["seed_namespace"] == SEED_NAMESPACE
        assert case["x"].shape == (T,)
        assert np.isfinite(case["x"]).all()
        np.testing.assert_array_equal(case["x"], replay["x"])
        json.dumps(case["details"], allow_nan=False)


def test_each_base_has_two_distinct_normals_and_three_local_substitutions():
    grouped = {}
    for case in cases():
        grouped.setdefault(case["base"], {})[case["cond"]] = case
    for by_cond in grouped.values():
        assert tuple(by_cond) == ("N0", "N1", *EVENT_WIDTHS)
        normal = by_cond["N0"]["x"]
        other_normal = by_cond["N1"]["x"]
        assert np.count_nonzero(normal != other_normal) == T
        for family in ("N0", "N1"):
            assert by_cond[family]["labels"] == {"T": T, "kind": "normal", "events": []}
        for family, width in EVENT_WIDTHS.items():
            case = by_cond[family]
            assert case["labels"]["T"] == T
            assert case["labels"]["kind"] == "anomalous"
            event, = case["labels"]["events"]
            assert event["id"] == f"{family.lower()}0"
            assert event["cls"] == "weak"
            start, end = event["start"], event["end"]
            assert 0 < start < end < T
            assert end - start == width
            assert case["details"]["comparison"] == {"cond": "N0", "start": start, "end": end}
            assert by_cond["N0"]["details"]["normal_packets"][family] == {"start": start, "end": end}
            np.testing.assert_array_equal(case["x"][: start + 1], normal[: start + 1])
            np.testing.assert_array_equal(case["x"][end - 1 :], normal[end - 1 :])
            assert not np.allclose(case["x"][start:end], normal[start:end])


def test_match_diagnostics_cover_amplitude_and_slopes():
    for case in cases():
        if case["cond"] == "N0":
            normal = case["x"]
        if case["cond"] not in EVENT_WIDTHS:
            continue
        details = case["details"]
        span = details["comparison"]
        start, end = span["start"], span["end"]
        component_ratios = details["component_match"]["event_over_normal"]
        np.testing.assert_allclose(component_ratios["centered_rms"], 1.0, atol=1e-12)
        ratio = details["match"]["event_over_normal"]
        assert 0.95 < ratio["rms"] < 1.06
        assert 0.78 < ratio["peak_to_peak"] < 1.18
        assert 0.83 < ratio["slope_rms"] < 1.19
        for name, x in (("event", case["x"]), ("normal", normal)):
            slopes = np.diff(x[start - 1 : end + 1])
            observed = details["match"][name]
            np.testing.assert_allclose(observed["slope_rms"], np.sqrt(np.mean(slopes**2)))
            np.testing.assert_allclose(observed["peak_to_peak"], np.ptp(x[start:end]))
