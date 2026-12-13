from __future__ import annotations

import importlib.util
from pathlib import Path


ANALYSIS_PATH = Path(__file__).with_name("g1prime_a4_analysis.py")
SPEC = importlib.util.spec_from_file_location("g1prime_a4_analysis", ANALYSIS_PATH)
assert SPEC is not None and SPEC.loader is not None
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


def test_candidate_event_hit_union_is_unique_and_validated():
    rows = [
        {"candidate_id": "a", "event_index_range": [0, 1]},
        {"candidate_id": "b", "event_index_range": [1, 2]},
        {"candidate_id": "c", "event_index_range": None},
    ]
    assert analysis.candidate_event_hits(rows, ["a", "b"], 3) == [True, True, True]


def test_cluster_bootstrap_is_deterministic_and_uses_group_samples():
    values = [0.1, 0.2, 0.3, 0.4]
    left = analysis.bootstrap_mean_ci(values, seed=17, replicates=500)
    right = analysis.bootstrap_mean_ci(values, seed=17, replicates=500)
    assert left == right
    assert left["clusters"] == 4
    assert left["replicates"] == 500


def test_recall_turnover_distinguishes_pooled_and_group_equal():
    packets = [
        {"packet_id": "one", "group_id": "A"},
        {"packet_id": "two", "group_id": "A"},
        {"packet_id": "three", "group_id": "B"},
    ]
    b0 = {"one": [True, False], "two": [False], "three": [True, False, False, False]}
    v1 = {"one": [False, True], "two": [True], "three": [False, False, False, False]}
    hits = {
        (packet_id, arm): (v1 if arm == "V1" else b0)[packet_id]
        for packet_id in b0 for arm in analysis.ALL_ARMS
    }
    result = analysis._recall_turnover(packets, hits)["arms"]["V1"]
    assert result["group_equal"]["net_recall_change"] == 0.125
    assert result["pooled"]["net_recall_change"] == 0
    assert result["pooled"]["added_hits"] == result["pooled"]["lost_hits"] == 2
    assert result["r_del_prime_counts"] == {"numerator": 2, "denominator": 2, "affected_groups": 2}
