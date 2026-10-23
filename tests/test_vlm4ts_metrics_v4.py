import importlib.util
from pathlib import Path

P = Path(__file__).parents[1] / "experiments/vlm4ts_g0/metrics_v4.py"
spec = importlib.util.spec_from_file_location("metrics_v4", P)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_event_gain_loss_relation_and_univariate_and_boundary_exclusion():
    cs = {
        "B0": [dict(start=10, end=14, support_start=9, support_end=15),
               dict(start=30, end=34, support_start=30, support_end=34)],
        "B1": [dict(start=10, end=14, support_start=10, support_end=14)],
        "B2": [dict(start=20, end=24, support_start=19, support_end=25)],
        "B3": [], "B4": [],
    }
    events = [dict(id="r", kind="relation", start=10, end=16, eligible_start=10, eligible_end=16),
              dict(id="u", kind="univariate", start=30, end=36)]
    out = m.account(cs, events, (0, 40), [(0, 10), (16, 30), (36, 40)], slots=16, univariate_min_overlap=1)
    assert out["events"][0]["hits"] == {"B0": False, "B1": True, "B2": False, "B3": False, "B4": False}
    assert out["events"][0]["gained_vs_B0"]["B1"] is True
    assert out["events"][1]["lost_vs_B0"]["B0"] is False
    assert out["events"][1]["hits"]["B0"] is True
    assert len(out["uncredited_boundary_candidates"]["B0"]) == 1


def test_partial_univariate_overlap_credits_support_within_test():
    events=[{"id":"u","kind":"univariate","start":100,"end":140}]
    candidates={"B0":[{"start":60,"end":116,"support_start":10,"support_end":180}],"B2":[]}
    result=m.account(candidates,events,(0,200),[(0,100),(140,200)],univariate_min_overlap=16)
    assert result["events"][0]["hits"]["B0"] is True


def test_slot_limit_sham_false_rate_and_native_clipping_preserve_source():
    rows = [dict(start=0, end=2, support_start=0, support_end=2, sham=True)]
    rows += [dict(start=2*i, end=2*i+1, support_start=2*i, support_end=2*i+1) for i in range(1, 18)]
    out = m.account({"B0": rows, "B1": rows, "B2": rows, "B3": rows, "B4": rows},
                   [], (0, 40), [(0, 40)], slots=16,
                   native_intervals=[dict(channel=0, start=-2, end=4), dict(channel=1, start=40, end=42)])
    assert out["sham_overlaps"]["B0"] == 1
    assert out["normal_false_proposals_per_1000"]["B0"] == 400
    assert len(out["uncredited_boundary_candidates"]["B0"]) == 0
    assert out["native_intervals_clipped"] == [dict(channel=0, start=0, end=4, original_start=-2, original_end=4)]
    assert out["native_intervals_original"][0]["start"] == -2
