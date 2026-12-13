import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import vlm_loop as vl  # noqa: E402


def test_p_normal_from_logprobs():
    top = [{"token": "B", "logprob": math.log(0.6)}, {"token": " A", "logprob": math.log(0.2)},
           {"token": "C", "logprob": math.log(0.1)}]
    assert abs(vl.p_normal_from_top_logprobs(top) - 0.75) < 1e-9
    assert vl.p_normal_from_top_logprobs([{"token": "x", "logprob": 0.0}]) is None


def test_request_shape():
    r = vl.build_pointwise_request("m", [{"type": "text", "text": "hi"}])
    assert r["max_tokens"] == 1 and r["logprobs"] and r["top_logprobs"] == 5
    assert r["temperature"] == 0


def test_novelty_gate():
    mem = np.eye(4)[:2]
    cand = np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0]])
    assert vl.novelty_gate(cand, mem, pool_nn_median=0.5).tolist() == [False, True]


def test_select_admissions_and_split():
    assert vl.select_admissions({"c1": .95, "c2": .5, "c3": None}, .9) == ["c1"]
    a, b = vl.temporal_split(1000)
    assert a == slice(0, 500) and b == slice(500, 1000)


def test_recall_at_budget():
    s = np.zeros(2000)
    s[300:340] = 5
    s[1500:1520] = 3
    assert vl.event_recall_at_budget(s, [(300, 340), (1500, 1520)], budget=3) == 1.0  # NMS 120 < 窗長 240：同一事件可吃掉兩格預算（與 S8 相同）
    assert vl.event_recall_at_budget(s, [(300, 340), (1500, 1520)], budget=1) == 0.5


def test_l1_is_null_on_second_half_dot_counterexample():
    # Dot 在 #114 的合成反例：前段 480 個 0、遮罩只開前 240 點；後段 [4,3,3]x80 接 [30,1,0,1,0,1]x40
    first = np.zeros(480)
    second = np.concatenate([np.tile([4, 3, 3], 80), np.tile([30, 1, 0, 1, 0, 1], 40)]).astype(float)
    s = np.concatenate([first, second]) + np.arange(960) * 1e-6
    cut = 480
    mask = np.zeros(960, bool)
    mask[:240] = True
    ev = [(900, 901)]
    b0 = vl.posthalf_recall(s, ev, cut, budget=1)
    for p in (np.zeros(960), np.ones(960)):
        out = vl.fuse_rank(s, p, mask, cut)
        assert np.array_equal(out[cut:], s[cut:])
        assert vl.posthalf_recall(out, ev, cut, budget=1) == b0



def test_purge_and_reinforce():
    starts = np.arange(0, 1200, 60)
    refs = np.arange(len(starts))
    kept = vl.purge_refs(refs, starts, [(600, 640)])
    gone = set(refs) - set(kept)
    assert gone == {i for i, s in enumerate(starts) if s < 640 and s + 240 > 600}
    assert len(vl.reinforce_refs(np.array([0, 1, 2]), [1], copies=3)) == 5
    m = vl.fit_mask_excluding(5, [1, 3])
    assert m.tolist() == [True, False, True, False, True]


def test_flag_by_quantile_and_cut():
    p = {"c1": .9, "c2": .1, "c3": .5, "c4": None, "c5": .9}
    assert vl.flag_by_quantile(p, .2) == ["c1"]
    assert vl.flag_by_quantile(p, .5) == ["c1", "c5"]
    assert vl.flag_by_quantile({"x": None}) == []
    assert vl.crosses_cut([(100, 200), (490, 510)], 500)
    assert not vl.crosses_cut([(100, 200), (500, 510)], 500)


def test_posthoc_best_and_prompt_has_no_whole_series():
    assert vl.posthoc_best_option({"b": .1, "a": .1, "c": -.2}) == ("a", .1)
    assert "whole series" not in vl.SYSTEM_PROMPT_POINTWISE
