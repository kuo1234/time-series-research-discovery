import numpy as np
import pandas as pd

from evaluate import real_metrics, summarize
from interaction import arms
from probe import core, fragments, with_fusion


def test_real_slice_uses_event_id_and_unique_scored_rows():
    score = np.arange(110, dtype=float)
    mask = np.zeros(110, bool)
    mask[10:19] = mask[23:80] = True
    meta = {"events_by_original_id": [fragments(mask), [[90, 92]]]}
    r = real_metrics(meta, score)
    assert "ap_gt64" in r and "ap_le4" in r and "ap_5to64" not in r
    assert real_metrics({"events_by_original_id": [[]]}, score) is None


def test_fixed_fusion_does_not_modify_anchor_or_move_local_control_unintentionally():
    x = np.arange(1440, dtype=float)
    base = {"BASE_LMP": x, "BASE_P": x[::-1]}
    base.update({a: x + 10 for a in ("HAAR", "DILATED", "FIR", "DIFF1", "ROLL32", "RAWZN32")})
    r = with_fusion(base)
    assert r["BASE_LMP"] is x and r["BASE_P"] is base["BASE_P"]
    np.testing.assert_array_equal(r["LMP_HAAR"], r["LMP_FIR"])
    assert not np.array_equal(r["LMP_HAAR"], r["LMP_HAAR_SHIFT"])


def test_pairing_averages_within_base_first():
    rows = [dict(kind_c="N0", label_kind="normal", unit=unit, condition=cond, arm=arm,
                 **{"far_point@0.01": value if arm == "HAAR" else 0})
            for unit, cond, value in (("A", "N0", .2), ("A", "N1", 0), ("B", "N0", .6))
            for arm in ("HAAR", "FIR")]
    _, pairs, units = summarize(pd.DataFrame(rows), "dev")
    assert len(pairs) == 1 and pairs[0]["n"] == 2 and pairs[0]["n_conditions"] == 3
    assert np.isclose(pairs[0]["mean"], .35)
    assert {u["unit"]: u["delta"] for u in units} == {"A": .1, "B": .6}


def test_interaction_equals_anchor_inside_sustained_visual_support():
    rng = np.random.default_rng(98)
    lmp, haar = rng.normal(size=(2, 1440))
    lmp[500:630] = 10
    result = arms(lmp, haar, haar)
    n = core.robust_z(lmp)
    np.testing.assert_array_equal(result["GATED_HAAR"][530:600], n[530:600])
    assert np.all(result["GATED_HAAR"] >= n)
    assert np.all(result["GATED_HAAR"] <= result["POS_HAAR"])
    np.testing.assert_array_equal(result["GATED_HAAR"], result["GATED_FIR"])
