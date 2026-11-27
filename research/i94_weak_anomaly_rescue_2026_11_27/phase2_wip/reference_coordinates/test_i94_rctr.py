from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "phase1/eval_fixture"))
import i94_rctr as rctr


def test_forced_trust_requires_one_flag_per_view():
    x = np.sin(np.arange(1440) / 23)
    with pytest.raises(ValueError, match="one flag per view"):
        rctr.select_trusted(x, forced=np.ones(22, bool))


def test_forced_trust_refits_on_short_override():
    x = np.sin(np.arange(1440) / 23)
    forced = np.zeros(len(rctr.starts(len(x))), bool)
    forced[:3] = True
    result = rctr.select_trusted(x, forced=forced)
    np.testing.assert_array_equal(result["trust"], forced)
    t = np.arange(len(x))
    expected = np.polyval(np.polyfit(t[:360], x[:360], 1), t)
    np.testing.assert_allclose(result["line"], expected)


def test_score_images_validates_stitched_length_from_views():
    scorer = rctr.RCTRScorer.__new__(rctr.RCTRScorer)
    scorer.stats = {"t_score": 0, "n_series": 0}
    scorer.encode = lambda imgs: imgs
    scorer.score_P = lambda *args: {"M0": np.zeros(360)}
    result = scorer.score_images([None] * 3)
    assert result["M0"].shape == (360,)
