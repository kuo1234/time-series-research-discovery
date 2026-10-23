import copy
import unittest

import numpy as np

from tools.swat_p2_numeric import fit_score


def fixture():
    rng = np.random.default_rng(81)
    n = 2400
    fit = rng.normal(size=n)
    lit = np.zeros(n)
    for i in range(1, n):
        lit[i] = lit[i - 1] + 0.35 * fit[i] + rng.normal(scale=0.05)
    normal = np.column_stack([fit, lit])
    attack = normal.copy()
    attack[:, 1] += np.sin(np.arange(n) / 13)
    ts = np.arange(n, dtype=np.int64)
    cases = [
        {"case_id": f"P{i:02}", "kind": "positive" if i % 2 else "negative",
         "start": 1200 + i * 224, "end": 1424 + i * 224}
        for i in range(1, 5)
    ]
    manifest = {
        "pair": ["FIT101", "LIT101"],
        "normal_fit_calibration_rows": [[0, 1000], [1000, 1400]],
        "calibration_starts": [1000, 1024],
        "case_index": {"cases": cases},
    }
    return normal, attack, ts, ts.copy(), manifest


class P2NumericTests(unittest.TestCase):
    def test_selects_contemporaneous_fit_lag_and_scores_215_predictions(self):
        normal, attack, nts, ats, manifest = fixture()
        out = fit_score(normal, attack, nts, ats, manifest)
        self.assertEqual(out["chosen_lag"], 0)
        self.assertEqual(len(out["case_scores"]["ARX"]), 4)
        self.assertEqual(len(out["normal_case_scores"]["ARX"]), 2)
        self.assertEqual(len(out["attack_case_scores"]["ARX"]), 2)
        self.assertEqual(len(out["normal_calibration_scores"]["ARX"]), 2)
        self.assertEqual(out["window_score_points"], 215)
        self.assertEqual(out["warm_context_points"], 9)
        self.assertTrue(np.isfinite(out["normal_case_scores"]["ARX"]).all())

    def test_case_scoring_does_not_read_outside_its_224_point_window(self):
        normal, attack, nts, ats, manifest = fixture()
        first = fit_score(normal, attack, nts, ats, manifest)
        altered = attack.copy()
        start = manifest["case_index"]["cases"][0]["start"]
        end = manifest["case_index"]["cases"][0]["end"]
        altered[start - 1, :] += 1e6
        altered[end, :] -= 1e6
        second = fit_score(normal, altered, nts, ats, manifest)
        self.assertEqual(first["attack_case_scores"]["ARX"][0], second["attack_case_scores"]["ARX"][0])

    def test_result_hashes_are_deterministic(self):
        args = fixture()
        a = fit_score(*args)
        b = fit_score(*args)
        self.assertEqual(a["parameter_sha256"], b["parameter_sha256"])
        self.assertEqual(a["score_sha256"], b["score_sha256"])

    def test_negative_case_is_from_attack_period_not_normal_training(self):
        normal,attack,nts,ats,m=fixture()
        first=fit_score(normal,attack,nts,ats,m)
        negative=next(c for c in m['case_index']['cases'] if c['kind']=='negative')
        changed=attack.copy();s=negative['start'];changed[s:s+224,1]+=np.arange(224)*100
        second=fit_score(normal,changed,nts,ats,m)
        i=m['case_index']['cases'].index(negative)
        self.assertNotEqual(first['case_scores']['ARX'][i],second['case_scores']['ARX'][i])


if __name__ == "__main__":
    unittest.main()
