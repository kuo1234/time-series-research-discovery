"""Public checks, including semantic mutations with otherwise valid CSV."""
import csv
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_gpu as vg

ROOT = Path(__file__).resolve().parent
if len(sys.argv) == 2 and Path(sys.argv[1]).is_dir():
    ROOT = Path(sys.argv.pop())


class Verify(unittest.TestCase):
    def test_public(self):
        vg.verify(ROOT)

    def test_tamper(self):
        with (ROOT/"gpu_controls.csv").open(encoding="utf8", newline="") as f:
            rows = list(csv.DictReader(f))
        for policy, field in (("downgrade", "status"), ("rank", "wins"), ("visibility", "visible"),
                              ("third", "n"), ("phase_win", "ties"), ("contamination", "common"),
                              ("impossible", "fault_dropped"), ("all", "pass4")):
            with self.subTest(policy=policy, field=field):
                item = next(r for r in rows if r["policy"] == policy and
                            r["panel"] in ("holdout", "G2", "G2_old_holdout"))
                value = item[field]
                item[field] = "99999"
                with self.assertRaises((ValueError, AssertionError)):
                    vg.check_controls(rows)
                item[field] = value

    def test_order_and_cost(self):
        rows = vg.table(ROOT, "gpu_cost.csv")
        _, bills, valid = vg.check_controls(vg.table(ROOT, "gpu_controls.csv"))
        h = next(r for r in rows if r["panel"] == "holdout" and r["arm"] == "G1")
        for field, wrong in (("images", "84480"), ("lock", "0"*64), ("start", vg.LOCKED),
                             ("central_pairs", "0"), ("replay_diff", "1")):
            with self.subTest(field=field):
                value, h[field] = h[field], wrong
                with self.assertRaises(AssertionError):
                    vg.costs(rows, bills, valid)
                h[field] = value

    def test_duplicate_and_missing(self):
        rows = vg.table(ROOT, "gpu_controls.csv")
        with self.assertRaises(AssertionError):
            vg.check_controls(rows+[rows[0]])
        with self.assertRaises((AssertionError, KeyError)):
            vg.check_controls(rows[:-1])


if __name__ == "__main__":
    unittest.main()
