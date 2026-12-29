"""Check the acceptance logic with fabricated categorical answers only."""
import unittest

from probe_gate import CASES, evaluate


def sample(stage, task):
    order = {"R3": "Q12", "L3": "ABCDE", "G3": ""}[task]
    for f in range(4):
        for b in range(4 if stage == "PILOT" else 16):
            for case in CASES[task]:
                if case == "blank":
                    x, y = "UNSURE", "UNSURE"
                elif task == "R3":
                    x, y = {"111": ("ALL", "ALL"), "000": ("ALL", "ALL"),
                            "100": ("BC", "AB"), "011": ("BC", "AB"),
                            "110": ("AB", "AC"), "010": ("AC", "BC")}[case]
                elif task == "G3":
                    x = y = ("TWO" if case.startswith("two") else
                             "JOINED" if case.startswith("joined") else "NEITHER")
                elif case.startswith("s"):
                    slot = int(case[1])
                    x, y = order[slot], order[(slot + 2) % 5]
                else:
                    x = y = "NONE"
                yield dict(stage=stage, task=task, family=f, base=b, case=case, order=order,
                           first=x, second=y)


class GateTests(unittest.TestCase):
    def test_good_and_constant(self):
        for stage in ("PILOT", "LOCK"):
            for task, fixed in (("R3", "ALL"), ("L3", "C"), ("G3", "TWO")):
                data = list(sample(stage, task))
                self.assertEqual(evaluate(data, stage, task)["decision"], "PASS_" + stage)
                for row in data:
                    row.update(first=fixed, second=fixed)
                self.assertEqual(evaluate(data, stage, task)["decision"], "STOP_" + stage)

    def test_integrity(self):
        data = list(sample("PILOT", "L3"))
        for bad in (data[1:], data + [data[0]], data + [dict(data[0], stage="LOCK")]):
            with self.assertRaises(ValueError):
                evaluate(bad, "PILOT", "L3")
        for row in data[:3]:
            row["first"] = "!TRANSPORT"
        self.assertFalse(evaluate(data, "PILOT", "L3")["checks"]["technical"]["passed"])


if __name__ == "__main__":
    unittest.main()
