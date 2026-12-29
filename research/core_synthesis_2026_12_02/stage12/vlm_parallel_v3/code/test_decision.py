"""Interface tests with fabricated replies. Run with python3 test_decision.py."""
import json
import unittest
from itertools import permutations

from decision import decide, parse


def reply(letter):
    return json.dumps({"answer": letter})


class DecodeTests(unittest.TestCase):
    def test_blind_rows(self):
        for permutation in permutations("Q12"):
            layout = "".join(permutation)
            pair = lambda x: "".join(k for k, v in zip("ABC", x) if v != "Q")
            first, second = pair(layout), pair(layout[1:] + layout[:1])
            self.assertEqual(decide("R3", reply(first), reply(second), layout), ("12", 1))
            self.assertEqual(decide("R3", reply(first), reply(first), layout), ("disagree", 0))
        self.assertEqual(decide("R3", reply("ALL"), reply("ALL"), "Q12"), ("ALL", -1))
        self.assertEqual(decide("R3", reply("AB"), reply("AC"), "Q12")[1], 0)

    def test_all_slots(self):
        for permutation in permutations("ABCDE"):
            layout = "".join(permutation)
            for i, mark in enumerate(layout):
                other = layout[(i + 2) % 5]
                self.assertEqual(decide("L3", reply(mark), reply(other), layout), ("slot", i))
                self.assertIsNone(decide("L3", reply(mark), reply(mark), layout)[1])
        self.assertIsNone(decide("L3", reply("NONE"), reply("NONE"), "ABCDE")[1])

    def test_mirror(self):
        for a, b, status, action in (("LEFT", "RIGHT", "LEFT", 0), ("JOINED", "JOINED", "JOINED", 0),
                                      ("TWO", "TWO", "TWO", 1), ("TWO", "JOINED", "disagree", 0)):
            self.assertEqual(decide("G3", reply(a), reply(b)), (status, action))

    def test_fallback(self):
        for raw in ('{"answer":"ALL","answer":"AB"}', '{}', '["ALL"]', '{"answer":true}',
                    '{"answer":"AB","x":0}', reply("ALL") + " text", reply("two")):
            self.assertEqual(parse("R3", raw), ("invalid", None))
        self.assertEqual(decide("G3", reply("TWO"), None)[1], 0)
        self.assertIsNone(decide("L3", reply("UNSURE"), reply("B"), "EDCBA")[1])
        with self.assertRaises(ValueError):
            decide("R3", reply("ALL"), reply("ALL"), "QQ1")


if __name__ == "__main__":
    unittest.main()
