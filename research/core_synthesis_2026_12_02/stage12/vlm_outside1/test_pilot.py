import unittest
from pilot import design, select, decode


class PilotTests(unittest.TestCase):
    def test_separate_mothers(self):
        rows = list(design())
        self.assertEqual(len(rows), 16)
        self.assertEqual(len({(f, b) for f, b, v in rows}), 16)
        for i in (0, 1):
            for j in range(4):
                self.assertEqual({r[2] for r in rows if r[i] == j}, {"D0","D2","D3","D5"})

    def test_identical_window_reused_and_order_retained(self):
        pool = {"RAW": [5, 70, 180+4, 244, 320], "AGREE": [70, 6, 185, 310, 380]}
        arms, unique = select(pool, 480, [[100, 105]])
        self.assertEqual(arms["RAW"], [5, 70, 184, 244])
        self.assertEqual(arms["AGREE"], [70, 6, 185, 310])
        self.assertEqual(unique, [5, 6, 70, 184, 185, 244, 310])

    def test_reject_bad_window(self):
        for q in ([1], [59], [62, 67], [104], [478]):
            with self.assertRaises(ValueError):
                select({"RAW": q, "AGREE": q}, 480, [[100, 105]])

    def test_reversed_letters_and_abstention(self):
        self.assertEqual(decode(62, "A", "E"), 60)
        self.assertEqual(decode(62, "D", "B"), 63)
        self.assertEqual(decode(62, "C", "C"), 62)
        for answers in [("A","A"), ("N","C"), ("N","N")]:
            self.assertIsNone(decode(62, *answers))
        for bad in ["", "AB", "?", None]:
            with self.assertRaises(ValueError):
                decode(62, bad, "E")
