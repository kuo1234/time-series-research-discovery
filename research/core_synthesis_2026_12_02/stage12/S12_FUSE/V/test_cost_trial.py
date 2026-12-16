import csv
import tempfile
import unittest
from pathlib import Path

from cost_trial import select_longest


class SelectLongestTests(unittest.TestCase):
    def test_selects_unique_e0_series_by_length_without_using_result_columns(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "series.csv"
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("id", "group", "E", "system", "T", "hits"))
                writer.writerows((
                    ("e0-short", "g1", "0", "B0", 100, "1"),
                    ("e0-long", "g2", "0", "B0", 500, "0"),
                    ("e0-long", "g2", "0", "W6", 500, "1"),
                    ("e1-long", "g3", "1", "B0", 900, "99"),
                    ("e0-tie-b", "g4", "0", "B0", 500, "99"),
                    ("e0-tie-a", "g5", "0", "B0", 500, "0"),
                ))

            self.assertEqual(
                select_longest(path, n=3),
                [("e0-long", 500), ("e0-tie-a", 500), ("e0-tie-b", 500)],
            )

    def test_rejects_inconsistent_duplicate_lengths(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "series.csv"
            path.write_text("id,E,T\nsame,0,10\nsame,0,11\n")
            with self.assertRaisesRegex(ValueError, "inconsistent T"):
                select_longest(path)


if __name__ == "__main__":
    unittest.main()
