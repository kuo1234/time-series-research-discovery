import csv
import os
import tempfile
import unittest
from pathlib import Path

from cost_trial import output_path, select_longest


class SelectLongestTests(unittest.TestCase):
    def test_selects_longest_metadata_rows_with_deterministic_tie_break(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "series.csv"
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("id", "T", "train_end"))
                writer.writerows((
                    ("short", 100, 10),
                    ("long", 500, 50),
                    ("tie-b", 500, 40),
                    ("tie-a", 500, 30),
                ))

            self.assertEqual(
                select_longest(path, n=3),
                [("long", 500, 50), ("tie-a", 500, 30), ("tie-b", 500, 40)],
            )

    def test_rejects_inconsistent_duplicate_lengths(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "series.csv"
            path.write_text("id,T,train_end\nsame,10,1\nsame,11,1\n")
            with self.assertRaisesRegex(ValueError, "inconsistent metadata"):
                select_longest(path)

    def test_rejects_any_non_metadata_columns(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "series.csv"
            path.write_text("id,T,train_end,label\ns,10,1,0\n")
            with self.assertRaisesRegex(ValueError, "only id, T, train_end"):
                select_longest(path)

    def test_output_path_survives_a_later_working_directory_change(self):
        original_cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as temp:
            try:
                os.chdir(temp)
                resolved = output_path("cost-output")
                self.assertTrue(resolved.is_absolute())
                os.chdir(original_cwd)
                self.assertEqual(resolved, Path(temp).resolve() / "cost-output")
            finally:
                os.chdir(original_cwd)


if __name__ == "__main__":
    unittest.main()
