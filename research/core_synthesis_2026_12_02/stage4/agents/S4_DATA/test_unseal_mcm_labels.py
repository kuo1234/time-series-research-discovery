#!/usr/bin/env python3
"""Synthetic-only alignment test for unseal_mcm_labels.py."""
from __future__ import annotations

import csv
import hashlib
import io
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from unseal_mcm_labels import run_unseal


class SyntheticMCMUnsealTest(unittest.TestCase):
    def test_label_rows_align_with_value_only_rows(self) -> None:
        member_name = "synthetic/data/demo/demo.csv"
        source_bytes = (
            b"Timestamp,Value,Label\n"
            b"t0,10,0\n"
            b't1,"20,000","1"\n'
            b"t2,30,0\n"
        )
        values_bytes = b'Timestamp\tValue\nt0\t10\nt1\t"20,000"\nt2\t30\n'
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive_path = root / "synthetic.zip"
            values_root = root / "values"
            value_path = values_root / "values/mcm/demo.tsv"
            value_path.parent.mkdir(parents=True)
            value_path.write_bytes(values_bytes)
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr(member_name, source_bytes)

            row = {
                "dataset": "Microsoft Cloud Monitoring",
                "source_path": member_name,
                "series_id": "MCM::demo::demo.csv",
                "group_id": "MCM_DOMAIN::demo",
                "domain": "demo",
                "length": "3",
                "source_file_sha256": hashlib.sha256(source_bytes).hexdigest(),
                "values_path": "values/mcm/demo.tsv",
                "values_file_sha256": hashlib.sha256(values_bytes).hexdigest(),
            }
            output = root / "unsealed_mcm"
            file_count, _, _ = run_unseal(
                archive_path=archive_path,
                series_rows=[row],
                values_root=values_root,
                output_dir=output,
                expected_series_count=1,
            )
            self.assertEqual(file_count, 3)

            with (output / "mcm_domain_map.csv").open(
                "r", encoding="utf-8", newline=""
            ) as stream:
                mapping = next(csv.DictReader(stream))
            self.assertEqual(mapping["domain"], "demo")
            self.assertEqual(mapping["point_count"], "3")

            with np.load(output / mapping["label_npz"], allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["label"], np.asarray([0, 1, 0], dtype=np.uint8))
                self.assertEqual(str(saved["series_id"].item()), "MCM::demo::demo.csv")


if __name__ == "__main__":
    unittest.main()
