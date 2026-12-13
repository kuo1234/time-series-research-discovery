from __future__ import annotations

import unittest
from unittest.mock import patch

import run_w2q_rss_guard as rss_guard


class RssGuardTests(unittest.TestCase):
    def test_rss_read_treats_process_lookup_race_as_process_exit(self):
        with patch.object(rss_guard.Path, "read_text", side_effect=ProcessLookupError):
            self.assertIsNone(rss_guard._rss_mib(12345))

    def test_process_group_scan_skips_process_that_exits_during_stat_read(self):
        class GoneStat:
            def read_text(self):
                raise ProcessLookupError

        class ProcEntry:
            name = "12345"

            def __truediv__(self, _name):
                return GoneStat()

        class ProcRoot:
            def iterdir(self):
                return [ProcEntry()]

        with patch.object(rss_guard, "Path", return_value=ProcRoot()):
            self.assertIsNone(rss_guard._process_group_rss_mib(67890))


if __name__ == "__main__":
    unittest.main()
