import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from tools.swat_p2_freeze import verify_reviewed_inputs


class AnchorTests(unittest.TestCase):
    def test_incomplete_and_empty_anchor_rejected(self):
        for hashes in [{},{'experiments/swat_p1d/result.json':'x'}]:
            with tempfile.TemporaryDirectory() as d:
                p=Path(d)
                (p/'reviewed_p1d_inputs.json').write_text(json.dumps({'reviewed_commit':'1809e4897437224725c208e56e9b5dd49d251013','sha256':hashes}))
                with patch('tools.swat_p2_freeze.OUT',p):
                    with self.assertRaisesRegex(ValueError,'key set is incomplete'):verify_reviewed_inputs()


if __name__=='__main__':unittest.main()
