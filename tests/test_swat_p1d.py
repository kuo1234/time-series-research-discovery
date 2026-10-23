import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from tools.swat_p1d import canonical,verify_new_manifest,run


class IntegrityTests(unittest.TestCase):
    def test_one_shot_marker_rejects_second_run_before_label_access(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);(out/'manifest.json').write_text(json.dumps({'manifest_sha256':'locked'}))
            (out/'run_started.json').write_text('{}')
            with patch('tools.swat_p1d.OUT',out),patch('tools.swat_p1d.verify_new_manifest'),patch('tools.swat_p1d.load_context',return_value=({},{})),patch('tools.swat_stream.read_shared_strings') as reader:
                with self.assertRaises(FileExistsError):run()
                reader.assert_not_called()

    def test_tampered_contract_rejected_before_evaluation(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);(out/'label_contract.json').write_text('{}')
            m={'contract_sha256':'wrong','code_sha256':{},'p1c_artifact_sha256':{}}
            m['manifest_sha256']=hashlib.sha256(canonical(m)).hexdigest()
            with patch('tools.swat_p1d.OUT',out):
                with self.assertRaisesRegex(ValueError,'Label contract changed'):verify_new_manifest(m)

    def test_changed_p1c_artifacts_including_marker_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);(out/'label_contract.json').write_bytes(b'{}')
            m={'contract_sha256':hashlib.sha256(b'{}').hexdigest(),'code_sha256':{},'p1c_artifact_sha256':{'audit_started.json':'old'}}
            m['manifest_sha256']=hashlib.sha256(canonical(m)).hexdigest()
            with patch('tools.swat_p1d.OUT',out),patch('tools.swat_p1d.old_snapshot',return_value={'audit_started.json':'changed'}):
                with self.assertRaisesRegex(ValueError,'Old P1c artifact/marker changed'):verify_new_manifest(m)


if __name__=='__main__':unittest.main()
