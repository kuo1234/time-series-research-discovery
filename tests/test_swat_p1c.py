import unittest
import tempfile
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from tools.swat_p1c import grid, equal_block_grid, event_spans, coverage,verify_locked_inputs,sha,audit


class ProtocolTests(unittest.TestCase):
    def test_existing_audit_marker_rejects_second_attempt(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'audit_started.json').write_text('{}')
            with patch('tools.swat_p1c.OUT',root):
                with self.assertRaises(FileExistsError):audit()

    def test_changed_raw_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);out=root/'out';out.mkdir();(out/'scratch').mkdir()
            (out/'protocol.json').write_text('{}')
            data={'row_count':1,'numeric_path':str(out/'scratch/a.npy'),
                  'timestamps_path':str(out/'scratch/a.npy'),'label_refs_path':str(out/'scratch/a.npy')}
            (out/'normal_parse.json').write_text(json.dumps(data))
            raw=root/'experiments/swat_kaggle/inputs';raw.mkdir(parents=True)
            (raw/'SWaT_Dataset_Normal_v1.xlsx').write_bytes(b'changed')
            m={'protocol_sha256':sha(out/'protocol.json'),'parse_summary_sha256':{'normal':sha(out/'normal_parse.json')},
               'row_counts':{'normal':1},'scratch_sha256':{'a.npy':'irrelevant'},'source_sha256':{'normal':'wrong'}}
            with patch('tools.swat_p1c.OUT',out),patch('tools.swat_p1c.ROOT',root):
                with self.assertRaisesRegex(ValueError,'Raw source changed'):verify_locked_inputs(m)

    def test_changed_parse_summary_is_rejected_before_raw_access(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'protocol.json').write_text('{}')
            (root/'normal_parse.json').write_text('{"tampered":true}')
            m={'protocol_sha256':sha(root/'protocol.json'),'parse_summary_sha256':{'normal':'wrong'}}
            with patch('tools.swat_p1c.OUT',root):
                with self.assertRaisesRegex(ValueError,'Parse summary changed'):
                    verify_locked_inputs(m)

    def test_grid_does_not_cross_gap(self):
        ts=np.r_[np.arange(300),np.arange(400,700)]
        self.assertEqual(grid(ts),[0,56,300,356])

    def test_event_is_not_truncated_at_half_boundary(self):
        ts=np.arange(1000)
        spans=event_spans(np.r_[np.zeros(300),np.ones(600),np.zeros(100)],ts)
        self.assertEqual(spans,[(300,900)])
        # Complete long event cannot be made shorter by the sampled horizon.
        self.assertEqual(coverage([(0,3000)], [0],224)['eligible_event_ids'],[])

    def test_blocks_cover_whole_horizon_without_crossing(self):
        ts=np.arange(20000)
        blocks=equal_block_grid(ts)
        self.assertEqual(len(blocks),4)
        for block in blocks:
            self.assertEqual(len(block['sampled_starts']),24)
            for s in block['sampled_starts']:
                self.assertGreaterEqual(ts[s],block['time_start'])
                self.assertLess(ts[s+223],block['time_end'])


if __name__=='__main__': unittest.main()
