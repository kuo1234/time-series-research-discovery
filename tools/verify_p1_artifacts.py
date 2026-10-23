"""Offline readback of the frozen P1 artifacts; no scoring or network calls."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from tools.p1_preflight import transformation_cases, render_joint, window_starts


def verify():
    root = Path(__file__).resolve().parents[1]
    run = root / 'experiments/frozen_clip_p1/run'
    manifest = json.loads((run/'frozen_manifest.json').read_text())
    digest = manifest.pop('manifest_sha256')
    canonical = json.dumps(manifest, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    assert hashlib.sha256(canonical).hexdigest() == digest
    assert hashlib.sha256((root/'tools/p1_preflight.py').read_bytes()).hexdigest() == manifest['code_protocol_sha256']
    assert hashlib.sha256((root/'experiments/frozen_clip_p1/pre_execution_protocol.md').read_bytes()).hexdigest() == manifest['p1_protocol_sha256']
    for start in manifest['reference_starts']:
        assert 0 <= start and start + 224 <= manifest['split']['fit_rows'][1]
    for start in manifest['calibration_starts']:
        assert manifest['split']['calibration_rows'][0] <= start
        assert start + 224 <= manifest['split']['calibration_rows'][1]
    complete = json.loads((run/'diagnostics_complete.json').read_text())
    for name, expected in complete['image_sha256'].items():
        path = run/'diagnostics'/name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
        with Image.open(path) as im:
            assert im.size == (224,224) and im.mode == 'RGB'
    for i in range(4):
        joint = Image.open(run/f'diagnostics/ref{i:02d}_joint.png')
        for panel, letter in enumerate('ab'):
            half = Image.open(run/f'diagnostics/ref{i:02d}_half_{letter}.png')
            box = (0,112*panel,224,112*(panel+1))
            assert joint.crop(box).tobytes() == half.crop(box).tobytes()
    a = np.sin(np.arange(224)*2*np.pi/64)
    b = np.cos(np.arange(224)*2*np.pi/64)
    cases = transformation_cases(a,b)
    assert np.isnan(cases['prescribed_lag_16'][1][:16]).all()
    assert np.array_equal(cases['prescribed_lag_16'][1][16:], b[:-16])
    assert np.array_equal(cases['phase_order'][1], b[::-1])
    base, _ = render_joint(a,b,'34','35')
    swapped, meta = render_joint(*cases['label_swap'],'35','34')
    assert base.tobytes() == swapped.tobytes() and meta['panels'][0]['channel'] == '35'
    equal, _ = render_joint(*cases['equal'])
    assert equal.crop((0,0,224,112)).tobytes() == equal.crop((0,112,224,224)).tobytes()
    spans = json.loads((run/'audit.json').read_text())['full_event_spans_point_index_half_open']
    n = manifest['inputs']['test_shape'][0]
    starts = window_starts(n)
    def eligible(span):
        for s in starts:
            overlap = max(0,min(s+224,span[1])-max(s,span[0]))
            if overlap/(224+span[1]-span[0]-overlap) >= .1:
                return True
        return False
    numeric = {}
    for name in ('train','test'):
        x = np.loadtxt(run/f'{name}.txt',delimiter=',')
        numeric[name] = {'shape':list(x.shape),'nonfinite_counts': (~np.isfinite(x)).sum(0).tolist(),
                         'constant_channels':np.flatnonzero(np.ptp(x,axis=0)==0).tolist()}
    result = {'manifest_sha256':digest,'artifact_hash_and_geometry_checks':'PASS',
              'diagnostic_images':len(complete['image_sha256']), 'full_test_events':len(spans),
              'full_test_windows':len(starts),'full_test_eligible_events_iou_0_1':sum(map(eligible,spans)),
              'full_test_uncovered_tail_points': n-(starts[-1]+224), 'numeric_audit':numeric,
              'scope':'offline artifact readback, no encoder sensitivity or detector performance claim'}
    (run/'artifact_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='numeric_audit'}))


if __name__ == '__main__':
    verify()
