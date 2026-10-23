from pathlib import Path
import importlib.util
import numpy as np
import os
import pytest

P = Path(__file__).parents[1] / 'experiments/vlm4ts_g0/provenance.py'
spec = importlib.util.spec_from_file_location('vlm4ts_provenance', P)
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


def test_candidate_nominally_in_event_has_image_support_outside_guarded_event():
    windows = p.image_windows(2048, 224, 56)
    event = p.guarded_event(512, 448, 64)
    candidate = p.Support(576, 800)
    assert event.start <= candidate.start and candidate.end <= event.end
    support = p.candidate_support(candidate.start, candidate.end-candidate.start, windows)
    assert support.start < event.start
    assert support.end > event.end


def test_native_score_to_interval_fixture_preserves_half_open_bounds():
    # Fixture for the pinned get_intervals convention; no checkpoint or model.
    got = p.interval_starts(np.array([0., 2., 3., 0., 4., 0.]), 1.)
    assert got == [(1, 3), (4, 5)]


def test_actual_pinned_stitch_and_native_interval_path():
    root=os.environ.get('VLM4TS_OFFICIAL_ROOT')
    if not root:
        pytest.skip('Set VLM4TS_OFFICIAL_ROOT to pinned upstream checkout')
    tap=p.official_dependency_tap(root)
    assert tap['neighbor_start']==448
    assert tap['candidate_delta']>0
    assert tap['native_empty']==[]
    assert tap['native_perturbed']
    for start in (0, 576, 1568):
        observed=p.observed_candidate_support(root,2048,start)
        conservative=p.candidate_support(start,224,p.image_windows(2048,224,56))
        assert conservative.start<=observed.start
        assert conservative.end>=observed.end
