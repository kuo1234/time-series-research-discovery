"""Signal-only numeric mocks and opaque header rejection; no anomaly GT."""
import hashlib
from pathlib import Path
from unittest import mock
import numpy as np
import pytest
from gx_geometry import no_gt_provenance_audit as a


def write_signal(path,header='timestamp,value'):
    path.write_text(header+'\n'+''.join(f'{i},{i*i+1}\n' for i in range(28)))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_signal_hash_length_and_normalized_digest_only(tmp_path):
    p=tmp_path/'signal.csv';sha=write_signal(p)
    result=a.signal_audit(p,sha,28,lambda x:np.arange(28,dtype=float)/27)
    assert result['sha256']==sha and result['length']==28 and result['normalized_dtype']=='<f8'
    assert result['normalized_sha256']==hashlib.sha256((np.arange(28,dtype='<f8')/27).tobytes()).hexdigest()
    assert 'values' not in result and 'timestamps' not in result


def test_extra_header_stops_before_body_hash_or_normalization(tmp_path):
    p=tmp_path/'bad.csv';p.write_text('timestamp,value,FORBIDDEN_EXTRA_FIELD\nOPAQUE_BODY_NOT_READ\n')
    with mock.patch.object(a,'sha_file',side_effect=AssertionError('must not hash body')):
        with pytest.raises(a.Blocked,match='HEADER'):a.signal_audit(p,'a'*64,28,lambda _:None)


@pytest.mark.parametrize('fault',['hash','length','timestamp','nonfinite'])
def test_signal_mismatch_stop_without_repair(tmp_path,fault):
    p=tmp_path/'signal.csv';sha=write_signal(p)
    if fault=='hash':sha='0'*64
    if fault=='timestamp':p.write_text('timestamp,value\n1,2\n0,3\n');sha=a.sha_file(p)
    if fault=='nonfinite':p.write_text('timestamp,value\n0,nan\n');sha=a.sha_file(p)
    with pytest.raises(a.Blocked):a.signal_audit(p,sha,27 if fault=='length' else 28,lambda _:np.ones(28))


def test_checkpoint_is_bytes_only_and_strict(tmp_path):
    p=tmp_path/'checkpoint';p.write_bytes(b'opaque binary mock')
    out=a.checkpoint_audit(p,a.sha_file(p),len(p.read_bytes()))
    assert out['tensor_deserialization'] is False
    with pytest.raises(a.Blocked,match='SIZE'):a.checkpoint_audit(p,'0'*64,1)
    with pytest.raises(a.Blocked,match='SHA'):a.checkpoint_audit(p,'0'*64,p.stat().st_size)


def test_missing_receipt_preserves_blocked_with_no_fallback(tmp_path):
    out=a.audit(tmp_path,'UNIT_TEST_ONLY','a'*64)
    assert out['status']=='BLOCKED_PROVENANCE' and out['failed_stage']=='existing_receipts'
    assert out['subjects']=={} and out['checkpoint'] is None and out['model_forwards']==0
