import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('o2b_fetch', Path(__file__).parents[1]/'tools/o2b_fetch_ecl.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_full_download_response_is_rejected_before_reading(monkeypatch, tmp_path):
    class Response:
        status = 200
        headers = {}
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self, limit): raise AssertionError('must not read full response')
    monkeypatch.setattr(m.urllib.request, 'urlopen', lambda *args, **kw: Response())
    with pytest.raises(RuntimeError, match='honor bounded'):
        m.fetch(tmp_path)
    assert not (tmp_path/'ecl_prefix.csv').exists()


def test_only_declared_rows_are_saved_with_source_hash(monkeypatch, tmp_path):
    import hashlib
    import json
    header = ','.join(['date'] + [str(i) for i in range(321)]) + '\n'
    row = '2016-01-01 00:00:00,' + ','.join(['1']*321) + '\n'
    prefix = (header + row*(m.ROWS+2)).encode()
    class Response:
        status = 206
        headers = {'Content-Range': f'bytes 0-{len(prefix)-1}/9999999'}
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self, limit):
            assert limit == m.LIMIT+1
            return prefix
    monkeypatch.setattr(m.urllib.request, 'urlopen', lambda *args, **kw: Response())
    m.fetch(tmp_path)
    data = (tmp_path/'ecl_prefix.csv').read_bytes()
    meta = json.loads((tmp_path/'acquisition.json').read_text())
    assert len(data.splitlines()) == m.ROWS+1
    assert meta['selected_sha256'] == hashlib.sha256(data).hexdigest()
