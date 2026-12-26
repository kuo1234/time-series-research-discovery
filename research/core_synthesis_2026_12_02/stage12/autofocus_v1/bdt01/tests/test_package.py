"""Run python3 -IB test_package.py DIR from a trusted, initialized release.

Only the verifier relative to THIS script is trusted. DIR is data, never code.
All mutations are in memory or in a fresh temporary directory.
"""
import csv
import importlib.util
import io
from pathlib import Path
import stat
import sys
import tempfile
import warnings
import zipfile


def trusted_verifier():
    here = Path(__file__).resolve().parent
    base = here.parent if here.name == 'tests' else here
    spec = importlib.util.spec_from_file_location('trusted_verifier', base / 'verify_public.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rejected(check, reason):
    try:
        check()
    except ValueError as exc:
        if reason not in str(exc):
            raise AssertionError('expected ' + reason + ', got ' + str(exc)) from exc
    else:
        raise AssertionError('accepted: ' + reason)


def archive(files, extra=None, link=None):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            if name == link:
                info = zipfile.ZipInfo(name)
                info.create_system = 3
                info.external_attr = (stat.S_IFLNK | 0o777) << 16
                z.writestr(info, b'elsewhere')
            else:
                z.writestr(name, data)
        if extra is not None:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', UserWarning)
                z.writestr(extra, b'')
    return buf.getvalue()


def csv_bytes(rows):
    stream = io.StringIO(newline='')
    csv.writer(stream, lineterminator='\n').writerows(rows)
    return stream.getvalue().encode('utf-8')


def exercises(v, files):
    v.check_package(files)
    csv_name = next(n for n, s in v.SCHEMA.items() if n.endswith('.csv') and s['rows'])
    rows = list(csv.reader(io.StringIO(files[csv_name].decode('utf-8'), newline='')))

    def changed(name, data, reason, reseal=True):
        trial = dict(files)
        trial[name] = data
        if reseal:
            trial[v.SUMS] = ''.join(v.digest(content) + '  ' + n + '\n'
                                    for n, content in trial.items() if n != v.SUMS).encode()
        rejected(lambda: v.check_package(trial), reason)

    changed(csv_name, csv_bytes(rows[:-1]), 'row count')
    changed(csv_name, csv_bytes(rows + [rows[-1]]), 'duplicate CSV')
    changed(csv_name, csv_bytes([r[:-1] for r in rows]), 'schema mismatch')
    changed(csv_name, csv_bytes([rows[0] + ['file_id']] + [r + ['x'] for r in rows[1:]]),
            'schema mismatch')
    changed(csv_name, csv_bytes(rows + [[]]), 'row width')
    changed(v.SELF, b'raise SystemExit(0)\n', 'verifier differs')
    changed(csv_name, b'', 'member checksum', False)
    changed(v.SUMS, b'', 'coverage', False)
    changed(v.SUMS, (files[v.SUMS].splitlines()[0] + b'\n') * 2, 'repeated checksum', False)
    changed('tests/test_package.py', b'raise SystemExit(0)\n', 'trusted digest')
    json_name = next(n for n in v.SCHEMA if n.endswith('.json'))
    changed(json_name, b'{"a":{"k":1,"k":2}}', 'duplicate JSON')
    changed(json_name, b'{"file_id":"x"}', 'private JSON')
    # Check arithmetic directly, independent of any release's pinned digest.
    good = dict(before='3', kept='2', lost='1', new='4', after='6')
    v.check_record(good)
    rejected(lambda: v.check_record(dict(good, kept='1')), 'event counts')
    rejected(lambda: v.check_record(dict(good, after='5')), 'event counts')
    rejected(lambda: v.check_record(dict(good, lost='NA', status='PASS')), 'unknown')
    rejected(lambda: v.check_record(dict(checked='3', passed='1', failed='0')), 'checks')
    rejected(lambda: v.check_record(dict(checked='0', passed='0', failed='0', status='PASS')),
             'unverified success')
    rejected(lambda: v.check_csv(b'id,n\na,1\na,2\n',
                                 dict(header=['id', 'n'], rows=2, key=['id'])), 'duplicate CSV')

    def bad_zip(reason, **kwargs):
        blob = archive(kwargs.pop('members', files), **kwargs)
        rejected(lambda: v.read_zip(blob, v.digest(blob), v.expected()), reason)

    bad_zip('duplicate', extra=csv_name)
    bad_zip('unexpected', extra='unlisted.txt')
    bad_zip('missing', members={k: x for k, x in files.items() if k != csv_name})
    bad_zip('symlink', link=csv_name)
    for name in ('../escape', '/outside', 'x/./y', 'x//y', 'C:/outside', 'x\\y'):
        bad_zip('unsafe', extra=name)


def main(root):
    v = trusted_verifier()
    v.verify(root)
    files = v.read_directory(root, v.expected())
    exercises(v, files)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        bundle = tmp / 'test.zip'
        blob = archive(files)
        bundle.write_bytes(blob)
        sha = v.digest(blob)
        v.verify(bundle, sha)
        sidecar = tmp / 'test.zip.sha256'
        sidecar.write_text(sha + '  test.zip\n', encoding='ascii')
        v.verify(bundle, sidecar)
        rejected(lambda: v.verify(bundle, '0' * 64), 'external SHA256')
        rejected(lambda: v.verify(bundle), 'expected DIR')
        copy = tmp / 'copy'
        for name, data in files.items():
            out = copy / name
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
        v.verify(copy)
        marker = copy / v.SUMS
        marker.unlink()
        rejected(lambda: v.verify(copy), 'missing member')
        marker.symlink_to('absent')
        rejected(lambda: v.verify(copy), 'symlink')
        marker.unlink()
        marker.write_bytes(files[v.SUMS])
        (copy / 'extra').mkdir()
        rejected(lambda: v.verify(copy), 'extra directory')
    print('OK: trusted directory, ZIP, sidecar and tamper tests')


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit('usage: python3 -IB test_package.py DIR')
    main(Path(sys.argv[1]))
