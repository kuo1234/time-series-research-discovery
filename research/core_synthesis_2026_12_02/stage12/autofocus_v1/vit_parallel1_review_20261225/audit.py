"""Verify the published snapshot, with no experiment code, raw scores or labels."""
import csv
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1] / 'vit_parallel1'
ZIP_SHA = '19683ffea7a5841c9dada494e679a7bbd1bc3576d45cf96a454a8cc7ee442471'
PANELS = ['U350', 'U279', 'Old129', 'Other327', 'New472', 'New248', 'CHECK', 'SHIFT']


def sha(data):
    return hashlib.sha256(data).hexdigest()


def integrity():
    pins = json.loads((ROOT / 'freeze.json').read_text())['artifacts_to_fill_before_freeze']
    assert len(pins['code_hashes']) == 37
    for name, digest in pins['code_hashes'].items():
        assert sha((ROOT / 'code' / name).read_bytes()) == digest, name
    if len(sys.argv) == 2:
        archive = Path(sys.argv[1])
        assert sha(archive.read_bytes()) == ZIP_SHA
        with ZipFile(archive) as z:
            names = z.namelist()
            lines = z.read('SHA256SUMS').decode().splitlines()
            assert len(set(names)) == len(names) == 61 and len(lines) == 60
            files = {str(p.relative_to(ROOT)) for p in ROOT.rglob('*')
                     if p.is_file() and '__pycache__' not in p.parts}
            manifest = {line.split('  ', 1)[1]: line.split('  ', 1)[0] for line in lines}
            assert files == set(manifest) == set(names) - {'SHA256SUMS'}
            for name, ref in manifest.items():
                assert sha(z.read(name)) == ref == sha((ROOT / name).read_bytes()), name
        print('ZIP and tree: 60/60')
    print('frozen code: 37/37')


def read(name):
    with (ROOT / 'interim' / (name + '.csv')).open(encoding='utf8') as stream:
        return list(csv.DictReader(stream))


def cnt(row, col):
    value = float(row[col])
    assert value.is_integer()
    return int(value)


def check(row):
    def n(c):
        return cnt(row, c)
    assert n('N') == n('covered') + n('fn') == n('tp11') + n('fn11')
    assert n('covered') == n('short_C') + n('long_C') <= n('tp')
    assert n('boxes') == n('tp11') + n('fp11')
    assert n('fp') <= n('fp11') and n('valid') <= n('dense')
    assert n('seeds') == n('normal_peaks') + n('repeat') + n('Pmulti')
    assert n('Pmulti') == n('short_M') + n('long_M')
    assert n('short_M') <= n('short_C') <= n('short_N')


def diff(b, a, fields):
    return [cnt(b, c) - cnt(a, c) for c in fields.split()]


def main():
    if not __debug__ or len(sys.argv) > 2:
        raise SystemExit('Use python3 audit.py [vit_parallel1_interim.zip] without -O')
    integrity()
    rows = read('alarms_Bi_01')
    budgets = read('V6_all_budgets')
    data = {(r['panel'], r['arm']): r for r in rows}
    assert len(data) == len(rows) == 4997 and len(budgets) == 1216
    for r in rows + budgets:
        check(r)
    for r in budgets:
        if r['alpha'] == '0.1' and r['smooth'] == 'Bi':
            assert r == data[r['panel'], r['arm']]
    print('count identities: 4997 + 1216')
    fields = 'short_M one_M matched_pairs long_M normal_peaks repeat'
    print('SPREAD minus DONLY:', fields)
    for k in ['K', 'K2']:
        effects = {}
        for p in PANELS:
            arms = [data[p, 'V1_' + k + '_' + a]
                    for a in ('SPREAD', 'DONLY', 'HEIGHT', 'NO_DIST', 'SHIFT')]
            fixed = 'files seeds boxes points short_C long_C short_P fp'.split()
            assert all(len({r[c] for r in arms}) == 1 for c in fixed)
            effects[p] = diff(*arms[:2], fields)
            assert sum(effects[p][j] for j in [0, 3, 4, 5]) == 0
            print(k, p, *effects[p])
        for p, sub in [('U350', 'Old129'), ('U279', 'Old129'), ('New472', 'New248')]:
            print(k, p + '-' + sub, *[x-y for x, y in zip(effects[p], effects[sub])])
    print('cut accounting: cuts empty nonempty fp11 tp11 covered tp excess_tp '
          'fragmented_long valid positive_removed normal_removed')
    for label, before, after in [('V2', 'V2_SPREAD_MARK', 'V2_SPREAD_SAFE'),
                                 ('V6', 'V6_NO_SPLIT', 'V6_FULL')]:
        for p in PANELS:
            a, b = data[p, before], data[p, after]
            cuts, fp, fp11, tp11, cov, tp, frag, valid, pts, norm = diff(
                b, a, 'boxes fp fp11 tp11 covered tp wrong_long valid points fp_points')
            assert cuts == fp11 + tp11 and b['seeds'] == a['seeds']
            if label == 'V2':
                assert not any(diff(b, a, fields))
            print(label, p, cuts, fp, cuts-fp, fp11, tp11, cov, tp, tp-cov,
                  frag, valid, norm-pts, -norm)
            if label == 'V2':
                rand = [data[p, f'V2_SPREAD_RAND{i:02d}'] for i in range(20)]
                assert all(not any(diff(r, b, 'points boxes seeds')) for r in rand)
                print(' RAND mean', *(f'{c}={mean(cnt(r,c) for r in rand):.2f}'
                                       for c in ('fp','valid','wrong_long','short_C')))
    print('SPREAD DUAL minus RAW:', fields, 'five near2 near4')
    for p in ['Old129', 'Other327']:
        a, b = [data[p, 'V1B_K_SPREAD_' + m] for m in ['RAW', 'DUAL']]
        assert not any(diff(b, a, 'files seeds win_points boxes'))
        print(p, a['files'], *diff(b, a, fields + ' five near2 near4'))
    probes = read('old129')
    for r in probes:
        if r['short']:
            assert float(r['short']) == 233 + float(r['new_short']) - float(r['lost_short'])
    fast = {(r['panel'], r['smooth']): r for r in read('fastvus250')}
    print('PENDING_NATIVE_RANK: inferred remainder means NONE Bi CAP240')
    for p, sub, n, m in [('U350', 'U279', 350, 279), ('New472', 'New248', 472, 248)]:
        vals = []
        for s in ['NONE', 'Bi', 'CAP240']:
            a, b = fast[p, s], fast[sub, s]
            assert a['status'] == b['status'] == 'PENDING_NATIVE_RANK'
            vals.append((n*float(a['delta']) - m*float(b['delta']))/(n-m))
        print(p + '-' + sub, *(f'{x:+.8f}' for x in vals))
    assert all(any(r['split'] == p and r['arm'] == 'V6_FULL' and r['smooth'] == sm
                   and r['status'] == 'FAIL' and r['rule'] == 'long_fragmentation'
                   for r in read('safety')) for p in ['CHECK', 'SHIFT'] for sm in ['Bi', 'CAP240'])
    print('V6_FULL STOP_UNSAFE; no individual transitions or new predictions inferred')


if __name__ == '__main__':
    main()
