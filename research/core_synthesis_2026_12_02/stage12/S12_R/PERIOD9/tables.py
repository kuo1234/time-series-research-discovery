"""Standard-library replay of the locked decisions after unblinding."""
import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parents[1]/'S12_X/P1B_P2A'
PREV = ROOT.parent/'PERIOD8'
ARMS = ('harmonic', 'first.dip', 'left28')
WAVES = ('base', 'saw', 'pulse', 'weak', 'low')
OTHER = ('step', 'gradual', 'multi')
NEG = ('walk', 'AR0.5', 'AR0.9', 'AR0.99', 'slow', 'drift', 'pink', 'white')


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def load():
    for line in (ROOT/'LOCK.sha256').read_text().splitlines():
        sha, name = line.split()
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == sha
    index = json.loads((ROOT/'index.json').read_text())
    for name, sha in index['hashes'].items():
        data = (gzip.decompress((ROOT/'curves.csv.gz').read_bytes()) if name == 'curves.csv'
                else (ROOT/Path(name).name).read_bytes())
        assert hashlib.sha256(data).hexdigest() == sha
    starts = json.loads((ROOT/'starts.json').read_text())
    assert starts != json.loads((PREV/'index.json').read_text())['starts']
    assert starts not in json.loads((OLD/'index7.json').read_text())['starts'].values()
    assert len(starts) == 77 and starts[0] == 0 and starts[-1] == 4560
    assert all(s % 4 == 0 and abs(s-60*i) <= 24 for i, s in enumerate(starts))
    for base, names in [(ROOT, ['generate.py']), (PREV, ['run8.py']),
                        (OLD, ['run.sh', 'score.py', 'validate7.py', 'encode.py'])]:
        for name in names:
            assert hashlib.sha256((base/name).read_bytes()).hexdigest() == index['code'][name]
    truth = read(ROOT/'truth.csv')
    predictions = read(ROOT/'predictions.csv')
    inputs = {r['input_sha'] for r in truth}
    for path in (PREV/'curves.csv', OLD/'validation7.csv'):
        assert inputs.isdisjoint(r['input_sha'] for r in read(path))
    by_key = {r['key']: r for r in predictions}
    assert len(truth) == len(inputs) == len(predictions) == len(by_key) == 848
    assert set(by_key) == {r['key'] for r in truth}
    for i, r in enumerate(truth):
        assert int(r['i']) == i
        r['p'] = float(r['p'] or 0)
        for arm in ARMS:
            p = int(by_key[r['key']][arm])
            assert p == 0 or 32 <= p <= 600 and (arm == 'harmonic' or p % 4 == 0)
            r[arm] = p
    assert Counter(r['wave'] for r in truth) == {
        w: n for group, n in [(WAVES, 60), (OTHER, 12), (NEG, 64)] for w in group}
    return truth


def summarize(rows):
    stable = [r for r in rows if r['wave'] in WAVES]
    edge = [r for r in stable if r['p'] <= 48]
    assert len(stable) == 300 and len(edge) == 120
    groups = [('穩定', stable), ('近界', edge), ('長', [r for r in stable if r['p'] >= 347]),
              ('非整數', [r for r in stable if not r['p'].is_integer()])]
    for field in ('wave', 'sigma', 'p'):
        for v in sorted({r[field] for r in stable}):
            groups.append((f'{field}={v}', [r for r in stable if r[field] == v]))
    out = ['# PERIOD9｜鎖定輸出對表', '', '拒答計入分母。P/2、2P 各容許目標值的 ±10%。', '']
    for arm in ARMS:
        out += [f'## {arm}', '', '|穩定|n|10%|5%|2%|拒答|P/2|2P|其他錯|',
                '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        gates = []
        for name, subset in groups:
            n = len(subset)
            def count(tol, scale=1):
                return sum(abs(r[arm]-scale*r['p']) <= tol*scale*r['p'] for r in subset)
            ok, half, twice = count(.1), count(.1, .5), count(.1, 2)
            reject = sum(r[arm] == 0 for r in subset)
            other = n-ok-half-twice-reject
            out.append(f'|{name}|{n}|{ok}|{count(.05)}|{count(.02)}|{reject}|{half}|{twice}|{other}|')
            if name in ('穩定', '近界'):
                gates.append(5*ok >= 4*n)
        out += ['', '|類型|n|啟用|拒答|', '|---|---:|---:|---:|']
        for w in OTHER+NEG:
            s = [r for r in rows if r['wave'] == w]
            yes = sum(r[arm] > 0 for r in s)
            out.append(f'|{w}|{len(s)}|{yes}|{len(s)-yes}|')
            if w in NEG:
                gates.append(20*yes <= len(s))
        if arm == 'harmonic':
            out += ['', '主判定：'+('通過' if all(gates) else '未通過')]
        out.append('')
    return '\n'.join(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    text = summarize(load())
    target = ROOT/'TABLES.md'
    if args.check:
        assert text == target.read_text()
        print('TABLES_MATCH')
    else:
        target.write_text(text)
