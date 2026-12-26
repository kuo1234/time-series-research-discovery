"""Rebuild the Stage 12 paper extracts from the two fixed review archives (stdlib, Python 3.10+)."""
import argparse
import csv
import hashlib
import io
import math
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parent
DIGESTS = ('6bc1f9220232c4f4c7c47cfe83e752bda0a7cb1cad55f4272c2080bb8e119fa5',
           '56e8f5ca0ae7d830a95a26c5aa57b87d793b3a59d8d65ed987bbd18b4654ccb0')


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path, digest, files):
    h = hashlib.sha256()
    with path.open('rb') as src:
        for buf in iter(lambda: src.read(1 << 20), b''):
            h.update(buf)
        require(h.hexdigest() == digest, f'Unexpected SHA-256: {path.name}')
        with zipfile.ZipFile(src) as z:
            return [list(csv.DictReader(io.StringIO(z.read(name).decode('utf-8-sig')))) for name in files]


def one(table, **criteria):
    rows = [r for r in table if all(r[k] == v for k, v in criteria.items())]
    require(len(rows) == 1, f'Expected one row: {criteria}, found {len(rows)}')
    return rows[0]


def extract(first, second):
    prior, = read(first, DIGESTS[0], ['rank_summary.csv'])
    ranking, paired, counts = read(second, DIGESTS[1], ['stats/ranking.csv', 'stats/paired.csv', 'stats/counts.csv'])
    rows = [['panel', 'endpoint', 'reference', 'candidate', 'files', 'groups', 'reference_value',
             'candidate_value', 'delta', 'ci_low', 'ci_high', 'min_leave_one', 'valid_draws', 'source_status']]
    loc = [['panel', 'arm', 'slots', 'short_events', 'short_hits', 'single_hits', 'long_events',
            'long_hits', 'normal_peaks', 'repeat_peaks', 'window_matches']]
    panels = ('U350', 'U279', 'New472', 'New248', 'CHECK2', 'SHIFT2')
    for panel in panels:
        c = one(counts, panel=panel)
        for arm in ('DONLY_RAW', 'L4_RAW', 'DONLY_LOCK2', 'L4_LOCK2'):
            def value(field):
                return int(c[f'{arm}_{field}'])
            require(value('slots') == int(c['DONLY_RAW_slots']) == sum(value(x) for x in ('S','long','normal','repeat')), (panel, arm))
            loc.append([panel,arm,value('slots'),c['S'],value('S'),value('one'),c['long'],value('long'),value('normal'),value('repeat'),value('window')])
        pairs = [('M2', 'W2_L4', 'NONE_VUS-PR'), ('DONLY_RAW', 'DONLY_LOCK2', 'loc_S')]
        if panel in ('U350','U279'):
            pairs += [('N0','M2','NONE_VUS-PR'), ('DONLY_LOCK2','L4_LOCK2','loc_S')]
            pairs += [('M2','W2_L4',x) for x in ('NONE_AP','NONE_full','Bi_VUS-PR','CAP240_VUS-PR','Bi_F1_max','Bi_F1_fixed','Bi_F1_11_max')]
        for ref, arm, ep in pairs:
            r = one(paired, panel=panel, left=ref, right=arm, endpoint=ep)
            left, right = float(r['left_value']), float(r['right_value'])
            require(abs(right-left-float(r['delta'])) < 1e-12 and int(r['valid']) == 10000, (panel, ep))
            for name, x in ((ref,left),(arm,right)):
                if ep == 'loc_S':
                    expected = int(c[name+'_S'])/int(c['S'])
                elif 'F1' not in ep:
                    sm, metric = ep.split('_',1)
                    expected = float(one(ranking, panel=panel, arm=name, smooth=sm)[metric])
                    if panel in panels[:4] and name=='M2':
                        baseline = float(one(prior, panel=panel, arm=name, smooth=sm)[metric])
                        require(abs(baseline-expected)<1e-9, (panel, ep, 'batch mismatch'))
                else:
                    continue  # F1 comes from paired.csv, not the ranking table.
                require(math.isclose(expected,x,abs_tol=1e-12,rel_tol=0), (panel, name, ep))
            rows.append([panel,ep,ref,arm]+[r[k] for k in ('files','groups','left_value','right_value','delta','lower','upper','min_leave_one','valid','status')])
    return {'paired.csv': rows, 'localization.csv': loc}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('first', type=Path)
    p.add_argument('second', type=Path)
    p.add_argument('--output', type=Path, help='Write extracts to a NEW directory instead of checking existing files.')
    args = p.parse_args()
    tables = extract(args.first, args.second)
    if args.output:
        args.output.mkdir()
    for name, data in tables.items():
        buf = io.StringIO(newline='')
        csv.writer(buf, lineterminator='\n').writerows(data)
        content = buf.getvalue().encode('utf-8')
        if args.output:
            (args.output / name).write_bytes(content)
        else:
            require((HERE / 'tables' / name).read_bytes() == content, 'Changed extract: '+name)
        print(name, len(data)-1, 'rows OK')
