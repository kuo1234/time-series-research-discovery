"""Independent STUMPY AB joins (both metrics) for the event peaks in classes.csv.

Same check as pilot/verify_ab.py, extended to every event whose query block fits the
cost cap (query windows x series length); the cap only bounds the cross-check, never
the classification. Writes stumpy_ab.csv.
"""
import csv, sys
from multiprocessing import Pool
from profile_cpu import load, np, stumpy
from freeze import LEVELS, write

CAP = 2e9  # query windows x reference length per join


def verify(task):
    r, k = task
    x, y = load(r['id'])
    m = int(r[k + '_m'])
    a, b = int(r['start']), int(r['end'])
    queries = x[max(0, a - m + 1):b + m - 1].copy()
    x[y.astype(bool)] = np.nan
    row = dict(id=r['id'], event=r['event'], level=k, m=m)
    for name in ('z', 'raw'):
        ref = float(r[k + '_' + name + '_max'])
        res = stumpy.stump(queries, m, T_B=x, ignore_trivial=False, normalize=name == 'z')
        peak = float(res.P_.max())
        row[name] = peak
        row[name + '_error'] = abs(peak - ref)
        row[name + '_rel'] = abs(peak - ref) / max(abs(ref), 1e-9)
    print(r['id'], k, row['z_error'], row['raw_error'], file=sys.stderr, flush=True)
    return row


if __name__ == '__main__':
    rows = list(csv.DictReader(open('classes.csv')))
    tasks, skipped = [], 0
    for r in rows:
        for k in LEVELS:
            if r[k + '_z_max'] in ('', 'nan'):
                continue
            q = int(r['end']) - int(r['start']) + int(r[k + '_m'])
            if q * int(r['T']) <= CAP:
                tasks.append((r, k))
            else:
                skipped += 1
    tasks.sort(key=lambda t: -int(t[0]['T']))
    print('tasks', len(tasks), 'skipped', skipped, file=sys.stderr, flush=True)
    with Pool(10) as pool:
        out = pool.map(verify, tasks, chunksize=1)
    write('stumpy_ab.csv', out)
    print('max z error', max(o['z_error'] for o in out),
          'max raw error', max(o['raw_error'] for o in out), 'skipped', skipped)
