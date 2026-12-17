import csv
import sys
from pathlib import Path


def sample():
    src = Path(__file__).resolve().parents[2] / 'reviews/pr123_review6_aliases.csv'
    rows = list(csv.DictReader(src.open()))
    assert len({r['id'] for r in rows}) == len(rows) == 109
    singles = [r for r in rows if int(r['b']) - int(r['a']) == 1]
    assert len(singles) == 20
    matches = {}
    for r in singles:
        valid = [s for s in rows if s['group'] == r['group'] and s['K'] == r['K']
                 and s['input_sha256'] != r['input_sha256'] and s['B0'] == '1']
        matches[r['id']] = min((s['id'] for s in valid), default='NA')
    fields = 'id group input_sha256 score_cache_sha256 train_end K a b'.split()
    return [dict(**{k: r[k] for k in fields}, control=matches.get(r['id'], 'control'))
            for r in rows if r['id'] in matches or r['id'] in matches.values()]


if __name__ == '__main__':
    rows = sample()
    out = csv.DictWriter(sys.stdout, rows[0], lineterminator='\n')
    out.writeheader()
    out.writerows(rows)
