"""Cross-check the pinned post hoc supplement against VP2 paper tables."""
import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / 'tables'
SHA = '8e0f82afa5017703a02a2ee341b5c2d5a2a29d4a706f9c09744d2d5d70366b9b'


def require(condition, label):
    if not condition:
        raise ValueError(label)


def rows(name):
    with (TABLES / name).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def check():
    require(hashlib.sha256((TABLES / 'ink01_ablation.csv').read_bytes()).hexdigest() == SHA,
            'Expected ablation.csv at ViT c06b28c7')
    data = rows('ink01_ablation.csv')
    arms = {(v['panel'], v['seed_policy'], v['locator']): v for v in data}
    panels = ('U350', 'U279', 'OLD', 'REST', 'OVER', 'CHECK2', 'SHIFT2')
    for panel in panels:
        for seed in ('DONLY', 'L4'):
            raw = arms[panel, seed, 'RAW']
            dual = arms[panel, seed, 'DUAL']
            for name in ('RAW', 'MID', 'PIX', 'GAUSS', 'DUAL'):
                r = arms[panel, seed, name]
                require(r['K'] == raw['K'] and sum(int(r[k]) for k in
                        ('short', 'long', 'normal', 'duplicate')) == int(r['K']), (panel, seed, name))
                if name in ('PIX', 'GAUSS', 'DUAL'):
                    require(r['event_set_diff_vs_dual'] == '0' and all(r[k] == dual[k] for k in
                            ('short', 'single', 'long', 'gained_long', 'lost_long')), (panel, seed, name))
    require(len(arms) == len(data) == 70, 'Supplement shape')
    fields = ('K', 'short', 'single', 'long', 'normal', 'duplicate')
    old = ('slots', 'short_hits', 'single_hits', 'long_hits', 'normal_peaks', 'repeat_peaks')
    matched = set()
    for row in rows('localization.csv'):
        if row['panel'] not in panels:
            continue
        seed, method = row['arm'].split('_')
        key = (row['panel'], seed, {'LOCK2': 'DUAL', 'RAW': 'RAW'}[method])
        require(all(arms[key][a] == row[b] for a, b in zip(fields, old)), key)
        matched.add(key)
    require(len(matched) == 16, 'Overlapping original rows')
    for row in rows('long_protection.csv'):
        r = arms[row['panel'], 'DONLY', 'DUAL']
        require((r['long'], r['gained_long'], r['lost_long']) ==
                (row['after'], row['gained'], row['lost']), row['panel'])
    text = (ROOT / 'MANUSCRIPT.md').read_text(encoding='utf-8')
    table = text.split('**表 IV　', 1)[1].split('\n\n')[1].splitlines()[2:]
    for line, (seed, name) in zip(table, [('DONLY', 'RAW'), ('L4', 'RAW'),
                                        ('DONLY', 'DUAL'), ('L4', 'DUAL')], strict=True):
        r = arms['U350', seed, name]
        require(line.strip('|').split('|')[1:] == [f'{int(r[k]):,}' for k in fields[1:]], line)
    print('INK01: 70 rows, 16 shared VP2 rows, long protection and table IV OK')


if __name__ == '__main__':
    check()
