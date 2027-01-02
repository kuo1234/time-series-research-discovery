"""Check the published INK01 aggregates, not the private label-side replay."""
import argparse
import csv
import hashlib
import json
import statistics
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PANELS = dict(OLD=129, REST=150, OVER=71, U350=350, U279=279, CHECK2=1280, SHIFT2=640)
SEEDS = ('DONLY', 'L4')
ARMS = ('RAW', 'MID', 'PIX', 'GAUSS', 'DUAL')
FIELDS = ('moved', 'mismatch', 'event_diff', 'short', 'single', 'long', 'gain_short',
          'lost_short', 'gain_long', 'lost_long', 'normal', 'dup')
HEADER = ('panel,seed_policy,locator,K,additional,movable,changed_vs_raw,position_diff_vs_dual,'
          'event_set_diff_vs_dual,short,single,long,gained_short,lost_short,gained_long,'
          'lost_long,normal,duplicate,mean_short_random_20').split(',')
PINS = {
    'sealed.json': '47da73cd0b6dfe146e3d0b749351d4ff3cd4eca4595785433f8e8b24f762f02b',
    'aggregate.json': '17bde01562857922cfcf7ca7e645e2c0c3955277b38110e5700447b417ff4030',
    'margins.json': '33da5bbad17e35f4dfae364b1cc4c36ef27e89fbffb27f159fff2769d41955a8',
}


def require(test, where):
    if not test:
        raise ValueError(where)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(name):
    return json.loads((ROOT / name).read_bytes())


def check_zip(path):
    require(path.with_suffix('.zip.sha256').read_text().split() == [digest(path), path.name], 'ZIP SHA')
    expected = set(PINS) | {'README.md', 'METHOD.md', 'ablation.csv', 'execution.json', 'verify.py'}
    expected.update('replay/' + n + '.py' for n in ('common', 'identity', 'margin', 'predict', 'render', 'score', 'verify'))
    with zipfile.ZipFile(path) as z:
        require(len(z.namelist()) == len(expected) and set(z.namelist()) == expected, 'ZIP names')
        for name in expected:
            original = (ROOT / name).read_bytes()
            require(z.getinfo(name).file_size == len(original) and z.read(name) == original, name)
    print('ZIP matches trusted checkout:', len(expected), 'files')


def check_parent(path, results):
    with path.open(encoding='utf-8-sig', newline='') as f:
        old = {r['panel']: r for r in csv.DictReader(f)}
    for panel in PANELS:
        if panel == 'OVER':  # derived by subtraction, not a separate VP2 row
            continue
        row = old[{'OLD': 'Old129', 'REST': 'REST150'}.get(panel, panel)]
        for seed in SEEDS:
            r = results[panel + '_' + seed]
            for arm, name in [('RAW', 'RAW'), ('DUAL', 'LOCK2')]:
                prefix = seed + '_' + name + '_'
                require(int(row[prefix + 'slots']) == r['N'], (panel, prefix))
                for col, field in zip(('S', 'one', 'long', 'normal', 'repeat'), FIELDS[3:6] + FIELDS[-2:]):
                    require(int(row[prefix + col]) == r[arm + '_' + field], (panel, prefix, col))
    print('VP2: 24 original rows matched')


def rebuild(results, margins):
    yield HEADER
    for key, r in sorted(results.items()):
        panel, seed = key.split('_')
        require(all(type(x) is int and x >= 0 for x in r.values()), key)
        require(r['free'] <= r['add'] <= r['N'], key)
        if panel in ('U350', 'U279'):
            parts = ('OLD', 'REST', 'OVER') if panel == 'U350' else ('OLD', 'REST')
            for field, val in r.items():
                require(val == sum(results[p + '_' + seed][field] for p in parts), (key, field))
        if key in margins:
            m = margins[key]
            require((m['free'], m['mismatch']) == (r['free'], r['PIX_mismatch']), key)
            require(m['max_shift'] <= 3 and m['max_shift_random'] <= 3, key)
        jitter = statistics.mean(r[f'jitter{i:02d}'] for i in range(20))
        for arm in ARMS:
            def value(field):
                return r[arm + '_' + field]
            require(sum(map(value, ('short', 'long', 'normal', 'dup'))) == r['N'], (key, arm))
            require(value('single') <= value('short') and max(value('moved'), value('mismatch')) <= r['free'], key)
            for size in ('short', 'single', 'long'):
                require(value(size) == r['RAW_' + size] + value('gain_' + size) - value('lost_' + size), (key, arm, size))
            if arm in ('PIX', 'GAUSS', 'DUAL'):
                require(value('event_diff') == 0 and all(value(f) == r['DUAL_' + f] for f in FIELDS[3:-2]), key)
                if arm != 'DUAL':
                    require(value('mismatch') == r['DUAL_vs_' + arm + '_diff'], key)
                if panel in ('U350', 'U279', 'CHECK2', 'SHIFT2'):
                    require(value('lost_long') == {'CHECK2': 4, 'SHIFT2': 2}.get(panel, 0), key)
            yield [panel, seed, arm, *map(str, (r['N'], r['add'], r['free'], *map(value, FIELDS), jitter))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path)
    parser.add_argument('--zip', type=Path)
    args = parser.parse_args()
    if args.zip:
        check_zip(args.zip)
    for name, sha in PINS.items():
        require(digest(ROOT / name) == sha, name)
    audit, seal, data, margins = map(read, ('execution.json', 'sealed.json', 'aggregate.json', 'margins.json'))
    scripts = audit['original_scripts_sha256']
    require(data['code'] == scripts['score.py'] and seal['code'] == scripts['predict.py'], 'original scripts')
    require(data['sealed'] == PINS['sealed.json'] and seal['time'] < data['time'], 'seal')
    views = audit['w60_views']
    require(views.keys() == seal['files'].keys() == PANELS.keys() - {'U350', 'U279'}, 'splits')
    require(sum(views.values()) == 426001 and sum(PANELS[s] for s in views) == 2270, 'totals')
    results = data['results']
    require(data['counts'] == PANELS and set(results) == {p+'_'+s for p in PANELS for s in SEEDS}, 'panels')
    require(set(margins) == {p+'_'+s for p in ('U350','CHECK2','SHIFT2') for s in SEEDS}, 'margins')
    with (ROOT / 'ablation.csv').open(encoding='utf-8', newline='') as f:
        require(list(csv.reader(f)) == list(rebuild(results, margins)), 'ablation.csv')
    print('7 panels, 2 seed policies, 70 rows; counts, gains/losses and event differences OK')
    if args.parent:
        check_parent(args.parent, results)


if __name__ == '__main__':
    main()
