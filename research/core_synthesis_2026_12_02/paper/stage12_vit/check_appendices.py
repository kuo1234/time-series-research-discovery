"""Check synchronized Markdown and optionally audit appendix counts against E2/E4/E5."""
import argparse
from collections import defaultdict
from math import fsum, isclose
from pathlib import Path
import sys

# -I omits the script directory. Import only from this trusted checkout, never from a ZIP.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from check_tables import DIGESTS, one, read, require

CPU_DIGEST = '35b5600118e16d45c065edee7ad1db31c488f40b22e8bac0fb86a2488c2fae7d'


def document(stem):
    return (HERE / (stem + '.md')).read_text(encoding='utf-8').strip()


def check_markdown():
    manuscript = document('MANUSCRIPT')
    related, references = document('RELATED_WORK').split('## 全文參考文獻')
    for section in (related, document('PROBLEM_FORMULATION'), document('EVALUATION_METRICS'),
                    document('SUBGROUP_RESULTS'), document('DISCUSSION'),
                    document('DATA_AND_SPLITS'), document('REPRODUCIBILITY'),
                    document('SOURCE_ATLAS'), document('PAIRED_CONTROLS')):
        title = section.splitlines()[0]
        require(manuscript.count(title + '\n') == 1, 'Missing or repeated: ' + title)
        body = manuscript.split(title + '\n')[1].split('\n## ', 1)[0]
        require((title + '\n' + body).strip() == section.strip(), 'Out of sync: ' + title)
    require(manuscript.partition('\n## 參考文獻\n')[2].strip() == references.strip(),
            'Reference lists differ')
    print('Markdown sections II, III, V, VI-C, VII, appendices A/B/C/D and references OK')


def check_table(text, label, expected, has_notes=True):
    """Read the numeric columns of the pipe table following its caption."""
    caption = '**表 ' + label + '　'
    require(text.count(caption) == 1, 'Missing or repeated caption: ' + label)
    table = text.split(caption)[1].split('\n\n')[1].splitlines()
    found = set()
    for line in table[2:]:
        fields = [v.strip() for v in line.strip('|').split('|')]
        key = fields[0]
        require(key in expected and key not in found, (label, key))
        found.add(key)
        actual = fields[1:-1] if has_notes else fields[1:]
        target = [f'{v:,}' if isinstance(v, int) else v for v in expected[key]]
        require(actual == target, (label, key, actual, 'expected', target))
    require(found == set(expected), (label, 'missing', set(expected) - found))
    print(f'{label}: {len(found)} rows OK')


def check_real(cpu, roster, counts, pairs):
    require(len(cpu) == len({r['key'] for r in cpu}) == 350, 'U350 inventory')
    require(all(r['T_raw'] == r['T'] and r['dropped'] == '0' for r in cpu), 'U350 dropna')
    require(len({r['input_sha256'] for r in cpu}) == 335, 'Input groups')
    excluded = [r['source'] for r in cpu if r['overlap'] == '1']
    require({k: excluded.count(k) for k in set(excluded)} ==
            {'YAHOO': 30, 'NAB': 18, 'SMAP': 16, 'MSL': 7}, 'U279 exclusions')

    real = {r['key']: r for r in roster if r['split'] == 'REAL'}
    panels = defaultdict(set)
    for key, row in real.items():
        for name in row['panel'].split('|'):
            panels[name].add(key)
    require(panels['U279'] == {k for k in panels['U350'] if real[k]['overlap'] == '0'},
            'U279 membership')
    old, rest = panels['Old129'], panels['REST150']
    require(old.isdisjoint(rest) and (old | rest) == panels['U279'], 'U279 partition')
    require(panels['New248'] == {k for k in panels['New472'] if real[k]['source'] != 'YAHOO'},
            'New248 membership')
    expected = {}
    for name in ('U350', 'U279', 'Old129', 'REST150', 'New472', 'New248'):
        members = panels[name]
        sources = {real[k]['source'] for k in members}
        c = one(counts, panel=name)
        short, single, long = (int(c[k]) for k in ('S', 'single', 'long'))
        require(single <= short and short + long == int(c['N']), name)
        require(short == short_denominator(pairs, name), (name, 'loc_S'))
        expected[name] = (len(sources), len(members), short, single, long)
    check_table(document('DATA_AND_SPLITS'), 'A.1', expected)


def short_denominator(pairs, name):
    return float(one(pairs, panel=name, endpoint='loc_S', left='DONLY_RAW',
                     right='DONLY_LOCK2')['denominator'])


def synthetic(roster, ranking, second):
    groups = defaultdict(lambda: defaultdict(list))
    for r in roster:
        if r['split'] == 'REAL':
            continue
        mother = (r['source'], r['mother']) if second else (r['family'], r['base'])
        groups[r['split']][mother].append(r['variant'])
    expected = {}
    for split, mothers in groups.items():
        variants = sorted(next(iter(mothers.values())))
        require(len(variants) == len(set(variants)) and
                all(sorted(v) == variants for v in mothers.values()), (split, 'variants'))
        files = len(mothers) * len(variants)
        if split == 'CAL2':
            require('X0' in variants and not any(r['panel'] == split for r in ranking), split)
            valid = '不計分'
        else:
            m2 = one(ranking, panel=split, arm='M2', smooth='NONE')
            valid = int(m2['valid' if second else 'eligible'])
            normal = {'T0', 'D2', 'X0'} if second else {'T0', 'D2'}
            require(normal <= set(variants) and valid == files - len(mothers) * len(normal), split)
        expected[split] = (len(mothers), len(variants), files, valid)
    return expected


def check_cost(roster, cache, costs):
    def keys(rows):
        return {(r['split'], r['key']) for r in rows}
    require(len(roster) == len(cache) == len(keys(cache)) and keys(cache) == keys(roster),
            'Cache/roster mismatch')
    expected = {}
    for split in {r['split'] for r in cache}:
        rows = [r for r in cache if r['split'] == split]
        cost = one(costs, split=split)
        images = sum(int(r['images']) for r in rows)
        seconds = fsum(float(r['gpu_seconds']) for r in rows)
        peak = max(int(r['peak_bytes']) for r in rows)
        require(len(rows) == int(cost['files']) and images == int(cost['images']) and
                isclose(seconds, float(cost['gpu_elapsed_seconds']), rel_tol=1e-12) and
                peak == int(cost['peak_bytes']), (split, 'cache vs cost'))
        expected[split] = (len(rows), images, round(seconds), peak)
    check_table(document('REPRODUCIBILITY'), 'B.1', expected, has_notes=False)


def check_directions(rows, first):
    # The first release oriented improvement upward, the second reports right minus left.
    for r in rows:
        if r['delta'] in ('', 'NA'):
            continue
        sign = int(r['sign']) if first else -1
        delta = sign * (float(r['left_value']) - float(r['right_value']))
        require(isclose(delta, float(r['delta']), abs_tol=1e-12, rel_tol=0),
                ('paired direction', r['panel'], r['left'], r['right']))


def check_archives(cpu_zip, first_zip, second_zip):
    cpu, = read(cpu_zip, CPU_DIGEST, ['roster.csv'])
    first, prior, prior_pairs = read(first_zip, DIGESTS[0], [
        'roster.csv', 'rank_summary.csv', 'paired.csv'])
    roster, ranking, counts, pairs, cache, costs = read(second_zip, DIGESTS[1], [
        'roster.csv', 'stats/ranking.csv', 'stats/counts.csv', 'stats/paired.csv',
        'cache.csv', 'stats/cost.csv'])
    check_directions(prior_pairs, first=True)
    check_directions(pairs, first=False)
    print('First and second release paired directions OK')
    check_real(cpu, roster, counts, pairs)
    panels = synthetic(first, prior, False) | synthetic(roster, ranking, True)
    check_table(document('DATA_AND_SPLITS'), 'A.2', panels)
    rank = one(pairs, panel='CHECK2', endpoint='NONE_VUS-PR', left='M2', right='W2_L4')
    require(int(rank['files']) == 1280 and float(rank['denominator']) == 1088 and
            short_denominator(pairs, 'CHECK2') == int(one(counts, panel='CHECK2')['S']) == 3706,
            'CHECK2 denominators')
    check_cost(roster, cache, costs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archives', type=Path, nargs='*', help='Optional ZIPs: M2 CPU, first, second')
    args = parser.parse_args()
    if len(args.archives) not in (0, 3):
        parser.error('Supply either no paths or all three ZIP paths.')
    check_markdown()
    if args.archives:
        check_archives(*args.archives)
