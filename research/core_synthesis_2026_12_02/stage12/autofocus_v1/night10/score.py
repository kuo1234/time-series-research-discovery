"""Isolated score process. Only summary.json is intended for public export."""
from pathlib import Path as P
from collections import Counter
from statistics import mean
import sys
import time
import numpy as np

from predict import signature, check, ARMS
from base import get, put, file, array, read
from evaluate import evaluate
from locate import score

N9 = P('../night09')
VP = P('../vit_parallel4')
SC = P('../scorecache02')


def preflight(pin):
    seal = get('sealed.json', pin)
    cfg = get('freeze.json', seal['freeze'])
    m = get('manifest.json', cfg['manifest'])
    assert cfg['code'] == signature() and cfg['at'] <= seal['at'] <= time.time()
    assert set(m['files']) == set(seal['files']) and seal['reverse'] == len(m['files']) == 46
    for k, h in seal['files'].items():
        curves = array(P('pred')/f'{k}.npz', h['scores'])
        check(curves, len(curves['R0']))
        assert set(get(P('pred')/f'{k}.json', h['points'])) == {'W2','L6','S6','L7','S7'}
        assert file(P('blind')/f'{k}.npz') == m['files'][k]
    return seal, m


def aggregate(rows):
    def sums(rr):
        out = Counter()
        for r in rr:
            out.update(r)
        return dict(out)

    out = {'files': len(rows)}
    for policy in ('alpha', 'pts', 'fp', 'locations'):
        out[policy] = {a: sums(r[policy][a] for r in rows) for a in rows[0][policy]}
    out['rank'] = {}
    if rows[0]['rank']:
        for a in ARMS:
            entry = {}
            for metric in ('fast250', 'AP'):
                val = [r['rank'][a][metric] for r in rows]
                entry[metric] = mean(val)
                for ref in ('R0', 'R1'):
                    delta = [v - r['rank'][ref][metric] for v, r in zip(val, rows)]
                    entry[metric+'_'+ref] = dict(delta=mean(delta),
                                                  won=sum(d > 1e-12 for d in delta),
                                                  lost=sum(d < -1e-12 for d in delta))
            out['rank'][a] = entry
    return out


def main(pin):
    seal, m = preflight(pin)
    old = get(N9/'manifest.json', '134eeeded6702dc009ad18c39674f57485eb03a380c12804437ff8c6153cb114')
    previous = get(N9/'sealed.json', '6b64609612cf823fd82152274fb950ea448765fd4a065c43aee8463be4ec7ab3')
    reverse = get('reverse.json', m['reverse'])
    links = get(N9/'match.json', old['match'])
    assert set(reverse) == set(seal['files']) and set(reverse.values()) == set(links)
    control = get(N9/'control.json', old['control'])
    read(SC/'cache.py', 'f0c31b4201bb88f11f2fb66aa0b1d9eaf83ed770b7a0210aec60ba3a13338ca6')
    opening = put('opened.json', dict(seal=pin, at=time.time(), scorer=file(__file__)))
    sys.path.insert(0, str(SC.resolve()))
    import cache
    assert P(cache.__file__).resolve() == (SC/'cache.py').resolve()
    store = cache.Store('quick')
    prior = get(N9/'rows.json', '288ad8ed8edb024e37ab68dff652b9f79c2dc90030e2c0e807e7c0f25d3b2350')
    fast = get(VP/'elastic/REAL_fast.json', '0ffaab8b1606f9c83a6f84714425f05d1ebd33bd2962b5fe86035c88a3a3b5aa')
    pins = {'REAL': 'a85fa51a8ecf68db08580ee58bcee8fdc5d1b0c9a5c7bd73b47d0033b28ffc11',
            'NORMAL4': '7f405978467e340d276cf2a2e11fde5a6d29c0ef1a2a40fac4d57479bfb47269'}
    truth = {t: get(VP/'out'/f'{t}_opened.json', h)['truth'] for t, h in pins.items()}
    rows, counts, errors = {}, Counter(), []
    for k, key in reverse.items():
        panel, u = links[key]
        stage = 'NORMAL4' if panel == 'CLEAN' else 'REAL'
        lab = array(VP/'private'/stage/'labels'/f'{u}.npz', truth[stage][u])
        y, w = lab['y'], int(lab['w'])
        assert w == lab['w'] and w > 0 and (0 < y.sum() < len(y) if stage == 'REAL' else not y.any())
        item = seal['files'][k]
        curves = array(P('pred')/f'{k}.npz', item['scores'])
        loc = get(P('pred')/f'{k}.json', item['points'])
        x = array(N9/'blind'/f'{key}.npz', old['files'][key])
        oldc3 = array(N9/'pred'/key/'rank.npz', previous['files'][key]['rank'])['C3']
        assert np.array_equal(curves['R0'], x['d']) and np.array_equal(curves['R2'], oldc3)
        r = evaluate(y, curves)
        r['locations'] = score(y, x['boxes'], control[key]['D'], loc)
        r['rank'] = {}
        for a, curve in curves.items():
            val, status, _ = store.score(curve, y, w, opening)
            counts[status] += 1
            if stage == 'REAL':
                r['rank'][a] = val
                if a in ('R0', 'R1', 'R2'):
                    expected = (fast[u]['M2'] if a == 'R0' else fast[u]['W2_L4'] if a == 'R1'
                                else [prior[key]['rank']['C3'][f] for f in ('vus', 'ap')])
                    errors.extend(abs(val[b] - t) for b, t in zip(('fast250', 'AP'), expected))
            else:
                assert status == 'NO_CLASS'
        for a, name in [('R0', 'M2'), ('R2', 'C3')]:
            ref = prior[key]['rank'][name]
            for f in ('short', 'single', 'long', 'normal', 'empty', 'alarms'):
                assert r['alpha'][a][f] == ref.get('covered_'+f, ref.get(f))
        rows[k] = r
    store.close()
    assert len(errors) == 180 and max(errors) <= 1e-9
    groups = {'MIX10-C': 10, 'SINGLE10-B': 10, 'LONG10': 10, 'REAL30': 30,
              'CLEAN': 16, 'OMIT_SINGLE': 20}
    panels = {}
    for panel, n in groups.items():
        kept = [rows[k] for k, j in reverse.items() if (s := links[j][0]) == panel
                or panel == 'REAL30' and s != 'CLEAN'
                or panel == 'OMIT_SINGLE' and s not in ('CLEAN', 'SINGLE10-B')]
        assert len(kept) == n
        panels[panel] = aggregate(kept)
    rows_pin = put('rows.json', rows)
    summary = put('summary.json', dict(panels=panels, cache=dict(counts), max_error=max(errors)))
    print('SCORED', put('receipt.json', dict(opening=opening, rows=rows_pin, summary=summary,
                                              at=time.time())), summary, dict(counts))


if __name__ == '__main__':
    main(sys.argv[1])
