"""Supplemental official VUS-PR replay only. No fast metrics written to the native store."""
from pathlib import Path as P
import json
import sys
import time
import numpy as np
from measure import preflight, VP, SC
from base import get, put, array, file

OPEN = '1221580948fd3f58b20f0a5e48158ad80d797bb64c6d408eb528354a0ea20736'
SEAL = '8ffaaf81fa1ce20beb90709d221adb24bc827d9ca132c62e434b6ade07f22813'
UPSTREAM = '1fcddedf5ada1d5221f39ee568c7fddb9e7181bd7e1c19636c2cbecf40c97707'


def run(pin, arm):
    assert arm in ('R6','U4') and file(__file__) == pin
    assert get('opened.json', OPEN)['sealed'] == SEAL
    seal, manifest = preflight(SEAL)
    links = get('links.json', get('stage.json', manifest['stage'])['links'])
    truth = get(VP/'out/REAL_opened.json', '15cdf548382ecf008968ac162689c44120fff9e3d5fb89be1ab0debad59b0887')['truth']
    sys.path.insert(0, str(SC.resolve()))
    import cache
    assert file(cache.__file__) == 'f0c31b4201bb88f11f2fb66aa0b1d9eaf83ed770b7a0210aec60ba3a13338ca6'
    assert file(cache.basic_metrics.__file__) == UPSTREAM
    store = cache.Store('quick')
    root = P('replay_'+arm)
    root.mkdir(exist_ok=True)
    entries = {}
    for k in sorted(links, key=lambda t: -(P('pred')/f'{t}.npz').stat().st_size):
        key = links[k]['key']
        h = seal['files'][k]['sha']
        source = [OPEN, pin, UPSTREAM, arm, h, truth[key]]
        dest = root/f'{k}.json'
        if not dest.exists():
            lab = array(VP/'private/REAL/labels'/f'{key}.npz', truth[key])
            y, w = lab['y'].astype(int), int(lab['w'])
            x = array(P('pred')/f'{k}.npz', h)[arm]
            assert np.array_equal(lab['y'], y) and 0 < y.sum() < len(y) and lab['w'] == w
            z = (x-x.min()) / np.ptp(x) if np.ptp(x) else np.zeros_like(x)
            start = time.monotonic()
            v = float(cache.basic_metrics.generate_curve(y, z, w, 'opt', 250)[-1])
            duration = time.monotonic()-start
            # Reuse the exact quick key if present. The official call above is always independent.
            quick, status, _ = store.score(x, y, w, OPEN)
            assert abs(v-quick['fast250']) <= 1e-9
            tmp = dest.with_suffix('.pending')
            tmp.write_text(json.dumps(dict(source=source, vus=v, quick=quick['fast250'],
                                           status=status, seconds=duration), allow_nan=False))
            tmp.rename(dest)
        r = json.loads(dest.read_bytes())
        assert r['source'] == source and 0 <= r['vus'] <= 1 and abs(r['vus']-r['quick']) <= 1e-9
        entries[k] = file(dest)
        if len(entries) % 50 == 0:
            print(arm, len(entries))
    store.close()
    assert len(entries) == 350 and file(__file__) == pin
    print('NATIVE', arm, put(root/'receipt.json', dict(files=entries, opening=OPEN, code=pin)))


def verify(quick_pin, r6, u4):
    rec = get('receipt.json', quick_pin)
    assert rec['opening'] == OPEN
    rows = get('rows.json', rec['rows'])
    out = {}
    for arm, pin in [('R6',r6), ('U4',u4)]:
        root = P('replay_'+arm)
        ref = get(root/'receipt.json', pin)
        assert ref['opening'] == OPEN and ref['code'] == file(__file__)
        assert ref['files'].keys() == rows.keys() and len(rows) == 350
        items = {k: get(root/f'{k}.json', h) for k,h in ref['files'].items()}
        err = max(abs(v['vus']-rows[k]['rank'][arm]['fast250']) for k,v in items.items())
        assert err <= 1e-9
        out[arm] = dict(receipt=pin, max_error=err, files=len(items),
                        quick_hits=sum(v['status']=='HIT' for v in items.values()),
                        seconds=sum(v['seconds'] for v in items.values()),
                        vus=float(np.mean([v['vus'] for v in items.values()])))
    print(out, put('native.json', dict(arms=out, upstream=UPSTREAM, code=file(__file__))))


if __name__ == '__main__':
    {'run':run, 'verify':verify}[sys.argv[1]](*sys.argv[2:])
