"""R7 selected AFTER reviewing the quick table. Only verify VUS-PR."""
import sys
import time
import json
import numpy as np
from pathlib import Path as P
from native_vus import OPEN, SEAL, UPSTREAM, VP, SC, preflight
from base import array, get, file, put


def replay(pin, quick_pin):
    assert file(__file__) == pin
    rec = get('receipt.json', quick_pin)
    assert rec['opening'] == OPEN and get('opened.json', OPEN)['sealed'] == SEAL
    quick = get('rows.json', rec['rows'])
    s, m = preflight(SEAL)
    links = get('links.json', get('stage.json', m['stage'])['links'])
    assert quick.keys() == links.keys() == s['files'].keys()
    labels = get(VP/'out/REAL_opened.json', '15cdf548382ecf008968ac162689c44120fff9e3d5fb89be1ab0debad59b0887')['truth']
    sys.path.insert(0, str(SC.resolve()))
    import cache
    assert file(cache.__file__) == 'f0c31b4201bb88f11f2fb66aa0b1d9eaf83ed770b7a0210aec60ba3a13338ca6'
    assert file(cache.basic_metrics.__file__) == UPSTREAM
    root = P('replay_R7')
    root.mkdir(exist_ok=True)
    entries, errors, scores, times = {}, [], [], []
    for k in sorted(links, key=lambda t: -(P('pred')/f'{t}.npz').stat().st_size):
        key = links[k]['key']
        h = s['files'][k]['sha']
        source = [quick_pin, pin, UPSTREAM, 'R7', h, labels[key]]
        dest = root/f'{k}.json'
        if not dest.exists():
            lab = array(VP/'private/REAL/labels'/f'{key}.npz', labels[key])
            x = array(P('pred')/f'{k}.npz', h)['R7']
            z = (x-x.min())/np.ptp(x) if np.ptp(x) else np.zeros_like(x)
            start = time.monotonic()
            vus = float(cache.basic_metrics.generate_curve(
                lab['y'].astype(int), z, int(lab['w']), 'opt', 250)[-1])
            tmp = dest.with_suffix('.pending')
            tmp.write_text(json.dumps(dict(source=source, vus=vus, seconds=time.monotonic()-start),
                                      allow_nan=False))
            tmp.rename(dest)
        row = json.loads(dest.read_bytes())
        assert row['source'] == source and 0 <= row['vus'] <= 1
        errors.append(abs(row['vus'] - quick[k]['rank']['R7']['fast250']))
        assert errors[-1] <= 1e-9
        scores.append(row['vus'])
        times.append(row['seconds'])
        entries[k] = file(dest)
        if len(entries) % 50 == 0:
            print('R7',len(entries))
    assert file(__file__) == pin and len(entries) == 350
    receipt = put(root/'receipt.json', dict(files=entries, code=pin, opening=OPEN))
    out = dict(selected_after_quick=True, receipt=receipt, code=pin, files=len(entries),
               upstream=UPSTREAM, vus=float(np.mean(scores)), max_error=max(errors), seconds=sum(times))
    print(out, put('selected.json', out))


if __name__ == '__main__':
    replay(*sys.argv[1:])
