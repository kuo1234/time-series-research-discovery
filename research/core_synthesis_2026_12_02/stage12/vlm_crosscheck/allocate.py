"""Secondary diagnostic defined after looking at blind action counts only."""
from pathlib import Path
import json
import sys
from hashlib import sha256
import numpy as np
from decide import BASE,checked

SEAL = '12883d426455d0a8c7055a975c250d53e0eb89a1a0ccb8865486dcc1a83790b3'
ARMS = ['AGREE','POS','TOP_AGREE','TOP_POS','FIRST']


def run(base):
    rows = json.loads(checked('private/sealed.json',SEAL))
    pins = json.loads(checked(base/'out/pred_seal.json',BASE))['files']
    for panel in ['Bi','CAP240']:
        group = [r for r in rows if r['panel']==panel]
        ranks = {}
        for r in group:
            r['batch'] = {}
            if not r['out']:
                continue
            k = r['key']
            path = base/'private'/(k+'.npz')
            checked(path,pins[k])
            with np.load(path) as z:
                d = z['M2_NONE']
            i, = r['pick']['RAW']['selected']
            peak = r['out'][i]['raw']
            ranks[k] = dict(z=(peak-d.mean())/(d.std() or 1.0),
                            rank=(np.sum(d<peak)+0.5*np.sum(d==peak))/len(d),
                            absolute=peak)
        for name in ARMS:
            n = sum(bool(r['pick'][name]['selected']) for r in group)
            for control in ('z','rank','absolute'):
                top = set(sorted(ranks,key=lambda k:(-ranks[k][control],sha256(k.encode()).digest()))[:n])
                assert len(top)==n
                for r in group:
                    r['batch'].setdefault(name,{})[control] = r['pick']['RAW']['selected'] if r['key'] in top else []
    b = json.dumps(rows,sort_keys=True).encode()
    with open('private/batch.json','xb') as f:
        f.write(b)
    print(sha256(b).hexdigest())


if __name__=='__main__':
    assert __debug__
    run(Path(sys.argv[1]))
