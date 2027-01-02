"""Post-hoc single contrast, declared after reading the 24-arm aggregate.

Prefer a strict swap if available, otherwise use the equal-box/point U2
boundary adjustment. Uses pre-sealed decisions only. No threshold search.
"""
import sys
import time
import numpy as np
from seal11 import get, put, file, code

SEAL = '6514c297d2b3641762db2d4a01880eef6e54a9fee7224acc1e31300eb7509086'
PARENT = 'caae8d7142556da1e396f9e00b0d032ecbbeed17a8add56fd30f32caa5b51c00'


def choose(alarms):
    return 'Xstrict' if alarms['Xstrict'][0] != alarms['M2'][0] else 'Y_U2'


def seal():
    s = get('sealed.json',SEAL)
    assert get('freeze.json',s['freeze'])['code'] == code()
    a = {k:choose(r['meta']['alarms']) for k,r in s['files'].items()}
    assert len(a) == 396 and all(choose(s['files'][k]['meta']['alarms']) == a[k] for k in reversed(a))
    print('FOLLOW',put('follow_seal.json',dict(parent=PARENT,source=SEAL,code=file(__file__),
                                             choices=a,at=time.time())))


def compare(pin):
    from open11 import opened
    from tables11 import totals,stats
    from metrics11 import evaluate
    from open11 import read_one
    s = get('follow_seal.json',pin)
    assert s['parent'] == PARENT and s['source'] == SEAL and s['code'] == file(__file__)
    prior = get('summary.json',PARENT)
    rec = get('receipt.json',prior['receipt'])
    rows = get('rows.json',rec['rows'])
    real,_,_ = opened(rec['opening'])
    assert rows.keys() <= s['choices'].keys()
    for k,r in rows.items():
        a = s['choices'][k]
        r['alarms'] = {name:r['alarms'][name] for name in ('M2','Y_U2','Xstrict')}
        r['alarms']['H'] = r['alarms'][a]
        if r['clean']:
            continue
        item = real[k]
        y,_,_ = read_one(k,item)
        masks,centers = {},{}
        for name in ('M2',a):
            boxes,pts = item[0]['meta']['alarms'][name]
            mask = np.zeros(len(y),bool)
            for i,j in boxes:
                mask[i:j] = True
            masks[name] = mask
            centers[name] = np.array(pts,dtype=int)
        assert evaluate(y,masks,centers)[a].items() <= r['alarms']['H'].items()
    data = list(rows.values())
    rr = [r for r in data if not r['clean']]
    out = {}
    for name,group in [('U350',rr),('U279',[r for r in rr if r['outside']]),
                       ('OMIT30',[r for r in rr if not r['pilot']]),('CLEAN',[r for r in data if r['clean']])]:
        t = totals([r['alarms']['H'] for r in group])
        for k in ('added_hit','added_boxes','removed_hit'):
            t.pop(k,None)
        b = prior['panels'][name]['alarms']['M2']
        assert t['boxes'] == b['boxes'] and t['points'] == b['points']
        out[name] = dict(counts=t)
        if name != 'CLEAN':
            out[name]['paired'] = stats(group)['alarm']['H']
            sources = set(r['source'] for r in group)
            differences = [sum(r['alarms']['H']['short']-r['alarms']['M2']['short']
                               for r in group if r['source']==src) for src in sources]
            out[name].update(short_wins=sum(v>0 for v in differences),short_losses=sum(v<0 for v in differences),
                             omit_best=sum(differences)-max(differences))
    print('FOLLOW RESULT',put('follow.json',dict(panels=out,seal=pin,code=file(__file__))))


if __name__ == '__main__':
    {'seal':seal,'compare':compare}[sys.argv[1]](*sys.argv[2:])
