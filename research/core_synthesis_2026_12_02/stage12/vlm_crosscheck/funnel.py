"""After-scoring diagnostic only: no proposal is fed back into the queue."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import csv
import gzip
import json
import sys
import numpy as np
from ceiling import TRANSFER
from decide import LOCAL, FREEZE, checked
from score import ROSTER


def inspect(local,root,freeze,roster,truth):
    rows = json.loads(checked('private/transfer.json',TRANSFER))
    pins = json.loads(checked(local/'public/pred_seal.json',LOCAL))['files']
    old = json.loads(checked(freeze,FREEZE))['historical_queue_and_receipts']
    def read(name):
        return map(json.loads,checked(root/name,old[name]).splitlines())
    answers = {r['body']:r['answer'] for r in read('micro/answers.jsonl')}
    micro = {}
    for q in read('micro/queue.jsonl'):
        values = []
        for v in q['views']:
            ans = answers[v['body']]
            values.append(q['seed']-2+v['slots']['ABCDE'.index(ans)] if ans in list('ABCDE') else ans)
        micro[q['key'],q['j']] = (values[0] if len(values)==2 and values[0]==values[1] else 'split',len(values)==2)
    meta = {r['key']:r for r in csv.DictReader(checked(roster,ROSTER).decode().splitlines())}
    src = sorted({meta[k]['source'] for k in rows})
    result = []
    for j,(k,row) in enumerate(sorted(rows.items())):
        ev = json.loads(gzip.decompress(checked(local/'private'/(k+'.json.gz'),pins[k])))['evidence']
        cells = {v['j']:v for v in ev if v['W']==60}
        y = np.load(truth/(k+'.npy')).astype(np.int8)
        assert sha256(y.tobytes()).hexdigest()==meta[k]['label_sha256']
        singles = set(np.flatnonzero((y==1)&(np.r_[0,y[:-1]]==0)&(np.r_[y[1:],0]==0)))
        for l,r,_ in row['old']:
            singles -= {x for x in singles if l<=x<r}
        for g,pool in row['pools'].items():
            c = Counter()
            for v in pool:
                points = [x for x in singles if v['l']<=x<v['r']]
                c['frames']+=int(bool(points))
                c['multi']+=int(len(points)>1)
                c['raw']+=int(v['x'] in points)
                for x in points:
                    c['visible']+=1
                    t = cells.get(x//60)
                    if not t:
                        continue
                    c['scheduled']+=1
                    if not t['asked']:
                        continue
                    c['asked']+=1
                    if t['sign']!=1:
                        c['negative' if t['sign']==-1 else 'undecided']+=1
                        continue
                    c['positive']+=1
                    a = t['start']
                    if a is None:
                        continue
                    c['first_valid']+=1
                    if not a<=x<a+5:
                        continue
                    c['grid_contains']+=1
                    if (k,x//60) not in micro:
                        continue
                    z,asked = micro[k,x//60]
                    if not asked:
                        continue
                    assert z==t['micro']
                    c['micro_asked']+=1
                    c['micro_exact']+=int(z==x)
            fields = ('visible frames multi raw scheduled asked negative undecided positive '
                      'first_valid grid_contains micro_asked micro_exact').split()
            result.append(dict(file=f'F{j:03}',source=f'S{src.index(meta[k]["source"]):02}',group=g,
                               **{name:c[name] for name in fields}))
    with open('public/funnel.csv','x',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(result)


if __name__=='__main__':
    assert __debug__
    inspect(*map(Path,sys.argv[1:]))
