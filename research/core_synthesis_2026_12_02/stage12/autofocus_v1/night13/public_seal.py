"""Prepare non-identifying commitments, independently verifying the full blind replay."""
from collections import Counter
from pathlib import Path as P
import sys
from rankwork import CPU,ARMS,preflight,sha,write,get


def main(pin):
    files,m = preflight(CPU,pin)
    seal = get(CPU/'sealed.json',pin)
    cfg = get(CPU/'freeze.json',seal['freeze'])
    assert seal['freeze']=='3f4fe2536072c56c76387e8518998345f46b00e37e20f27973339a1c1e825f97'
    assert len(files)==cfg['count']==396 and m['files'].keys()==files.keys()
    counts = Counter()
    for v in files.values():
        t = v['meta']['targets']
        assert len(t['short'])<=25 and len(t['long'])==len(t['bands'])<=5 and len(t['outside'])<=5
        counts.update({a:len(t[a]) for a in ('short','long','outside')})
    print('FREEZE_PUBLIC',write(P('freeze_public.json'),dict(cfg,sha256=seal['freeze'],
          smoke_seal='67c9d4d515c9cd3bdebab90626379e91abcb99018e22cbef6c09a1f6f6f4f20d')))
    print('SEAL_PUBLIC',write(P('seal_public.json'),dict(at=seal['at'],sha256=pin,
          elapsed=seal['at']-cfg['at'],replay=seal['replay'],arms=ARMS,targets=counts,
          score_driver=sha(P('rankwork.py')),freeze=seal['freeze'])))
    print('TARGETS',dict(counts))


if __name__=='__main__':
    main(sys.argv[1])
