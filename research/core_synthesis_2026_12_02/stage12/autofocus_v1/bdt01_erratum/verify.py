import sys,csv,hashlib
from pathlib import Path as P
p=P(sys.argv[1]);q=P(sys.argv[2]);assert hashlib.sha256(q.read_bytes()).hexdigest()=='87889917c10f03d6f8625ab3cbcb0b5bb78f896a6af269faaae23f9dd6d87415'
a,b=[list(csv.DictReader(f.open())) for f in [p,q]];assert len(a)==len(b)==600 and len({(v['panel'],v['arm'],v['rep']) for v in b})==600
for x,y in zip(a,b):
    assert x.keys()==y.keys() and all(x[k]==y[k] for k in x if k!='unpermutable')
    assert int(y['unpermutable'])==dict(U350=[957,960,955],U279=[840,843,839])[y['panel']][['R-MOVE','R-POS','R-ALT'].index(y['arm'])]
assert sum(x!=y for x,y in zip(a,b))==400;print('PASS: 400 corrections to one field, no other edits')
