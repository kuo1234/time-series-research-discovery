from pathlib import Path as P
import sys,hashlib,json
if not __debug__:raise RuntimeError('checks required')
r=P(sys.argv[1]) if len(sys.argv)>1 else P(__file__).resolve().parent
for i,h in [(2,'9307c067f80e71e8b8a47c27460a4ece6b985cf105f0aae1c821717c281dfc78'),(3,'9517aa536818c1f8bdf30992f0e385da27f7b25276592a6e99a5e6b521f62b16')]:
    f=f'summary{i}.json';data=(r/'corrected'/f).read_bytes();assert hashlib.sha256(data).hexdigest()==h
    old=json.loads((r/f).read_bytes());sources=json.loads((r/'audit.json').read_bytes())['corrected_sources']
    for name,n in sources.items():
        base=old.get('results',old)[name]['base'];assert base['sources']==0;base['sources']=n
    assert old==json.loads(data)
print('PASS: exactly four source-count corrections; no other field changed')
