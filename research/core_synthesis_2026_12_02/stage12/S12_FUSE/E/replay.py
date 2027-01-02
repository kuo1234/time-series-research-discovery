"""Standard library. With points.f64 on kuo also verify every score and re-pool max."""
import csv, gzip, hashlib, json, struct
from pathlib import Path
from itertools import accumulate
from contextlib import nullcontext


def sha(data):
    return hashlib.sha256(data).hexdigest()


meta=json.loads(Path('archive.json').read_text())
raw=Path('means.f64.gz').read_bytes()
assert sha(raw)==meta['means_sha256']
means=gzip.decompress(raw)
with open('events.csv') as f:
    rows={(r['id'],r['region'],r['system']):r for r in csv.DictReader(f)}
path=Path('points.f64'); digest=hashlib.sha256(); offset=0
with path.open('rb') if path.exists() else nullcontext() as points:
    for m in meta['records']:
        r=rows.pop((m['id'],m['region'],m['system']))
        n=m['n'];lo=m['lo'];hi=m['hi'];cut=m['cut']
        assert [lo,hi,cut,n,m['T']]==[int(r[k]) for k in ('lo','hi','cut','N','T')]
        starts=[t for t in range(cut,hi-239,60) if t>=lo]
        assert len(starts)==n and starts[0]==m['first'] and m['offset']==offset
        block=means[offset:offset+8*n];offset+=8*n
        assert sha(block)==m['sha256']
        scores=struct.unpack(f'<{n}d',block)
        chosen=[];blocked=set()
        for i in sorted(range(n),key=lambda i:-scores[i]):
            if i not in blocked:
                chosen.append(starts[i]);blocked.update((i-1,i,i+1))
            if len(chosen)==(n+99)//100:break
        assert ' '.join(map(str,chosen))==r['selected']
        if points:
            assert points.tell()==m['points_offset']
            buf=points.read(8*m['T']);digest.update(buf)
            assert sha(buf)==m['points_sha256']
            if m['system'].startswith('max+'):
                c=list(accumulate(struct.unpack_from(f'<{hi-lo}d',buf,lo*8),initial=0.))
                assert scores==tuple((c[t-lo+240]-c[t-lo])/240 for t in starts)
    if points: assert not points.read(1) and digest.hexdigest()==meta['points_sha256']
assert not rows and offset==len(means)
print(len(meta['records']), 'rankings verified;',offset//8,'windows; points:',path.exists())
