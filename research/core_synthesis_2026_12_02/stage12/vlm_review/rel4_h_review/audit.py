"""Read only the two pinned public archives, without loading their code."""
from collections import Counter, defaultdict
import csv
from datetime import datetime
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

E0 = 'f13eddc73a0a9108d704ff73de47a1b0711e998d324c286e9fa6e6ac77447481'
H = '69959b5e8be3f3c2d282a78eac092354a0bfd47a2291b2691d0177d3db1e1218'


class Public:
    def __init__(self, path, pin):
        assert sha256(Path(path).read_bytes()).hexdigest() == pin
        with ZipFile(path) as z:
            assert len(z.namelist()) == len(set(z.namelist())) and not z.testzip()
            self.data = {n.split('/',1)[1]:z.read(n) for n in z.namelist() if not n.endswith('/')}
        entries = self.data.pop('SHA256SUMS').decode().splitlines()
        assert len(entries) == len(self.data)
        assert {k:sha256(v).hexdigest() for k,v in self.data.items()} == {
            k:h for h,k in (line.split('  ') for line in entries)}
        self.meta = json.loads(self.data['manifest.json'])
        assert self.meta['D']=='NOT_RUN' and not self.meta['official_changes']
        self.src = defaultdict(dict)
        self.sizes = {}
        for r in self.rows('source'):
            key = r['panel'],r['table'],r['arm'],r['measure']
            s = r['source']
            assert s not in self.src[key]
            self.src[key][s] = float(r['total'])
            assert self.sizes.setdefault((r['panel'],s),int(r['n'])) == int(r['n'])
        print('SHA-256 OK',pin,'internal',len(entries),'source',sum(map(len,self.src.values())))

    def rows(self, table):
        return csv.DictReader(io.StringIO(self.data[table+'.csv'].decode()))

    def total(self, p, t, a, m):
        x = self.src[p,t,a,m]
        assert x and set(x) == {s for q,s in self.sizes if p==q}
        y = sum(x.values())
        assert y.is_integer()
        return int(y)

    def reconcile(self, tables):
        for t in tables:
            for r in self.rows(t):
                for m,v in r.items():
                    if m in ('panel','n','arm'):
                        continue
                    key = (r['panel'],t,r['arm'],m)
                    assert abs(sum(self.src.get(key,{}).values())-float(v))<1e-7, key


def run(e,h):
    e.reconcile(['bridge','constraints','witness_checks'])
    h.reconcile(['consensus','opportunity','calibration','paid','guard','empty','supply','responses_summary'])
    m = h.meta
    # Published UTC instants of comments 8154263470 and 8154585476 on PR 129.
    freeze,opening = (datetime.fromisoformat('2026-12-28T'+t+'+00:00').timestamp()
                      for t in ('14:56:04','15:07:26'))
    assert m['freeze_utc']<freeze<m['start']<m['last_find']<=m['first_cal']<m['end']<m['sealed_utc']
    assert m['sealed_utc']<opening==m['posted_utc']<m['open_utc']<m['eval_utc']
    assert m['requests']==m['unique_ids']==960 and m['payloads']==958 and m['retry']==0
    print('Chronology OK. Requests, payloads, generated:',m['requests'],m['payloads'],m['tokens'])
    counts = Counter()
    for r in h.rows('format'):
        p,a = r['panel'],r['arm']
        n = int(r['sent'])
        assert n==int(r['stop'])==int(r['invalid'])==int(r['json_fence'])
        for k in ('sent','http_ok','stopped','invalid'):
            assert h.total(p,'responses_summary',a,k)==n
        counts[p,a.split('_')[0]] += n
    assert counts=={('H33','find'):330,('B39','find'):390,('H33','read'):120,('B39','read'):120}
    for p,n in [('H33',33),('B39',39)]:
        def value(t,a,k):
            return h.total(p,t,a,k)
        assert value('consensus','main','invalid')==5*n and value('calibration','both','valid')==0
        for a in ('far_model','any_model'):
            assert value('paid',a,'edits')==value('guard',a,'unsafe')==0
            for k in ('single','short2','long','normal','repeat'):
                assert value('paid',a,k)==value('paid','O',k)
        print(p,'valid required',(95*5*n+99)//100,'O [S short2 long normal repeat]',
              *(value('paid','O',k) for k in ('single','short2','long','normal','repeat')))
        print('oracle O U O_V U_V full',*(value('opportunity',a,'S') for a in ('O','U','O_V','U_V','full')))
        print('fresh, empty',*(value('empty','model/'+k,'windows') for k in ('fresh','empty')))
    assert h.total('B39','opportunity','full','S')-h.total('B39','paid','O','single')==2
    bins = Counter()
    for r in h.rows('null_input'):
        if r['method']=='uniform':
            k,t = map(int,r['group'].split('_'))
            assert k==0 and not int(r['hits'])
            bins[t]+=int(r['n'])
    assert sum(bins.values())==165 and sum(k*v for k,v in bins.items())==84
    print('Targets per H33 window -> windows',sorted(bins.items()))
    for k in (1,2):
        print('max proposals at k =',k,'without other constraints',sum(min(t,k)*v for t,v in bins.items()))
    assert all(float(r['tail'])==1 and int(r['actual'])==0 for r in h.rows('null'))
    p='Full822'
    def b(a,k='S',goal='S'):
        return e.total(p,'bridge',a+'/'+goal,k)
    def c(a,k):
        if k in ("required","possible") and c(a,"targets")==0:
            return 0
        return e.total(p,'constraints',a,k)
    for a in ('W','without','UP','UPM','OM_raw','OM_61','remote_raw','remote_61'):
        assert b(a,'S','min')==b(a)==b(a,'S','max')
        assert c(a,'required')<=b(a,'M','min')<=b(a,'M','max')<=b(a,'M','first')<=c(a,'possible')
        assert b(a)+c(a,'loss')==b('W')
        print(a,'S, required, min/max M at S, first M/S, feasible',b(a),c(a,'required'),
              b(a,'M','min'),b(a,'M','max'),b(a,'M','first'),b(a,'S','first'),c(a,'possible'))
    assert b('W')-b('without')==27 and c('W','required')==26 and c('without','loss_files')==14
    assert b('OM_raw')-b('OM_raw','M')==b('OM_61')-b('OM_61','M')==671
    assert b('OM_raw','M')==165-bins[0]==52 and b('OM_61','M')==31
    print('source: O, target, W required, S lost without M, raw M, protected possible M, protected joint M')
    for s in ('S17','S18','S19'):
        def src(t,a,k):
            return int(e.src[p,t,a,k][s])
        o=int(h.src['H33','paid','O','single'][s])
        assert src('bridge','OM_61/S','S')==o+src('bridge','OM_61/S','M')
        assert src('constraints','W','targets')==h.src['H33','consensus','main','targets'][s]
        print(s,o,src('constraints','W','targets'),src('constraints','W','required'),
              src('constraints','without','loss'),src('bridge','OM_raw/S','M'),
              src('constraints','OM_61','possible'),src('bridge','OM_61/S','M'))
    print('E0 checks PASS. Historical H = TECHNICAL, autonomous performance unknown.')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    run(Public(sys.argv[1], E0), Public(sys.argv[2], H))
