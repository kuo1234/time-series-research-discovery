"""Post-S2 entry point; keep parent permissions and its receipts separate."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common22 import H,OLD,env,load,write,sha,arrays,digest,encode,np,time,AUDIT,frozen,roster,resource,ProcessPoolExecutor
from seals22 import S0,keys
import native21 as parent

class Open:
    def __init__(self,pin):
        env()
        self.pin=pin
        op=self.opened=load(H/'opened.json',pin)
        first=load(H/'S1.json',op['s1'])
        cfg=self.cfg=frozen(S0)
        assert op['checker']==first['checker']==sha(H/'seals22.py') and op['s0']==S0
        assert cfg['utc']<first['start']<first['utc']<op['start']<op['utc']<time.time()
        assert {k:v for k,v in first.items() if k not in ('start','utc')}=={
            k:v for k,v in op.items() if k not in ('start','utc','s1')}
        self.idx=roster(cfg)
        self.audit=audit=load(OLD/'public2/audit.json',AUDIT)
        assert op['keys']==cfg['keys']==audit['keys']==digest(encode(sorted(self.idx)))
        assert audit['evaluator']==cfg['evaluator'] and op['files']==len(self.idx)==870
        assert all(sha(OLD/k)==h for k,h in audit['code'].items())
        self.prev=b=parent.Batch(audit['s2'])
        self.keys=b.keys
        self.items=b.items
        self.owners=b.owners
        self.labels=b.labels
        keys(self.keys,self.idx)
        self.books={k:load(H/k/'done.json',h)['files'] for k,h in op['books'].items()}
        for k,rows in self.books.items():
            keys(b.repeat if k=='G22' else self.keys,rows)
        self.ledger=load(OLD/'ledger.json',audit['ledger'])
        assert self.ledger['pin']==b.pin and self.ledger['work']==audit['work']
        keys(self.keys,self.ledger['files'])
        self.arms=op['ranking']
        self.base=cfg['base']

    def ranking(self,k):
        result={}
        for prefix in ('R22','S22'):
            if prefix not in self.books:
                continue
            rec=self.books[prefix][k]
            out=arrays(H/prefix/(k+'.npz'),rec['curves'])
            assert {a:digest(x) for a,x in out.items()}==rec['fields']
            assert all(x.dtype==np.float64 and x.shape==(self.items[k]['n'],) and np.isfinite(x).all()
                       for x in out.values())
            assert not result.keys() & out.keys()
            result.update(out)
        keys(self.arms,result)
        return result

    def old_rank(self,k):
        r=load(OLD/'rank'/(k+'.json'),self.ledger['files'][k])
        assert (r['key'],r['pin'],r['work'],r['truth'])==(
            k,self.prev.pin,self.ledger['work'],self.items[k]['truth'])
        assert max(r['data']['errors'].values())<=1e-9
        return r['data']

    def outputs(self,stage,k):
        return load(H/stage/(k+'.json'),self.books[stage][k])

def unit(k):
    p=dest/(k+'.json')
    identity=dict(code=code,key=k,pin=b.pin,truth=b.items[k]['truth'])
    if p.exists():
        h=sha(p)
        r=load(p,h)
        assert all(r[a]==v for a,v in identity.items())
        return k,h
    cpu=time.process_time()
    data=inspect(b,k)
    r=dict(identity,data=data,cpu=time.process_time()-cpu,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    parent.m.prior.write(p,r)
    return k,sha(p)

def evaluate(name,fn,pin,workers,setup=None,dependencies=()):
    global b,dest,inspect,code
    start=time.time()
    b=Open(pin)
    inspect=fn
    code={Path(p).name:sha(p) for p in (fn.__code__.co_filename,__file__,*dependencies)}
    dest=H/name
    dest.mkdir(exist_ok=True)
    assert not (dest/'done.json').exists() and 1<=int(workers)<=12
    if setup:
        code.update(setup(b))
    with ProcessPoolExecutor(int(workers)) as pool:
        files=dict(pool.map(unit,sorted(b.keys,key=lambda k:-b.items[k]['n'])))
    keys(b.keys,[f.stem for f in dest.glob('*.json')])
    print(name,write(dest/'done.json',dict(files=files,pin=pin,code=code,start=start,utc=time.time())))
