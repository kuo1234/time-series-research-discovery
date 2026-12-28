"""Private join, only after the three seals have been posted."""
from datetime import datetime
from collections import Counter
import itertools
import json
from blind4 import D,W,H,B,OLD,PINS,read,s,config,digest,order,sha256,q,sys,os,time,np

LEDGER='cf775b2a787e0fbca40862557c5aa68f40e653951de44498d8b86eb95d369122'
MEASURE='c369a4c7c2b2d3e56f258a89f5245f7ea9b7ad964b5afaa8b8340f94c4d99f02'
KINDS=('single','short2','long')


def authenticate(pins):
    f,c,d=[read(W/(n+'.json'),h) for n,h in zip(('freeze','candidates','decisions'),pins,strict=True)]
    assert config()==f['config'] and c['freeze']==pins[0] and d['candidates']==pins[1]
    assert f['utc']<c['utc']<d['utc']<time.time() and not c['queue']
    assert len(c['files'])==870 and c['files'].keys()==d['choices'].keys()==c['views'].keys()
    return c,d


def announce():
    post=json.load(sys.stdin)
    pins=sys.argv[1:]
    assert post['issue_url'].endswith('/issues/129') and all(h in post['body'] for h in pins)
    t=datetime.fromisoformat(post['created_at']).timestamp()
    c,d=authenticate(pins)
    assert d['utc']<t<time.time()
    print(s.save(W/'opened.json',dict(post=post['id'],published=t,pins=pins,utc=time.time())))


def setup():
    op=read(W/'opened.json',os.environ['OPEN4'])
    c,d=authenticate(op['pins'])
    assert d['utc']<op['published']<op['utc']<=time.time()
    old=read(OLD/'private/candidates.json',PINS['rel3'])
    measured=read(OLD/'private/measured.json',MEASURE)
    ledger=read(H/'night17/public3_ledger.json',LEDGER)
    os.chdir(H/'night17')
    import score17 as src
    items=src.setup(ledger['pin'])
    reg=src.prior.registry()
    os.chdir(D)
    assert items.keys()==reg.keys()==c['files'].keys()==old['files'].keys()==measured.keys()
    for k,v in items.items():
        v.update(slate=c['files'][k],views=c['views'][k],actions=d['choices'][k],parent=reg[k]['x'],
                 source=reg[k]['source'],scope=reg[k]['scope'],old=old['files'][k],previous=measured[k],
                 native=ledger['files']['native'][k])
    return src,items


def load(src,k,d):
    v=read(W/'slates'/(k+'.json'),d['slate'])
    r=read(OLD/'private/slates'/(k+'.json'),d['old'])
    assert v['parent']==d['old'] and v['ctx']==r['options'][0] and v['n']==d['n']
    assert r['d0']['centers']==d['centers'] and not any(x['start']<0 for x in v['rows'])
    data=src.op.array(src.op.VP/f"private/REAL/labels/{d['name']}.npz",d['truth'])
    y=data['y'].astype(int)
    assert np.array_equal(y,data['y']) and np.isin(y,[0,1]).all() and len(y)==v['n']
    assert sha256(y.astype(np.int8).tobytes()).hexdigest()==d['previous']['truth']
    truth=src.alarm13.Truth(y,d['centers'])
    return Case(v,r,d['actions'],truth),truth


def fixed(src,k,d,case,truth):
    with np.load(s.check(B/d['lane']/(k+'.npz'),d['pred'])) as z:
        m,j=z['M2'],z['J14']
    native=read(H/'night17/native'/(k+'.json'),d['native'])
    assert native['truth']==d['truth'] and native['key']==k
    for arm,t in [('J14',j),('M2',m)]:
        assert native['data'][arm]['curve']==sha256(t.tobytes()).hexdigest()
    b=src.alarm13.bi(m,max(1,len(m)//100))
    mask=b>src.score14.threshold(b)
    assert case.v['mask']==sha256(mask.tobytes()).hexdigest() and mask[d['centers']].all()
    record=truth.measure(b,mask)
    row=truth.compare(record,record)
    ref=read(B/'alarm'/(k+'.json'),d['alarm'])['data']['alarm']['Bi/0.1/M2/M2']
    assert all(ref[name]==x for name,x in row.items())
    return dict(verified=1,author=float(row['author_file']),empty=int(row['empty']),alarm_normal=int(row['normal']),
                vus=native['data']['J14']['metrics']['VUS-PR'],centers=len(d['centers']),changes=0)


class Case:
    def __init__(self,v,r,actions,truth):
        self.v,self.actions=v,actions
        self.starts=sorted(v['ctx']['starts'])
        self.win={p:a for a in self.starts for p in range(a,a+61)}
        self.pos=sorted(self.win)
        assert len(self.pos)==305 and [row['start'] for row in v['rows']]==self.starts
        self.o=tuple(sorted(v['ctx']['marks']))
        self.vit=tuple(actions['V']['points'])
        assert list(self.o)==actions['O']['points'] and q.valid(self.o)
        self.ids=np.cumsum(np.diff(truth.y.astype(int),prepend=0)==1)*truth.y
        self.groups=[set(map(int,np.flatnonzero(truth.group[name])+1)) for name in KINDS]
        self.ignored=self.hit(range(r['first'],r['first']+61))
        for a,b in r['strict']['case']['boxes']:
            self.ignored.update(self.hit(range(a,b)))
        self.d0=self.hit(r['d0']['centers'])
        assert self.d0<=self.ignored
        self.available=self.hit(self.pos)
        self.target=self.available-self.ignored
        self.at={p:int(self.ids[p]) for p in self.pos}
        self.dense=[frozenset(range(int(i)+1,int(j)+2)) for i,j in truth.dense]
        short=self.groups[0]|self.groups[1]
        self.pairs=[[] for _ in range(4)]
        for i,gap in enumerate(truth.lo[1:]-truth.hi[:-1],1):
            if gap<240 and i in short and i+1 in short:
                self.pairs[sum(gap>t for t in (1,4,59))].append(frozenset((i,i+1)))
        self.visible_single={p for p in self.pos if self.at[p] in self.target & self.groups[0]}
        self.quota=Counter(self.win[p] for p in self.o)

    def hit(self,ps):
        return set(map(int,self.ids[list(ps)]))-{0}

    def edges(self,ps):
        return {(self.win[p],self.at[p]) for p in ps if self.at[p] in self.groups[2]}

    def metrics(self,ps):
        hit={self.at[p] for p in ps}-{0}
        fresh=hit-self.ignored
        normal=sum(self.at[p]==0 for p in ps)
        repeat=len(ps)-normal-len(fresh)
        assert repeat>=0
        return dict(k=len(ps),normal=normal,repeat=repeat,waste=normal+repeat,new=len(fresh),
                    **{a:len(fresh&g) for a,g in zip(KINDS,self.groups)})

    def valid(self,ps,level):
        assert q.valid(ps) and set(ps)<=self.win.keys()
        assert self.hit(self.o)<=self.hit(ps)
        if level!='P0':
            assert self.edges(self.o)<=self.edges(ps)
        if level not in ('P0','P1'):
            assert Counter(self.win[p] for p in ps)==self.quota
        if level.startswith('P3'):
            changed=Counter(self.win[p] for p in set(ps)-set(self.o))
            assert max(changed.values(),default=0)<=(1 if level=='P3a' else 2)


if __name__=='__main__':
    announce()
