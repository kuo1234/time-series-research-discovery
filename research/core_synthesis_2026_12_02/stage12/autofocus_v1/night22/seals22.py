"""Blind S1 and S2. Reopen immutable receipts in a restricted process, without labels."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common22 import *
from payment22 import l,READY,JOINT,S0,challenge,VISUAL
from receive22 import ADD
from joint22 import axis_pin
import export_lc1

PINS=dict(R22='9b90356d1ba79f525e9875f339cea5cfc09b890e7355fa9d1a0e3500bd0495dc',
          payments='fe0204547ec97874bcbde7c9747f59c9c5d601664df036869afd590d5732e4b0',
          G22='494939e9e309e207269f7871c52c9f17d746d56613a8a9c406fd622601d3b85b')
CHECKS=dict(payments='payment22.py',G22='grid22.py',R22='read22.py',S22='read22.py',W22='window22.py')

def keys(want,actual):
    assert len(want)==len(set(want))==len(actual) and set(want)==set(actual)

def verify_rank(j,curves,aux,records,arm):
    n=len(j)
    assert j.dtype==np.float64 and j.shape==(n,) and np.isfinite(j).all()
    keys(records,curves)
    for name,x in curves.items():
        assert x.shape==j.shape and x.dtype==j.dtype and digest(x)==records[name]
        assert np.isfinite(x).all() and np.all(x<=j) and np.all(x>=j-.1*np.ptp(j))
    maps={}
    expected=set()
    for w in s.GLOBAL:
        views=[]
        for side,t in zip('AB',bg.axes(n,w)[1:]):
            if not len(t):
                views.append((np.full(n,.5),np.zeros(n,int)))
                continue
            tags=[f'{p}{w}{side}' for p in ('count','third','view')]
            expected.update(tags)
            count,third,score=[aux[k] for k in tags]
            assert count.shape==(len(t),) and count.dtype.kind in 'iu'
            assert third.shape==score.shape==(len(t),15) and third.dtype==np.int64
            assert score.dtype==np.float64 and ((score>=0)&(score<=1)).all()
            pool=t[np.linspace(0,len(t)-1,min(len(t),67),dtype=int)]
            m=len(pool)-np.searchsorted(pool,t+w)+np.searchsorted(pool,t-w,'right')
            assert np.array_equal(count,np.minimum(m,64))
            valid=count>=8
            assert np.all(third[~valid]==-1) and np.all(score[~valid]==.5)
            assert np.isin(third[valid],pool).all() and (abs(third[valid]-t[valid,None])>=w).all()
            views.append(bg.paint(n,t,w,score,count))
        maps[w]=(np.maximum(views[0][0],views[1][0]),np.minimum(views[0][1],views[1][1]))
    keys(expected,aux)
    for suffix,rule in [('','both'),('_240','240'),('_960','960'),('_NO_SHORT','no_short')]:
        assert digest(bg.revise(j,maps,rule=rule)[0])==records[arm+suffix]
    if arm=='S22':
        assert records['S22_REDRAW']==records['S22']

def verify_decisions(f,arms):
    assert arms['O']==list(f.original)
    def drops(after):
        return [len(set(f.part(a))-set(after)) for a in f.starts]
    for name,pts in arms.items():
        assert all(type(p) is int for p in pts) and sorted(pts)==pts
        parts=loc.ctx_windows(f.length,pts,f.starts)
        assert not set(f.fixed).intersection(set(f.original)-set(pts))
        for a,part in parts.items():
            old=set(f.part(a))
            assert len(old)==len(part) and len(old-set(part))<=(2 if name=='two' else 1)
            assert all(loc.covered(d,part,f.fixed,f.length) for d in old-set(part))
            if name!='near':
                assert all(min(abs(p-q) for q in f.original)>=3 for p in set(part)-old)
        if name.startswith('equal_'):
            assert drops(pts)==drops(arms['LC1'])

def inspect(k):
    d=idx[k]
    v=load(OLD/'geometry'/(k+'.json'),d['geometry'])
    o=v['o']
    r=books['joint_cache']['files'][k]
    m=load(JOINT/k/'manifest.json',r['manifest'])
    assert (m['key'],m['n'],m['raw_digest'],m['d0_digest'])==(k,d['n'],d['signal'],d['d0'])
    assert m['parent_digest']==l.digest(['NIGHT21',v['case']['boxes'],v['first']])
    assert m['starts']==o['starts']==v['ctx'][:5] and m['axis_digest']==axis_pin(d['n'],o['starts'])
    f=l.File(d['n'],tuple(sorted(o['starts'])),tuple(sorted(o['marks'])),tuple(sorted(v['case']['anchors'])))
    assert m['O']==list(f.original) and m['P0']==list(f.fixed)
    assert r['priority']==[o['starts'].index(a) for a in f.starts] and r['quota']==[len(f.part(a)) for a in f.starts]
    z=arrays(JOINT/k/'maps.npz',r['maps'])
    slots=load(JOINT/k/'slots.json',r['slots'])
    assert encode(export_lc1.compute(m,z))==encode(slots)
    pay=load(H/'payments'/(k+'.json'),books['payments']['files'][k])
    assert pay['prior']==r['slots'] and pay['arms']['LC1']==slots['visual']
    keys((set(cfg['controls'])-{'L3b'})|{'equal_'+a for a in ('uniform','V','ink','early','random')},pay['arms'])
    verify_decisions(f,pay['arms'])
    for a,w in zip(f.starts,slots['windows']):
        row=pay['windows'][str(a)]
        assert sum(row['first'].values())==61*w['k']==len(w['checks'])
        assert row['all']['fixed']==[[a,g[0]['p'],g[0]['d'],g[0]['r']] for g in w['slots']]
    if 'W22' in books:
        item=load(H/'W22'/(k+'.json'),books['W22']['files'][k])
        maps={int(a):x for a,x in arrays(H/'W22'/(k+'.npz'),item['views']).items()}
        keys(v['ctx'],maps)
        for i,a in enumerate(f.starts):
            assert np.array_equal(maps[a],np.stack((z['z21'][i],z['z15'][i])))
        assert encode(item)==encode(dict(views=item['views'],**challenge(f,o['starts'],maps)))
        for name in cfg['transfer']:
            slate=item[name]
            new=loc.ctx_windows(f.length,slate['marks'],slate['starts'])
            assert [len(new[a]) for a in slate['starts']]==[len(f.part(a)) for a in o['starts']]
            assert sum(a!=b for a,b in zip(o['starts'],slate['starts']))<=1
    if k in books['G22']['files']:
        grid=load(H/'G22'/(k+'.json'),books['G22']['files'][k])
        assert len(grid)==3*3*2*7
        for label,rows in grid.items():
            w=int(label.split('/')[1])
            axis=s.starts(d['n'],w)
            assert [q['position'] for q in rows]==axis[sorted({0,len(axis)//2,len(axis)-1})].tolist()
            for q in rows:
                left,right=set(q['base']),set(q['after'])
                assert left and right and q['intersection']==len(left&right)
                assert q['overlap']==len(left&right)/len(left|right)
    j=arrays(OLD/'historical'/(k+'.npz'),d['tracks'])['J14']
    assert digest(j)==d['j'] and len(j)==d['n']
    arms=[]
    for arm in ('R22','S22'):
        if arm not in books:
            continue
        rec=books[arm]['files'][k]
        assert rec['j']==d['j'] and rec['n']==d['n']
        curves=arrays(H/arm/(k+'.npz'),rec['curves'])
        aux=arrays(H/arm/(k+'_aux.npz'),rec['aux'])
        verify_rank(j,curves,aux,rec['fields'],arm)
        arms.extend(curves)
    keys(ranking,arms)
    return len(j)

def verify(workers,omissions):
    global cfg,idx,books,ranking
    cfg=frozen(S0)
    idx=roster(cfg)
    assert len(idx)==870 and digest(encode(sorted(idx)))==cfg['keys']
    assert set(omissions)<={'S22','W22'} and all(v in ('TECHNICAL','INCOMPLETE','NOT_RUN') for v in omissions.values())
    assert all(not (H/f/'done.json').exists() for f in omissions)
    ranking=[a for a in cfg['ranking'] if 'S22' not in omissions or (a.startswith('R22') and a!='R22_REDRAW')]
    ready=load(JOINT/'READY.json',READY)
    assert ready['pin']==S0 and ready['pairs']==1326750
    sample=load(OLD/'render/sample.json',cfg['sample'])
    assert len(sample)==len(set(sample))==42 and set(sample)<=idx.keys()
    hashes=dict(PINS,joint_cache=ready['book'])
    for name in {'S22','W22'}-omissions.keys():
        hashes[name]=sha(H/name/'done.json')
    books={f:load(H/f/'done.json',h) for f,h in hashes.items()}
    deps={}
    for name,book in books.items():
        assert cfg['utc']<book['start']<book['utc']<time.time() and book['reverse'] is True
        keys(sample if name=='G22' else idx,book['files'])
        if name=='joint_cache':
            assert book['pin']==S0 and book['code']==sha(H/'joint22.py')
            continue
        rec=load(H/name/'recipe.json',book['pin'])
        assert rec['s0']==S0 and book['code']==rec['code']==sha(H/CHECKS[name])
        if name=='payments':
            assert rec['ready']==READY and rec['visual']==VISUAL and ready['utc']<book['start']
        if name in ('R22','S22'):
            assert rec['device']==ADD and rec['index']==cfg['index'] and rec['arm']==name
            if name=='S22':
                valid=load(H/'validate_bank/accepted.json',rec['bank'])
                assert valid['add']==ADD and valid['utc']<book['start'] and valid['metrics']['batches']==46575
                keys(idx,valid['files'])
                deps['signed']=rec['bank']
        if name=='W22':
            gpu=load(H/'windows/done.json',rec['gpu'])
            assert len(gpu['files'])==4231 and gpu['utc']<book['start'] and rec['pay']==sha(H/'payment22.py')
            for unit,h in gpu['files'].items():
                path=H/'windows'/unit
                item=load(path.with_suffix('.json'),h)
                assert item['pin']==gpu['pin'] and sha(path.with_suffix('.npz'))==item['out']
                assert unit==digest(encode([item['signal'],item['job'][1]]))
            deps['windows']=rec['gpu']
    restrict([OLD/'geometry',OLD/'historical',*(H/name for name in books)],
             [OLD/'render',OLD/'rank',OLD/'alarm',OLD/'location',H/'D22'])
    with ProcessPoolExecutor(workers) as pool:
        size=sum(pool.map(inspect,sorted(idx,key=lambda k:-idx[k]['n'])))
    assert size==33768217
    return dict(s0=S0,keys=cfg['keys'],books=hashes,parents=deps,ready=READY,ranking=ranking,
                omissions=omissions,files=870,points=size,windows=4350,paid=21750,holm=2)

def run(stage,workers,*args):
    env()
    start=time.time()
    workers=int(workers)
    assert 1<=workers<=12 and stage in ('seal','open') and not (H/'opened.json').exists()
    if stage=='seal':
        assert not (H/'S1.json').exists()
        missing=dict(arg.split('=',1) for arg in args)
        assert len(missing)==len(args)
    else:
        pin,=args
        prior=load(H/'S1.json',pin)
        assert prior['start']<prior['utc']<start and prior['checker']==sha(__file__)
        missing=prior['omissions']
    with ProcessPoolExecutor(1) as pool:
        result=pool.submit(verify,workers,missing).result()
    if stage=='open':
        assert all(prior[k]==v for k,v in result.items())
        result['s1']=pin
    path=H/('S1.json' if stage=='seal' else 'opened.json')
    print(stage,write(path,dict(result,start=start,utc=time.time(),checker=sha(__file__))),missing)

if __name__=='__main__':run(*sys.argv[1:])
