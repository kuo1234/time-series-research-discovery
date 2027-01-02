"""Synthetic labels only. Require a complete blind reverse replay before joining cases."""
import sys,time,ctypes
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fixture_read22 import H,DEST,SRC,PLAN,CROPS,env,load,sha,write,arrays,digest,np,s
import phase21

LOCK='584b6aff57004a881283c84439625bb555c75318aa8bcf8c0b31fae9d1960757'
READER='60fbce9d69c952e7ad8dbffa3cdd9e17b40c8cfaa31ae59fb9e81301a2073a6d'
FIELDS=('energy','signed')
GLOBAL=[f+'_'+v for f in FIELDS for v in ('P','T')]
CAPS=(8,16,64)

def measure(v,t,spans,abstain,gap):
    assert v.shape==t.shape and len(v)>1 and np.isfinite(v).all() and (np.diff(t)>0).all()
    if abstain:
        peaks=(v>np.r_[-np.inf,v[:-1]])&(v>=np.r_[v[1:],-np.inf])
        ix=np.flatnonzero(peaks & (v>np.quantile(v,.95,method='higher')))
    else:
        ix=np.arange(len(t))
    pts=[]
    for i in ix[np.argsort(-v[ix],kind='stable')]:
        if all(abs(t[i]-p)>=gap for p in pts):
            pts.append(int(t[i]))
        if len(pts)==2:
            break
    assert abstain or len(pts)==2
    present=[(a,b) for a,b in spans if t.searchsorted(a)<t.searchsorted(b)]
    single=[a for a,b in present if b==a+1]
    long=[(a,b) for a,b in present if b-a>60]
    def hit(a,b):
        return any(a<=p<b for p in pts)
    exact=sum(a in pts for a in single)
    return dict(cases=1,points=len(t),positive=len(present),hits=sum(hit(a,b) for a,b in present),
        submitted=int(bool(pts)),paid=len(pts),peak=float(v.max()),rejected=int(not pts),
        normal=sum(not any(a<=p<b for a,b in spans) for p in pts),
        far=sum(not any(a-60<=p<b+60 for a,b in spans) for p in pts),
        singles=len(single),exact=exact,within1=sum(hit(a-1,a+2) for a in single),
        within2=sum(hit(a-2,a+3) for a in single),long=len(long),
        inner=sum(hit(a+30,b-30) for a,b in long),boundary=sum(hit(a,a+30) or hit(b-30,b) for a,b in long),
        pairs=int(len(single)==2),impossible=int(len(single)==2 and single[1]-single[0]<gap),
        double=int(exact==2),cross=int(len(spans)==2 and len(single)==1 and all(b-a==1 for a,b in spans)))

def score(x,spans):
    n=len(x['energy_P'])
    assert n in (1440,11520,23040) and all(0<=a<b<=n for a,b in spans)
    out={}
    def add(scope,arm,t,v):
        for policy,abstain,gap in [('pay',False,3),('offer',True,3),('recognition',False,1)]:
            out[f'{scope}/{arm}/{policy}']=measure(v,t,spans,abstain,gap)
    for arm in GLOBAL:
        add('global',arm,np.arange(n),x[arm])
    if n==1440:
        for field in FIELDS:
            for width in (15,30,'both'):
                arm=f'{field}_{width}'
                parts=[]
                for a in CROPS:
                    v=x[f'{field}_z{a}_{width}'][30:91]
                    add('crop'+str(a),arm,np.arange(a+30,a+91),v)
                    # Midpoint ties at the two shared endpoints go to the earlier crop.
                    parts.append(v if a==CROPS[0] else v[1:])
                add('overlap',arm,np.arange(570,751),np.concatenate(parts))
    else:
        for w in s.GLOBAL:
            valid=np.logical_and.reduce([x[f'count{w}_{c}'][:1440]>=8 for c in CAPS])
            t=np.flatnonzero(valid)
            assert 600 in t
            for c in CAPS:
                for field in FIELDS:
                    a=f'{field}_{w}_{c}'
                    add('prefix',a,t,x[a][t])
    return out

def paired(x,ref,spans):
    out={}
    for k in GLOBAL:
        delta=x[k]-ref[k]
        assert delta.shape==(1440,) and np.isfinite(delta).all()
        def stats(intervals):
            vals=[delta[a:b] for a,b in intervals]
            return sum(map(len,vals)),sum(float(v.sum()) for v in vals)
        total,diff=stats(spans)
        inner,center=stats([(a+30,b-30) for a,b in spans if b-a>60])
        boundary,edge=stats([seg for a,b in spans if b-a>60 for seg in ((a,a+30),(b-30,b))])
        out[k]=dict(points=total,diff=diff,inner=inner,center=center,boundary=boundary,edge=edge)
    return out

def context(cell):
    light=np.asarray(cell['brightness'])
    assert light.shape==(11,) and np.isfinite(light).all() and light[0]==light[1]
    delta=light[2:].reshape(3,3)-light[0]
    assert np.max(abs(delta[:,0]-delta[:,1]))<1e-12
    out={}
    for name,r in cell['rows'].items():
        near,shuffled,seam=r['medians']
        assert r['base']==r['repost'] and abs(r['base'])<1e-4
        out[name]=dict(frames=1,base=r['base'],normal=near,shuffle=shuffled,seam=seam,
                       above_seam=int(near>seam),above_shuffle=int(near>shuffled),
                       brightness=float(np.median(abs(delta[:,0]))),cut=float(np.median(abs(delta[:,2]))))
    return out

def stress(x):
    # Fixed normalized query prefix, same indices for every length and background.
    out={}
    for w in s.GLOBAL:
        ix=np.arange(w//2,1440)
        for c in CAPS:
            count=x[f'count{w}_{c}'][ix]
            assert count.min()>=8
            for field in FIELDS:
                name=f'{field}_{w}_{c}'
                v=x[name]
                normal=ix[abs(ix-600)>60]
                out[name]=dict(points=len(ix),normal=len(normal),sum=float(v[normal].sum()),
                               probe=float(v[600]),references=int(count.sum()),at_cap=int((count==c).sum()))
    for field in FIELDS:
        for c in CAPS:
            name=f'{field}_penalty_{c}'
            v=x[name]
            ix=np.arange(480,1440)
            normal=ix[abs(ix-600)>60]
            out[name]=dict(points=len(ix),normal=len(normal),sum=float(v[normal].sum()),probe=float(v[600]))
    return out

def await_read(tag):
    assert tag=='read1'
    p=H/(tag+'.request')
    req=load(p,sha(p))
    assert req['script']=='fixture_read22.py' and req['pin']==READER==sha(H/req['script'])
    assert req['args']==['synthetic1','3']
    exitfile=H/(tag+'.exit')
    if not exitfile.exists():
        api=ctypes.windll.kernel32
        api.OpenProcess.restype=ctypes.c_void_p
        pid=int((H/(tag+'.pid')).read_text())
        handle=ctypes.c_void_p(api.OpenProcess(0x100000,False,pid))
        print('QUEUED',tag,pid,flush=True)
        assert handle and api.WaitForSingleObject(handle,0xffffffff)==0
        api.CloseHandle(handle)
    ex=load(exitfile,sha(exitfile))
    assert ex['code']==0 and ex['log']==sha(H/(tag+'.log'))
    return sha(DEST/'done.json')

def run(tag):
    env()
    plan=load(H/'synthetic_plan.json',PLAN)
    assert plan['lock']==LOCK and all(sha(H/k)==v for k,v in plan['code'].items())
    root=H/'fixture_score'
    root.mkdir(exist_ok=True)
    assert not (root/'done.json').exists()
    code=sha(__file__)
    pin=await_read(tag)
    start=time.time()
    cpu=time.process_time()
    read=load(DEST/'done.json',pin)
    assert read['reverse'] is True and read['plan']==PLAN and read['code']==READER and read['utc']<start
    bank=load(SRC/'done.json',read['parent'])
    assert bank['utc']<=read['start'] and load(SRC/'recipe.json',bank['pin'])['plan']==PLAN
    lock=load(H/'fixture_lock.json',LOCK)
    assert sha(phase21.__file__)==lock['parent'] and lock['index']==plan['index']
    jobs=load(H/'fixture_data/index.json',lock['index'])
    assert jobs.keys()==read['files'].keys()==bank['files'].keys() and len(jobs)==412
    truth=load(H/'fixture_truth.json',lock['truth'])
    keys={tuple(r['key']) for r in truth}
    linked={(r['tag'],r['row']):r for r in truth}
    assert len(linked)==len(keys)==len(truth)==13140
    controls={}
    def values(k):
        rec=read['files'][k]
        z=arrays(DEST/(k+'.npz'),rec['output'])
        assert rec['fields']=={field:digest(v) for field,v in z.items()}
        assert rec['source']==bank['files'][k] and all(len(v)==jobs[k]['rows'] for v in z.values())
        return z
    for k,job in jobs.items():
        indices=[i for i in range(job['rows']) if linked[k,i]['key'][-1] in ('clean','periodic')]
        if indices:
            z=values(k)
            for i in indices:
                _,seed,bg,kind=linked[k,i]['key']
                controls[seed,bg,kind]={name:z[name][i].copy() for name in GLOBAL}
    assert len(controls)==3600
    receipts={}
    counts=Counter()
    for k,job in jobs.items():
        z=values(k)
        raw=arrays(H/'fixture_data'/(k+'.npz'),job['h'])['x']
        meta=load(SRC/(k+'.json'),bank['files'][k])
        assert meta['input']==job['h'] and meta['pin']==bank['pin']
        rows=[]
        for i in range(job['rows']):
            r=linked[k,i]
            assert digest(raw[i])==r['hash'] and len(raw[i])==job['n']
            lane,seed,bg,kind=r['key']
            counts[lane]+=1
            x={a:v[i] for a,v in z.items()}
            row=dict(key=r['key'],cells=score(x,r['spans']))
            if lane=='main' and r['spans']:
                row['pair']={control:paired(x,controls[seed,bg,control],r['spans'])
                             for control in ('clean','periodic')}
            elif lane=='length':
                row['prefix']=stress(x)
            if i in plan['panel'].get(k,[]):
                counts['panel']+=1
                cells={}
                for name,cell in meta['controls'].items():
                    ix,w,j=map(int,name.split('/'))
                    if ix!=i:
                        continue
                    a=int(s.starts(job['n'],w)[j])
                    inside=any(l<=a and a+w<=h for l,h in r['spans'])
                    cells[f'{w}/{j}']=dict(interior=inside,available=bool(cell['donors']),
                                           stats=context(cell) if cell['donors'] else {})
                assert cells
                row['context']=cells
            rows.append(row)
        data=dict(source=pin,code=code,rows=rows)
        path=root/(k+'.json')
        if path.exists():
            assert load(path,sha(path))==data
        else:
            write(path,data)
        receipts[k]=sha(path)
        if len(receipts)==1 or len(receipts)%25==0:
            print('SYNTHETIC SCORE',len(receipts),round(time.time()-start,2),flush=True)
    assert counts==dict(main=12600,length=240,position=300,panel=96)
    assert set(receipts)=={p.stem for p in root.glob('*.json')}
    print('VERIFIED',write(root/'done.json',dict(start=start,utc=time.time(),cpu=time.process_time()-cpu,
          counts=counts,files=receipts,code=code,source=pin,lock=LOCK)))

if __name__=='__main__':run(sys.argv[1])
