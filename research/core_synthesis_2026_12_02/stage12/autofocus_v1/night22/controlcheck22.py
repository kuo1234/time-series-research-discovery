"""Check the public phase and TUNE controls locally, with no private roster or network."""
import sys,re,time,ctypes
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fixture_read22 import H,np,s,env,load,sha,write,digest,encode,arrays,controls
from fixture_score22 import context

PLAN='0353dc8aea1c066ae0dbf8a53cfdbafaded7a6535739d9da0575f2b73fb7d4d6'
TAGS=[mode+'_'+tag for mode in ('axis','plain') for tag in ('base','dup','left','right')]

def phase_check(n,z,bank,logs):
    fields={f't{w}' for w in s.GLOBAL}
    fields.update(f'{tag}{w}_{l}' for tag in TAGS for w in s.GLOBAL for l in s.LAYERS)
    assert z.keys()==fields and logs.keys()==set(map(str,s.GLOBAL))
    cost=Counter()
    for w in s.GLOBAL:
        axis=s.starts(n,w)
        assert np.array_equal(bank[f't{w}'],axis)
        t=z[f't{w}']
        row=logs[str(w)]
        ix=sorted({0,len(axis)//2,len(axis)-1})
        assert t.dtype==np.int64 and np.array_equal(t,axis[ix]) and digest(t)==row['axis']
        assert row['real']==len(t)*8==32-row['pad']
        assert len(row['token'])==3 and all(re.fullmatch('[0-9a-f]{64}',h) for h in [row['image'],*row['token']])
        desc=[]
        for l in s.LAYERS:
            views=[z[tag+f'{w}_{l}'] for tag in TAGS]
            assert all(v.dtype==np.float32 and v.shape==(len(t),15,30) and np.isfinite(v).all()
                       and v.min()>=0 and v.max()<=4.001 for v in views)
            for j in (0,4):
                assert np.array_equal(views[j],views[j+1])
            desc.append(digest(np.concatenate(views)))
        assert row['descriptor']==desc
        err=float(abs(z[f'axis_base{w}_4']-bank[f'energy{w}'][ix]).max())
        assert err==row['max_abs'] and err<=.001
        cost.update(frames=len(t),batches=1,real=row['real'],pad=row['pad'])
    return cost

def context_check(bank,rec):
    # Use a single anonymous row with the same contract as the synthetic batch.
    z={f't{w}':bank[f't{w}'] for w in s.GLOBAL}
    z.update({f'energy{w}':bank[f'energy{w}'][None] for w in s.GLOBAL})
    controls(z,[0],{'0/'+name:cell for name,cell in rec.items()})
    counts=Counter()
    for cell in rec.values():
        counts.update(queries=1)
        if cell['donors']:
            stats=context(cell)
            assert len(stats)==8
            counts.update(supported=1,batches=1,real=11,pad=21)
        else:
            counts.update(unsupported=1)
    return counts

def run(tag):
    env()
    assert tag=='controls1'
    plan=load(H/'controls_plan.json',PLAN)
    req=H/(tag+'.request')
    request=load(req,sha(req))
    assert request['pin']==plan['code']['replica_controls22.py']==sha(H/'replica_controls22.py')
    assert request['args']==[PLAN,'synthetic1']
    out=H/'controls_check'
    out.mkdir(exist_ok=True)
    assert not (out/'accepted.json').exists()
    start=write(out/f'start_{time.time_ns()}.json',dict(code=sha(__file__),request=sha(req),plan=PLAN,
                deps={k:sha(H/k) for k in ('fixture_read22.py','fixture_score22.py','context22.py')},utc=time.time()))
    done=H/(tag+'.exit')
    if not done.exists():
        api=ctypes.windll.kernel32
        api.OpenProcess.restype=ctypes.c_void_p
        pid=int((H/(tag+'.pid')).read_text())
        handle=ctypes.c_void_p(api.OpenProcess(0x100000,False,pid))
        print('QUEUED',tag,pid,start,flush=True)
        assert handle and api.WaitForSingleObject(handle,0xffffffff)==0
        api.CloseHandle(handle)
    exit=load(done,sha(done))
    assert exit['code']==0 and exit['log']==sha(H/(tag+'.log'))
    root=H/'controls'
    src=H/'bank'
    when=time.time()
    cpu=time.process_time()
    pin=sha(root/'done.json')
    book=load(root/'done.json',pin)
    recipe=load(root/'recipe.json',book['pin'])
    assert recipe['plan']==PLAN and recipe['code']==plan['code']
    bank=load(src/'done.json',recipe['bank'])
    assert bank['pin']==plan['bank'] and book['files'].keys()==bank['files'].keys()
    assert set(book['files'])=={f'{i:04}' for i in range(852)}=={p.stem for p in root.glob('*.npz')}
    total=Counter()
    tune=[]
    max_abs=0.
    for i,(key,h) in enumerate(sorted(book['files'].items()),1):
        r=load(root/(key+'.json'),h)
        assert r['parent']==bank['files'][key] and r['pin']==book['pin']
        parent=load(src/(key+'.json'),r['parent'])
        assert parent['pin']==bank['pin']
        data=arrays(src/(key+'.npz'),parent['output'])
        z=arrays(root/(key+'.npz'),r['output'])
        total.update(phase_check(parent['n'],z,data,r['phase']))
        max_abs=max(max_abs,max(row['max_abs'] for row in r['phase'].values()))
        if r['controls']:
            tune.append(parent['signal'])
            total.update(context_check(data,r['controls']))
        if i==1 or i%100==0:
            print('VERIFIED',i,round(time.time()-when,2),flush=True)
    assert len(tune)==len(set(tune))==48 and digest(encode(sorted(tune)))==plan['panel']
    assert total['frames']==plan['counts']['phase_frames']==7547
    assert total['batches']==852*3+total['supported'] and total['batches']*32==total['real']+total['pad']
    assert total['supported']+total['unsupported']==total['queries']
    print('ACCEPTED',write(out/'accepted.json',dict(start=start,utc=time.time(),cpu=time.process_time()-cpu,
          elapsed=time.time()-when,parent=pin,plan=PLAN,counts=total,max_abs=max_abs)),dict(total))

if __name__=='__main__':run(sys.argv[1])
