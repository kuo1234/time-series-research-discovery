"""Separate historical replay: only NIGHT21 data, no NIGHT22 images or outcomes."""
import sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common22 import *
from receive22 import S0
import native21 as n,alarm21,report21,history21
from setup21 import blind18

ARMS=[*n.OLD,'P21','T21']
BOUNDS={'Z0/offers':690,'Z0/score':706,'Z0/geometry':711,'Z1/ten':838,'Z1/expanded':844,'Z1/four':714}

def old(stage,k):
    entry=load(OLD/stage/(k+'.json'),books[stage][k])
    assert entry['key']==k
    return entry['data']

def cells(y,curves,k):
    truth=n.m.alarm13.Truth(y,b.items[k]['centers'])
    out={a:[] for a in ARMS}
    for cap in (False,True):
        base=blind18.rank17.smooth(curves['M2'],cap)
        mask=base>n.m.score14.threshold(base)
        for a in ARMS:
            v=blind18.rank17.smooth(curves[a],cap)
            for policy in ('0.1','points'):
                z,m,info=blind18.track(v,(base,mask),policy)
                assert info['weight']==1
                view=truth.measure(z,m)
                e=int(view['pieces'].sum())
                empty=int((view['degree']==0).sum())
                missed=int((~view['hit']).sum())
                out[a].append([int((m&~y).sum()),empty,n.m.alarm13.f1(e,empty,missed)])
    return out

def constraints(matrix,base,candidate):
    z=np.asarray(matrix)
    passed=n.shadow20.admissible(matrix)
    flags=np.asarray(candidate)>np.asarray(base)
    normal,empty=flags[:,:2].any(0)
    f1=bool((np.asarray(candidate)[:,2]<np.asarray(base)[:,2]).any())
    assert passed[7]==(passed[6] and not (normal or empty))
    return [int(not passed[5]),int(z[:,6].any()),int(normal),int(empty),int(f1)]

def one(k):
    path=H/'D22'/(k+'.json')
    if path.exists():
        h=sha(path)
        assert load(path,h)['recipe']==pin
        return h
    y,w,curves=b.previous_curves(k)
    y=y.astype(bool)
    scores=old('rank',k)['values']
    v=b.ranks(k)
    curves.update({a:v[a] for a in ('P21','T21')})
    del v
    metrics=cells(y,curves,k)
    prior=old('history',k)
    alarm=old('alarm',k)
    rejected={}
    for a in ARMS:
        matrix=[z['cell'] for z in prior['proof'][a]] if a in n.OLD else alarm['proof'][a]
        rejected[a]=constraints(matrix,metrics['M2'],metrics[a])
    assert not any(rejected['M2'])
    upper=old('upper',k)
    witness=old('witness',k)
    assert witness['receipt']==books['upper'][k] and witness['upper']==sha(OLD/'upper/done.json')
    values={}
    for name in BOUNDS:
        label=name+'/cost'
        u=upper[label]
        assert u['status']=='OPTIMAL' and u['value']==u['upper'] and u['gap']==0
        assert len(u['witness'])==witness['checked'][label]
        values[name]=u['value']
    x=curves['J14']
    data=old('diagnose',k)
    peaks=np.flatnonzero(x==x.max())
    maxima=n.m.alarm13.runs(x==x.max())
    starts=b.meta(k)['ctx']['plans']['W0_M0']['starts']
    hits=np.zeros(len(y),int)
    for a in starts:
        j=loc.zoom_start(a,len(y))
        hits[j:j+120]+=1
    return check(path,dict(recipe=pin,bins=idx[k]['bins'],cost=metrics,fail=rejected,
                score={a:scores[a]['VUS-PR'] for a in ARMS},prior=values,ctx=prior['ctx'],
                targets=prior['targets'],support={u:v for u,v in data['support'].items() if u.startswith('J14/')},
                pairs=data['pairs']['P21'],events=int(len(n.m.alarm13.runs(y))),w=w,
                max_points=len(peaks),max_plateau=int(np.max(np.diff(maxima,axis=1))),
                overlap=int((hits>1).sum()),peak_crop=int((hits[peaks]>0).sum())))

def run(workers):
    global books,idx,b,pin
    env()
    frozen(S0)
    audit=load(OLD/'public2/audit.json',AUDIT)
    b=n.Batch(audit['s2'])
    books={u:load(OLD/u/'done.json',audit['books'][u])['files'] for u in
           ('alarm','history','diagnose','upper','witness')}
    books['rank']=load(OLD/'ledger.json',audit['ledger'])['files']
    idx=load(n.prev.OLD/'d19.json',b.audit['d19'])['files']
    assert len(ARMS)==48 and all(set(b.keys)==set(v) for v in books.values())
    root=H/'D22'
    root.mkdir(exist_ok=True)
    pin=check(root/'recipe.json',dict(code=sha(__file__),s0=S0,audit=AUDIT,arms=ARMS,panels=13))
    result=batch('D22',pin,sorted(b.keys,key=lambda k:-b.items[k]['n']),workers,one,False)
    by_key=load(root/'done.json',result)['files']
    full=[load(root/(b.keys[i]+'.json'),by_key[b.keys[i]]) for i in b.panels['Full822']]
    assert all(sum(r['prior'][a] for r in full)==v for a,v in BOUNDS.items())
    assert sum(r['ctx']['single'] for r in full)==671
    for level in (0,1,2,3,4,5):
        best=[max(r['score'][a] for a in ARMS if not any(r['fail'][a][:level])) for r in full]
        mean=math.fsum(best)/len(best)
        print('old library',level,mean,flush=True)
        if level in (2,4):
            assert round(mean,6)=={2:.709896,4:.668243}[level]
    print('D22 confirmed',result)

if __name__=='__main__':run(*sys.argv[1:])
