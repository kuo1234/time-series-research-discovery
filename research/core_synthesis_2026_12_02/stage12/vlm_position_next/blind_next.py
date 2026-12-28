"""Reproduce cold, label-free decisions on authenticated real envelopes."""
from pathlib import Path
from itertools import combinations
from collections import Counter
import os,sys,time
import controls as ctl

HERE=Path.cwd()
WORK=HERE/'private'
os.chdir(os.environ['POS'])
from position import P,ROOT,s,read,digest,np,parent,ARMS,Window,choose
os.chdir(HERE)

SEED=4218433
ORDER=(*ARMS,'separated')
RULES={'A3':'width3','A4':'both','A1':'near1','A2':'two'}
PINS=dict(parent='469fefb273d6836e7d0daae3c0b4d97599f54f93cf68419a32442293ec3e088c',
    ledger='936e6889585eac39b2f8e3b38ec064cc71f5aa5a66e5aab54967961f4922bcef',
    controls='9cc004107b9f6af5c69d90448c5b7b3a514807c72fe21734d481641a706e6bab',
    tests='1e0ebafc2474333cbea27c8968a46873854c02a3d3e37d335aa31699f49014f7',
    next='13d35e6a86aca80d4428a8ac0f3476997ffc6cd4a6e6cbfe092ab30952e38fd7')


def config():
    for f,key in [('controls.py','controls'),('test_controls.py','tests'),('NEXT.md','next')]:
        s.check(HERE/'plan'/f,PINS[key])
    s.check(ROOT/'rel4_position_cpu_v1.zip',PINS['parent'])
    assert ROOT==Path(os.environ['POS']) and Path(ctl.__file__)==HERE/'plan/controls.py'
    return dict(pins=PINS,order=list(ORDER),rules=RULES,seed=SEED,bootstrap=4218430,requests=0,
                code={f:s.digest(HERE/f) for f in ('blind_next.py','test_next.py','protocol.md')})


def parents():
    book=read(P/'blind.json',PINS['ledger'])['files']
    prior=read(parent.OLD/'private/candidates.json',parent.PINS['rel3'])['files']
    assert len(book)==870 and book.keys()==prior.keys()
    return {k:(h,prior[k]) for k,h in book.items()}


def load_old(k,pins):
    b=read(P/'blind'/(k+'.json'),pins[0])
    base=read(parent.OLD/'private/slates'/(k+'.json'),pins[1])
    assert sorted(base['options'][0]['marks'])==b['original']['O']
    return b,base['d0']['p0']


def options(windows,old,ranked,p0,length,far):
    anchors=set(sum(old,()))
    result=[]
    for marks,ps in zip(old,ranked):
        choices=[]
        for p in ps:
            if p in anchors or far and min(abs(p-x) for x in anchors)<3:
                continue
            for x in marks:
                if any(abs(p-y)<3 for y in anchors-{x}):
                    continue
                keep=sorted((set(marks)-{x})|{p}|set(p0)|{-1,length})
                if x in keep or min(y for y in keep if y>x)-max(y for y in keep if y<x)<=61:
                    choices.append((x,p))
        result.append(choices)
    return result


def predict(b,p0,rng):
    windows=b['windows']
    starts=[w['start'] for w in windows]
    o,v=b['original']['O'],b['original']['V']
    old,new=ctl.check_file(starts,o,v)
    paid=dict(b['original'])
    flags={}
    states={}
    for arm,rule in RULES.items():
        paid[arm],flags[arm],states[arm]=ctl.rollback(starts,o,v,rule)
        assert set(flags['A3'])<=set(flags[arm])
    matched=[]
    for sub in combinations(flags['A2'],len(flags['A3'])):
        points=sum((old[i] if i in sub else new[i] for i in range(5)),())
        fallback=not ctl.spaced(points)
        matched.append((sub,o if fallback else points,fallback))
    flags['sample'],paid['sample'],states['sample']=matched[int(rng.integers(len(matched)))]
    ink={p:x for w in windows for p,x in zip(w['positions'],w['values']['ri'])}
    offers={a:[w['proposals'][a] for w in windows] for a in ARMS}
    offers['separated']=[ctl.separated(w['start'],w['values']['V']) for w in windows]
    attempts={}
    valid={}
    # Recompute the V-sum counterexample on the new pool, too.
    vals=np.zeros(b['n'],dtype=int)
    ws=[]
    for w,ps in zip(windows,old):
        vals[w['positions']]=w['values']['V']
        ws.append(Window(dict(start=w['start'],choices=[ps]),dict(V=vals)))
    together={}
    for a,ranked in offers.items():
        together[a]=[]
        for w,ids in zip(ws,ranked):
            mask=w.mask(ids)
            together[a].append(bool(np.any((w.masks&mask)==mask)))
        if a!='separated':
            assert together[a]==[r['joint'][a] for r in windows]
        for n in (1,2):
            tag=f'{a}{n}'
            prop=[ids[:n] for ids in ranked]
            for start in ('O','U'):
                key=f'{start}_{tag}'
                if a!='separated':
                    paid[key]=b['paid'][key]
                else:
                    base=set(o) if start=='O' else set().union(*b['original'].values())
                    pools=[w.pool((base&w.points)|set(ids)) for w,ids in zip(ws,prop)]
                    paid[key]=choose(ws,pools)[1]
            for far,label in [(True,'far'),(False,'any')]:
                key=f'{label}_{tag}'
                points,swaps,state=ctl.shadow(starts,o,prop,p0,b['n'],ink,far)
                opts=options(windows,old,prop,p0,b['n'],far)
                brute=[]
                for a0,pairs,ids in zip(starts,opts,prop):
                    if pairs:
                        x,y=min(pairs,key=lambda pair:(ids.index(pair[1]),ink[pair[0]],pair[0]))
                        brute.append((a0,x,y))
                assert tuple(brute)==swaps
                paid[key],attempts[key],states[key],valid[key]=points,swaps,state,opts
    for ps in paid.values():
        ctl.check_file(starts,o,ps)
    return dict(paid=paid,flags=flags,states=states,random=matched,offers=offers,attempts=attempts,
                valid=valid,together=together)


def main():
    config_data=config()
    if sys.argv[1]=='freeze':
        print(s.save(WORK/'freeze.json',dict(config=config_data,utc=time.time())))
        return
    pin=sys.argv[2]
    assert read(WORK/'freeze.json',pin)['config']==config_data
    rng=np.random.default_rng(SEED)
    files={}
    totals=Counter()
    for k,pins in sorted(parents().items()):
        b,p0=load_old(k,pins)
        data=predict(b,p0,rng)
        data.update(parents=pins)
        path=WORK/'blind'/(k+'.json')
        if sys.argv[1]=='predict' and not path.exists():
            s.save(path,data)
        files[k]=digest(data)
        s.check(path,files[k])
        totals.update({k:len(x) for k,x in data['flags'].items()})
    if sys.argv[1]=='predict':
        print(s.save(WORK/'blind.json',dict(files=files,freeze=pin,utc=time.time(),requests=0)))
    else:
        assert read(WORK/'blind.json',sys.argv[3])['files']==files
    print(len(files),dict(totals))


if __name__=='__main__':
    main()
