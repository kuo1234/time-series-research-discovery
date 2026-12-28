"""Accept only a published blind ledger and a complete A1 regression."""
from collections import Counter
from datetime import datetime
import json
from position import P, W, ROOT, config, read, s, os, time, sys, np
import open4
from audit4 import BOUNDS, OPTIONS
from collect4 import AUDIT, SITES, panels


def book(pin):
    b=read(P/'blind.json',pin)
    f=read(P/'freeze.json',b['freeze'])
    assert f['config']==config() and f['utc']<b['utc']<time.time()
    assert len(b['files'])==870 and not b['requests']
    return b


def start():
    post=json.load(sys.stdin)
    pin=sys.argv[1]
    b=book(pin)
    assert post['issue_url'].endswith('/issues/129')
    assert all(h in post['body'] for h in (pin,b['freeze']))
    utc=datetime.fromisoformat(post['created_at']).timestamp()
    assert b['utc']<utc<time.time()
    print(s.save(P/'open.json',dict(post=post['id'],published=utc,blind=pin,utc=time.time())))


def load_book():
    opened=read(P/'open.json',os.environ['POS_OPEN'])
    b=book(opened['blind'])
    assert b['utc']<opened['published']<opened['utc']
    os.chdir(open4.D)
    src,items=open4.setup()
    os.chdir(ROOT)
    names=sorted({d['source'] for d in items.values()})
    assert names[17:20]==['Stock','TAO','TODS'] and names[22]=='YAHOO'
    audit=read(W/'audit.json',AUDIT)
    sites=read(W/'sites.json',SITES)['data']
    bounds=read(W/'bounds.json',BOUNDS)
    options=read(W/'options.json',OPTIONS)
    seen=set()
    assert items.keys()==b['files'].keys()==audit.keys()==sites.keys()
    for k,d in sorted(items.items()):
        d.update(blind=b['files'][k],old_bounds=bounds[k],old_options=options[k],
                 audit=audit[k],sites=sites[k],anon=f'S{names.index(d["source"]):02d}',
                 panels=[p for p in panels(d,audit[k],seen) if p!='Zero'])
    return src,items


def case(src,k,d):
    b=read(P/'blind'/(k+'.json'),d['blind'])
    c,t=open4.load(src,k,d)
    assert b['parent']==d['slate'] and b['n']==d['n']
    assert [w['start'] for w in b['windows']]==c.starts
    assert all(b['original'][a]==d['actions'][a]['points']==b['paid'][a] for a in 'OVL')
    assert np.array_equal([c.at[p] for p in c.pos],(t.hi.searchsorted(c.pos,side='right')+1)*t.y[c.pos])
    c.u=set().union(*b['original'].values())
    return c,t,b


def regression():
    src,items=load_book()
    files={}
    total=Counter()
    for k,d in sorted(items.items()):
        c,t,b=case(src,k,d)
        old=read(W/'bounds'/(k+'.json'),d['old_bounds'])
        opts=read(W/'options'/(k+'.json'),d['old_options'])
        assert old['truth']==opts['truth']==d['truth'] and old['slate']==opts['slate']==d['slate']
        assert open4.fixed(src,k,d,c,t)==old['checks']
        stats=dict(files=1,visible=len(c.visible_single),U=len(c.visible_single & c.u),
                   OV=len(c.visible_single.intersection(set(c.o)|set(c.vit))))
        for a,points in b['original'].items():
            stats[a]=len(c.visible_single.intersection(points))
            stats[a+'1']=sum(min(abs(p-x) for x in points)==1 for p in c.visible_single)
            ref=opts['data']['paid'][a+'-O']
            assert stats[a]==ref['single'] and stats[a+'1']==ref['miss1']
        assert stats['U']==d['sites']['represented']
        if 'Full822' in d['panels']:
            total.update(stats)
        files[k]=stats
    print(dict(total))
    assert total==dict(files=822,O=671,V=560,L=571,OV=729,U=752,visible=977,O1=71,V1=173,L1=152)
    print(s.save(P/'regression.json',dict(opened=os.environ['POS_OPEN'],files=files,utc=time.time())))


def ready():
    r=read(P/'regression.json',os.environ['REG'])
    assert r['opened']==os.environ['POS_OPEN']
    src,items=load_book()
    assert r['files'].keys()==items.keys()
    return src,items


if __name__=='__main__':
    start() if len(sys.argv)>1 else regression()
