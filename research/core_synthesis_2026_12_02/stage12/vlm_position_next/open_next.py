"""Independent, post-notice join to the parent event ledger."""
from datetime import datetime
from collections import Counter
import json
from blind_next import *
# The legacy event loader imports its own unrelated module named controls.
# Keep the sealed functions bound to ctl, but isolate the legacy import.
sys.path.remove(str(HERE/'plan'))
assert sys.modules['controls'] is ctl
del sys.modules['controls']
from join import ready,case
from open4 import fixed
from collect import BOUND
from audit_position import LEDGER


def ledger(pin):
    b=read(WORK/'blind.json',pin)
    f=read(WORK/'freeze.json',b['freeze'])
    assert f['config']==config() and f['utc']<b['utc']<time.time()
    assert len(b['files'])==870 and not b['requests']
    return b


def start():
    pin=sys.argv[1]
    post=json.load(sys.stdin)
    b=ledger(pin)
    published=datetime.fromisoformat(post['created_at']).timestamp()
    assert post['issue_url'].endswith('/issues/129') and b['utc']<published<time.time()
    assert all(x in post['body'] for x in (pin,b['freeze']))
    print(s.save(WORK/'opened.json',dict(blind=pin,post=post['id'],published=published,utc=time.time())))


def setup(reg=True):
    opened=read(WORK/'opened.json',os.environ['OPEN_NEXT'])
    b=ledger(opened['blind'])
    assert b['utc']<opened['published']<opened['utc']
    if reg:
        r=read(WORK/'regression.json',os.environ['REG_NEXT'])
        assert r['opened']==os.environ['OPEN_NEXT']
    src,items=ready()
    os.chdir(HERE)
    old=read(P/'analysis.json',LEDGER)
    caps=read(P/'bounds.json',BOUND)
    assert items.keys()==b['files'].keys()==old['scores'].keys()==caps.keys()
    for k,d in items.items():
        d.update(current=b['files'][k],sc=old['scores'][k],cap=caps[k],k=k)
    return src,items


def load(src,d):
    k=d['k']
    c,t,b=case(src,k,d)
    x=read(WORK/'blind'/(k+'.json'),d['current'])
    assert x['parents']==[d['blind'],d['old']] and x['paid']['O']==list(c.o) and x['paid']['V']==list(c.vit)
    c.outside=c.visible_single-c.u
    c.far={p for p in c.outside if min(abs(p-y) for y in c.o)>2}
    return c,t,b,x


def prior(d,which):
    name,key=('bounds','cap') if which=='bounds' else ('score','sc')
    v=read(P/name/(d['k']+'.json'),d[key])
    assert v['blind']==d['blind'] and v['truth']==d['truth']
    return v


def regression():
    src,items=setup(False)
    stats=Counter()
    checks={}
    for k,d in sorted(items.items()):
        c,t,b,x=load(src,d)
        prev=prior(d,'score')['summary']
        caps=prior(d,'bounds')['summary']['capacity']
        old=fixed(src,k,d,c,t)
        assert prev['fixed']['receipts']==old
        checks[k]=old
        if 'Full822' not in d['panels']:
            continue
        for a in ('O','V','L','U_V2'):
            ps=set(x['paid'][a])
            count=len(c.visible_single&ps)
            assert count==prev['paid'][a]['single']
            stats[a]+=count
        stats.update(n=1,lost=len((set(c.o)-set(c.vit))&c.visible_single),
                     gain=len((set(c.vit)-set(c.o))&c.visible_single),outside=len(c.outside),far=len(c.far))
        for a in ('U','U_V2','full'):
            stats['safe_'+a]+=caps['O_safe/'+a]['single']
    print(dict(stats))
    assert stats==dict(n=822,O=671,V=560,L=571,U_V2=560,lost=169,gain=58,outside=225,
                       far=129,safe_U=727,safe_U_V2=743,safe_full=796)
    print(s.save(WORK/'regression.json',dict(opened=os.environ['OPEN_NEXT'],utc=time.time(),stats=stats,fixed=checks)))


if __name__=='__main__':
    start() if len(sys.argv)>1 else regression()
