"""List ready work from accepted terminal receipts. Does not acquire site locks."""
import argparse
import csv
import json
import re
from pathlib import Path

HERE=Path(__file__).resolve().parent
KEYS=('P','S','BUY','Z','T')
SHORT=('DOT','PULSE','MAG','ROLL','RES')


def check(ok,message):
    if not ok:
        raise ValueError(message)


def count(x):
    check(type(x) is int and x>=0,'nonnegative count')
    return x


def effect(rows,arm,control,field):
    by={}
    for r in rows:
        v=r['result']
        x=count(v[arm][field])
        if control=='controls':
            check(len(v[control])==32,'32 paired draws')
            y=sum(count(d[field]) for d in v[control])/32
        else:
            y=count(v[control][field])
        s=r['source']
        by[s]=by.get(s,0.)+x-y
    return dict(net=sum(by.values()),sources=sum(v>0 for v in by.values()),
                omit_best=sum(by.values())-max(by.values()))


def check_rows(rows):
    check(len(rows)==350 and [count(r['slot']) for r in rows]==list(range(350)),'U350 slots')
    check({count(r['source']) for r in rows}==set(range(23)),'U350 sources')


def paid(row):
    for x in row.values():
        for r in x if isinstance(x,list) else [x]:
            n=count(r['points'])
            check(count(r['single'])<=count(r['short'])<=n and count(r['normal'])<=n
                  and r['normal']+r['short']<=n,'event count')


def decide(data, root):
    check(re.fullmatch('[0-9a-f]{64}',root) and data['root']==root and
          data['scope']=='U350' and data['trunk_intact'] is True and
          data['coordinates_ok'] is True,'unverified U350 parents')
    flag={k:False for k in KEYS}
    detail={}
    check(set(data['branches'])<={'P','S','T','Z'},'branch')
    for arm in ('P','S','T','Z'):
        packet=data['branches'].get(arm)
        if packet is None:
            detail[arm]='NO_RECEIPT'
            continue
        try:
            check(packet['verified'] is True,'unsealed branch')
            if packet.get('state','OK')!='OK':
                check(packet['state'] in ('INCOMPLETE','INVALID') and
                      isinstance(packet['reason'],str) and bool(packet['reason'].strip()),'unsupported terminal state')
                detail[arm]=packet['state']+' '+packet['reason']
                continue
            if arm=='T':
                paired=count(packet['supported_pairs'])
                groups=count(packet['sources'])
                check(groups<=min(paired,23),'support counts')
                flag[arm]=paired>=20 and groups>=3 and packet['full_tokens'] is True
                detail[arm]=dict(pairs=paired,sources=groups)
                continue
            rows=packet['rows']
            check_rows(rows)
            if arm=='P':
                for r in rows:
                    x=r['result']
                    paid({k:x[k] for k in ('raw','matched','controls')})
                    check(all(d['points']==x['matched']['points'] for d in x['controls'])
                          and x['raw']['points']>=x['matched']['points'],'unmatched budget')
                check(sum(r['result']['raw']['single'] for r in rows)==174,'PULSE replay')
                effect_p=effect(rows,'matched','controls','single')
                detail[arm]=effect_p
                flag[arm]=(effect_p['sources']>=3 and effect_p['omit_best']>0 and
                           effect(rows,'matched','controls','normal')['net']<=0 and
                           effect(rows,'matched','controls','runs')['net']<=0)
            if arm=='S':
                for r in rows:
                    x=r['result']
                    paid({a:x[a] for a in (*SHORT,'CENTER')})
                    paid(x['funnel'])
                    for field in ('points','single','short'):
                        seq=[x['funnel'][name][field] for name in ('raw','whole','interior')]
                        check(seq==sorted(seq,reverse=True) and
                              all(x[a][field]<=seq[-1] for a in SHORT),'invalid candidate counts')
                    k=x['CENTER']['points']
                    check(k<=4 and all(x[a]['points']==8*k for a in SHORT)
                          and x['CENTER']['single']<=x['DOT']['single'],'wrong cell count')
                kept={stage:sum(r['result']['funnel'][stage]['single'] for r in rows)
                      for stage in ('raw','whole','interior')}
                check(kept['raw']==174,'PULSE replay')
                scores={b:effect(rows,'DOT',b,'short') for b in SHORT[1:]}
                best=effect(rows,'DOT','PULSE','normal')
                outside=effect(rows,'DOT','PULSE','outside_normal')
                seats=sum(r['result']['CENTER']['points'] for r in rows)
                bound=effect(rows,'DOT','CENTER','single')['net']
                reserved=32*((2*seats+31)//32)+64 if seats else 0
                detail[arm]=dict(funnel=kept,contrasts=scores,seats=seats,ceiling=bound,reserved=reserved)
                flag['S']=(all(v['net']>0 for v in scores.values()) and
                           scores['PULSE']['sources']>=3 and scores['PULSE']['omit_best']>0
                           and best['net']<=0 and outside['net']<=0)
                flag['BUY']=flag['S'] and reserved>0 and bound*1000>=2*reserved
            if arm=='Z':
                check(flag['BUY'],'S not cleared')
                for q,r in zip(data['branches']['S']['rows'],rows,strict=True):
                    x=r['result']
                    paid({k:x[k] for k in ('CENTER','MIRROR','W90')})
                    check(q['source']==r['source'] and q['result']['CENTER']==x['CENTER']
                          and x['MIRROR']['points']==x['CENTER']['points']==x['W90']['points']
                          and max(x['MIRROR']['single'],x['W90']['single'])<=q['result']['DOT']['single'],
                          'zoom seats')
                cost=count(packet['inputs'])
                check(cost>=detail['S']['reserved'],'incomplete image bill')
                d=effect(rows,'W90','CENTER','single')
                detail[arm]=dict(effect=d,inputs=cost)
                flag[arm]=(d['net']*1000>=2*cost and d['sources']>=2 and
                           effect(rows,'W90','MIRROR','single')['net']>0 and
                           effect(rows,'W90','CENTER','normal')['net']<=0 and
                           sum(count(r['result'][k]) for r in rows for k in ('lost_long','lost_medium'))==0)
        except (KeyError,TypeError,ValueError,OverflowError) as exc:
            detail[arm]='INVALID '+str(exc)
            flag[arm]=False
            if arm=='S':
                flag['BUY']=False
    return flag,detail


def ready(done,flags=None,detail=None):
    with (HERE/'jobs.csv').open() as f:
        rows=list(csv.DictReader(f))
    needs={r['job']:set(filter(None,r['needs'].split('|'))) for r in rows}
    check(len(set(done))==len(done) and set(done)<=needs.keys(),'unknown or repeated job')
    check(len(needs)==len(rows)==len({r['artifact'] for r in rows}),'duplicate job or output')
    seen=set()
    while seen!=needs.keys():
        nxt={k for k,v in needs.items() if k not in seen and v<=seen}
        check(nxt,'dependencies')
        seen.update(nxt)
    check(all(needs[k]<=set(done) for k in done),'not dependency closed')
    result={}
    for r in rows:
        k=r['job']
        req=set(filter(None,r['permit'].split('|')))
        check(req<=set(KEYS),'permit names')
        if k in done or not needs[k]<=set(done):
            continue
        def pending(t):
            if detail is None:
                return False
            if t=='Z' and not flags['BUY']:
                return detail['S']=='NO_RECEIPT'
            return detail['S' if t=='BUY' else t]=='NO_RECEIPT'
        if req and (flags is None or any(pending(t) for t in req)):
            result[k]='WAIT_RECEIPT'
        elif req and not any(flags[t] for t in req):
            result[k]='NOT_RUN'
        else:
            result[k]='READY'
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('done',nargs='*')
    p.add_argument('--receipt',type=Path)
    p.add_argument('--root')
    a=p.parse_args()
    check(bool(a.root)==bool(a.receipt),'root and receipt together')
    flags,detail=decide(json.loads(a.receipt.read_text()),a.root) if a.receipt else (None,None)
    print(json.dumps(dict(root=a.root,permit=flags,summary=detail,actions=ready(a.done,flags,detail)),
                     allow_nan=False,indent=2))
