"""Score-host release checks. Export aggregate tables and digests only."""
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path as P
import sys
import time
import numpy as np
import rankwork as rw
from ranktables import save
from finish13 import PIN
from match13 import PREFIX, CPU

ALARM = '642924fba4d5115d0928881bf19559e33cfa49102919f0a95d26dd401b39f0f3'
MARKS = 'a87029724659231d9e5ee3e56460d3e5cc9aade35d953893d8d4405c956e018e'
PRIMARY = 'e244b09a893d0dc6509a5aacc4be7cc866c374c354c8cdb6ee67a06dd2617d24'
KEYS = 'points boxes events truth_points edges empty missed tp11 tp_points normal'.split()


def private_counts():
    return dict(quick=350,primary=700,full=1750,vus=5250)


def harm(r):
    length = int(r['length'])
    assert length>=61 and 0<=int(r['new'])<int(r['old'])<=length
    group = '61_120' if length<=120 else '121_240' if length<=240 else '241_480' if length<=480 else 'over480'
    return dict(length_bin=group,lost=int(int(r['new'])==0),
                fraction_pp=round(100*float(r['drop_fraction']),1))


def source_groups(sources,aliases):
    sizes = Counter(sources)
    return [aliases[s] if sizes[s]>1 else 'pooled' for s in sources]


def read(path):
    op = gzip.open if path.suffix=='.gz' else open
    with op(path,'rt',encoding='utf8',newline='') as f:
        yield from csv.DictReader(f)


def alarms(rows,d):
    root = P('alarm')
    rec = rw.get(root/'private/receipt.json',ALARM)
    assert rec['valid']
    for sub,group in [('', 'public'),('private','audit')]:
        for n,h in rec[group].items():
            rw.check(root/sub/n,h)
    totals = defaultdict(Counter)
    seen = set()
    for r in read(root/'private/files.csv.gz'):
        if (r['arm'],r['mode'],r['policy'])!=('M2','Bi','a0.1') or r['key'] not in rows:
            continue
        assert r['key'] not in seen
        seen.add(r['key'])
        totals[rows[r['key']]['source']].update({k:int(r[k]) for k in KEYS})
    assert seen==rows.keys()
    index = {tuple(int(r[k]) for k in KEYS):r['source'] for r in read(root/'f1_source.csv')
             if (r['arm'],r['mode'],r['policy'])==('M2','Bi','a0.1')}
    aliases = {s:index[tuple(item[k] for k in KEYS)] for s,item in totals.items()}
    assert len(index)==len(set(aliases.values()))==len(aliases)==23
    drops = defaultdict(list)
    for r in read(root/'private/long_drops.csv.gz'):
        if r['arm'] in ('C_JOINT','PERM','LOCAL') and r['policy'] in ('a0.1','points','boxes_points'):
            assert r['key'] in rows
            drops[r['mode'],r['arm'],r['policy']].append(r)
    tail = []
    for r in read(root/'alarm.csv.gz'):
        key = r['mode'],r['arm'],r['policy']
        if key not in drops or r['panel']!='U350':
            continue
        records = drops[key]
        assert len(records)==int(r['less_long'])
        assert sum(int(b['old'])-int(b['new']) for b in records)==int(r['drop_points_long'])
        for i,b in enumerate(sorted(records,key=lambda b:-float(b['drop_fraction']))[:10],1):
            tail.append(dict(panel='U350',arm=r['arm'],reference='M2',mode=r['mode'],policy=r['policy'],
                             status='OK',n=len(records),order=i,**harm(b)))
    save(d/'long_tail.csv',tail)
    return source_groups([r['source'] for r in rows.values()],aliases)


def check_receipts(rec,rows):
    assert rec['pin']==PIN and rec['code']==rw.sha(P('ranktables.py'))
    first = rw.get(P('report_primary_private.json'),PRIMARY)
    for mode in ('primary','quick'):
        assert rec['files'][mode]==first['files'][mode]
    summary,items = [],{}
    for mode,expected in private_counts().items():
        files = rec['files'][mode]
        assert len(files)==expected and len(list(P(mode).glob('*.json')))==expected
        seconds = hits = 0
        for k,a in rw.queue(rows,mode):
            f = P(mode)/f'{k}_{a}.json'
            r = rw.get(f,files[f.name])
            assert (r['mode'],r['pin'],r['k'],r['a'])==(mode,PIN,k,a)
            seconds += r['seconds']
            v = r['value']
            if mode=='quick':
                assert set(v)==set(rw.ARMS)
                hits += sum(q['state']=='HIT' for q in v.values())
            else:
                assert abs(items['quick',k,'ALL'][a]['fast250']-v['VUS-PR'])<=1e-9
                hits += int(v.get('state')=='HIT')
                if mode=='full':
                    assert abs(v['AUC-PR']-v['AP'])<=1e-9
                    if a in rw.MAIN:
                        assert abs(items['primary',k,a]['VUS-PR']-v['VUS-PR'])<=1e-9
            items[mode,k,a] = v
        summary.append(dict(panel='U350',arm='ALL',reference='roster',policy=mode,n=expected,
                            status='OK',curves=7700 if mode=='quick' else expected,
                            cache_hits=hits if mode in ('quick','full') else 'NA',
                            worker_seconds=seconds))
    return items,summary


def main(report,digest,dest):
    root,d = P(report),P(dest)
    rec = rw.get(P(report+'_private.json'),digest)
    roster = rw.get(P('roster.json'),PIN)
    assert roster['code']==rw.sha(P('rankwork.py'))
    rows = roster['rows']
    prefix = rw.get(P('prefix.json'),PREFIX)
    assert prefix['cpu']==CPU and prefix['replay']==396
    marks = rw.get(P('marks/private/receipt.json'),MARKS)
    assert marks['valid']
    for f,h in marks['outputs'].items():
        rw.check(P('marks')/f,h)
    rw.check(P('marks/private/singletons.jsonl.gz'),marks['events'])
    alarm = rw.get(P('alarm/private/receipt.json'),ALARM)
    now = {}
    for label,f,h in [('rank','rank_open.json',roster['opened']),('alarm','alarm/private/opened.json',alarm['opening']),
                      ('marks','marks/private/opened.json',marks['opening'])]:
        opened = rw.get(P(f),h)
        assert opened['seal']==CPU and opened['at']>=prefix['at']
        now[label] = dict(sha256=h,at=opened['at'])
    items,summary = check_receipts(rec,rows)
    d.mkdir(mode=0o700)
    codes = np.array(alarms(rows,d))
    save(d/'accounting.csv',summary)
    groups,extremes = [],[]
    for a in rw.ARMS:
        def value(k):
            if a in rw.FULL:
                return items['full',k,a]['VUS-PR']
            if a in rw.REST:
                return items['vus',k,a]['VUS-PR']
            return rows[k]['refs'][a]
        vals = np.array([value(k) for k in rows])
        for b in ('W2','R7'):
            x = vals-np.array([r['refs'][b] for r in rows.values()])
            tag = dict(panel='U350',arm=a,reference=b,policy='native250',status='OK')
            for code in np.unique(codes):
                idx = codes==code
                assert idx.sum()>1
                groups.append(dict(tag,n=int(idx.sum()),source=code,mean=float(x[idx].mean()),
                                   contribution=float(x[idx].sum()/350)))
            extremes.append(dict(tag,n=350,**{f'loss_rank_{i}':v for i,v in enumerate(sorted(x)[:10],1)}))
            assert np.isfinite(x).all()
    save(d/'rank_sources.csv',groups)
    save(d/'rank_tail.csv',extremes)
    public = {p.name:rw.sha(p) for folder in (d,root) for p in folder.glob('*.csv')}
    print('AUDIT',rw.write(d/'receipts.json',dict(opening=now,rank=digest,roster=PIN,alarm=ALARM,
          marks=MARKS,prefix=PREFIX,prefix_at=prefix['at'],primary=PRIMARY,files=public,
          counts=private_counts(),at=time.time(),script=rw.sha(P(__file__)))))


if __name__=='__main__':
    main(*sys.argv[1:])
