"""Build an immutable, private report draft. Publication requires a separate privacy check."""
import csv,json,re,sys,zipfile,time,resource
from collections import Counter,defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import verify_public as check
import report22 as report,summary22
from report22 import head,total,np
from common22 import H,R,OLD,PLAN,load,write,sha,digest,encode,env

JOINT='8e29a68d2c8f484a845d24a3290dc01759501961e9a0e582f551947e1ef3f8ee'
PROBE='76e16a0b9ae7ef2e0fc2f0f45529cf0925ad6e0a75536391f6f9c0f9d0a85384'

def duration(book):
    assert book['utc']>=book['start']>0
    return book['utc']-book['start']

def cost(t,name,device,n,wall,**values):
    t['cost'].append(dict(head('Run',name,device,n),wall_seconds=wall,requests=0,tokens=0,**values))

def gpu(t,name,device,book,rows,blocks,repeats):
    assert all(0<v['real']<=32 and v['real']+v['pad']==32 for v in blocks)
    cost(t,name,device,len(rows),duration(book),batches=len(blocks),frames=sum(v['real'] for v in blocks),
         padding=sum(v['pad'] for v in blocks),vram_bytes=max(v['vram'] for v in rows),white_batches=2,
         repeated_batches=repeats,cpu_seconds=sum(v['cpu'] for v in rows))

def combine(keys,rows,receipts):
    assert len(keys)==len(rows)==len(set(keys)) and set(keys)<=receipts['files'].keys()
    joint=defaultdict(dict)
    for k,r in zip(keys,rows):
        for a,levels in r['capacity'].items():
            z=levels['strict']
            joint[a][k]=dict(receipt=receipts['files'][k],edits=z['witness'][0],cost=z['cost'],value=z['value'])
    assert all(set(v)==set(keys) for v in joint.values())
    return dict(joint)

def prior_flow(old,payment,q):
    points={p for values in old['offers'].values() for p in values}
    slots={edit[1] for w in payment['windows'].values() for edit in w['offer']['LC1']}
    assert old['marks']==payment['arms']['L0'] and q['offers']==len(points)
    return dict(positions=len(points),common=len(points&slots),extra=len(points-slots),
                absent=len(slots-points),windows=q['windows']-q['empty'],approved=q['legal'],
                old_overlap=len(points.intersection(payment['arms']['O'])),
                offered=q['offered'],feasible=q['feasible'],paid=q['paid_exact'])

def regressions(t,b,ix):
    loc=load(OLD/'location/done.json',b.audit['books']['location'])['files']
    fixed=load(OLD/'fixed/done.json',b.cfg['books']['fixed'])['files']
    counts=Counter()
    for i in ix:
        k=b.keys[i]
        paid=b.outputs('payments',k)
        assert paid['legacy']==fixed[k]
        old=load(OLD/'fixed'/(k+'.json'),fixed[k])['z0']['Z21']
        q=load(OLD/'location'/(k+'.json'),loc[k])['data']['proposals']['Z21']
        counts.update(prior_flow(old,paid,q))
    assert tuple(counts[f] for f in ('offered','feasible','paid'))==(69,38,32)
    t['flow'].append(dict(head('Full822','L0','legacy',len(ix)),**counts))
    intersects=Counter()
    for k in b.books['G22']:
        for label,rows in b.outputs('G22',k).items():
            intersects[label]+=sum(r['intersection']>0 for r in rows)
    for row in t['phase']:
        if row['scope'].startswith('legacy/'):
            label=row['arm']+'/'+row['scope'].split('/',1)[1]
            row['intersect_frames']=intersects.pop(label)
    assert not intersects

def controls_cost(t,mode,receipt):
    import evidence22 as ev
    pins=load(R/(receipt['tag']+'.json'),receipt['receipt'])
    path=H/(receipt['tag']+'.zip')
    assert sha(path)==pins['archive']
    cost(t,mode,'LAN',pins['files'],duration(pins),bytes=pins['bytes'])
    with zipfile.ZipFile(path) as z:
        if mode=='maps':
            book=json.loads(z.read('replica_maps/done.json'))
            cpu=sum(ev.get(z,'replica_maps/'+k+'.json',h)['cpu'] for k,h in book['files'].items())
            cost(t,'replica_maps','CPU',852,duration(book),cpu_seconds=cpu)
            return
        root='controls' if mode=='controls' else 'synthetic'
        book=json.loads(z.read(root+'/done.json'))
        rows=[ev.get(z,root+'/'+k+'.json',h) for k,h in book['files'].items()]
        blocks=[]
        ctx=[]
        for r in rows:
            ctx.extend(dict(real=11,pad=21) for cell in r['controls'].values() if cell['donors'])
            if mode=='controls':
                blocks.extend(r['phase'].values())
            else:
                blocks.extend([dict(real=r['rows'],pad=32-r['rows'])]*(len(r['images'])+3))
        repeats=0 if mode=='controls' else len(rows)*3
        gpu(t,root,'RTX3070',book,rows,blocks+ctx,repeats)
        t['cost'][-1]['intervention_batches']=len(ctx)
        if mode=='fixture':
            for name in ('fixture_read','fixture_score'):
                data=json.loads(z.read(name+'/done.json'))
                cost(t,name,'CPU',13140,duration(data),cpu_seconds=data['cpu'])
        else:
            rec=json.loads(z.read('controls_check/accepted.json'))
            assert rec['counts']['batches']==len(blocks)+len(ctx)
            cost(t,'controls_check','CPU',852,rec['elapsed'],cpu_seconds=rec['cpu'])

def accounting(t,b,locks):
    first=load(H/'S1.json',b.opened['s1'])
    for name,book in [('S1',first),('S2',b.opened)]:
        cost(t,name,'CPU',870,duration(book))
    p=load(H/'P22.json',b.cfg['p22'])
    ready=load(H/'joint_cache/READY.json',b.opened['ready'])
    peer=load(R/'joint_confirm.json',JOINT)
    assert peer['ready']==b.opened['ready'] and peer['unmatched']==0 and ready['book']==first['books']['joint_cache']
    assert peer['candidates']=='5996755dc03516aac6d5c946ded3c963862bb658dc8f338b86b757631d2156bc'
    for panel,row,n in [('All870',ready,870),('Joint120',peer,120)]:
        assert row['files']==n and row['windows']==5*n and row['pairs']==1525*n
        t['join'].append(dict(head(panel,'LC1','independent' if n==120 else 'reverse',n),
                              window_count=5*n,pairs=1525*n,unmatched=0))
    for name,obj,pin in [('S0',b.cfg,b.opened['s0']),('P22',p,b.cfg['p22']),('LC1',ready,b.opened['ready']),
                         ('joint',peer,JOINT),('S1',first,b.opened['s1']),('S2',b.opened,b.pin)]:
        locks[name]=dict(utc=obj['utc'],sha256=pin)
    for name,pin in dict(first['books'],preflight=p['preflight'],D22=report.D22).items():
        book=load(H/name/'done.json',pin)
        locks[name]=dict(utc=book['utc'],sha256=pin)
        cost(t,name,'CPU',len(book['files']),duration(book),cpu_seconds=book['cpu'],rss_kib=book['rss'])
    for name in ('probe','bank'):
        pin=PROBE if name=='probe' else first['parents']['signed']
        valid=load(H/('validate_'+name)/'accepted.json' if name=='bank' else H/'probe_ok.json',pin)
        root=H/('peer_'+name)
        book=load(root/'done.json',valid['book'])
        rows=[load(root/(k+'.json'),h) for k,h in book['files'].items()]
        blocks=[blk for r in rows for group in r['blocks'].values() for blk in group]
        repeated=[v for v in blocks if v['repeat']]
        metrics=valid['metrics']
        assert len(blocks)==metrics['batches'] and len(repeated)==metrics['repeat']
        assert metrics['max_abs']<=.001 and not metrics['images_different']
        t['cache'].append(dict(head('Replica',name,'cross_device',len(rows)),**metrics))
        gpu(t,name,'RTX3070',book,rows,blocks+repeated,len(repeated))
        locks[name]=dict(utc=valid['utc'],sha256=pin)
        move=json.loads((R/('direct'+name+'1.json')).read_bytes())
        assert move['done']==valid['book']
        cost(t,name,'LAN',move['files'],duration(move),bytes=move['bytes'])
        proof=load(H/('validate_'+name)/'done.json',valid['proof'])
        cost(t,'validate_'+name,'CPU',len(rows),duration(proof),cpu_seconds=proof['cpu'],rss_kib=proof['rss'])
    windows=load(H/'windows/done.json',first['parents']['windows'])
    rows=[load(H/'windows'/(k+'.json'),h) for k,h in windows['files'].items()]
    assert len(rows)==4231
    gpu(t,'windows','GB10',windows,rows,[v['log'] for v in rows]+[rows[0]['log']],1)
    t['cache'].append(dict(head('All870','W22','crops',870),requested=4318,distinct=4231,reused=87))
    t['cache'].append(dict(head('All870','R22','historical',870),requested=870,distinct=852,reused=870))
    for name in ['device22.json','run_record_v1/joint2_addendum.json','run_record_v1/checkprobe1_confirm.json',
                 'run_record_v1/gb10_retry1.json','run_record_v1/chain1.request','run_record_v1/evidence_chain1.request']:
        path=H/name
        locks[path.stem]=dict(utc=json.loads(path.read_bytes())['utc'],sha256=sha(path))
    for name in ('joint1','checkprobe1','memprobe1','memprobe2','windows1'):
        path=R/(name+'.log')
        locks[name]=dict(utc=path.stat().st_mtime,sha256=sha(path))

def legacy_and_rank(t,b,panels,read,locks):
    old=load(H/'D22/done.json',report.D22)
    rows=[load(H/'D22'/(k+'.json'),old['files'][k]) for k in b.keys]
    ix=panels['Full822']
    summary22.history(t,[rows[i] for i in ix],b.prev.src[ix])
    rank=read('rank')
    ledger=load(H/'ledger.json',locks['ledger']['sha256'])
    work=load(H/'work.json',ledger['work'])
    assert work['pin']==ledger['pin']==b.pin and work['arms']==b.arms
    c=total(r['cost'] for r in rank)
    n=sum(c.get(f'{i}_repeat',0) for i in range(3))
    assert n==42*(len(b.arms)+1) and len(work['jobs'])==n+sum(c.get(f'{i}_fresh',0) for i in range(3))
    assert len(work['jobs'])-n+sum(map(len,work['shared'].values()))==870*len(b.arms)
    for i in range(3):
        fresh,repeat=[c.get(f'{i}_{f}',0) for f in ('fresh','repeat')]
        if fresh+repeat:
            cost(t,'native','CPU'+str(i),fresh+repeat,None,task_seconds=c[f'{i}_seconds'],fresh=fresh,repeat=repeat)
    cost(t,'scoring','CPU',len(work['jobs']),ledger['start']-work['utc'])
    return report.ranks(t,b,panels,rank,rows)

def stages(b,t,locks):
    def read(name):
        path=H/'ledger.json' if name=='rank' else H/name/'done.json'
        pin=sha(path)
        book=load(path,pin)
        assert book['pin']==b.pin and book['files'].keys()==set(b.keys)
        assert b.opened['utc']<book['start']<book['utc']
        locks['ledger' if name=='rank' else name]=dict(utc=book['utc'],sha256=pin)
        if name=='rank':
            assert book['worker']==sha(H/'native22.py')
        else:
            assert all(sha(H/f)==h for f,h in book['code'].items() if f.endswith('.py'))
        out=[]
        cpu=rss=0
        for k in b.keys:
            row=load(H/name/(k+'.json'),book['files'][k])
            assert (row['pin'],row['key'],row['truth'])==(b.pin,k,b.items[k]['truth'])
            assert row['work']==book['work'] if name=='rank' else row['code']==book['code']
            data=row['data']
            if name=='alarm':
                data={k:data[k] for k in ('alarm','delta')}
            if name=='witness':
                assert data['receipt']==locations['files'][k]
            out.append(data)
            cpu+=row['cpu']
            rss=max(rss,row['rss'])
        cost(t,name,'CPU',len(out),duration(book),cpu_seconds=cpu,rss_kib=rss)
        return out
    locations=load(H/'location/done.json',sha(H/'location/done.json'))
    return read

def add_evidence(t,b,locks):
    for mode in ('fixture','maps','controls'):
        folder=H/('evidence_'+mode)
        pin=sha(folder/'done.json')
        r=load(folder/'done.json',pin)
        assert r['pin']==b.pin and r['code']==sha(H/'evidence22.py')
        locks['evidence_'+mode]=dict(utc=r['utc'],sha256=pin)
        controls_cost(t,mode,r)
        cost(t,'evidence_'+mode,'CPU',1,duration(r),cpu_seconds=r['cpu'])
        for f,h in r['files'].items():
            path=folder/(f+'.csv')
            assert sha(path)==h and f in ('phase','dense','cache')
            for row in check.parse(f,path.read_bytes()):
                row['units']=int(row['units'])
                row['missing']=int(row['missing'])
                for key in row:
                    if row[key]=='NA':row[key]=None
                    elif isinstance(row[key],str) and row[key].startswith('-'):row[key]=float(row[key])
                t[f].append(row)

def jobs(t,b):
    jobs=list(csv.DictReader((PLAN/'jobs.csv').open()))
    units=dict(P22=870,S0=1,LC1=4350,D22=870,G22=42,R22=870,D_SIGN=46575,CONTEXT=144,
               W22=870,S22=870,S1=870,S2=870,RANK=870*(len(b.base)+len(b.arms)),ALARM=870,LOC=870,ZIP=22)
    assert units.keys()=={r['job'] for r in jobs}
    for r in jobs:
        name=r['job']
        t['jobs'].append(dict(head('Run',name,'tables' if name=='ZIP' else r['scope'].replace(' ','_'),units[name]),
                              completed=units[name],device=r['device'],stage=r['stage']))

def run(pin,name):
    from open22 import Open
    from report21 import panel_map
    env()
    start=time.time()
    assert re.fullmatch(r'draft[0-9]+',name)
    root=H/name
    root.mkdir()
    b=Open(pin)
    assert b.opened['omissions']=={} and b.arms==check.NEW
    panels=panel_map(b.prev)
    assert {p:len(ix) for p,ix in panels.items()}==check.N
    t=defaultdict(list)
    locks={}
    accounting(t,b,locks)
    read=stages(b,t,locks)
    rank=legacy_and_rank(t,b,panels,read,locks)
    print('RANK OK',flush=True)
    rows=read('location')
    proofs=read('witness')
    loc=report.locations(t,b,panels,rows,proofs)
    ix=panels['Full822']
    merged=combine([b.keys[i] for i in ix],[rows[i] for i in ix],load(H/'location/done.json',locks['location']['sha256']))
    for r in t['capacity']:
        if r['scope']=='strict':assert sum(v['value'] for v in merged[r['arm']].values())==r['joint']
    joint=write(root/'combined.json',merged)
    del rows,proofs,merged
    print('LOCATION OK',flush=True)
    alarm=report.alarms(t,b,panels,read('alarm'))
    print('ALARM OK',flush=True)
    summary22.diagnostics(t,read('diagnose'),ix)
    regressions(t,b,ix)
    add_evidence(t,b,locks)
    jobs(t,b)
    assert set(t)==set(check.TABLES)
    for f,rows in t.items():report.save(root/(f+'.csv'),rows)
    stats={f:len(rows) for f,rows in t.items()}
    del t
    data={f:check.parse(f,(root/(f+'.csv')).read_bytes()) for f in check.TABLES}
    decision=check.decisions(data,b.arms)
    assert decision['ranking']=={a:{k:all(v.values()) for k,v in d.items()} for a,d in rank.items()}
    assert decision['location']==all(loc.values())
    assert decision['alarm']=={a:all(all(q.values()) for k,q in alarm.items() if k.startswith(a+'/')) for a in rank}
    lock=write(root/'locks.json',locks)
    print('DRAFT',decision,write(root/'done.json',dict(pin=pin,start=start,utc=time.time(),cpu=time.process_time(),
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,combined=joint,locks=lock,decision=decision,
        rows=stats,files={k:sha(root/(k+'.csv')) for k in stats},
        code={k:sha(H/k) for k in ['assemble22.py','report22.py','stats22.py','summary22.py','verify_public.py']})))

if __name__=='__main__':run(*sys.argv[1:])
