"""Original-host evaluator. Private inputs/outputs must not accompany the public tables."""
from pathlib import Path as P
import sys,json,hashlib,time,gzip,csv,io,resource,os
from collections import Counter,defaultdict
import numpy as np
sys.path.insert(0,str(P(__file__).resolve().parent))
import metrics,bounds
from seal import load,put,valid,digest,sha
from export_blind import check,checked,views,registry,geometry,KEYS
if not __debug__:raise RuntimeError('assertions required')

def writer(p,rows):
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)

def guard(run,hash_seal):
    seal=checked(run/'pred_seal.json',hash_seal);fr=checked(run/'freeze.json',seal['freeze']);assert fr['commit']=='42e4737584ba6eee7f0da7af995fcebe1d5cd38f'
    for f,h in fr['code'].items():assert digest(f)==h
    inv=checked(P('data/inventory.json'),fr['inputs']);files=checked(P('data/inputs.json'),inv['inputs']);assert len(files)==seal['replayed']==350
    assert fr['time']<=seal['start']<=seal['end']<=seal['time']<=time.time() and fr['arms']==318
    assert set(files)==set(seal['files']) and len(list((run/'pred').iterdir()))==350
    for name,h in files.items():
        path=run/'pred'/(name+'.json.gz');prev=json.loads(gzip.decompress(check(path,seal['files'][name])))
        with np.load(io.BytesIO(check(P('data/blind')/(name+'.npz'),h)),allow_pickle=False) as q:valid(q['slots'],prev,set(metrics.ALL))
    return seal,inv,files

def run_score():
    run=P(sys.argv[1]);pin=sys.argv[2];out=P(sys.argv[3]);out.mkdir();pub=out/'tables';pub.mkdir();private=out/'private';private.mkdir();t=time.time()
    seal,inv,files=guard(run,pin)
    marker=P('opened.json')
    if not marker.exists():put(marker,dict(time=time.time(),seal=pin,files=350,arms=318,code={f:digest(f) for f in ('score.py','metrics.py','bounds.py')}))
    op=load(marker);assert op['seal']==pin and op['time']>=seal['time'];print('OPENED',digest(marker))
    v=P('../vit_parallel2');r=v/'private/REAL';src=P('../capacity02/results02');mp=checked(P('data/map.json'),inv['mapping']);assert set(mp)==set(files) and len(set(mp.values()))==350
    pred,cats=registry(v);assert set(mp.values())==set(cats)
    labels=checked(v/'out/REAL_opened.json','15cdf548382ecf008968ac162689c44120fff9e3d5fb89be1ab0debad59b0887');assert labels['seal']==digest(v/'out/REAL_pred.json')
    tab=checked(v/'out/REAL_event.json','56dab0b5b90b94607c695ea5fca5970d0ffcc2a6e897891b056e08e7925ab989');reports={}
    for i,h in enumerate(tab['shards']):
        d=r/'jobs'/str(i)/'event';rec=checked(d/'receipt.json',h);assert not rec['errors'] and rec['status']=='DONE'
        for k,j in rec['files'].items():assert k not in reports;reports[k]=d/k/'result.json.gz',j
    meta={m['key']:m for m in csv.DictReader((v.parent/'vec870/private/list.csv').open(encoding='utf-8-sig')) if m['scope']=='old'}
    check(src/'totals.json','1f8aaa27033aff231bb48ee741ac80bc7208c1de620afa69d03b9dfa81d2f6d6');check(src/'local.json','b830fb7dd0436561df2810097cee064ac0d0ef52571702ecc7005cdb175d0d21')
    wp={p.stem:p.read_bytes() for p in sorted(src.glob('*.points'))};assert set(wp)==set(meta)
    assert sha(''.join(f'{sha(b)}  {k}.points\n' for k,b in wp.items()).encode())=='1fed29511ae5721599c92bbf3cd037b58110191197d9d302f5942bde40d885a5'
    records=[];cost=defaultdict(Counter);signals=[];empty=Counter();size=0;peak=0
    for name in sorted(mp):
        k=mp[name];sub=not int(meta[k]['overlap']);z,grid,arms=views(v,k,pred)
        with np.load(io.BytesIO(check(P('data/blind')/(name+'.npz'),files[name])),allow_pickle=False) as a:
            slots=a['slots'];assert np.array_equal(slots,geometry(grid,arms,{q:a[q] for q in KEYS},z['T']))
        obj=check(run/'pred'/(name+'.json.gz'),seal['files'][name]);size+=len(obj);b=json.loads(gzip.decompress(obj));valid(slots,b,set(metrics.ALL));peak=max(peak,b['stats']['rss'])
        for arm,j in b['cost'].items():cost[arm].update(j)
        with np.load(io.BytesIO(check(r/'labels'/(k+'.npz'),labels['truth'][k])),allow_pickle=False) as x:y=x['y']
        assert y.shape==(z['T'],) and np.isin(y,[0,1]).all()
        ev=np.flatnonzero(np.diff(np.r_[0,y,0])).reshape(-1,2).tolist();eid=np.where(y==1,np.cumsum((y==1)&np.r_[True,y[:-1]==0])-1,-1)
        original=json.loads(gzip.decompress(check(*reports[k])))['tables']
        for arm,code in [('ZB','L4_RAW'),('ZD','L4_LOCK2')]:
            [row]=[a for a in original['local'] if a[:4]==['Bi','0.1','K',code]]
            assert set(eid[b['points'][arm]])-{-1}==set(row[-1])
        ne=sum(not y[a:c].any() for a,c,p,m in grid);empty['U350']+=ne
        if sub:empty['U279']+=ne
        records.append(dict(events=ev,subset=sub,source=meta[k]['source'],slots=slots.tolist(),points=b['points'],info=b['info'],witness=json.loads(wp[k])))
    assert empty=={'U350':960,'U279':844};print('E6 REPLAY',len(records),empty)
    for panel in ['U350','U279']:
        allrows=[a for rec in records if panel=='U350' or rec['subset'] for a in rec['info'] if a['overlap'] is not None];good=[a for a in allrows if a['valid']];n=sum(len(a['e']) for a in good)
        counts=Counter(v for a in allrows for v in a['invalid']);o=[a['overlap'] for a in allrows]
        signals.append(dict(panel=panel,arm='P',movable=len(allrows),valid=len(good),invalid=len(allrows)-len(good),ref_pairs=len(o),shared_sum=sum(o),shared_fraction=sum(o)/(8*len(o)),same8=o.count(8),zero_overlap=o.count(0),candidate_count=n,consistent=sum(e>0 for a in good for e in a['e']),positive=sum(s>0 for a in good for s in a['signs']),negative=sum(s<0 for a in good for s in a['signs']),veto=sum(a['v_d']>=1.5 for a in good),**{f'margin_p{q}':np.percentile([a['margin'] for a in good],q) for q in (0,25,50,75,100)},**{f'invalid_{layer}':sum(layer in a['layer_invalid'] for a in allrows) for layer in ('ref4','ref12','refconv','neg')},shape_invalid=sum(bool(a['shape_invalid']) for a in allrows),invalid_reasons=json.dumps(counts,sort_keys=True)))
    writer(pub/'signals.csv',signals)
    costs=[]
    def add(arm,wall,cpu,rss,read,write,mode,iw='NA',ic='NA'):
        costs.append(dict(panel='U350',arm=arm,wall_s=wall,cpu_s=cpu,rss_KiB=rss,read_bytes=read,write_bytes=write,scope=mode,inclusive_wall_s=iw,inclusive_cpu_s=ic))
    add('EXPORT',inv['end']-inv['start'],inv['cpu'],inv['rss'],int(inv['io'].split()[1]),inv['bytes'],'logical_process_reads_blind_payload_writes')
    add('PREDICT',seal['end']-seal['start'],sum(v['cpu'] for v in cost.values()),peak,inv['bytes'],size,'elapsed_sum_arm_cpu_peak_worker_payload_bytes')
    add('REPLAY',seal['time']-seal['end'],'NA','NA',inv['bytes']+size,0,'independent_order_uncached_worker')
    for arm in sorted(cost):
        v=cost[arm];add(arm,v['wall'],v['cpu'],'NA',0,0,'summed_in_memory_shared_worker',v['inclusive_wall'],v['inclusive_cpu'])
    writer(pub/'cost.csv',costs);print(metrics.run(records,pub,private));bounds.run(records,pub,private)
    put(out/'receipt.json',dict(start=t,end=time.time(),cpu=time.process_time(),rss=resource.getrusage(0).ru_maxrss,opened=digest(marker),seal=pin,files={p.name:digest(p) for p in pub.iterdir()},code={f:digest(f) for f in ('score.py','metrics.py','bounds.py')}));print('SCORED',digest(out/'receipt.json'))
if __name__=='__main__':run_score()
