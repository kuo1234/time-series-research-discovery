"""Record completed stages and measured costs alongside an anonymous export."""
from datetime import datetime,timezone
from pathlib import Path
import csv
import json
import sys
import zipfile
from opening import W,PUB,H,read,s
from export import CHECK,MEASURE,SENS


def utc(t):
    return datetime.fromtimestamp(t,timezone.utc).isoformat()


def table(name):
    with (PUB/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def write(name,rows):
    with (PUB/(name+'.csv')).open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def record(commit):
    pins={}
    for name in ('freeze','candidates','choices','opening'):
        path=W/(name+'.json')
        h=s.digest(path)
        pins[name]=dict(sha256=h,utc=utc(read(path,h)['utc']))
    c=read(W/'candidates.json',pins['candidates']['sha256'])
    op=read(W/'opening.json',pins['opening']['sha256'])
    assert op['comment']==8140419266
    for f in ('d0','receipts','plateau'):
        pins[f]=dict(sha256=s.digest(W/(f+'.json')))
    assert len(read(W/'receipts.json',pins['receipts']['sha256']))==870
    meta=dict(version='REL3 v1 real CPU',implementation=commit,blind_commit='9f3a4d44bab507bd4372720cff7952f4b8e073f7',
              plan='ff75e93d43d0cbccc273b84b7490a78e63adf11c',plan_sha256=s.digest(Path('plan.zip')),
              parents=dict(REL2='aebef655',CROSSCHECK1='5a6a80b3',NIGHT17='28997d8c',NIGHT18_plan='fcc7173c'),
              environment='Python 3.12.3 NumPy 1.26.4 pandas 2.3.3 SciPy 1.16.3; nice 19; GPU disabled; BLAS/OMP/MKL 1',
              model=None,prompt=None,logical_requests=0,overlap='U350 x 2 paired by multiset only; DEV1 separate',
              opening_post=op['comment'],post_utc=utc(op['post']),seals=pins,measured=MEASURE,checks=CHECK,
              sensitivity=SENS,common=c['common'],cases=c['cases'],peer='829ded3de2a4ff39f7fe38092a09da1eb891c1e6af7711565966c09e660408ec',
              H18='da32d89c1b35e64a5d19573e338a6e2f49536ef18ecf2eba4a2deabc20d11def',
              comparison='870/870 equal',status=dict(T='real controls only',C0='replayed',C1='STOP_SUPPLY',
              C2='STOP_GUARD',C3='native diagnostic only',G1='NOT_RUN',G2='NOT_RUN',S='NOT_RUN',D='NOT_RUN'),
              seed=4218430,draws=10000,interval='paired source clusters; percentile, linear; two-sided 95%',
              notes='Exposure history only. No deployment or changes to production scores or alerts.')
    (PUB/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    for name,stage,reason in [('synthetic','G1','real measurements only'),('hard','G2','real measurements only'),
            ('invariance','G1/G2','no generated images'),('confusion','G1/G2','no new inference'),
            ('opportunity','S','no verified independent cohort with channel-specific annotations'),
            ('natural','D','C1 stopped; G1/G2 and S missing'),('transfer','D','no eligible natural development batch')]:
        write(name,[dict(stage=stage,status='NOT_RUN',reason=reason)])
    costs=[]
    def cost(task,paid,seconds='NA',reused='NA',new='NA'):
        costs.append(dict(task=task,paid=paid,views=0,payloads=0,requests=0,failures=0,retries=0,
                      inference_cache=0,tokens=0,gpu_seconds=0,native_calls=new,native_reused=reused,
                      native_seconds=seconds,wall_seconds='NA',cost_per_net_new='NA'))
    for row in table('handoff'):
        if row['panel']=='Full822':
            cost('C1/'+row['arm'],int(float(row['k'])))
    for row in table('outer'):
        if row['panel']=='Full822':
            cost('C2/'+row['arm'],20550)
    for row in table('rank_ceiling'):
        if row['panel']=='All870' and row['arm'] in ('J14','swap','shift'):
            cost('C3/'+row['arm'],'NA',row['seconds'],int(float(row['reuse'])),int(float(row['native'])))
    for row in table('history'):
        if row['arm'] in ('HEIGHT','ADD1','ADD1_L61','EXTRA_MICRO','EXTRA_SEC_MAX') or row['stage']=='DEV1' and row['arm'][-3:] in {f'{i:03b}' for i in range(8)}:
            cost('C0/'+row['stage']+'/'+row['panel']+'/'+row['arm'],row['extra'])
    write('cost',costs)
    timings=[]
    for file in sorted(W.glob('*.time')):
        lines=file.read_text().splitlines()
        if lines and 'elapsed' in lines[0]:
            timings.append((file.stem,lines[0].split('elapsed')[0].split()[-1]))
    write('timings',[dict(process=name,elapsed_clock=val) for name,val in timings])


def archive():
    files=sorted(p for p in PUB.rglob('*') if p.is_file())
    assert not any(p.is_symlink() for p in PUB.rglob('*'))
    sums=PUB/'SHA256SUMS'
    with sums.open('x') as f:
        for p in files:
            f.write(s.digest(p)+'  '+p.relative_to(PUB).as_posix()+'\n')
    path=PUB.with_suffix('.zip')
    with zipfile.ZipFile(path,'x',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(files+[sums]):
            z.writestr(PUB.name+'/'+p.relative_to(PUB).as_posix(),p.read_bytes())
    with path.with_suffix('.zip.sha256').open('x') as f:
        f.write(s.digest(path)+'  '+path.name+'\n')
    print(len(files),path.stat().st_size,s.digest(path))


if __name__=='__main__':
    if sys.argv[1]=='archive':
        archive()
    else:
        record(sys.argv[1])
