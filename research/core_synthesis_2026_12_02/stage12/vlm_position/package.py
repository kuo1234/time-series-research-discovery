"""Copy an allowlist only. Raw arrays, event ledgers and witness points stay private."""
import csv
import json
import re
import shutil
import sys
import scipy
from position import ROOT,P,s,read,os,np,parent
from join import book
from collect import BOUND,OUT
from audit_position import LEDGER

AUDIT='755398f59a4d3bee480d4f112342d0bbc6b58addf841b93bf16d079555b6effe'
POST='0dc4bf919083a237719a8401dbfcd0c372ae45d36cd5e3270fd0a3fa6fffb09f'


def package(commit):
    assert re.fullmatch('[0-9a-f]{40}',commit)
    opened=read(P/'open.json',os.environ['POS_OPEN'])
    blind=book(opened['blind'])
    freeze=read(P/'freeze.json',blind['freeze'])
    reg=read(P/'regression.json',os.environ['REG'])
    analysis=read(P/'analysis.json',LEDGER)
    audit=read(P/'audit.json',AUDIT)
    post=read(P/'post.json',POST)
    assert post['parent']==analysis['bounds']==BOUND and analysis['reg']==os.environ['REG']
    assert audit['ledger']==LEDGER and reg['opened']==os.environ['POS_OPEN']
    assert s.digest(OUT/'source.csv')==analysis['source']
    assert s.digest(OUT/'attribution_source.csv')==post['source']
    for name in ('protocol.md','README.md','decision.md','commands.md','tests.txt','verify_public.py'):
        shutil.copyfile(ROOT/name,OUT/name)
    for name in ('position','join','score','bounds','collect','audit_position','followup','package',
                 'test_position','test_bounds','test_score'):
        shutil.copyfile(ROOT/(name+'.py'),OUT/'code'/(name+'.py'))
    for name in ('open4','blind4','audit4','collect4','capacity4','choices4'):
        f=parent.D/(name+'.py')
        assert f.read_bytes()==(parent.D/'vlm_rel4_results_v1/code'/f.name).read_bytes()
        shutil.copyfile(f,OUT/'code'/f.name)
    shutil.copyfile(parent.T/'slate4.py',OUT/'code/slate4.py')
    with (OUT/'cost.csv').open('x') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['stage','status','model','requests','images','tokens','gpu_seconds','reason'])
        w.writerow(['D','NOT_RUN','',0,0,0,0,'no approved independent real cohort'])
    with (OUT/'timings.csv').open('x') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['stage','cpu_user_s','cpu_system_s','wall_s'])
        for key in ('blind','regression','score','bounds','collect','audit','followup','finalexport'):
            line=(P/(key+'.time')).read_text()
            u,v,m,t=re.match(r'([\d.]+)user ([\d.]+)system (\d+):([\d.]+)elapsed',line).groups()
            w.writerow([key,u,v,round(int(m)*60+float(t),2)])
    meta=dict(version=1,commit=commit,study='REL4 position CPU A-C',D='NOT_RUN',requests=0,model='',
        plan_commit='3121b0527dc2432d7e61dc9fab3f1d7bfd53c6e4',
        parent_commit='cd453437f8542a95881e148849a38b86df8ca00f',
        blind_commit='cf030b582afa43215084732e1ca3c28420b13d23',
        parent_open=os.environ['OPEN4'],parents=freeze['config']['parents'],blind_code=freeze['config']['code'],
        freeze=blind['freeze'],blind=opened['blind'],opened=os.environ['POS_OPEN'],announcement=opened['post'],
        regression=os.environ['REG'],bounds=BOUND,analysis=LEDGER,audit=AUDIT,post=POST,
        freeze_utc=freeze['utc'],blind_utc=blind['utc'],posted_utc=opened['published'],open_utc=opened['utc'],
        a1_utc=reg['utc'],analysis_utc=analysis['utc'],source=analysis['source'],attribution_source=post['source'],
        audit_counts=audit['checks'],identical_to_V=audit['full_agreement'],
        python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__,
        bootstrap_seed=4218430,resamples=10000,real_only=True,seen=True,
        A='PASS',B='PASS',C_supply='PASS',C_adoption='STOP_GUARD',official_changes=0,
        renderer='NOT_RUN',processor='NOT_RUN')
    with (OUT/'manifest.json').open('x') as f:
        json.dump(meta,f,sort_keys=True,indent=2)
        f.write('\n')
    assert not any(x.name.startswith('.') or x.is_symlink() for x in OUT.rglob('*'))


if __name__=='__main__':
    package(sys.argv[1])
