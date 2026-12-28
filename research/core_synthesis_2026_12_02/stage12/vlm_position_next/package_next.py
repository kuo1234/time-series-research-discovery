"""Assemble the allowlisted, aggregate-only CPU results."""
import csv
import re
import shutil
import scipy
from open_next import *
from audit_next import OUT

ANALYSIS='681f39bc2e19dd9daa6c11f16ccc7463a3c64c8fe81f1165041eefa046a486ac'


def package(commit):
    assert re.fullmatch('[0-9a-f]{40}',commit)
    analysis=read(WORK/'analysis.json',ANALYSIS)
    reg=read(WORK/'regression.json',analysis['reg'])
    op=read(WORK/'opened.json',reg['opened'])
    blind=ledger(op['blind'])
    freeze=read(WORK/'freeze.json',blind['freeze'])
    assert analysis['source']==s.digest(OUT/'source.csv')
    assert analysis['ledgers'].keys()==reg['fixed'].keys()==blind['files'].keys()
    assert all(s.digest(WORK/stage/(k+'.json'))==h for k,z in analysis['ledgers'].items() for stage,h in z.items())
    for name in ('README.md','decision.md','protocol.md','commands.md','tests.txt','verify_public.py','eligibility.csv'):
        shutil.copyfile(HERE/name,OUT/name)
    for name in ('blind_next','test_next','open_next','flanks_next','far_next','score_next','audit_next','package_next'):
        shutil.copyfile(HERE/(name+'.py'),OUT/'code'/(name+'.py'))
    for name in ('controls.py','test_controls.py'):
        shutil.copyfile(HERE/'plan'/name,OUT/'code'/name)
    for f in sorted((ROOT/'rel4_position_cpu_v1/code').glob('*.py')):
        if f.stem in ('position','join','score','bounds','audit_position','collect'):
            assert f.read_bytes()==(ROOT/f.name).read_bytes()
        shutil.copyfile(f,OUT/'code'/f.name)
    with (OUT/'cost.csv').open('x') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['stage','status','cpu_user_s','cpu_system_s','wall_s','model','requests','images','tokens','gpu_seconds'])
        for stage in ('predict','replay','regression','capacity','score','audit','export','rebuild'):
            text=(WORK/(stage+'.time')).read_text()
            u,v,m,t=re.match(r'([\d.]+)user ([\d.]+)system (\d+):([\d.]+)elapsed',text).groups()
            w.writerow([stage,'PASS',u,v,round(60*int(m)+float(t),2),'',0,0,0,0])
        w.writerow(['D','NOT_RUN',0,0,0,'',0,0,0,0])
    meta=dict(**freeze['config'],version=1,study='REL4 position follow-up CPU A-C',real_only=True,seen=True,
        commit=commit,blind_commit='29c50d0b9d9365d6fd9dd1baee53b7cd5aa2e87f',
        parent_commit='7e650d0498c9858b9d139e95e96216ca6a57e46f',
        review_commit='8d21205aa83f3e9c128573d9aee6caaa3624a345',
        freeze=blind['freeze'],blind=op['blind'],post=op['post'],opened=reg['opened'],reg=analysis['reg'],
        analysis=ANALYSIS,source=analysis['source'],parent_analysis=LEDGER,parent_bounds=BOUND,
        freeze_utc=freeze['utc'],blind_utc=blind['utc'],posted_utc=op['published'],open_utc=op['utc'],
        reg_utc=reg['utc'],analysis_utc=analysis['utc'],audit=analysis['audit'],regression=reg['stats'],
        python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__,resamples=10000,
        A='EXPLANATORY_ONLY',B='PASS',C_supply='PASS',C_adoption='STOP_GUARD',official_changes=0,
        D='NOT_RUN',approved_new_sources=0,conditional_D_limit=960,model='',renderer='NOT_RUN',processor='NOT_RUN')
    with (OUT/'manifest.json').open('x') as f:
        json.dump(meta,f,indent=2,sort_keys=True)
        f.write('\n')


if __name__=='__main__':
    package(sys.argv[1])
