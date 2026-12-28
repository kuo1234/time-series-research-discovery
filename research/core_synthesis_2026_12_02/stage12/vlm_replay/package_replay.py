"""Assemble only the anonymized post-hoc tables, code, and audit records."""
from pathlib import Path
import csv,json,os,re,shutil,sys,zipfile
import numpy,scipy
from lock_replay import P, OLD, REVIEW, BLIND, sign, verify_runs, replay, digest
from verify_public import LOCK, PARENT

ROOT=Path(os.environ['PUB'])
CODE=ROOT/'code'
E0='f13eddc73a0a9108d704ff73de47a1b0711e998d324c286e9fa6e6ac77447481'


def cost():
    rows=[]
    for stage in ('first','second','score','collect','export'):
        line=(P/(stage+'.time')).read_text()
        user,system,m,s=re.match(r'([\d.]+)user ([\d.]+)system (\d+):([\d.]+)elapsed',line).groups()
        rows.append(dict(stage=stage,cpu_user_s=user,cpu_system_s=system,wall_s=round(int(m)*60+float(s),2)))
    data_bytes=sum(f.stat().st_size for name in ('first','second','eval') for f in (P/name).rglob('*') if f.is_file())
    rows.append(dict(stage='private_decisions_and_scores',disk_bytes=data_bytes))
    for r in csv.DictReader((OLD.parent/os.environ['HIST']/'cost.csv').open()):
        if int(r['requests']):
            rows.append(dict(stage='v1_'+r['stage'],historical_requests=r['requests'],
                             historical_input_tokens=r['input_tokens'],historical_output_tokens=r['output_tokens']))
    with (ROOT/'cost.csv').open('w') as f:
        fields=list(dict.fromkeys(k for r in rows for k in r))+['requests','input_tokens','output_tokens','retry','gpu_seconds']
        w=csv.DictWriter(f,fields,lineterminator='\n',restval='0')
        w.writeheader()
        w.writerows(rows)


def package(commit):
    assert re.fullmatch('[0-9a-f]{40}',commit) and not ROOT.with_suffix('.zip').exists()
    assert digest(Path(os.environ['H_ZIP']))==PARENT and digest(Path(os.environ['E0_ZIP']))==E0
    lock=replay.read(P/'locked.json',LOCK)
    assert lock==dict(sign(),utc=lock['utc'])
    blind=verify_runs()
    _,answers,raw=replay.ledgers(OLD)
    assert replay.sha(replay.encode(raw))==lock['raw']
    assert all(digest(OLD/'decisions'/(k+'.json'))==v for k,v in answers['decisions'].items())
    opened=replay.read(P/'opened.json',os.environ['OPEN_REPLAY'])
    book=replay.read(P/'eval.json',os.environ['EVAL'])
    assert opened['locked']==LOCK and book['blind']==BLIND and book['opened']==os.environ['OPEN_REPLAY']
    assert book['files'].keys()==blind['decisions'].keys()
    for k,pin in book['files'].items():
        record=replay.read(P/'eval'/(k+'.json'),pin)
        assert record['decision']==blind['decisions'][k]
    for name in ('README.md','protocol.md','decision.md','commands.md','tests.txt','verify_public.py'):
        shutil.copyfile(name,ROOT/name)
    for name in ('lock_replay.py','score_replay.py','test_real.py','package_replay.py','check_archive.py','release.sh'):
        shutil.copyfile(name,CODE/name)
    for sub,names in [('rel4_h_review',['gate','replay','test_replay','audit']),
                      ('relation_v4_position_review',['controls','test_controls']),
                      ('rel4_proposal_followup',['pilot','test_pilot','nulls'])]:
        (CODE/sub).mkdir(exist_ok=True)
        for name in names:
            shutil.copyfile(REVIEW.parent/sub/(name+'.py'),CODE/sub/(name+'.py'))
    prefix=os.environ['HIST']+'/'
    (CODE/'v1').mkdir(exist_ok=True)
    with zipfile.ZipFile(os.environ['H_ZIP']) as z:
        prior=json.loads(z.read(prefix+'manifest.json'))
        for name in lock['dependencies']:
            (CODE/'v1'/(name+'.py')).write_bytes(z.read(prefix+'code/'+name+'.py'))
        (CODE/'v1/verify_public.py').write_bytes(z.read(prefix+'verify_public.py'))
        for name in ('format','responses_summary','calibration'):
            (ROOT/(name+'_v1.csv')).write_bytes(z.read(prefix+name+'.csv'))
    assert prior['decisions']==replay.PINS['decisions'] and prior['raw']==lock['raw']
    cost()
    status=next(csv.DictReader((ROOT/'gate.csv').open()))['status']
    manifest=dict(version='1.1',scope='POSTHOC / EXPOSED',status=status,v1_status=prior['status'],commit=commit,
        scoring_commit='8b9642fb8475b3886b5f836392ff0078a19d0499',parent_commit=prior['commit'],review_commit=lock['plan'],
        parent=PARENT,bridge=E0,old_decisions=prior['decisions'],old_answers=prior['answers'],old_freeze=prior['freeze'],
        parent_announcement=prior['post'],review=8155212481,locked=LOCK,seal=lock,opened=book['opened'],
        post=opened['post'],published=opened['published'],opened_utc=opened['utc'],eval_utc=book['utc'],
        analysis=os.environ['EVAL'],source=digest(ROOT/'source.csv'),null_input=digest(ROOT/'null_input.csv'),
        anonymous_checks=prior['anonymous_checks'],python=sys.version.split()[0],numpy=numpy.__version__,scipy=scipy.__version__,
        historical_model=prior['actual_model'],revision=prior['model']['revision'],historical_requests=prior['requests'],
        historical_tokens=prior['tokens'],requests=0,tokens=0,gpu_seconds=0,official_changes=0,D='NOT_RUN',
        permutation_seed=4218436,draws=10000,real_only=True,deployment=False)
    (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
    print('Ready:',ROOT,status,commit)


if __name__=='__main__':
    package(sys.argv[1])
