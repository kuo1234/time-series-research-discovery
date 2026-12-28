"""Authenticate the two private runs and the public announcement before scoring."""
from datetime import datetime, timezone
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import json, os, sys, time

assert __debug__ and os.nice(0)==19 and os.environ['CUDA_VISIBLE_DEVICES']==''
P=Path.cwd()/'private'
OLD=Path(os.environ['H_PRIVATE'])
REVIEW=Path(os.environ['REVIEW'])
PLAN='aef9fd3ee4c27568ac32754104fc78ff1d9c1eff'
BLIND='789295a8195a57886ef44572d4166e3768a08cd792148ff8b2d9f5d6dc5699ac'
SCRIPT='ef828470162057525bfe6123e78323558996119787c655058c7b1e1d797171c4'
GATE='e376ef7c6247e967cb6528fd10de94fd2af2f9beb9c1d4f01a33b012aad458ab'
PRIOR='37585ceaea8f0b10b2d985b4bf70a00ba719f7b4ce8ec24b966d3be2e701696a'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


assert digest(REVIEW/'replay.py')==SCRIPT and digest(REVIEW/'gate.py')==GATE
spec=spec_from_file_location('pinned_h_replay',REVIEW/'replay.py')
replay=module_from_spec(spec)
spec.loader.exec_module(replay)


def verify_runs():
    a,b=P/'first',P/'second'
    doc=replay.read(a/'blind.json',BLIND)
    assert digest(b/'blind.json')==BLIND and doc['script']==SCRIPT
    assert doc['prior']==replay.PINS and doc['rule']==replay.RULE and doc['requests']==0
    assert sum(doc['strict'].values())==960 and all(k.endswith('/invalid') for k in doc['strict'])
    assert len(doc['decisions'])==72
    for path in (a,b):
        files={f.stem:digest(f) for f in (path/'decisions').glob('*.json')}
        assert files==doc['decisions']
    return doc


def sign():
    doc=verify_runs()
    assert digest(OLD.parent/'evaluate_h.py')==PRIOR
    dependencies={}
    for env,modules in [('H_ROOT','bridge history evaluate_h aggregate'),('NEXT','blind_next open_next score_next flanks_next'),
                        ('POS','join position score bounds'),('REL4','open4')]:
        for mod in modules.split():
            dependencies[mod]=digest(Path(os.environ[env])/(mod+'.py'))
    return dict(plan=PLAN,rule=doc['rule'],rule_hash=replay.sha(replay.RULE.encode()),
                script=SCRIPT,gate=GATE,blind=BLIND,raw=doc['prior']['raw'],
                dependencies=dependencies,
                decisions=replay.sha(replay.encode(doc['decisions'])),prior_evaluator=PRIOR,
                score=digest(Path('score_replay.py')),lock_code=digest(Path(__file__)),
                protocol=digest(Path('protocol.md')),pilot=doc['pilot'],
                controls=digest(Path(replay.pilot.ctl.__file__)),
                nulls=digest(Path(replay.PILOT).with_name('nulls.py')),
                first=(P/'first/blind.json').stat().st_mtime,second=(P/'second/blind.json').stat().st_mtime)


def stamp():
    doc=sign()
    doc.update(utc=time.time())
    with (P/'locked.json').open('xb') as f:
        f.write(replay.encode(doc))
    print(digest(P/'locked.json'),datetime.fromtimestamp(doc['utc'],tz=timezone.utc).isoformat())
    print({k:v for k,v in doc.items() if k!='dependencies'})


def check_post(post,pin):
    locked=replay.read(P/'locked.json',pin)
    utc=locked.pop('utc')
    assert locked==sign()
    assert post['issue_url'].endswith('/issues/129') and post['author_association']=='OWNER'
    assert all(locked[k] in post['body'] for k in ('script','rule','raw','blind','score','decisions','rule_hash'))
    assert pin in post['body']
    published=datetime.fromisoformat(post['created_at']).timestamp()
    assert max(locked['first'],locked['second'])<=utc<published<time.time()
    return dict(locked=pin,published=published,post=post['id'],utc=time.time())


if __name__=='__main__':
    if len(sys.argv)==1:
        stamp()
    else:
        opened=check_post(json.load(sys.stdin),sys.argv[1])
        with (P/'opened.json').open('xb') as f:
            f.write(replay.encode(opened))
        print(digest(P/'opened.json'))
