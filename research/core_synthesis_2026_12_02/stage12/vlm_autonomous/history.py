"""Trusted real-only registry and preflight. Never imports a scorer."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import json,os,sys,time
import numpy as np
import pilot

P=Path('private')
NEXT=Path(os.environ['NEXT'])
POS=Path(os.environ['POS'])
PLAN=Path(os.environ['PLAN'])
REVIEW='2d01cdf5c0aadcd8040add12d42786166c5bcdef'
PINS=dict(plan='09e8a01573b363988cfaa829f4d08f3210427c74d11e5de75ffcb53023965d02',
          release='fa0fc2a2171dbebf7f98ce4db92f886c0005ed68d2e37a0de960adee120d2900',
          registry='a1be8e695956ec8be1b2d9d825c23e2778eaa86ab6a88ce3db6750fd60fe06d6',
          previous='21a5e604f081e4eaaab39b05ed5d2a461047e1f7f25266146fcd891a22c34db2',
          old='936e6889585eac39b2f8e3b38ec064cc71f5aa5a66e5aab54967961f4922bcef',
          weights='a1740715486b70e6020fea975e00ee73a1004f0f5f681be86e5c1a41063529bf',
          server='0a51fcedbcc6216eb2f915fa93ef81e4713932161a8fc49f036e1e5860a0b6f2')
assert __debug__ and os.nice(0)==19


def sha(x):
    return sha256(x if isinstance(x,bytes) else x.read_bytes()).hexdigest()


def encode(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def digest(x):
    return sha(encode(x))


def save(path,x):
    data=encode(x)
    with path.open('xb') as f:
        f.write(data)
    return sha(data)


def read(path,h=None):
    b=path.read_bytes()
    if h is not None:
        assert sha(b)==h
    return json.loads(b)


def old(k,book,folder):
    return read(folder/'private/blind'/(k+'.json'),book[k])


def identity():
    snap=Path(os.environ['SNAP'])
    assert snap.name=='4d35041fcd017a5608bd83bb65388757919d029c'
    assert sha(P/'args')==PINS['server'] and sha(P/'reference.sha256')==PINS['weights']
    ref={name:h for h,name in (line.split() for line in (P/'reference.sha256').read_text().splitlines())}
    seen={name:h for h,name in (line.split() for line in (P/'weights.sha256').read_text().splitlines())}
    assert len([k for k in ref if k.endswith('.safetensors')])==33
    for name,h in ref.items():
        assert h==(seen[name] if name.endswith('.safetensors') else sha(snap/name))
    template={name:sha(snap/name) for name in ('processing_qwen4.py','encoding_qwen4.py','tokenization_qwen4.py',
                                              'tokenizer_config.json','tokenizer-compat/chat_template.jinja','tiktoken.model')}
    return dict(revision=snap.name,weights=sha(P/'weights.sha256'),template=template,
                image=os.environ['IMAGE'],name='Qwen/Qwen4-35B-A3B-FP8',model='qwen4-35b-a3b-fp8',
                processor=ref['preprocessor_config.json'],seed=4218429,temperature=0,top_p=1,
                thinking=False,max_tokens=96,requests_limit=960,workers=8)


def prepare():
    assert sha(Path('plan.zip'))==PINS['plan']
    assert sha(NEXT/'rel4_position_next_cpu_v1.zip')==PINS['release']
    assert sha(P/'weights.sha256')=='a9becf427b88c7b52dce13dc8ecc410db1d86f3b2258dfe5f689e25267a333d9'
    model=identity()
    base=Path(os.environ['PARENT'])/'night16_all870'
    jobs=read(base/'jobs.json',PINS['registry'])
    entries=read(base/'registry.json',jobs['registry'])
    names=sorted({r['source'] for r in entries.values()})
    assert names[17:20]==['Stock','TAO','TODS']
    roster={k:f'S{names.index(r["source"]):02d}' for k,r in entries.items() if r['scope']!='tune'}
    focus,rest,cal=pilot.sample_h(roster)
    schedule=pilot.plan_h(roster)
    prev=read(NEXT/'private/blind.json',PINS['previous'])['files']
    book=read(POS/'private/blind.json',PINS['old'])['files']
    selected={}
    arrays={}
    for k in sorted(focus+rest):
        row=entries[k]
        path=base.parent/'vit_parallel2'/'private'/row['stage']/'x'/(row['key']+'.npy')
        assert sha(path)==row['x']
        y=np.load(path,allow_pickle=False)
        b=old(k,book,POS)
        assert y.shape==(row['n'],)==(b['n'],) and np.isfinite(y).all()
        parent=old(k,prev,NEXT)
        assert parent['parents'][0]==book[k]
        starts=[w['start'] for w in b['windows']]
        assert len(starts)==5 and starts[-1]+61<=len(y)
        selected[k]=dict(source=roster[k],panel='H33' if k in focus else 'B39',starts=starts,
                         x=row['x'],scope=row['scope'],parent_known=False,seen=True,blind=book[k],previous=prev[k])
        for j,a in enumerate(starts):
            v=np.full(549,np.nan)
            lo=max(0,a-244)
            hi=min(len(y),a+305)
            v[lo-a+244:hi-a+244]=y[lo:hi]
            assert np.array_equal(v[244:305],y[a:a+61])
            arrays[k,j]=v
    prompts=[line[2:] for line in (PLAN/'NEXT.md').read_text().splitlines() if line.startswith('> ')]
    assert len(prompts)==2 and '三角形' not in prompts[0] and '三角形' in prompts[1]
    visual={}
    for q,task,k,j,reverse,dot in schedule:
        v=arrays[k,j]
        if reverse:
            v=v[::-1]
        with (P/'input'/(q+'.npy')).open('xb') as f:
            np.save(f,v)
        visual[q]=dict(sha=sha(P/'input'/(q+'.npy')),task=task,
                       dot=60-dot if reverse and dot is not None else dot)
    print('registry',save(P/'registry.json',dict(files=selected,cal=cal,schedule=schedule,
                  roster=digest(roster),pins=PINS,utc=time.time(),model=model,review=REVIEW)))
    print('inputs',save(P/'input.json',visual))
    print('prompts',save(P/'prompts.json',dict(zip(('find','read'),prompts))))
    print('files',len(selected),'unique',len(set(r['x'] for r in selected.values())),Counter(r['scope'] for r in selected.values()))


if __name__=='__main__':
    prepare()
