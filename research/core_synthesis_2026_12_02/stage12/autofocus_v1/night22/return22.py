"""One-way return of allow-listed public control evidence. No host file requests."""
import ctypes,json,os,re,shutil,sys,time,zipfile,subprocess as sp
from pathlib import Path
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
from direct22 import sha

JOBS={'maps':['maps1'],'controls':['controls1','cverify1'],'fixture':['synthetic1','read1','score1']}
PIN='ea536177b3f3969bfcff53b8ec064289df741957d2c78e75da3a3fe79be74d14'

def members(mode):
    jobs=JOBS[mode]
    names=[j+ext for j in jobs for ext in ('.request','.exit')]
    if mode=='maps':
        names+=['replica_maps/done.json']+[f'replica_maps/{i:04}.json' for i in range(852)]
    elif mode=='controls':
        names+=['controls_plan.json','controls_check/accepted.json','controls/recipe.json','controls/done.json']
        names+=[f'controls/{i:04}.{ext}' for i in range(852) for ext in ('npz','json')]
    else:
        names+=['fixture_lock.json','synthetic_plan.json','fixture_data/index.json','synthetic/recipe.json',
                'synthetic/done.json','fixture_read/done.json','fixture_score/done.json']
        names+=[f'{root}/{i:04}.json' for i in range(412) for root in ('synthetic','fixture_score')]
    return names

def inspect(path,names,pin):
    assert sha(path)==pin
    with zipfile.ZipFile(path) as z:
        assert z.namelist()==names and z.testzip() is None

def send(mode,tag):
    assert os.name=='nt'
    job=JOBS[mode][-1]
    if not (H/(job+'.exit')).exists():
        kernel=ctypes.windll.kernel32
        kernel.OpenProcess.restype=ctypes.c_void_p
        pid=int((H/(job+'.pid')).read_text())
        handle=ctypes.c_void_p(kernel.OpenProcess(0x100000,False,pid))
        print('QUEUED',job,pid,flush=True)
        assert handle and kernel.WaitForSingleObject(handle,0xffffffff)==0
        kernel.CloseHandle(handle)
    for job in JOBS[mode]:
        req=json.loads((H/(job+'.request')).read_bytes())
        result=json.loads((H/(job+'.exit')).read_bytes())
        assert result['code']==0 and result['log']==sha(H/(job+'.log'))
        assert re.fullmatch(r'[a-z_]+22\.py',req['script']) and req['pin']==sha(H/req['script'])
    names=members(mode)
    path=H/(tag+'.zip')
    with zipfile.ZipFile(path,'x') as z:
        for name in names:
            p=H/name
            assert p.is_file() and p.resolve().is_relative_to(H) and not p.is_symlink()
            z.write(p,name)
    pin=sha(path)
    inspect(path,names,pin)
    cmd=['ssh','-T','-oBatchMode=yes','-oStrictHostKeyChecking=yes','-oForwardAgent=no',
         '-oServerAliveInterval=20','kuo',f'python3 -IBu night22/return22.py receive {mode} {tag} {pin} {sha(Path(__file__))}']
    with path.open('rb') as f:
        out=sp.check_output(cmd,stdin=f).decode().split()
    assert out==['OK',pin]
    print('DIRECT',mode,pin,len(names),path.stat().st_size)

def receive(mode,tag,pin,script):
    os.umask(0o077)
    start=time.time()
    assert os.name=='posix' and script==sha(Path(__file__)) and re.fullmatch('[a-f0-9]{64}',pin)
    assert sha(H/'device22.json')=='458d0e53803aa07a3008ff0ae5838f88afb1056a538f6fc5932a4a6d6a465851'
    rec=H/'run_record_v1'
    ref=json.loads((rec/'directprobe1.json').read_bytes())
    remote,_,local,_=os.environ['SSH_CONNECTION'].split()
    assert (remote,local,ref['code'])==(ref['source'],ref['target'],PIN)
    path=H/(tag+'.zip')
    names=members(mode)
    with path.open('xb') as f:
        shutil.copyfileobj(sys.stdin.buffer,f,1024**2)
        f.flush()
        os.fsync(f.fileno())
    inspect(path,names,pin)
    result=dict(mode=mode,code=script,archive=pin,files=len(names),bytes=path.stat().st_size,
                source=remote,target=local,start=start,utc=time.time())
    with (rec/(tag+'.json')).open('x') as f:json.dump(result,f,sort_keys=True)
    print('OK',pin,flush=True)

if __name__=='__main__':
    action,mode,tag,*args=sys.argv[1:]
    assert __debug__ and sha(H/'direct22.py')==PIN and mode in JOBS and re.fullmatch('return'+mode+'[0-9]+',tag)
    {'send':send,'receive':receive}[action](mode,tag,*args)
