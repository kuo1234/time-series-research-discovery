"""Detached, write-once GPU and LAN transfer jobs."""
import base64,hashlib,time,os,json,re,sys,subprocess as sp
from pathlib import Path
H=Path(__file__).resolve().parent

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def start(tag,script,*args):
    assert os.name=='nt' and re.fullmatch('[a-z]+[0-9]+',tag)
    assert re.fullmatch(r'\w+\.py',script) and all(re.fullmatch('[a-z0-9_]+',x) for x in args)
    p=H/script
    req=dict(script=script,pin=sha(p),args=args,utc=time.time(),launcher=sha(Path(__file__)))
    (H/(tag+'.request')).open('x').write(json.dumps(req))
    cmd=sp.list2cmdline([sys.executable,'-IBu',str(Path(__file__).resolve()),'work',tag])
    ps="$r=Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='"+cmd.replace("'","''")+"'}; if ($r.ReturnValue -ne 0) {throw $r.ReturnValue}; $r.ProcessId"
    pid=int(sp.check_output(['powershell','-NoProfile','-NonInteractive','-EncodedCommand',
                    base64.b64encode(ps.encode('utf-16-le')).decode()],stdin=sp.DEVNULL))
    (H/(tag+'.pid')).open('x').write(str(pid))
    print('detached',tag,pid)

def work(tag):
    req=json.loads((H/(tag+'.request')).read_bytes())
    assert sha(Path(__file__))==req['launcher'] and sha(H/req['script'])==req['pin']
    start=time.time()
    log=H/(tag+'.log')
    with log.open('xb') as f:
        rc=sp.call([sys.executable,'-IBu',H/req['script'],*req['args']],cwd=H,
                   stdin=sp.DEVNULL,stdout=f,stderr=sp.STDOUT)
    (H/(tag+'.exit')).open('x').write(json.dumps(dict(start=start,end=time.time(),code=rc,log=sha(log))))
    sys.exit(rc)

if __name__=='__main__':{'start':start,'work':work}[sys.argv[1]](*sys.argv[2:])
