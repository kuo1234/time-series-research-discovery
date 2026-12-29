"""One-way LAN transfer of sealed feature archives; verify existing files first."""
from pathlib import Path
import sys,os,time,subprocess as sp,hashlib,json,struct,re,uuid
H=Path(__file__).resolve().parent

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def receive(mode,tag):
    os.umask(0o077)
    remote,_,local,_=os.environ['SSH_CONNECTION'].split()
    assert sha(H/'device22.json')=='458d0e53803aa07a3008ff0ae5838f88afb1056a538f6fc5932a4a6d6a465851'
    root=H/('peer_'+mode)
    root.mkdir(exist_ok=True)
    stream=sys.stdin.buffer
    log=(H/'run_record_v1'/(tag+'.log')).open('x',buffering=1)
    t=time.time()
    print('direct',remote,local,t,file=log)
    header=json.loads(stream.readline(500000))
    assert header['code']==sha(Path(__file__)) and header['mode']==mode
    pins=header['files']
    todo=[]
    assert {'done.json','recipe.json'}<=pins.keys()
    for f,pin in pins.items():
        assert re.fullmatch(r'(?:\d{4}\.(?:npz|json)|(?:recipe|done)\.json)',f)
        assert re.fullmatch('[a-f0-9]{64}',pin)
        p=root/f
        assert not p.is_symlink()
        if p.exists():
            assert sha(p)==pin
        else:
            todo.append(f)
    print(json.dumps(todo),flush=True)
    total=0
    for i,f in enumerate(todo,1):
        n,=struct.unpack('!Q',stream.read(8))
        assert 0<n<300_000_000
        tmp=root/(uuid.uuid4().hex+'.pending')
        remaining=n
        with tmp.open('xb') as out:
            while remaining:
                b=stream.read(min(remaining,1024**2))
                assert b
                out.write(b)
                remaining-=len(b)
            out.flush()
            os.fsync(out.fileno())
        assert sha(tmp)==pins[f]
        os.link(tmp,root/f)
        tmp.unlink()
        total+=n
        if i%20==0:
            print(i,len(todo),total,time.time()-t,file=log)
    assert stream.read(6)==b'DONE22'
    assert all(sha(root/f)==h for f,h in pins.items())
    book=json.loads((root/'done.json').read_bytes())
    assert book['pin']==pins['recipe.json'] and len(pins)==2*len(book['files'])+2
    for k,h in book['files'].items():
        assert pins[k+'.json']==h and pins[k+'.npz']==json.loads((root/(k+'.json')).read_bytes())['output']
    result=dict(source=remote,target=local,files=len(pins),copied=len(todo),bytes=total,mode=mode,
                done=pins['done.json'],start=t,utc=time.time(),code=header['code'])
    (H/'run_record_v1'/(tag+'.json')).open('x').write(json.dumps(result,sort_keys=True))
    print('OK',result,file=log)
    print('OK',pins['done.json'],flush=True)

def send(mode,tag):
    assert os.name=='nt'
    root=H/mode
    book=json.loads((root/'done.json').read_bytes())
    pins={'recipe.json':book['pin']}
    for k,h in book['files'].items():
        assert re.fullmatch(r'\d{4}',k)
        pins[k+'.json']=h
        pins[k+'.npz']=json.loads((root/(k+'.json')).read_bytes())['output']
    pins['done.json']=sha(root/'done.json')
    assert all(sha(root/p)==h for p,h in pins.items())
    payload=dict(mode=mode,code=sha(Path(__file__)),files=pins)
    cmd=['ssh','-T','-oBatchMode=yes','-oStrictHostKeyChecking=yes','-oForwardAgent=no',
         '-oServerAliveInterval=20','kuo','python3 -IBu night22/direct22.py receive '+mode+' '+tag]
    with sp.Popen(cmd,stdin=sp.PIPE,stdout=sp.PIPE) as proc:
        proc.stdin.write(json.dumps(payload).encode()+b'\n')
        proc.stdin.flush()
        todo=json.loads(proc.stdout.readline())
        assert len(todo)==len(set(todo)) and set(todo)<=pins.keys()
        for i,f in enumerate(todo,1):
            p=root/f
            proc.stdin.write(struct.pack('!Q',p.stat().st_size))
            with p.open('rb') as fd:
                for b in iter(lambda:fd.read(1024**2),b''):
                    proc.stdin.write(b)
            if i%20==0:
                print(i,len(todo),flush=True)
        proc.stdin.write(b'DONE22')
        proc.stdin.close()
        result=proc.stdout.readline().decode().split()
        assert result==['OK',pins['done.json']] and proc.wait()==0
    print('direct verified',len(pins),len(todo),result,flush=True)

if __name__=='__main__':
    action,mode,tag=sys.argv[1:]
    assert __debug__ and mode in ('probe','bank','synthetic') and re.fullmatch('direct[a-z]+[0-9]+',tag)
    {'send':send,'receive':receive}[action](mode,tag)
