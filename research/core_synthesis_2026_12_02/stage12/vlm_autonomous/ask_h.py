"""One attempt per sealed view. Only the image and the fixed instruction go to the model."""
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from socket import inet_ntoa,INADDR_LOOPBACK
import subprocess
from history import *

REG='5f3298c62f98dbb387b6c07a96bf7788ee741947004e253e6c73e8e8dc1aedb7'
INPUT='f13606579f1b4e613e78585009bc56c7e0b8ad5b2139e8dd7aaa8ad39c156959'
PROMPTS='de8d2f0476a40866d9bbd44e44b0c72992d0c505433de63dbec05cc749aea251'
FILES=['protocol.md','history.py','views_h.py','processor_h.py','ask_h.py','serve_h.sh','seal_h.py']
LOOP=inet_ntoa(INADDR_LOOPBACK.to_bytes(4,'big'))


def body(q,info,prompts,model):
    img=(P/'views'/(q+'.png')).read_bytes()
    assert sha(img)==info['png']
    url='data:image/png;base64,'+b64encode(img).decode()
    content=[dict(type='image_url',image_url=dict(url=url)),dict(type='text',text=prompts[info['task']])]
    fields={k:model[k] for k in ('model','max_tokens','top_p','temperature','seed')}
    return encode(dict(**fields,n=1,stream=False,chat_template_kwargs=dict(enable_thinking=False),
                       messages=[dict(role='user',content=content)]))


def prepare():
    reg=read(P/'registry.json',REG)
    proc=read(P/'processor.json')
    view=read(P/'input.json',INPUT)
    prompts=read(P/'prompts.json',PROMPTS)
    model=identity()
    assert model==reg['model'] and proc['revision']==model['revision']
    assert sha(PLAN/'pilot.py')=='42f34d5b8fbb7dd10ebf1e0b10583214b7f068f72aa7927c9b8617da6064042e'
    assert sha(PLAN/'nulls.py')=='0fd86b3646f4e5f2a4c7a53c034a5358a85e4506a90de4f3171c75a0ad6e0086'
    tasks={}
    for i,(q,tag,k,w,rev,dot) in enumerate(reg['schedule']):
        assert q==pilot.token('question',tag,k,w,rev) and q not in tasks
        assert (tag=='find')==(i<720) and tag==view[q]['task']
        r=proc['views'][q]
        assert r['marker']==view[q]['dot'] and r['pitch']>=8 and r['offset']<r['pitch']/2
        assert r['marker']==(60-dot if rev and dot is not None else dot)
        row=dict(task=tag,png=r['png'],processed=r['processed'],prompt=sha(prompts[tag].encode()))
        row['payload']=sha(body(q,row,prompts,model))
        tasks[q]=row
    assert len(tasks)==len(view)==len(proc['views'])==960
    queue=save(P/'queue.json',dict(tasks=tasks,order=list(tasks)))
    print('payloads',len({r['payload'] for r in tasks.values()}))
    print('seal',save(P/'freeze.json',dict(utc=time.time(),model=model,queue=queue,registry=REG,inputs=INPUT,
          prompts=PROMPTS,processor=sha(P/'processor.json'),code={n:sha(Path(n)) for n in FILES},plan=PINS['plan'])))


def verify(pin):
    seal=read(P/'freeze.json',pin)
    assert seal['model']==identity() and seal['code']=={n:sha(Path(n)) for n in FILES}
    assert seal['processor']==sha(P/'processor.json') and seal['registry']==REG
    queue=read(P/'queue.json',seal['queue'])
    assert len(queue['order'])==len(set(queue['order']))==960
    return seal,queue


def ready(cid,port):
    deadline=time.monotonic()+1800
    while time.monotonic()<deadline:
        assert subprocess.check_output(['docker','inspect','--format','{{.State.Running}}',cid]).strip()==b'true'
        conn=HTTPConnection(LOOP,port,timeout=10)
        try:
            conn.request('GET','/v1/models')
            r=conn.getresponse()
            if r.status==200:
                data=r.read()
                entry,=json.loads(data)['data']
                assert entry['id']==identity()['model'] and entry['root']==identity()['name']
                (P/'models.json').write_bytes(data)
                return
        except (OSError,TimeoutError):
            pass
        finally:
            conn.close()
        time.sleep(5)
    raise TimeoutError('startup')


def send(pin,port):
    seal,queue=verify(pin)
    model=seal['model']
    prompts=read(P/'prompts.json',PROMPTS)
    assert read(P/'models.json')['data'][0]['id']==model['model']
    def ask(q):
        row=queue['tasks'][q]
        data=body(q,row,prompts,model)
        assert sha(data)==row['payload']
        path=P/'receipts'/q
        if path.with_suffix('.json').exists():
            return
        meta=dict(q=q,freeze=pin,**row)
        if path.with_suffix('.attempt').exists():
            attempt=read(path.with_suffix('.attempt'))
            assert attempt['meta']==meta
            save(path.with_suffix('.json'),dict(**meta,start=attempt['start'],end=time.time(),
                 status=0,error='interrupted_no_retry',raw=sha(b'')))
            return
        start=time.time()
        save(path.with_suffix('.attempt'),dict(start=start,meta=meta))
        conn=HTTPConnection(LOOP,port,timeout=1200)
        status,raw,error=0,b'',''
        try:
            conn.request('POST','/v1/chat/completions',data,{'Content-Type':'application/json'})
            reply=conn.getresponse()
            raw=reply.read()
            status=reply.status
        except Exception as e:
            error=type(e).__name__
        finally:
            conn.close()
        path.with_suffix('.raw').write_bytes(raw)
        save(path.with_suffix('.json'),dict(**meta,start=start,end=time.time(),status=status,error=error,raw=sha(raw)))
    with ThreadPoolExecutor(model['workers']) as pool:
        for lo,hi in ((0,720),(720,960)):
            for i in range(lo,hi,8):
                keys=queue['order'][i:i+8]
                list(pool.map(ask,keys))
                if (i+8)%80==0:
                    print('completed',i+8,flush=True)
                if all(read(P/'receipts'/(q+'.json'))['status']!=200 for q in keys):
                    raise RuntimeError('transport or service error; no retries')
            assert len(list((P/'receipts').glob('*.attempt')))<=960


if __name__=='__main__':
    if sys.argv[1]=='prepare':
        prepare()
    elif sys.argv[1]=='ready':
        ready(sys.argv[2],int(sys.argv[3]))
    elif sys.argv[1]=='send':
        send(sys.argv[2],int(sys.argv[3]))
    else:
        verify(sys.argv[1])
