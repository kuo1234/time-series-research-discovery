"""REL1 DEV private local-only queue. One attempt per distinct request."""
from pathlib import Path
from itertools import product
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from hashlib import sha256
from datetime import datetime, timezone
from base64 import b64encode
import json, os, socket, sys, time
from protocol import REL, digest, load, write
import views

P=Path("private")
def utc():
    return datetime.now(timezone.utc).isoformat()

def prepare(base,commit):
    m=load(P/"base.json",base)
    spec=json.loads(Path("../plan/freeze.template.json").read_text())
    spec.update(stage="DEV",created_utc=utc(),plan_commit="915f34ef3a1e34396b1864a59117872fd85efe84",
        runner_commit=commit,data_and_split_sha256=m["selection"],blind_index_sha256=m["index"],
        m2_baseline_manifest_sha256=base,weights_model_processor_sha256=digest(P/"weights.sha256"),
        prompt_renderer_sha256=digest("code/views.py"),server_and_precision=digest(P/"args"),
        code={p.name:digest(p) for p in Path("code").glob("*.py")},workers=8,
        exceptions=["M tuning first channel; multichannel labels; exploratory only","no resend","JSON enum envelope"])
    assert None not in spec.values()
    freeze=write(P/"freeze.json",spec)
    pins={}
    for sm,pin in m["index"].items():
        views.prepare(P/(sm+".json"),pin,P/sm)
        pins[sm]=digest(P/sm/"queue.json")
    print("QUEUE",write(P/"queues.json",dict(utc=utc(),freeze=freeze,pins=pins)))

def body(q,folder):
    img=folder/q["image"]
    assert digest(img)==q["png_sha"]
    assert sha256((q["prompt"]+"\n"+digest(img)).encode()).hexdigest()==q["request"]
    options=list("ABCDE")+["NONE","MULTIPLE","UNSURE"] if q["arm"].startswith("micro") else [" ".join(x) for x in product(REL,repeat=2)]
    schema=dict(type="object",properties=dict(answer=dict(type="string",enum=options)),required=["answer"],additionalProperties=False)
    data="data:image/png;base64,"+b64encode(img.read_bytes()).decode()
    content=[dict(type="image_url",image_url=dict(url=data)),dict(type="text",text=q["prompt"])]
    params=dict(model="qwen4-35b-a3b-fp8",messages=[dict(role="user",content=content)],
                temperature=0,top_p=1,seed=4218429,max_tokens=24,stream=False,n=1,
                chat_template_kwargs=dict(enable_thinking=False),
                response_format=dict(type="json_schema",json_schema=dict(name="answer",schema=schema,strict=True)))
    return json.dumps(params,sort_keys=True).encode(),options

def send(pin,port):
    data=load(P/"queues.json",pin)
    spec=load(P/"freeze.json",data["freeze"])
    assert digest(P/"args")==spec["server_and_precision"]
    assert all(digest(Path("code")/n)==h for n,h in spec["code"].items())
    tasks={}
    for sm,h in data["pins"].items():
        group=load(P/sm/"queue.json",h)
        assert len(group["queue"])<=80*len(group["plans"])
        for q in group["queue"]:
            item=body(q,P/sm)
            assert tasks.setdefault(q["request"],item)==item
    folder=P/"receipts"
    folder.mkdir(exist_ok=True)
    print("requests",len(tasks),flush=True)
    def ask(k):
        payload,options=tasks[k]
        path=folder/(k+".json")
        h=sha256(payload).hexdigest()
        if path.exists():
            assert json.loads(path.read_text())["payload"]==h
            return
        write(folder/(k+".attempt"),dict(utc=utc(),payload=h))
        conn=HTTPConnection(socket.inet_ntoa(socket.INADDR_LOOPBACK.to_bytes(4,"big")),port,timeout=1800)
        start=time.monotonic()
        try:
            conn.request("POST","/v1/chat/completions",payload,{"Content-Type":"application/json"})
            response=conn.getresponse()
            raw=response.read()
            (folder/(k+".raw")).write_bytes(raw)
            assert response.status==200
            r=json.loads(raw)
            c,=r["choices"]
            assert c["finish_reason"]=="stop"
            answer=json.loads(c["message"]["content"])["answer"]
            assert answer in options
            write(path,dict(request=k,answer=answer,status=200,finish="stop",payload=h,
                 utc=utc(),sha=sha256(raw).hexdigest(),seconds=time.monotonic()-start,usage=r["usage"]))
        finally:
            conn.close()
    keys=list(tasks)
    with ThreadPoolExecutor(8) as ex:
        for j in range(0,len(keys),8):
            list(ex.map(ask,keys[j:j+8]))
            print("completed",min(j+8,len(keys)),flush=True)
    pins={}
    for sm,h in data["pins"].items():
        ids={q["request"] for q in load(P/sm/"queue.json",h)["queue"]}
        rows=[json.loads((folder/(k+".json")).read_text()) for k in sorted(ids)]
        answers=P/(sm+".answers")
        a=write(answers,rows)
        views.collect(P/sm/"queue.json",h,answers,a,P/(sm+".pred"))
        pins[sm]=digest(P/(sm+".pred"))
    print("PRED",write(P/"predictions.json",dict(utc=utc(),queue=pin,pins=pins)))

if __name__=="__main__":
    assert __debug__ and os.nice(0)==19
    os.umask(0o077)
    if sys.argv[1]=="prepare":
        prepare(*sys.argv[2:])
    elif sys.argv[1]=="send":
        send(sys.argv[2],int(sys.argv[3]))
