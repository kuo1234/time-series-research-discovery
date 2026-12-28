"""Original workstation only. One private local vLLM queue, no remote endpoint."""
from base64 import b64encode
from datetime import datetime, timezone
from hashlib import sha256
from http.client import HTTPConnection
from itertools import product
import json
import os
from pathlib import Path
import sys
import time

from legacy import digest, load, require, write
from protocol import REL


def payload(q,root,model):
    path = root/q["image"]
    require(digest(path)==q["png_sha"] and
            sha256((q["prompt"]+"\n"+q["png_sha"]).encode()).hexdigest()==q["request"],"image pin")
    options = (list("ABCDE")+["NONE","MULTIPLE","UNSURE"] if q["arm"].startswith("micro")
               else [" ".join(t) for t in product(REL,repeat=2)])
    schema = dict(type="object",properties=dict(answer=dict(type="string",enum=options)),
                  required=["answer"],additionalProperties=False)
    image = "data:image/png;base64,"+b64encode(path.read_bytes()).decode()
    content = [dict(type="image_url",image_url=dict(url=image)),dict(type="text",text=q["prompt"])]
    body = dict(model=model,messages=[dict(role="user",content=content)],temperature=0,
                top_p=1,seed=4218429,max_tokens=24,stream=False,n=1,
                chat_template_kwargs=dict(enable_thinking=False),
                response_format=dict(type="json_schema",json_schema=dict(name="answer",schema=schema,strict=True)))
    return json.dumps(body,sort_keys=True).encode(),options


def ask(port,data,choices,folder,rid,pin):
    path = folder/(rid+".json")
    raw = folder/(rid+".raw")
    if path.exists():
        r = json.loads(path.read_text())
        require(r["payload"]==pin and digest(raw)==r["sha"] and r["request"]==rid and
                r["answer"] in choices and r["status"]==200 and r["finish"]=="stop","stale cache")
        return r
    write(folder/(rid+".attempt"),dict(payload=pin,utc=datetime.now(timezone.utc).isoformat()))
    conn = HTTPConnection("127.0.0.1",port,timeout=1800)
    start = time.monotonic()
    try:
        conn.request("POST","/v1/chat/completions",data,{"Content-Type":"application/json"})
        reply = conn.getresponse()
        blob = reply.read()
        with raw.open("xb") as stream:
            stream.write(blob)
        require(reply.status==200,"http failure")
        obj = json.loads(blob)
        v, = obj["choices"]
        parsed = json.loads(v["message"]["content"])
        require(v["finish_reason"]=="stop" and set(parsed)=={"answer"} and
                parsed["answer"] in choices,"decode")
        r = dict(payload=pin,request=rid,sha=digest(raw),answer=parsed["answer"],usage=obj["usage"],
                 status=200,finish="stop",seconds=time.monotonic()-start,
                 utc=datetime.now(timezone.utc).isoformat())
        write(path,r)
        return r
    finally:
        conn.close()


def run(queue,qpin,config,cpin,folder,port,target):
    spec = load(config,cpin)
    require(spec["model"] and all(len(spec[k])==64 and int(spec[k],16)>=0
            for k in ("weights_processor_sha256","server_args_sha256","code_sha256")), "runner pins")
    data = load(queue,qpin)
    require(qpin in spec["queue_pins"] and len(data["queue"])<=spec["queue_pins"][qpin], "cap")
    folder = folder/cpin
    folder.mkdir(mode=0o700,parents=True,exist_ok=True)
    ledger = {}
    for q in data["queue"]:
        body,choices = payload(q,queue.parent,spec["model"])
        pin = sha256(body).hexdigest()
        rid = q["request"]
        if rid in ledger:
            require(ledger[rid]["payload"]==pin,"request collision")
        else:
            ledger[rid] = ask(port,body,choices,folder,rid,pin)
    print("PRIVATE RECEIPTS",write(target,[ledger[k] for k in sorted(ledger)]))


if __name__=="__main__":
    os.umask(0o077)
    q,h,c,j,f,p,o = sys.argv[1:]
    run(Path(q),h,Path(c),j,Path(f),int(p),Path(o))
