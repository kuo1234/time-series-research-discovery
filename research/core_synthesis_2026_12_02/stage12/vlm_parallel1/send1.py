"""Standalone sender for an exported folder: send1.py FOLDER [PORT] [WORKERS]. Request bytes must match the recorded digest. Resumable."""
import base64, hashlib, http.client, json, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
D = Path(sys.argv[1]); PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8013; J = json.load(open(D / "requests.json")); C = J["cfg"]; M = C["model"]; log = D / "answers.jsonl"
done = {json.loads(l)["body"] for l in open(log)} if log.exists() else set(); lock = threading.Lock(); t0 = time.time()
ENC = [dict(ensure_ascii=a, sort_keys=s, separators=p) for a in (True, False) for s in (True, False) for p in ((",", ":"), (", ", ": "))]


def payload(q):
    p = C["prompts"][q["prompt"]]; schema = dict(type="object", properties=dict(answer=dict(type="string", enum=p["answers"])), required=["answer"], additionalProperties=False)
    user = [dict(type="image_url", image_url=dict(url="data:image/png;base64," + base64.b64encode((D / "png" / f"{q['png']}.png").read_bytes()).decode())), dict(type="text", text=p["user"])]
    b = dict(model=C["served"], messages=[dict(role="system", content=C["system"]), dict(role="user", content=user)], temperature=M["temperature"], top_p=M["top_p"], seed=M["seed"], max_tokens=M["max_tokens"], n=1, stream=False,
             chat_template_kwargs=dict(enable_thinking=False), response_format=dict(type="json_schema", json_schema=dict(name="answer", schema=schema, strict=True)))
    for e in ENC:
        x = json.dumps(b, **e).encode()
        if hashlib.sha256(x).hexdigest() == q["body"]: return x
    raise SystemExit("request bytes differ from the record")


def one(q):
    x = payload(q)
    for k in (1, 2):
        try:
            c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=600); s = time.time(); c.request("POST", "/v1/chat/completions", x, {"Content-Type": "application/json"}); r = c.getresponse(); status = r.status; y = json.loads(r.read()); break
        except OSError:
            if k == 2: raise
    assert status == 200, y; ch = y["choices"][0]
    try: a = json.loads(ch["message"]["content"])["answer"]; a = a if ch["finish_reason"] == "stop" and a in C["prompts"][q["prompt"]]["answers"] else "!INVALID"
    except (ValueError, KeyError, TypeError): a = "!INVALID"
    with lock, open(log, "a") as f: f.write(json.dumps(dict(body=q["body"], answer=a, http=status, attempts=k, model=y["model"], finish=ch["finish_reason"], seconds=round(time.time() - s, 3))) + "\n")


todo = [q for q in J["items"] if q["body"] not in done]
with ThreadPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 16) as ex: list(ex.map(one, todo))
A = {r["body"]: r["answer"] for r in map(json.loads, open(log))}; k = [q for q in J["items"] if q["known"]]
print("SENT", len(todo), round(time.time() - t0, 1), "s", "same answer as before", sum(A[q["body"]] == q["known"] for q in k), "of", len(k))
