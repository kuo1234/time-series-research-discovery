"""Issue #44 — LOCAL arm (owner request 2026-10-29): same paper prompt / image / candidate line as the NIM arm, served by
ollama `llama3.2-vision:90b` (Q4_K_M) on kuo. Reported as a SEPARATE arm (LOCAL_Q4); never mixed with or used to fill the
NIM arm. Data never leaves kuo. Decoding matched to the NIM arm: temperature 1.0, top_p 1.0 (overrides the Modelfile
0.6/0.9), num_predict 2048, num_ctx 16384, no `format` constraint, no system message (template has no default system).
Modes:  smoke <OUT> <PNG>   |   run <OUT> <REQUESTS_DIR>   (REQUESTS_DIR = NIM-arm work dir with requests.json + img/)
"""
import base64, json, os, pathlib, sys, time, urllib.request
import i44_stage2 as m

MODEL = "llama3.2-vision:90b"; OLLAMA = os.environ.get("I44_OLLAMA", "http://127.0.0.1:11434") + "/api/chat"
OPTS = {"temperature": 1.0, "top_p": 1.0, "num_predict": 2048, "num_ctx": 16384}
CAP = 38   # smoke attempts (1 load-failure on ollama 0.35.1, 0 tokens) + 1 smoke + 36 requests

def counter(OUT, inc=False):
    p = OUT / "calls_used_local.json"; n = json.load(open(p))["n"] if p.exists() else 0
    if inc:
        if n >= CAP: raise SystemExit("LOCAL_CALL_CAP_REACHED")
        json.dump({"n": n + 1}, open(p, "w"))
    return n

def call(prompt, img):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt, "images": [base64.b64encode(img.read_bytes()).decode()]}],
            "stream": False, "options": OPTS}
    t0 = time.time()
    try:
        r = json.load(urllib.request.urlopen(urllib.request.Request(OLLAMA, data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"}), timeout=1800))
    except Exception as e:
        return dict(raw=None, http_class="TRANSPORT", error=f"{type(e).__name__}: {str(e)[:200]}", wall_s=round(time.time() - t0, 2))
    return dict(raw=r["message"]["content"], http_class="OK", done_reason=r.get("done_reason"), prompt_tokens=r.get("prompt_eval_count"),
                completion_tokens=r.get("eval_count"), wall_s=round(time.time() - t0, 2), error=None)

if __name__ == "__main__":
    mode, OUT = sys.argv[1], pathlib.Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
    if mode == "smoke":
        img = pathlib.Path(sys.argv[3]); prompt = m.paper_prompt() + "\n" + m.vis_line("0.01", [[100, 112], [296, 305]])
        counter(OUT, True); r = call(prompt, img); r.update(model=MODEL, options=OPTS, image_sha=m.sha(img.read_bytes()), prompt_sha=m.sha(prompt.encode()))
        json.dump(r, open(OUT / f"smoke_local_{counter(OUT)}.json", "w"), indent=1); res, how = m.parse(r.get("raw"))
        print(json.dumps(dict(http=r["http_class"], parse=how, schema=m.schema(res) if how != "NO_RESPONSE" else "NO_RESPONSE",
                              ii=res.get("interval_index") if isinstance(res, dict) else None, conf=res.get("confidence") if isinstance(res, dict) else None,
                              wall=r["wall_s"], tok=(r.get("prompt_tokens"), r.get("completion_tokens")), raw=(r.get("raw") or "")[:700]), indent=1))
    elif mode == "run":
        RQ = pathlib.Path(sys.argv[3]); R = json.load(open(RQ / "requests.json")); res = OUT / "responses"; res.mkdir(exist_ok=True)
        for i in R["order"]:
            q = R["requests"][i]; fn = res / (q["id"].replace("|", "__") + ".json")
            if fn.exists(): continue
            counter(OUT, True); r = call(q["prompt"], RQ / "img" / q["image"])
            r.update(id=q["id"], order_pos=i, model=MODEL, options=OPTS, prompt_sha=q["prompt_sha"], image_sha=q["image_sha"],
                     t_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            json.dump(r, open(fn, "w"), indent=1); print(q["id"], r["http_class"], r.get("completion_tokens"), r["wall_s"], flush=True)
        print("local_calls_used", counter(OUT))
