"""RO on the 64 CHECK bases of v4 (root 6234102, never generated before). v4 pictures, prompt, decoding and limits.

    fixed5.py build | ask | score
The only difference is the input check: a picture with a missing trace is refused by the program and never sent.
"""
import json, sys, time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import ro5, vp_common as C
import pictures, suite as S

D = C.WORK / "private/q/fixed"; REFUSED = ("blank", "partial")


def start():
    pictures.load(__import__("os").environ["V3CODE"])


def paint(q):
    if q["case"] in REFUSED:
        return dict(q, png="", body="")
    png = pictures.render(q); h = ro5.sha(png)[:32]; C.atomic_bytes(D / "png" / f"{h}.{q['qid']}", png); (D / "png" / f"{h}.{q['qid']}").replace(D / "png" / f"{h}.png")
    return dict(q, png=h, body=ro5.sha(ro5.B4.payload("odd", png)))


def build():
    (D / "png").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(14, initializer=start) as ex:
        rows = list(ex.map(paint, S.jobs("CHECK", ("RO",)), chunksize=16))
    C.atomic_bytes(D / "queue.jsonl", "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()); print("BUILT fixed", len(rows), len({r["body"] for r in rows} - {""}), ro5.sha((D / "queue.jsonl").read_bytes()))


def ask():
    rows = [json.loads(l) for l in open(D / "queue.jsonl")]; todo = {r["body"]: r["png"] for r in rows if r["body"]}; t = time.time(); ro5.B4.preflight(ro5.PORT)
    one = lambda b: dict(ro5.B4.transmit(ro5.PORT, ro5.B4.payload("odd", (D / "png" / f"{todo[b]}.png").read_bytes()), "odd"), body=b)
    with ThreadPoolExecutor(16) as ex:
        a = list(ex.map(one, sorted(todo)))
    C.atomic_bytes(D / "answers.jsonl", "".join(json.dumps(r) + "\n" for r in a).encode()); print("ASKED fixed", len(a), round(time.time() - t), "s")


def score():
    a = {r["body"]: r["answer"] for r in map(json.loads, open(D / "answers.jsonl"))}
    rec = [dict(q, answer=a[q["body"]] if q["body"] else "UNSURE") for q in map(json.loads, open(D / "queue.jsonl"))]   # refused = no action
    r = S.score("CHECK", ("RO",), rec)["RO"]; C.atomic_bytes(C.WORK / "public/fixed.json", C.dump(dict(r, answers={c: dict(Counter(x["answer"] for x in rec if x["case"] == c and x["body"])) for c in S.RC})))
    print("FIXED", "PASS" if r["passed"] else "STOP", " ".join(f"{k}={c['n']}/{c['total']}{'' if c['passed'] else '*'}" for k, c in r["checks"].items()))


if __name__ == "__main__":
    dict(build=build, ask=ask, score=score)[sys.argv[1]]()
