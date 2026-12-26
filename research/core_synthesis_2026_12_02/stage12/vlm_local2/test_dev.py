"""Offline integration test. Exercise both schedules, reordered slots and cached bodies."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import dev_views as D

F = D.F


def mock(st,stage):
    directory = F.ROOT/st/stage
    q,got = F.load(st,stage)
    responses = {}
    for row in q:
        for v in row["views"]:
            if v["body"] in got:
                continue
            if stage=="micro":
                a = "ABCDE"[v["slots"].index(2)]
            elif stage=="first":
                a = "A"
            else:
                a = "ABC"[v["order"].index("Q")]
            responses[v["body"]] = dict(body=v["body"],answer=a,http=200,finish="stop")
    F.K.write(directory,"answers.jsonl",F.K.lines(directory/"answers.jsonl")+list(responses.values()))


def check(path):
    D.DATA = path
    F.ROOT = path/"v0"
    x = np.arange(3500,dtype=float)%147
    np.save(path/"test.npy",x)
    boxes = D.U.readout(D.U.smooth(x,"Bi"),x,(),"Bi",{})["0.1"]
    np.savez(path/"base.npz",d=x,P0=np.asarray(boxes,int))
    src = ("d2-test",path/"test.npy",path/"base.npz","d","P0")
    try:
        D.series("u")
    except AssertionError:
        pass
    else:
        raise AssertionError("real inputs must be rejected")
    D.series = F.series = lambda st:[src]
    F.ask = mock
    for st in D.PROFILES:
        D.setup(st)
        counts = Counter()
        for stage in D.U.STAGES:
            counts.update(D.send(st,stage))
        D.seal(st,counts)
        answers = F.K.lines(F.ROOT/st/"q1/answers.jsonl")
        if st=="N0":
            assert answers and all(v["reused_from"]=="M2" for v in answers)
        assert counts["d2-test"] <= (160 if st.endswith("_legacy") else 104)
        print(st,counts["d2-test"])


if __name__=="__main__":
    with TemporaryDirectory(dir=".") as tmp:
        check(Path(tmp))
