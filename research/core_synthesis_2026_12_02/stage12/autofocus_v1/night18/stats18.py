"""Recompute all source intervals and the three preregistered Holm tests."""
import csv,json,sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"night17_plan"))
from stats17 import summarize

PRIMARY=("R18","B18","C18")

def holm(results):
    last=0.
    for i,k in enumerate(sorted(PRIMARY,key=lambda k:results[k]["p"])):
        r=results[k]
        assert r["units"]==822 and r["sources"]==23
        last=max(last,min(1.,(3-i)*r["p"]))
        r["holm3"]=last

def rebuild(path):
    groups=defaultdict(list)
    with open(path,newline="") as stream:
        for r in csv.DictReader(stream):
            groups[r["comparison"]].append(r)
    result={k:summarize(v) for k,v in groups.items()}
    holm(result)
    return result

if __name__=="__main__":
    assert __debug__
    print(json.dumps(rebuild(sys.argv[1]),sort_keys=True,allow_nan=False,indent=2))
