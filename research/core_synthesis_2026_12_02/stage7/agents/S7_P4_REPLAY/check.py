import json
from pathlib import Path

base = Path(__file__).resolve().parents[3]
dira = base/"stage8/agents/S8_DIRA"


def check():
    rows = {r["series"]:r for r in map(json.loads,open("gate.jsonl"))}
    a7 = json.loads((dira/"A7/DIRA_A7_REPORT.json").read_text())["rows"]
    a5 = [r for r in json.loads((dira/"DIRA_A5_REPORT.json").read_text())["rows"]
          if r["cohort"]=="S7diff"]
    assert len(rows)==len(a7)==589 and len(a5)==422
    stems = {s.split("::")[1]:s for s in rows}
    for r in a7+a5:
        s = stems[r["series"].split("::")[1]]
        row = rows[s]
        assert row["T"]==r["T"] and row["pools"]["old"]==r["pools"]["old"],s
        for m,p in r["plans"].items():
            assert row["plans"][m]==p,(s,m)
        for m,d in r["diagnostics"].items():
            assert row["diagnostics"][m]==d,(s,m,d)
    print("A7 589 / A5 422 verified")
    return rows,a7,a5


if __name__=="__main__":
    check()
