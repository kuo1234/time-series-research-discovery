"""Read-only check of all four DEV2 predictions, then write separate diagnostic tables."""
from collections import Counter, defaultdict
import os


def check_box(record):
    (l,r,p),m,a,h = record
    assert all(type(x) is int for x in [l,r,p,m,*a,*h])
    assert 0<=l<=p<r and l<=m<r and abs(m-p)<=4
    assert len(a)==len(h)<=1 and all(l<=x<r and x!=p for x in a+h)


def check_receipts(expected,rows,prior):
    assert len(rows)==len(expected) and {r["body"] for r in rows}==set(expected)
    reused = attempts = 0
    for r in rows:
        b = r["body"]
        assert r["answer"]==expected[b] and r["finish"]=="stop" and r["http"]==200
        assert r["attempts"] in (1,2) and len(r["text_sha256"])==64
        source = r.get("reused_from")
        if source:
            assert source in prior and b in prior[source]
            assert r==dict(prior[source][b],reused_from=source)
            reused += 1
        else:
            attempts += r["attempts"]
    return len(rows)-reused,reused,attempts


def compare(old,new):
    return dict(shared=len(old&new),legacy_only=len(old-new),loc_only=len(new-old))


def main():
    import pandas as pd
    from dev_views import DATA,F,PROFILES,U,inspect,read,setup
    completed = read(DATA/"complete.json")
    opened = read(DATA/"opened.json")
    assert U.digest(DATA/"dev_results.csv")==completed["scores"]
    assert opened["utc"]<completed["utc"]
    results = pd.read_csv(DATA/"dev_results.csv",dtype={"alpha":str})
    assert len(results)==224*4*3*3*4
    assert not results.duplicated(["key","profile","smooth","alpha","arm"]).any()
    indices = results.set_index(["profile","key","smooth","alpha","arm"])
    ledger,changes = [],[]
    stages,history = {},defaultdict(dict)
    for st in PROFILES:
        setup(st)
        folder = F.ROOT/st
        assert U.digest(folder/"seal.json")==opened["profiles"][st]
        seal = read(folder/"seal.json")
        assert seal["utc"]<opened["utc"] and seal["caps"]==F.CAP
        assert all(U.digest(folder/name)==h for name,h in seal["files"].items())
        records = F.K.lines(folder/"predictions.jsonl")
        keys = {r["key"] for r in records}
        assert len(records)==len(keys)==224
        assert keys==set(read(DATA/st.split("_")[0]/"seal.json")["files"])
        used = Counter()
        for stage in U.STAGES:
            counts = inspect(st,stage,True)
            used.update(counts)
            queue,answers = F.load(st,stage)
            assert all(q["key"] in keys for q in queue)
            cells = defaultdict(set)
            for q in queue:
                if q["views"]:
                    cells[q["key"]].add((q["W"],q["j"]))
                for v in q["views"]:
                    assert answers[v["body"]] in F.K.B4.CFG["prompts"][v["prompt"]]["answers"]
            assert sum(map(len,cells.values()))*2==sum(counts.values())
            stages[st,stage]=cells
            rows = F.K.lines(folder/stage/"answers.jsonl")
            sent,cached,attempts = check_receipts(answers,rows,history[stage])
            history[stage][st] = {r["body"]:r for r in rows}
            ledger.append(dict(profile=st,stage=stage,files=len(counts),logical=sum(counts.values()),
                               unique=len(rows),requests=sent,reused=cached,attempts=attempts))
        assert dict(used)==seal["views"] and set(used)<=keys
        assert max(used.values(),default=0)<=(160 if st.endswith("_legacy") else 104)
        for r in records:
            for label,boxes in r["readouts"].items():
                sm,al = label.split("_")
                for b in boxes:
                    check_box(b)
                old = [b[0][2] for b in boxes]
                for name in ["KEEP","M4","ADD1","HEIGHT"]:
                    row = indices.loc[(st,r["key"],sm,al,name)]
                    assert row.n_main==len(old)
                    assert row.n_extra==(sum(len(b[2]) for b in boxes) if name in ("ADD1","HEIGHT") else 0)
                    assert row.n_total==row.n_main+row.n_extra
                    assert row.n_extra==row.extra_new+row.extra_normal+row.extra_duplicate+row.extra_already
                    if name!="M4":
                        assert not (row.parent_long_lost or row.long_lost or row.short_lost or row.moves)
        if st.endswith("_legacy"):
            arm = st.split("_")[0]
            for stage in U.STAGES:
                for k in sorted(keys):
                    changes.append(dict(key=k,arm=arm,stage=stage,
                                        **compare(stages[st,stage][k],stages[arm,stage][k])))
    totals = results[results.alpha.eq("0.1")].groupby(["profile","smooth","arm"]).sum(numeric_only=True)
    for st in PROFILES:
        for arm in ["KEEP","M4","ADD1","HEIGHT"]:
            assert totals.loc[(st,"Bi",arm)].to_dict()==completed["summary"][st+"_"+arm]
    out = DATA/"audit"
    out.mkdir()
    pd.DataFrame(ledger).to_csv(out/"cost.csv",index=False)
    pd.DataFrame(changes).to_csv(out/"schedule.csv",index=False)
    totals.to_csv(out/"totals.csv")
    U.save(out/"verified.json",complete=U.digest(DATA/"complete.json"),files={
        p.name:U.digest(p) for p in sorted(out.glob("*.csv"))})
    print(pd.DataFrame(ledger).groupby("profile").sum(numeric_only=True))
    print(totals.loc[(slice(None),"Bi",slice(None)),["short_P","single_P","long_lost","n_extra","extra_normal","both"]])


if __name__=="__main__":
    assert __debug__ and os.nice(0)==19 and os.environ["CUDA_VISIBLE_DEVICES"]==""
    main()
