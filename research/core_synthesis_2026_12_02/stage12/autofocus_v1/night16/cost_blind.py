"""Aggregate search and service charges over anonymous, unlinked workload bins."""
from collections import Counter,defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from report_rank import HERE,io,opened,prev,head,save,require


def run(pin):
    lanes = opened(pin)
    import opening14 as op
    files = {a:io.read(HERE/a/"sealed.json",lanes[a])["files"] for a in ("outside","controls")}
    data = defaultdict(Counter)
    for k,row in op.load(prev.BOOK)["rows"].items():
        panel = "CLEAN16" if row["clean"] else "U350"
        base = io.read(HERE/f"outside/{k}.json",files["outside"][k]["meta"])
        extra = io.read(HERE/f"controls/{k}.json",files["controls"][k]["meta"])["outside"]
        for label in ("CTX","B16","B_CONTEXT","B_FIFTH","B_NOINK","MATCH_RANDOM","CTRL_RANDOM","MATCH_SHIFT","CTRL_SHIFT"):
            plan = base if label in ("CTX","B16") else extra
            original = set(base["pools"].get("CTX",[]))
            pool = plan["pools"].get(label,[])
            novel = base.get("novel",0) if label!="CTX" else 0
            old = base.get("legal",0)
            for budget in (1,3,5):
                result = plan["output"].get(f"{label}/{budget}",dict(starts=[],marks=[]))
                starts = result["starts"]
                paid = len(result["marks"])
                changed = len(set(starts)-original)
                require(paid==5*len(starts),"marks")
                data[panel,label,budget].update(files=1,old_search=old,new_search=novel,
                    pool=len(pool),new_pool=len(set(pool)-original),windows=len(starts),inserted=changed,
                    paid=paid,forward=0,zero_pool=int(not pool),zero_novel=int(not novel))
    tables = defaultdict(list)
    for (panel,label,budget),counts in data.items():
        n = counts.pop("files")
        require(n==(350 if panel=="U350" else 16),"service roster")
        tables["search_cost"].append(dict(head(label,"CTX",f"K{budget}",n,panel,"Bi"),**counts,
             **{key+"_per_file":v/n for key,v in counts.items()}))
    save(HERE/"service_pub",tables)
    print("COST",io.sha(HERE/"service_pub/search_cost.csv"))


if __name__=="__main__":
    run(sys.argv[1])
