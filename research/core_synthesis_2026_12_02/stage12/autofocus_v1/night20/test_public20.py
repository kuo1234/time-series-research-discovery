"""Corrupt in-memory tables after the content check, then exercise scientific checks directly."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import verify_public as v


def gates():
    r=dict(estimate=".003",lo=".001",holm2=".049",leave_low=".001")
    assert v.verdict(r,[.01]*5,[0]*6)=="STABLE"
    for i in range(5):
        cuts=[.01]*5
        cuts[i]=0
        assert v.verdict(r,cuts,[0]*6)=="STOP"
    assert v.verdict(dict(r,estimate=.00299),[.01]*5,[0]*6)=="STOP"
    assert v.verdict(dict(r,holm2=.05),[.01]*5,[0]*6)=="EXPLORATORY"
    assert v.verdict(r,[.01]*5,[-.01]*6)=="EXPLORATORY"
    print("PASS preregistered gate boundaries")


def run(path):
    t=v.load(path)
    v.check(t)
    tested=set()
    def reject(check,key,col,match=lambda z:True):
        r=next(z for z in t[key] if match(z))
        old=r[col]
        if col=="n" and old=="822":
            r[col]="821"
        else:
            r[col]=str(int(old)+1) if old.isdecimal() else str(float(old)+1)
        try:
            check(t)
        except (AssertionError,ValueError):
            tested.add(key)
            print("REJECTED",key,col)
        else:
            raise AssertionError((key,col))
        finally:
            r[col]=old
    for check,fields in (
        (v.rank,dict(native="fresh",ranking="VUS-PR",regression="failures",edits="unchanged",stress="delta")),
        (v.diagnostics,dict(strata="score",top="below",overlap="both",pair_cost="tie_delta2",retrieval="trusted",
                            mechanism="positive_in",anchors="candidates",reference_overlap="queries")),
        (v.lineage,dict(blind_checks="byte_errors",cost="fresh")),
        (v.library,dict(oracle="wins_M2",oracle_source="total")),
        (v.alarms,dict(mapping="points",alarm="points",f1_source="author",gain_loss="lost_contact_single",
                       parent_edges="edges",dense="raw_lost"))):
        for key,col in fields.items():
            reject(check,key,col,lambda r:r["panel"] in ("Full822","All870") and r[col]!="NA")
    reject(v.diagnostics,"trigger","same",lambda r:r["kind"]=="all")
    for key,col in (("cluster","total"),("paired","holm2")):
        reject(v.statistics,key,col,lambda r:r["comparison"]=="R20")
    reject(v.statistics,"influence","total")
    reject(v.rank,"edits","untouched_delta")
    reject(v.rank,"native","n",lambda r:r["panel"]=="Full822")
    reject(v.library,"oracle","eligible",lambda r:r["policy"]=="free")
    reject(v.alarms,"alarm","boxes",lambda r:r["policy"]=="boxes_points")
    assert tested==v.TABLES
    status=v.decisions(t)
    v.check_status(t,status)
    next(r for r in status if r["policy"]=="native")["status"]="ORACLE"
    try:
        v.check_status(t,status)
    except AssertionError:
        print("REJECTED status substituted oracle verdict")
    else:
        raise AssertionError("substituted verdict")
    print("PASS mutation coverage",len(tested)+1)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    gates()
    if len(sys.argv)>1:
        run(Path(sys.argv[1]))
