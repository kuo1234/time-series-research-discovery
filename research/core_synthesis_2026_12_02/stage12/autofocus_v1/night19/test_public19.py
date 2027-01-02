"""Mutation checks in memory, leaving the published files intact."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import verify_public as v


def gates():
    r=dict(estimate=".003",lo=".001",holm2=".049",leave_low=".0001")
    assert v.rank_gate(r,.01,.01,[.01,.01],[0,0,0,0])=="STABLE"
    assert v.rank_gate(r,.01,.01,[.01,0],[0,0,0,0])=="STOP"
    assert v.rank_gate(r,0,.01,[.01],[0,0,0,0])=="STOP"
    assert v.rank_gate(dict(r,estimate=".00299"),.01,.01,[.01],[0,0,0,0])=="STOP"
    assert v.rank_gate(dict(r,holm2=".05"),.01,.01,[.01],[0,0,0,0])=="EXPLORATORY"
    assert v.rank_gate(r,.01,.01,[.01],[0,0,-.001,0])=="EXPLORATORY"
    print("PASS exploration and stability boundaries")


def run(root,only_diag):
    gates()
    tables=v.load(root)
    def reject(check,table,field,match=lambda r:True):
        row=next(r for r in tables[table] if match(r))
        orig=row[field]
        row[field]=str(int(orig)+1) if orig.isdecimal() else str(float(orig)+1)
        try:
            check(tables)
        except (AssertionError,ValueError):
            print("REJECTED",table,field)
        else:
            raise AssertionError((table,field))
        finally:
            row[field]=orig
    v.diagnostic(tables)
    for key,col in (("tie","below"),("transfer","lost"),("overlap","both"),("strata","headroom")):
        reject(v.diagnostic,key,col)
    if only_diag:
        return
    v.check(tables)
    for table,col in (("native","fresh"),("regression","failures"),("ranking","VUS-PR"),
                      ("layers","neither"),("oracle","wins_J14")):
        reject(v.rank,table,col)
    reject(v.rank,"oracle","eligible",lambda r:r["arm"]=="add_six" and r["policy"]=="free")
    for table,col in (("alarm","points"),("f1_source","author"),("gain_loss","lost_contact_single"),
                      ("dense","raw_lost"),("parent_edges","edges")):
        reject(v.alarms,table,col)
    for table,col in (("cluster","total"),("paired","holm2")):
        reject(v.statistics,table,col,lambda r:r["comparison"]=="O19")
    reject(v.lineage,"blind_checks","hook_errors",lambda r:r["mode"]=="GPU")
    reject(v.lineage,"blind_checks","rank_changes",lambda r:r["policy"]=="cross_device")
    reject(v.lineage,"blind_checks","threshold_changes",lambda r:r["policy"]=="normalization")
    reject(v.lineage,"cost","saved",lambda r:r["unit"]=="scale_seconds")
    reject(v.lineage,"cost","repeat",lambda r:r["policy"]=="native")


if __name__=="__main__":
    assert __debug__
    run(Path(sys.argv[1]),"diag" in sys.argv)
