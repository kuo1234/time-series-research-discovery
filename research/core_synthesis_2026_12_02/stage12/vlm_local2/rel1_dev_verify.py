"""Offline integrity checks for the four-record DEV export."""
from pathlib import Path
import csv, io
import pandas as pd
from reproduce import HEADER, replay

assert __debug__
index=["panel","file_id","source_id"]
keys=index+["arm"]
files=pd.read_csv("files.csv").set_index(index,verify_integrity=True)
c=pd.read_csv("counts.csv").set_index(keys,verify_integrity=True)
g=pd.read_csv("guard.csv").set_index(keys,verify_integrity=True)
assert len(files)==8 and len(c)==len(g)==8*15
assert c.index.equals(g.index)
assert c.stage.eq("DEV").all() and files.baseline_ok.eq(1).all()
assert c.index.droplevel("arm").unique().equals(files.index)
assert files.groupby(level="panel").k.sum().eq(16).all()
assert not g[["missing_primary","changed_alarms"]].any().any()
assert (c.extra==c.normal+c["repeat"]+c.new).all() and (c.new==c.repair+c.second).all()
loss=pd.read_csv("losses.csv")
assert not loss.duplicated(keys+["event_id"]).any()
for key,v in c.iterrows():
    a=key[-1]
    f=files.loc[key[:-1]]
    assert v.extra==(0 if a=="P0" else v.k)
    if a not in ("REFUSE","PREFIX"):
        assert v.k==f.k
    baseline=c.loc[(*key[:-1],g.loc[key,"reference"])]
    delta=loss[(loss.panel==key[0])&(loss.file_id==key[1])&(loss.arm==a)]
    for kind in ["single","two60","long"]:
        change=delta[delta.kind==kind].change
        assert v[kind]-baseline[kind]==(change=="gain").sum()-(change=="loss").sum()
    assert g.loc[key,"lost_long"]==(change=="loss").sum()
    assert g.loc[key,"lost_parent_long"]>=g.loc[key,"lost_long"]
receipts=pd.read_csv("receipts.csv")
assert len(receipts)==560 and receipts.groupby(["panel","pair"]).size().eq(2).all()
assert receipts.request_id.nunique()==receipts.cache.eq(0).sum()
assert receipts.finish.eq("stop").all() and receipts.status.eq(200).all()
assert not receipts.retries.any()
buf=io.StringIO()
writer=csv.writer(buf,lineterminator="\n")
writer.writerow(HEADER)
with open("counts.csv") as stream:
    writer.writerows(replay(csv.DictReader(stream)))
assert buf.getvalue()==Path("paired.csv").read_text()
print("Verified DEV file keys, budgets, losses, guards, paired effects and receipt totals.")
