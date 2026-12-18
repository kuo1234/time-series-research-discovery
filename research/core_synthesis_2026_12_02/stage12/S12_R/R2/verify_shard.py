"""Require complete, cut-specific identities before starting either evaluation."""
import json
import sys
from pathlib import Path
from evaluate import rows, cost, e1, preprocess, L, short, checked, expected_z, require
from preprocessing_id import sha

arm = sys.argv[1]
_, w, stride = next(f for f in short.FAMILIES if f[0] == arm)
require(len(cost) == 450 and set(cost) == {sid for sid,r in rows.items() if not r["E"]}, "E0 roster")
for sid in sorted(cost):
    print(sid, flush=True)
    key, r = L.key(sid), rows[sid]
    x,y = L.load(sid)
    file = Path("scores")/(key+".npz")
    require(len(x)==len(y)==r["T"] and sha(x)==json.loads(file.with_suffix(".json").read_text())["x_sha256"],sid)
    require(L.sha_file(file)==cost[sid]["npz_sha256"],sid)
    z = expected_z(sid,r,x,e1,preprocess)
    checked(Path("full/points"),sid,key,len(x),r["cut"],z,arm,w,stride)
print(arm,"450/450")
