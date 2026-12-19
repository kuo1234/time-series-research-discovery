"""Reconstruct the lab2 preprocessed inputs on their scoring host."""
from pathlib import Path
import json
import os
from preprocessing_id import upstream, sha
from redraw import cohort, shard, L, np

preprocess = upstream(Path(os.environ["R2_ENV"])/"S12_PERIOD/src")
rows = cohort()
out = {}
for sid in shard(1):
    x,_ = L.load(sid)
    z = np.asarray(preprocess(x), dtype=np.float64)
    out[sid] = dict(x=sha(x),z=sha(z),T=len(x),cut=rows[sid]["cut"])
Path("lab2_z.json").write_text(json.dumps(out,sort_keys=True,indent=2)+"\n")
