import json
from pathlib import Path

import numpy as np
import pandas as pd
import evaluate
from probes import rows, sha
from results import strata, stat

ARMS = ["OFF","EDGE","DELAY-60","DELAY-120","DELAY-180","PREF-EDGE","PREF-DELAY-120"]
METRICS = ["VUS-PR","AUC-PR","recall"]


def main():
    # PERIOD.evaluate expects full length FIX240 or test-only scores otherwise.
    evaluate.width = lambda row, arm: 240
    df = pd.read_csv("P2.csv").query("band == 0")[["id","group_id","stratum","test","events"]].set_index("id")
    for arm in ARMS:
        path = Path(arm+".json")
        if not path.exists():
            for sid in df.index:
                with np.load(Path("points")/(sha(sid)+".npz")) as z:
                    np.save(Path("points")/(sha(sid)+".npy"), z[arm] if arm in z else np.array([]))
            evaluate.score_file = lambda r, a: Path("points")/(sha(r["id"])+".npy")
            name = arm+"-PREF" if arm.startswith("PREF") else arm
            data = evaluate.evaluate(name,rows())
            path.write_text(json.dumps(data,allow_nan=False))
        d = pd.DataFrame.from_dict(json.loads(path.read_text()), orient="index")
        assert d.loc[d.status=="ok",METRICS].notna().all().all()
        df = df.join(d.add_prefix(arm+"_"))
    df.to_csv("P1.csv")
    pairs = [("EDGE","OFF"), *((a,b) for a in ARMS[2:5] for b in ["EDGE","OFF"]),
             ("PREF-DELAY-120","PREF-EDGE"), ("PREF-EDGE","EDGE"), ("PREF-DELAY-120","DELAY-120")]
    output = {}
    for layer,d in strata(df):
        out = {a:{m:stat(d,a+"_"+m) for m in METRICS} for a in ARMS}
        for a,b in pairs:
            out[a+" − "+b] = {m:stat(d.assign(delta=d[a+"_"+m]-d[b+"_"+m]),"delta") for m in METRICS}
        output[layer] = out
    Path("P1.json").write_text(json.dumps(output,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
