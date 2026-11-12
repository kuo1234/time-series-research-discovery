"""SMOKE ONLY (never part of the real run): builds a mock score dir so p11_metrics.py can be exercised with synthetic labels.
Reuse series get their sealed M-G0 vectors; new series get the saved FIXED stitched vector as a placeholder for OEWK and C (no encode).
Usage: python p11_smoke_mock.py <RUN> <MOCK_OUT> <series_manifest.csv>"""
import hashlib, json, pathlib, sys
import numpy as np, pandas as pd
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import p11_common as pc
RUN, MO, MAN = (pathlib.Path(a).resolve() for a in sys.argv[1:4]); G = {"NAB_Art": "NABDEV", "NAB_AdEx": "NABDEV", "NAB_AWS": "NABU", "NAB_Traffic": "NABU", "NAB_Tweets": "NABU", "A3": "A3"}
sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest(); sm = {}
for r in pd.read_csv(MAN).itertuples():
    d = MO / "scores" / r.benchmark; d.mkdir(parents=True, exist_ok=True)
    if r.reuse: z = np.load(RUN / "mg0_20261107" / "vectors" / G[r.benchmark] / f"{r.series}.npz"); o, c = z["cos"], z["C"]
    else: o = c = np.load(pc.paths(RUN, r.benchmark, r.series)["vit"])["FIXED"]
    np.savez(d / f"{r.series}.npz", OEWK=o, C=c); sm[f"scores/{r.benchmark}/{r.series}.npz"] = sha(d / f"{r.series}.npz")
(MO / "scores_manifest.json").write_text(json.dumps(sm, indent=0))
(MO / "gate.json").write_text(json.dumps({"status": "DONE", "MOCK": True, "scores_manifest_sha256": sha(MO / "scores_manifest.json")}))
print("MOCK_DONE", len(sm))
