"""SMOKE ONLY: mock SCALE score dir for p11sc_metrics.py with synthetic labels; every arm = Paper11-C OEWK vector (placeholder).
Usage: python p11sc_smoke_mock.py <RUN> <MOCK> <manifest> <P11_SCORE>"""
import hashlib, json, pathlib, sys
import numpy as np, pandas as pd
RUN, MO, MAN, P11 = (pathlib.Path(a).resolve() for a in sys.argv[1:5]); sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest(); sm = {}
for r in pd.read_csv(MAN).itertuples():
    d = MO / "scores" / r.benchmark; d.mkdir(parents=True, exist_ok=True); o = np.load(P11 / "scores" / r.benchmark / f"{r.series}.npz")["OEWK"]
    np.savez(d / f"{r.series}.npz", FULL=o, P_ONLY=o, L_ONLY=o, M_ONLY=o); sm[f"scores/{r.benchmark}/{r.series}.npz"] = sha(d / f"{r.series}.npz")
(MO / "scores_manifest.json").write_text(json.dumps(sm, indent=0)); (MO / "gate.json").write_text(json.dumps({"status": "DONE", "MOCK": True, "scores_manifest_sha256": sha(MO / "scores_manifest.json")}))
print("MOCK_DONE", len(sm))
