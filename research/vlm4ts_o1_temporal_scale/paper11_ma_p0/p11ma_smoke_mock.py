"""SMOKE ONLY: mock MA score dir for p11ma_metrics.py with synthetic labels. Reuse 245 get their MM-2 vectors; new 247 get the
Paper11-C OEWK vector as a placeholder for every AP arm (no tokens touched). Usage: python p11ma_smoke_mock.py <RUN> <MOCK> <manifest> <P11_SCORE> <MM2>"""
import hashlib, json, pathlib, sys
import numpy as np, pandas as pd
RUN, MO, MAN, P11, MM2 = (pathlib.Path(a).resolve() for a in sys.argv[1:6]); G = {"NAB_Art": "NABDEV", "NAB_AdEx": "NABDEV", "NAB_AWS": "NABU", "NAB_Traffic": "NABU", "NAB_Tweets": "NABU", "A3": "A3", "A4": "A4"}
ARMS = ["AP_med_self", "AP_k3_self", "AP_k1_self", "AP_k3_ovl", "AP_k1_ovl", "AP_med_ovl"]; sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest(); sm = {}
for r in pd.read_csv(MAN).itertuples():
    d = MO / "scores" / r.benchmark; d.mkdir(parents=True, exist_ok=True)
    if r.benchmark in G: z = np.load(MM2 / "scores" / G[r.benchmark] / f"{r.series}.npz"); v = {a: z[a] for a in ARMS}
    else: o = np.load(P11 / "scores" / r.benchmark / f"{r.series}.npz")["OEWK"]; v = {a: o for a in ARMS}
    np.savez(d / f"{r.series}.npz", **v); sm[f"scores/{r.benchmark}/{r.series}.npz"] = sha(d / f"{r.series}.npz")
(MO / "scores_manifest.json").write_text(json.dumps(sm, indent=0)); (MO / "gate.json").write_text(json.dumps({"status": "DONE", "MOCK": True, "scores_manifest_sha256": sha(MO / "scores_manifest.json")}))
print("MOCK_DONE", len(sm))
