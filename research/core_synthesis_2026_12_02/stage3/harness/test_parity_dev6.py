"""Parity: Stage 3 harness on DEV6 vs Stage 2 Block D table (STAGE2_REPORT §3.5)."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import s3_eval as E

t0 = time.time()
items, labels = E.load_dev6()
print("items", len(items), f"{time.time()-t0:.1f}s")
methods = {**E.BASELINES, **E.stage2_methods()}
df, taus = E.outer_lobo(items, labels, methods)
s = E.summary(df, methods=list(methods))
print(E.fmt(s, "WS"))
print(f"{time.time()-t0:.1f}s")
expected = {"BASE_LMP": .624, "ZFUSE_NUM": .888, "STITCHED_PRESERVE_DET_TRIM_NUM": .891, "PRESERVE_VIEWEX_DET_TRIM_NUM": .936}
ws = s[s.group == "WS"].set_index("method")
for m, v in expected.items():
    print(m, round(ws.loc[m, "weak_local_ap"], 3), "expected", v)
