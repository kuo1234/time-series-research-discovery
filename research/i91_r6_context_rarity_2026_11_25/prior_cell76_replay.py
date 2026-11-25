# Replay of the prior-session computation behind Issue #91 section 7.1 (prior session cell 76).
# The block below the marker is copied VERBATIM from that cell. Only this loading preamble is new.
# Preamble differences vs the prior session: RA holds only the LMP_RAW arm (built with the same runner
# function stitch_vectors on point_scores[:, :, 3], as in make_series_arms), and only for test/normal series.
# Usage: python prior_cell76_replay.py <round5_dir_with_trailing_slash>
import sys, json, importlib.util
import numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else "./"
spec = importlib.util.spec_from_file_location("r5run", D + "round5_scale_view_plugin.py")
R5 = importlib.util.module_from_spec(spec); sys.modules["r5run"] = R5; spec.loader.exec_module(R5)
T = R5.T
seeds = list(R5.TEST_SEEDS)
sm = json.load(open(D + "series_manifest.json"))
RA = {}
for r in sm["rows"]:
    if r["role"] == "test" and r["condition"] == "normal":
        raw = np.load(D + r["score_file"])["point_scores"].astype(np.float64)
        RA[r["series_id"]] = {"LMP_RAW": R5.stitch_vectors(raw[:, :, 3])}
# ---- verbatim prior cell 76 below ----
rt=np.load(D+"rank_calibration_tables.npz")
from scipy.stats import ks_2samp
out=[]
for s in ("P","M","L","LMP"):
    tabsP=[rt[f"{s}_local_patch_phase_{p}"] for p in range(16)]
    q=np.array([[np.quantile(t,qq) for qq in (0.5,0.95,0.99)] for t in tabsP])
    pooled=np.concatenate(tabsP)
    ks=[ks_2samp(t,pooled).statistic for t in tabsP]
    # relative spread of q99 across phases vs pooled IQR
    iqr=np.subtract(*np.quantile(pooled,[0.75,0.25]))
    out.append((s, q[:,2].min(), q[:,2].max(), (q[:,2].max()-q[:,2].min())/iqr, min(ks), max(ks)))
for o in out: print(f"{o[0]:4s} q99 across phases {o[1]:.4f}..{o[2]:.4f}  range/IQR={o[3]:.2f}  KS vs pooled {o[4]:.3f}..{o[5]:.3f}")
# coverage context: test-normal LMP_RAW by coverage count (already known FAR), here quantiles of raw stitched LMP
cov_n=np.array([len(R5.timestamp_views(t)) for t in range(T)])
v={m:np.concatenate([RA[f"test_{sd}_normal"]["LMP_RAW"][cov_n==m] for sd in seeds]) for m in (1,2,3,4)}
print({m:(round(float(np.quantile(x,0.5)),4),round(float(np.quantile(x,0.99)),4)) for m,x in v.items()})
