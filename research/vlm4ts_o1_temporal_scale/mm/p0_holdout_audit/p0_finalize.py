"""Apply P0_PROTOCOL.md §5 fallback deterministically to the sealed audit output (no re-read of any data).
If the UCR tr/train_end match rate < 0.9, the UCR archive source mapping is untrusted: UCR stat_cluster
falls back to the content cluster, and strict_eligible / same_source_as_read become NOT_ASSESSED.
Usage: python3 p0_finalize.py <out_dir>"""
import sys, os, json, hashlib, pandas as pd
out = sys.argv[1]; MIN_CLUSTERS = 20
d = pd.read_csv(os.path.join(out, "p0_eligibility.csv")); s = json.load(open(os.path.join(out, "p0_summary.json")))
rate = s["family"]["UCR"]["ucr_tr_match_rate"]; trusted = rate is not None and rate >= 0.9
d["stat_cluster_final"] = d.stat_cluster
if not trusted:
    u = d.family == "UCR"
    d.loc[u, "stat_cluster_final"] = "C:" + d.loc[u, "dup_cluster"].astype(str)
    d[["same_source_as_read", "strict_eligible"]] = d[["same_source_as_read", "strict_eligible"]].astype(object); d.loc[u, ["same_source_as_read", "strict_eligible"]] = "NOT_ASSESSED"
fin = {"ucr_source_mapping": "TRUSTED" if trusted else "UNTRUSTED_FALLBACK_TO_CONTENT_CLUSTERS", "ucr_tr_match_rate": rate, "family": {}}
for f in ("UCR", "WSD"):
    e = d[(d.family == f) & (d.status == "ELIGIBLE")]
    k = int(e.stat_cluster_final.nunique())
    fin["family"][f] = dict(n_eligible=len(e), n_clusters=k, verdict="FAMILY_USABLE" if k >= MIN_CLUSTERS else "FAMILY_UNDERPOWERED",
                            n_eligible_sens_t001=int(e.eligible_sens_t001.sum()), encodes=int(e.n_windows.sum()),
                            n_windows_q=dict(zip(["min", "p50", "p90", "max"], [int(e.n_windows.quantile(q)) for q in (0, .5, .9, 1)])),
                            n_series_windows_gt_2000=int((e.n_windows > 2000).sum()), domains=e.domain.value_counts().to_dict())
v = [fin["family"][f]["verdict"] for f in ("UCR", "WSD")]
fin["overall"] = "P0_ELIGIBLE_LIST_FROZEN" if all(x == "FAMILY_USABLE" for x in v) else ("P0_PARTIAL_ONE_FAMILY" if "FAMILY_USABLE" in v else "P0_NO_USABLE_HOLDOUT")
fl = d[d.status == "ELIGIBLE"][["oid", "family", "src_id", "domain", "T", "n_windows", "stat_cluster_final", "eligible_sens_t001", "sha_raw"]].sort_values(["family", "src_id"])
fl.to_csv(os.path.join(out, "p0_frozen_list.csv"), index=False)
fin["frozen_list_sha256"] = hashlib.sha256(open(os.path.join(out, "p0_frozen_list.csv"), "rb").read()).hexdigest()
d.to_csv(os.path.join(out, "p0_eligibility_final.csv"), index=False)
json.dump(fin, open(os.path.join(out, "p0_final.json"), "w"), indent=1)
print(json.dumps(fin, indent=1))
