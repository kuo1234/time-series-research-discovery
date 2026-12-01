"""Erratum item 6 extra: (e) P1 checkpoints (reused as P1NONE/P1MOR/P1STFT) vs the P1 hash list, repo and kuo ~/i98_adapter/pilot/runs;
(f) labels.json H-set labels == plan.json case labels; (g) git order: checkpoint-hash commit vs commit that adds heldout/results."""
import json
import subprocess

import pandas as pd
import common as C
from e6_audit_helpers import ssh_sha, sha_file, parse

P1 = C.ROOT / "adapter_pilot"
h1 = {k.split("/")[-1]: v for k, v in parse(P1 / "hashes.sha256").items() if "/runs/" in k and k.endswith(".pt")}
kuo = ssh_sha("cd ~/i98_adapter/pilot/runs && sha256sum MOR_s?.pt NONE_s?.pt STFT_s?.pt")
rows = []
for n in sorted(kuo):
    repo = sha_file(P1 / "training" / "runs" / n)
    rows.append(dict(part="e_p1_checkpoint", file=n, expected=h1.get(n), repo=repo, kuo=kuo[n], ok=bool(h1.get(n) == repo == kuo[n])))
plan = json.loads((C.P2 / "heldout" / "plan.json").read_text())
lab = json.loads((C.SCORES / "labels.json").read_text())
bad = [f"{c['set']}|{c['base']}|{c['cond']}" for c in plan["cases"] if lab[f"{c['set']}|{c['base']}|{c['cond']}"] != c["labels"]]
rows.append(dict(part="f_labels_vs_plan", file=f"{len(plan['cases'])} H cases", expected=0, repo=len(bad), kuo=None, ok=len(bad) == 0))
git = lambda *a: subprocess.run(["git", "-C", "/Users/kuo/Desktop/code/tsrd-i98", *a], capture_output=True, text=True).stdout.strip()
for f in ("reviews/p2/hashes_p2_checkpoints.sha256", "reviews/p2/results/scores_hashes_p2.sha256", "reviews/p2/heldout/plan.json", "reviews/p2/results/eval_rows_p2.csv.gz"):
    c = git("log", "--diff-filter=A", "--format=%h %ci", "--", f"research/i98_r2_wavelet_temporal_adapter/{f}")
    rows.append(dict(part="g_git_first_commit", file=f, expected=None, repo=c, kuo=None, ok=True))
def kuo_mtime(cmd):
    return subprocess.run(["ssh", "kuo", cmd], capture_output=True, text=True).stdout.strip()


for nm, cmd in (("last checkpoint (runs/ALLDONE)", "stat -c '%y' ~/i98_adapter/p2/runs/ALLDONE"),
                ("first token file written (plan index 0)", "stat -c '%y' ~/i98_adapter/p2/heldout/tokens/H1_AR2_202612993001_N0.npy"),
                ("heldout plan.json", "stat -c '%y' ~/i98_adapter/p2/heldout/plan.json")):
    rows.append(dict(part="h_kuo_mtime", file=nm, expected=None, repo=kuo_mtime(cmd), kuo=None, ok=True))
A = pd.DataFrame(rows)
A.to_csv(C.OUT / "audit_extra.csv", index=False)
print(A.to_string())
