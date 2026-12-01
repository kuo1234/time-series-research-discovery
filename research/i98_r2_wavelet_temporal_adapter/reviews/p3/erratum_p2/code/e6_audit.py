"""Erratum item 6: hash / key audit of the P2 artefacts (read-only; ssh kuo for sha256sum, nothing written on kuo).
(a) 18 checkpoint sha256 (hashes_p2_checkpoints.sha256, ledger_training_p2.json) vs repo training/runs and kuo ~/i98_adapter/p2/runs
(b) scores_hashes_p2.sha256 vs kuo scores/*.npz, heldout/{base_scores.npz,plan.json}, repo eval_rows_p2.csv.gz / plan.json
(c) heldout plan.json token_sha256 vs kuo heldout/tokens/*.npy (all 168, which includes any >=20 sample)
(d) eval_rows_p2 key completeness; labels.json keys == plan cases + E1/E2 keys."""
import json
from itertools import product

import numpy as np
import pandas as pd
import common as C
from e6_audit_helpers import ssh_sha, sha_file, parse

P2 = C.P2
KUO = "~/i98_adapter/p2"


rows = []
# ---- (a) checkpoints
ck = parse(P2 / "hashes_p2_checkpoints.sha256")
kuo_runs = ssh_sha(f"cd {KUO}/runs && sha256sum *.pt")
led = {f"{r['arm']}_s{r['seed']}.pt": r["checkpoint_sha256"] for r in json.loads((P2 / "ledger_training_p2.json").read_text())["runs"]}
for n, h in sorted(ck.items()):
    repo = sha_file(P2 / "training" / "runs" / n)
    cp = sha_file(C.TMP / "kuo_runs" / n)
    rows.append(dict(part="a_checkpoint", file=n, expected=h, repo=repo, kuo=kuo_runs.get(n), scp_copy=cp, ledger=led.get(n),
                     ok=bool(h == repo == kuo_runs.get(n) == cp == led.get(n))))
# ---- (b) scores + heldout
sh = parse(P2 / "results" / "scores_hashes_p2.sha256")
kuo_sc = ssh_sha(f"cd {KUO}/scores && sha256sum *.npz labels.json")
kuo_ho = ssh_sha(f"cd {KUO}/heldout && sha256sum base_scores.npz plan.json")
kuo_er = ssh_sha(f"cd {KUO} && sha256sum eval_rows_p2.csv.gz")
repo_loc = {"plan.json": P2 / "heldout" / "plan.json", "eval_rows_p2.csv.gz": C.EVAL_ROWS}
for n, h in sorted(sh.items()):
    k = kuo_sc.get(n) or kuo_ho.get(n) or kuo_er.get(n)
    scp = sha_file(C.SCORES / n) if (C.SCORES / n).exists() else None
    repo = sha_file(repo_loc[n]) if n in repo_loc else None
    got = [x for x in (k, scp, repo) if x is not None]
    rows.append(dict(part="b_scores_heldout", file=n, expected=h, repo=repo, kuo=k, scp_copy=scp, ledger=None,
                     ok=bool(k == h and all(x == h for x in got))))
extra = [("labels.json", kuo_sc["labels.json"], sha_file(C.SCORES / "labels.json"))]
for n, k, scp in extra:
    rows.append(dict(part="b_extra_not_in_hash_file", file=n, expected=None, repo=None, kuo=k, scp_copy=scp, ledger=None, ok=bool(k == scp)))
# ---- (c) token hashes
plan = json.loads((P2 / "heldout" / "plan.json").read_text())
kuo_tok = ssh_sha(f"cd {KUO}/heldout/tokens && sha256sum *.npy")
for c in plan["cases"]:
    n = c["token_file"].split("/")[-1]
    rows.append(dict(part="c_token", file=n, expected=c["token_sha256"], repo=None, kuo=kuo_tok.get(n), scp_copy=None, ledger=None,
                     ok=bool(kuo_tok.get(n) == c["token_sha256"])))
kuo_extra_tok = sorted(set(kuo_tok) - {c["token_file"].split("/")[-1] for c in plan["cases"]})
A = pd.DataFrame(rows)
A.to_csv(C.OUT / "audit_hashes.csv", index=False)

# ---- (d) keys
E = pd.read_csv(C.EVAL_ROWS, dtype={"seed": str, "readout": str})
labels = json.loads((C.SCORES / "labels.json").read_text())
plan_keys = {f"{c['set']}|{c['base']}|{c['cond']}" for c in plan["cases"]}
lab_keys = set(labels)
e12_keys = {k for k in lab_keys if k.startswith(("E1|", "E2|"))}
E["key"] = E.set + "|" + E.base + "|" + E.cond
expected_arms = []
for a, ro, s in product(["A1", "A2", "A3", "A4", "A5", "A6", "P1NONE", "P1MOR", "P1STFT"], ["LMP", "P"], ["0", "1", "2"]):
    expected_arms.append((a, ro, s))
for a in ("BASE_LMP", "BASE_P", "NUM_knn1_m4", "GO_MORLET", "GO_STFT", "RK(LMP+NUM)", "RK(LMP+GO_MORLET)", "RK(LMP+GO_STFT)"):
    expected_arms.append((a, "-", "-"))
for a, s in product(["RK(LMP+A4)", "RK(LMP+A5)"], ["0", "1", "2"]):
    expected_arms.append((a, "LMP", s))
cnt = E.groupby(["arm", "readout", "seed", "key"]).size()
kr = []
for a, ro, s in expected_arms:
    sub = cnt.loc[(a, ro, s)] if (a, ro, s) in cnt.index.droplevel(3) else pd.Series(dtype=int)
    present = set(sub.index) if len(sub) else set()
    kr.append(dict(arm=a, readout=ro, seed=s, n_keys=len(present), n_expected=len(lab_keys), n_rows=int(sub.sum()) if len(sub) else 0,
                   n_dup=int((sub > 1).sum()) if len(sub) else 0, n_missing=len(lab_keys - present), n_extra=len(present - lab_keys)))
K = pd.DataFrame(kr)
K.to_csv(C.OUT / "audit_keys_per_arm.csv", index=False)
unexpected = sorted(set(map(tuple, E[["arm", "readout", "seed"]].drop_duplicates().to_numpy())) - set(expected_arms))
summ = dict(
    ckpt_total=int((A.part == "a_checkpoint").sum()), ckpt_ok=int(A[A.part == "a_checkpoint"].ok.sum()),
    scores_hash_entries=int((A.part == "b_scores_heldout").sum()), scores_hash_ok=int(A[A.part == "b_scores_heldout"].ok.sum()),
    labels_json_kuo_eq_scp=bool(A[A.part == "b_extra_not_in_hash_file"].ok.all()),
    tokens_plan=int((A.part == "c_token").sum()), tokens_ok=int(A[A.part == "c_token"].ok.sum()), tokens_on_kuo_not_in_plan=len(kuo_extra_tok),
    eval_rows=len(E), eval_rows_unique_full_key=int(len(E.drop_duplicates(["set", "base", "cond", "arm", "readout", "seed"]))),
    n_expected_arm_readout_seed=len(expected_arms), arms_all_complete=bool(((K.n_missing == 0) & (K.n_dup == 0) & (K.n_extra == 0)).all()),
    rows_per_arm_min=int(K.n_rows.min()), rows_per_arm_max=int(K.n_rows.max()), unexpected_arm_keys=len(unexpected),
    labels_keys=len(lab_keys), plan_keys=len(plan_keys), e1e2_keys=len(e12_keys),
    labels_eq_plan_plus_e12=bool(lab_keys == plan_keys | e12_keys), labels_minus_union=len(lab_keys - (plan_keys | e12_keys)),
    union_minus_labels=len((plan_keys | e12_keys) - lab_keys), plan_h_keys_unique=bool(len(plan_keys) == len(plan["cases"])),
    eval_key_set_eq_labels=bool(set(E.key) == lab_keys),
    H1_cases=sum(c["set"] == "H1" for c in plan["cases"]), H2_cases=sum(c["set"] == "H2" for c in plan["cases"]))
(C.OUT / "audit_summary.json").write_text(json.dumps(summ, indent=1))
print(json.dumps(summ, indent=1))
print(A[~A.ok][["part", "file"]])
