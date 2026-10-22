"""Offline evaluator (frozen before results). Labels are joined here only.
python src/evaluate.py --candi-root <CANDI> --runs <RUNS> --out results/
"""
import argparse
import glob
import hashlib
import json
import os

import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score

ARMS = ["FROZEN", "OFFICIAL", "ORACLE_CLEAN_REPLAY", "PLACEBO_DROP_REPLAY", "RANDOM_CM", "SCORE_CM", "ORACLE_ENDO"]


def official_auprc(labels, scores):
    p, r, _ = precision_recall_curve(labels, scores)
    return float(auc(r, p))


def events(labels):
    """Maximal runs of consecutive anomalous windows -> list of (start, end_inclusive)."""
    lab = np.asarray(labels).astype(int)
    d = np.diff(np.concatenate([[0], lab, [0]]))
    st = np.where(d == 1)[0]
    en = np.where(d == -1)[0] - 1
    return list(zip(st.tolist(), en.tolist()))


def fixed_threshold_metrics(labels, scores, thr, evs):
    alarm = scores > thr
    lab = labels.astype(bool)
    out = {"window_recall": float(alarm[lab].mean()) if lab.any() else None,
           "fpr": float(alarm[~lab].mean()) if (~lab).any() else None}
    det, delays = 0, []
    for s, e in evs:
        hit = np.where(alarm[s:e + 1])[0]
        if len(hit):
            det += 1
            delays.append(int(hit[0]))
    out["event_recall"] = det / len(evs) if evs else None
    out["n_events"] = len(evs)
    out["median_delay_windows"] = float(np.median(delays)) if delays else None
    return out


def contamination(z, labels, steps):
    sel = z["sel"]
    res = {}
    for qname, q in (("hard", 0), ("moderate", 1), ("all", None)):
        rs = sel if q is None else sel[sel[:, 2] == q]
        evq = np.ones(len(z["ev_queue"]), bool) if q is None else (z["ev_queue"] == q)
        ptr = z["buf_ptr"]
        exp_ids, w_anom, w_tot, n_steps = [], 0.0, 0.0, 0
        for i in np.where(evq & ~z["ev_skipped"])[0]:
            ids = z["buf_ids"][ptr[i]:ptr[i + 1]]
            exp_ids.append(ids)
            frac = labels[ids].mean()
            w_anom += steps * frac
            w_tot += steps
            n_steps += steps
        exp_ids = np.concatenate(exp_ids) if exp_ids else np.array([], dtype=np.int64)
        res[qname] = {
            "selected": int(len(rs)), "selected_anomalous": int(labels[rs[:, 0]].sum()) if len(rs) else 0,
            "committed": int(len(exp_ids)), "committed_anomalous": int(labels[exp_ids].sum()) if len(exp_ids) else 0,
            "committed_unique_anomalous": int(labels[np.unique(exp_ids)].sum()) if len(exp_ids) else 0,
            "weighted_exposure_contamination": (w_anom / w_tot) if w_tot else None,
            "optimizer_steps": int(n_steps),
            "updates": int((evq & ~z["ev_skipped"]).sum()), "skipped_updates": int((evq & z["ev_skipped"]).sum()),
        }
        r = res[qname]
        r["selected_contamination"] = r["selected_anomalous"] / r["selected"] if r["selected"] else None
        r["committed_contamination"] = r["committed_anomalous"] / r["committed"] if r["committed"] else None
    res["pending"] = int(len(z["pending_hard"]) + len(z["pending_mod"]))
    res["dropped"] = int(len(z["dropped"]))
    return res


def first_contaminated_update_window(z, labels):
    """Window index after which the first update containing >=1 anomalous window was applied."""
    ptr = z["buf_ptr"]
    for i in range(len(z["ev_batch"])):
        if z["ev_skipped"][i]:
            continue
        ids = z["buf_ids"][ptr[i]:ptr[i + 1]]
        if labels[ids].any():
            b = z["ev_batch"][i]
            return int(np.where(z["batch_of"] == b)[0].max()) + 1
    return None


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candi-root", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = json.load(open(os.path.join(os.path.dirname(__file__), "..", "config.json")))
    os.makedirs(args.out, exist_ok=True)
    rows, gates, manifest = [], {}, {}
    for m in cfg["cases"]:
        for a in cfg["alphas"]:
            lab_path = glob.glob(os.path.join(args.runs, f"{m}_a{a}_s0", "UNMODIFIED", "*", "MLP", a, "test_labels.npy"))[0]
            labels = np.load(lab_path).astype(int).ravel()
            evs = events(labels)
            off0 = os.path.dirname(lab_path)
            # ---- V1 frozen parity vs author cache
            cache = np.load(os.path.join(args.candi_root, "results", m, "MLP", a, "test_scores.npy")).ravel()
            fz = np.load(os.path.join(off0, "test_scores.npy")).ravel()
            gates[f"V1_{m}_a{a}"] = float(np.max(np.abs(cache - fz) / np.maximum(np.abs(cache), 1e-6)))
            # ---- V2 unmodified vs instrumented OFFICIAL (seed0)
            unm = np.load(os.path.join(off0, "test_scores_w_tta.npy")).ravel()
            unm_meta = json.load(open(os.path.join(off0, "official_run.json")))
            z0 = np.load(os.path.join(args.runs, f"{m}_a{a}_s0", "OFFICIAL", "ledger.npz"))
            m0 = json.load(open(os.path.join(args.runs, f"{m}_a{a}_s0", "OFFICIAL", "meta.json")))
            gates[f"V2_{m}_a{a}"] = {"max_abs": float(np.abs(unm - z0["scores_tta"]).max()),
                                     "hash_equal": unm_meta["final_sana_hash"] == m0["final_sana_hash"]}
            # ---- V3 replay-all vs OFFICIAL (seed0)
            zr = np.load(os.path.join(args.runs, f"{m}_a{a}_s0", "REPLAY_ALL", "ledger.npz"))
            mr = json.load(open(os.path.join(args.runs, f"{m}_a{a}_s0", "REPLAY_ALL", "meta.json")))
            gates[f"V3_{m}_a{a}"] = {"max_abs": float(np.abs(zr["scores_tta"] - z0["scores_tta"]).max()),
                                     "hash_equal": mr["final_sana_hash"] == m0["final_sana_hash"]}
            for s in cfg["seeds"]:
                base = os.path.join(args.runs, f"{m}_a{a}_s{s}")
                zo = np.load(os.path.join(base, "OFFICIAL", "ledger.npz"))
                thr = json.load(open(os.path.join(base, "OFFICIAL", "meta.json")))["threshold"]
                t_first = first_contaminated_update_window(zo, labels)
                arm_scores = {"FROZEN": zo["scores_frozen"]}
                for arm in ARMS[1:]:
                    p = os.path.join(base, arm, "ledger.npz")
                    manifest[os.path.relpath(p, args.runs)] = sha(p)
                    z = np.load(p)
                    meta = json.load(open(os.path.join(base, arm, "meta.json")))
                    assert abs(meta["threshold"] - thr) < 1e-12
                    arm_scores[arm] = z["scores_tta"]
                    r = {"machine": m, "alpha": a, "seed": s, "arm": arm,
                         "contamination": contamination(z, labels, meta["steps_per_update"]),
                         "n_adapt": meta["n_adapt"], "n_skipped": meta["n_skipped"], "shortfall": meta["shortfall"],
                         "wall_s": meta["wall_s"],
                         "oldnormal_val_fpr_final": float((z["val_scores_final"] > thr).mean()),
                         "oldnormal_val_fpr_initial": float((z["val_scores"] > thr).mean())}
                    rows.append(r)
                rows.append({"machine": m, "alpha": a, "seed": s, "arm": "FROZEN", "contamination": None,
                             "oldnormal_val_fpr_final": float((zo["val_scores"] > thr).mean())})
                for r in rows:
                    if r["machine"] == m and r["alpha"] == a and r["seed"] == s and "auprc" not in r:
                        sc = arm_scores[r["arm"]]
                        r["auprc"] = official_auprc(labels, sc)
                        r["auroc"] = float(roc_auc_score(labels, sc))
                        r.update(fixed_threshold_metrics(labels, sc, thr, evs))
                        if t_first is not None:
                            post = np.zeros(len(labels), bool)
                            post[t_first:] = True
                            an = post & (labels == 1)
                            r["post_first_contam_anom_alarm_rate"] = float((sc[an] > thr).mean()) if an.any() else None
                            r["post_first_contam_normal_fpr"] = float((sc[post & (labels == 0)] > thr).mean())
                            r["auprc_post_first_contam"] = official_auprc(labels[post], sc[post]) if labels[post].any() else None
                        r["first_contaminated_update_window"] = t_first
                # paired flips vs oracle on anomalous windows after first contaminated update
                if t_first is not None:
                    an = np.zeros(len(labels), bool); an[t_first:] = True; an &= labels == 1
                    o = arm_scores["ORACLE_CLEAN_REPLAY"][an] > thr
                    f = arm_scores["OFFICIAL"][an] > thr
                    gates.setdefault("paired_flips", {})[f"{m}_a{a}_s{s}"] = {
                        "n_anom_windows_post": int(an.sum()), "official_miss_oracle_hit": int((o & ~f).sum()),
                        "official_hit_oracle_miss": int((~o & f).sum())}
    # V4
    pp = glob.glob(os.path.join(args.runs, "SMD_2-1_a5.0_s0", "UNMODIFIED_PERMUTED", "*", "MLP", "5.0", "test_scores_w_tta.npy"))[0]
    pu = glob.glob(os.path.join(args.runs, "SMD_2-1_a5.0_s0", "UNMODIFIED", "*", "MLP", "5.0", "test_scores_w_tta.npy"))[0]
    gates["V4_SMD_2-1_a5.0"] = float(np.abs(np.load(pp) - np.load(pu)).max())
    # ---- gate evaluation
    v_ok = all(v <= 1e-5 for k, v in gates.items() if k.startswith("V1_"))
    v_ok &= all(v["max_abs"] == 0 and v["hash_equal"] for k, v in gates.items() if k.startswith(("V2_", "V3_")))
    v_ok &= gates["V4_SMD_2-1_a5.0"] == 0
    # ---- harm per condition
    harm, cond = {}, {}
    for m in cfg["cases"]:
        for a in cfg["alphas"]:
            d_or, d_pl, expo = [], [], []
            for s in cfg["seeds"]:
                g = {r["arm"]: r for r in rows if r["machine"] == m and r["alpha"] == a and r["seed"] == s}
                d_or.append(g["ORACLE_CLEAN_REPLAY"]["auprc"] - g["OFFICIAL"]["auprc"])
                d_pl.append(g["ORACLE_CLEAN_REPLAY"]["auprc"] - g["PLACEBO_DROP_REPLAY"]["auprc"])
                expo.append(g["OFFICIAL"]["contamination"]["all"]["committed_anomalous"])
            mh = (np.mean(d_or) >= 0.02 and all(x > 0 for x in d_or) and np.mean(d_pl) >= 0.02 and all(e > 0 for e in expo))
            cond[f"{m}_a{a}"] = {"dAUPRC_oracle": d_or, "dAUPRC_oracle_mean": float(np.mean(d_or)),
                                 "dAUPRC_placebo": d_pl, "dAUPRC_placebo_mean": float(np.mean(d_pl)),
                                 "official_committed_anomalous": expo, "material_harm": bool(mh)}
    if not v_ok:
        verdict = "PROTOCOL_INVALID"
    else:
        per_machine = {m: any(cond[f"{m}_a{a}"]["material_harm"] for a in cfg["alphas"]) for m in cfg["cases"]}
        opposite = any(c["dAUPRC_oracle_mean"] <= -0.02 for c in cond.values())
        verdict = ("HARMFUL_FPM_FAILURE_REPRODUCED" if all(per_machine.values()) and not opposite
                   else "CONTAMINATION_BUT_NO_MATERIAL_HARM")
    out = {"verdict": verdict, "validity_ok": bool(v_ok), "gates": gates, "conditions": cond}
    json.dump(out, open(os.path.join(args.out, "gate.json"), "w"), indent=1, default=float)
    json.dump(rows, open(os.path.join(args.out, "rows.json"), "w"), indent=1, default=float)
    json.dump(manifest, open(os.path.join(args.out, "ledger_manifest.json"), "w"), indent=1)
    print(json.dumps({"verdict": verdict, "validity_ok": bool(v_ok)}, indent=1))


if __name__ == "__main__":
    main()
