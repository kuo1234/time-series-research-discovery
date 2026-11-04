"""E-LAYER Stage B0 data audit v2 (amendment A1: name-list exclusion = Eva + Tuning only, as in E_LAYER_PREREG.md section 3;
v1 also excluded TSB-AD-U-Eva-Full.csv and left 0 TSB candidates). Otherwise identical to v1.
 (E_LAYER_PREREG.md section 3; CPU only; no model).
Candidates:
  NAB @ ea702d75cc2258d9d7dd35ca8e5e2539d71f3140: data/realKnownCause (7) and data/artificialNoAnomaly (5),
  labels from labels/combined_windows.json;
  TSB-AD-U zip on kuo: files of the Stock / NAB / SMD families that appear in none of TSB-AD@303dffb File_List
  TSB-AD-U-Eva.csv, TSB-AD-U-Eva-Full.csv, TSB-AD-U-Tuning.csv.
Read universe (everything here is treated as read; conservative):
  every CSV under RUN/{VLM4TS,e_confirm,e_enc,e_expand,e_expand_attempt2_corrupt,e_align_a4}/data/raw, plus every
  TSB-AD-U zip member that is not a candidate.
Duplicate test per candidate, on 8-grams of the value sequence (constant grams excluded):
  EXACT = values rounded to 1e-6; AFFINE = (g - g[0]) / (max - min) rounded to 1e-3 (scale- and offset-invariant).
  DUP_READ if either fraction of the candidate's grams found in the read universe exceeds 0.3.
  Candidate-candidate duplicates (same test): keep the first in the fixed order NAB-KC, NAB-NO, TSB (by filename).
Outputs (in OUT):
  audit.json = frozen eligible list, with reasons and fractions;
  render/data/raw/*.csv (timestamp, value) + datasets_multivariate.csv. There is NO anomalies.csv, so the renderer
    never sees labels;
  labels/<name>.npy = bool point labels, kept out of the render dir; only the count of series with any labelled
    point is printed.
Usage: python elayer_b0_audit.py <RUN> <OUT>"""
import sys, io, json, re, zipfile, pathlib, urllib.request, numpy as np, pandas as pd
RUN = pathlib.Path(sys.argv[1]).resolve(); OUT = pathlib.Path(sys.argv[2]).resolve()
NAB_SHA = "ea702d75cc2258d9d7dd35ca8e5e2539d71f3140"; TSB_SHA = "303dffbfc11612995b17b06633f8c9d0ea0e38e5"
KC = ["ambient_temperature_system_failure", "cpu_utilization_asg_misconfiguration", "ec2_request_latency_system_failure",
      "machine_temperature_system_failure", "nyc_taxi", "rogue_agent_key_hold", "rogue_agent_key_updown"]
NO = ["art_daily_no_noise", "art_daily_perfect_square_wave", "art_daily_small_noise", "art_flatline", "art_noisy"]
FAMS = ("Stock", "NAB", "SMD"); READ_DIRS = ["VLM4TS", "e_confirm", "e_enc", "e_expand", "e_expand_attempt2_corrupt", "e_align_a4"]
W, S, G = 240, 60, 8; THR = 0.3; P64 = np.uint64(1099511628211)

def get(url):
    with urllib.request.urlopen(url, timeout=120) as r: return r.read()

def grams(v):
    v = np.asarray(v, float)
    if len(v) < G: return np.zeros(0, np.uint64), np.zeros(0, np.uint64)
    sw = np.lib.stride_tricks.sliding_window_view(v, G); rng = sw.max(1) - sw.min(1); keep = rng > 0
    sw, rng = sw[keep], rng[keep]
    ex = np.rint(sw * 1e6).astype(np.int64).view(np.uint64); af = np.rint((sw - sw[:, :1]) / rng[:, None] * 1e3).astype(np.int64).view(np.uint64)
    def h(a):
        out = np.full(a.shape[0], np.uint64(14695981039346656037))
        with np.errstate(over="ignore"):
            for j in range(G): out = (out ^ a[:, j]) * P64
        return out
    return np.unique(h(ex)), np.unique(h(af))

def tsb_values(raw):
    df = pd.read_csv(io.BytesIO(raw)); vc = "Data" if "Data" in df.columns else df.columns[0]
    return df[vc].to_numpy(float), df["Label"].to_numpy(int) if "Label" in df.columns else None

def main():
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "labels").mkdir(exist_ok=True); rd = OUT / "render" / "data" / "raw"; rd.mkdir(parents=True, exist_ok=True)
    lists = {}
    for nm in ("TSB-AD-U-Eva.csv", "TSB-AD-U-Tuning.csv"):        # B0 v2: Eva-Full no longer excluded (amendment A1)
        df = pd.read_csv(io.BytesIO(get(f"https://raw.githubusercontent.com/TheDatumOrg/TSB-AD/{TSB_SHA}/Datasets/File_List/{nm}")))
        lists[nm] = set(df.iloc[:, 0].astype(str).str.strip())
    excl = set().union(*lists.values())
    z = zipfile.ZipFile(RUN / "e_expand" / "dl" / "TSB-AD-U.zip"); zn = [n for n in z.namelist() if n.endswith(".csv")]
    tsb_c = sorted(n for n in zn if any(f"_{f}_" in n for f in FAMS) and pathlib.Path(n).name not in excl)
    cands = []                                      # (source, name, values, labels, timestamps)
    win = json.loads(get(f"https://raw.githubusercontent.com/numenta/NAB/{NAB_SHA}/labels/combined_windows.json"))
    for grp, names in (("NABKC", KC), ("NABNO", NO)):
        sub = "realKnownCause" if grp == "NABKC" else "artificialNoAnomaly"
        for n in names:
            df = pd.read_csv(io.BytesIO(get(f"https://raw.githubusercontent.com/numenta/NAB/{NAB_SHA}/data/{sub}/{n}.csv")))
            ts = pd.to_datetime(df["timestamp"]); lab = np.zeros(len(df), bool)
            for a, b in win[f"{sub}/{n}.csv"]: lab |= ((ts >= pd.Timestamp(a)) & (ts <= pd.Timestamp(b))).to_numpy()
            cands.append((grp, n, df["value"].to_numpy(float), lab, (ts.astype("int64") // 10**9).to_numpy()))
    for n in tsb_c:
        v, lab = tsb_values(z.read(n)); fam = next(f for f in FAMS if f"_{f}_" in n)
        cands.append((f"TSB{fam}", pathlib.Path(n).stem, v, lab.astype(bool) if lab is not None else np.zeros(len(v), bool), np.arange(len(v))))
    cand_names = {pathlib.Path(n).name for n in tsb_c}
    RE, RA = [], []; nread = 0                      # read-universe gram sets
    for d in READ_DIRS:
        p0 = RUN / d / "data" / "raw"
        for p in (sorted(p0.glob("*.csv")) if p0.exists() else []):
            if p.name in ("anomalies.csv", "datasets_multivariate.csv"): continue
            try: v = pd.read_csv(p)["value"].to_numpy(float)
            except Exception: continue
            e, a = grams(v); RE.append(e); RA.append(a); nread += 1
    for n in zn:
        if pathlib.Path(n).name in cand_names: continue
        v, _ = tsb_values(z.read(n)); e, a = grams(v); RE.append(e); RA.append(a); nread += 1
    RE = np.unique(np.concatenate(RE)); RA = np.unique(np.concatenate(RA))
    rows, kept = [], []
    for src, n, v, lab, ts in cands:
        e, a = grams(v)
        fe = float(np.isin(e, RE).mean()) if len(e) else 1.0; fa = float(np.isin(a, RA).mean()) if len(a) else 1.0
        dupc = None
        for k in kept:
            ke, ka = k["_g"]
            if (len(e) and np.isin(e, ke).mean() > THR) or (len(a) and np.isin(a, ka).mean() > THR): dupc = k["name"]; break
        T = len(v); nw = (T - W) // S + 1 if T >= W else 0
        reason = ("TOO_SHORT" if nw < 10 else "NO_VARIATION" if not len(e) else "DUP_READ" if max(fe, fa) > THR
                  else f"DUP_CANDIDATE:{dupc}" if dupc else "ELIGIBLE")
        name = re.sub(r"[^A-Za-z0-9_]", "_", f"ELB_{src}_{n}")
        r = {"source": src, "orig": n, "name": name, "T": T, "windows": nw, "exact_frac": fe, "affine_frac": fa, "status": reason,
             "has_labelled_anomaly": bool(lab.any())}
        rows.append(r)
        if reason == "ELIGIBLE":
            kept.append(dict(r, _g=(e, a)))
            pd.DataFrame({"timestamp": ts, "value": v}).to_csv(rd / f"{name}.csv", index=False); np.save(OUT / "labels" / f"{name}.npy", lab)
    groups = {}
    for r in rows:
        if r["status"] == "ELIGIBLE": groups.setdefault(f"ELB_{r['source']}", []).append(r["name"])
    with open(rd / "datasets_multivariate.csv", "w") as fh:
        for g_, ns in groups.items(): fh.write(f'{g_},"{tuple(ns)}"\n')
    el = [r for r in rows if r["status"] == "ELIGIBLE"]
    summ = {"version": "B0v2", "nab_sha": NAB_SHA, "tsb_sha": TSB_SHA, "n_read_series_hashed": nread, "n_candidates": len(rows), "n_eligible": len(el),
            "n_eligible_with_anomaly": sum(r["has_labelled_anomaly"] for r in el), "eligible_windows": sum(r["windows"] for r in el),
            "by_status": pd.Series([r["status"].split(":")[0] for r in rows]).value_counts().to_dict(), "groups": {k: len(v) for k, v in groups.items()},
            "rule_insufficient": sum(r["has_labelled_anomaly"] for r in el) < 10, "candidates": rows}
    (OUT / "audit.json").write_text(json.dumps(summ, indent=1, default=str))
    print("AUDIT", json.dumps({k: summ[k] for k in ("n_read_series_hashed", "n_candidates", "n_eligible", "n_eligible_with_anomaly", "eligible_windows", "by_status", "groups", "rule_insufficient")}))

if __name__ == "__main__":
    main()
