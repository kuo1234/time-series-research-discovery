"""P0 label-free eligibility & provenance audit for TSB-AD-U UCR/WSD non-eval series.

LABEL FIREWALL (sealed in P0_PROTOCOL.md):
  * Series files are parsed with usecols=["Data"] only; the second CSV column is never parsed.
  * The TSB-AD filename token `_1st_<int>` (first-anomaly index) is stripped at ingestion; only an
    opaque id oid = sha256(basename)[:12] leaves this script. The oid->basename map is PRIVATE
    (kept on kuo, never committed; its SHA-256 is recorded).
  * UCR archive provenance: only the zip central directory (file names) is fetched by HTTP Range;
    the begin/end anomaly fields of UCR names are discarded in memory; only (index, source, train_end)
    are kept.
  * No scores, plots or detector outputs are produced.
Usage: python3 p0_audit.py <TSB-AD-U.zip> <file_list_dir> <e_expand_X_scores_dir> <scan_roots colon-separated> <out_dir> [--smoke]
"""
import sys, os, re, io, json, zipfile, hashlib, struct, urllib.request, collections
import numpy as np, pandas as pd

W, S = 240, 60                     # frozen ViT4TS window/stride
K_SHINGLE, MOD, MIN_DISTINCT = 16, 16, 4
T_NEAR, T_SENS = 0.05, 0.01        # sealed containment thresholds (primary / sensitivity)
MIN_CLUSTERS = 20                  # sealed per-family usability threshold
FAMS = ("UCR", "WSD")
UCR_URL = "https://www.cs.ucr.edu/~eamonn/time_series_data_2018/UCR_TimeSeriesAnomalyDatasets2021.zip"
PAT = re.compile(r"^(\d+)_([A-Za-z0-9]+)_id_(\d+)_([A-Za-z]+)_tr_(\d+)_1st_\d+\.csv$")

def oid(b): return hashlib.sha256(b.encode()).hexdigest()[:12]
def sha(b): return hashlib.sha256(b).hexdigest()

def parse_name(b):
    m = PAT.match(b)
    if not m: raise ValueError("unparsed name")
    return dict(family=m.group(2), src_id=int(m.group(3)), domain=m.group(4), tr=int(m.group(5)))

def ucr_central_directory():
    """Fetch only the zip central directory of the UCR archive (file names; no data)."""
    def rng(a, b):
        req = urllib.request.Request(UCR_URL, headers={"Range": f"bytes={a}-{b}"})
        return urllib.request.urlopen(req, timeout=60).read()
    head = urllib.request.urlopen(urllib.request.Request(UCR_URL, method="HEAD"), timeout=60)
    size = int(head.headers["Content-Length"])
    tail = rng(max(0, size - 65558), size - 1)
    i = tail.rfind(b"PK\x05\x06")
    cd_size, cd_off = struct.unpack("<II", tail[i + 12:i + 20])
    cd = rng(cd_off, cd_off + cd_size - 1)
    names, p = [], 0
    while p < len(cd) and cd[p:p + 4] == b"PK\x01\x02":
        n, e, c = struct.unpack("<HHH", cd[p + 28:p + 34])
        names.append(cd[p + 46:p + 46 + n].decode("utf-8", "replace")); p += 46 + n + e + c
    rec = {}
    pat = re.compile(r"(\d{3})_UCR_Anomaly_(.+?)_(\d+)_\d+_\d+\.txt$")   # begin/end discarded
    for nm in names:
        m = pat.search(os.path.basename(nm))
        if m:
            src = m.group(2)
            rec[int(m.group(1))] = dict(ucr_source=re.sub(r"^DISTORTED", "", src), ucr_train_end=int(m.group(3)))
    return rec, dict(zip_size=size, n_names=len(names), n_parsed=len(rec), cd_sha256=sha(cd))

def shingles(x):
    """Offset-invariant content fingerprint: 64-bit polynomial hash of every k-gram of float64 bit patterns
    (uint64 wrap-around arithmetic), splitmix64 finaliser, kept if hash % MOD == 0 and the k-gram has
    >= MIN_DISTINCT distinct values (drops flat/near-constant runs)."""
    n = len(x) - K_SHINGLE + 1
    if n <= 0: return set()
    bits = np.ascontiguousarray(x, dtype=np.float64).view(np.uint64)
    h = np.zeros(n, dtype=np.uint64); P = np.uint64(0x100000001B3)
    with np.errstate(over="ignore"):
        for j in range(K_SHINGLE):
            h = h * P + bits[j:j + n]
        h ^= h >> np.uint64(30); h *= np.uint64(0xBF58476D1CE4E5B9)
        h ^= h >> np.uint64(27); h *= np.uint64(0x94D049BB133111EB); h ^= h >> np.uint64(31)
    v = np.lib.stride_tricks.sliding_window_view(x, K_SHINGLE)
    sel = np.flatnonzero(h % np.uint64(MOD) == 0)
    if sel.size == 0: return set()
    vs = np.sort(v[sel], axis=1)
    keep = (np.diff(vs, axis=1) != 0).sum(1) + 1 >= MIN_DISTINCT
    return set(h[sel[keep]].tolist())

def series_features(z, name):
    with z.open(name) as f:
        d = pd.read_csv(f, usecols=["Data"])["Data"].to_numpy(dtype=np.float64)
    fin = np.isfinite(d); T = len(d)
    raw = d[fin]
    sd = raw.std() if raw.size else 0.0
    zz = np.round((raw - raw.mean()) / sd, 3) if sd > 0 else np.zeros_like(raw)
    return dict(T=T, n_nonfinite=int((~fin).sum()), sha_raw=sha(d.tobytes()), sha_z=sha(zz.tobytes()),
                const=bool(sd == 0)), shingles(raw), shingles(zz)

def cont(a, b):
    m = min(len(a), len(b))
    return len(a & b) / m if m else 0.0

def main():
    zp, ld, xdir, scan, out = sys.argv[1:6]; smoke = "--smoke" in sys.argv
    os.makedirs(out, exist_ok=True); priv = os.path.join(out, "private"); os.makedirs(priv, exist_ok=True)
    lists = {k: set(pd.read_csv(os.path.join(ld, f"TSB-AD-U-{k}.csv")).iloc[:, 0]) for k in ("Eva", "Tuning", "Eva-Full")}
    z = zipfile.ZipFile(zp); names = {os.path.basename(n): n for n in z.namelist() if n.endswith(".csv")}
    xread = {os.path.splitext(f)[0] for f in os.listdir(xdir)}
    rows = []
    for b, full in sorted(names.items()):
        meta = parse_name(b)
        if meta["family"] not in FAMS: continue
        split = "EVA" if b in lists["Eva"] else "TUNING" if b in lists["Tuning"] else "EVAFULL_NONEVA" if b in lists["Eva-Full"] else "UNLISTED"
        stem = os.path.splitext(b)[0]
        rows.append(dict(oid=oid(b), _b=b, _full=full, split=split, read_e_expand_X=("X_" + stem) in xread, **meta))
    if smoke:
        rows = [r for r in rows if r["split"] == "EVA"][:3] + [r for r in rows if r["split"] != "EVA"][:3]
    # disk-touch scan: any non-eval basename stem present anywhere under scan_root (outside the zip)
    stems = {os.path.splitext(r["_b"])[0]: r["oid"] for r in rows if r["split"] != "EVA"}
    touched = collections.Counter()
    for sroot in scan.split(":"):
        for root, dirs, files in os.walk(sroot):
            for fn in files + dirs:
                if "_id_" not in fn: continue
                for st, o in stems.items():
                    if st in fn: touched[o] += 1
    feats, sh_raw, sh_z = {}, {}, {}
    for r in rows:
        f, a, bz = series_features(z, r["_full"]); feats[r["oid"]] = f; sh_raw[r["oid"]] = a; sh_z[r["oid"]] = bz
    # UCR provenance
    ucr, ucr_info = ucr_central_directory()
    df = pd.DataFrame(rows)
    df["touched_on_disk"] = df.oid.map(lambda o: touched.get(o, 0))
    for k in ("T", "n_nonfinite", "sha_raw", "sha_z", "const"): df[k] = df.oid.map(lambda o: feats[o][k])
    df["n_windows"] = df["T"].map(lambda t: (t - W) // S + 1 if t >= W else 0)
    df["n_shingles"] = df.oid.map(lambda o: len(sh_raw[o]))
    df["ucr_source"] = df.apply(lambda r: ucr.get(r.src_id, {}).get("ucr_source") if r.family == "UCR" else None, axis=1)
    df["ucr_tr_match"] = df.apply(lambda r: (ucr.get(r.src_id, {}).get("ucr_train_end") == r.tr) if r.family == "UCR" else None, axis=1)
    # pairwise containment within family (raw and z-normalised fingerprints)
    pairs = []
    for fam in FAMS:
        o = df[df.family == fam].oid.tolist()
        for i in range(len(o)):
            for j in range(i + 1, len(o)):
                cr = cont(sh_raw[o[i]], sh_raw[o[j]]); cz = cont(sh_z[o[i]], sh_z[o[j]])
                ex = feats[o[i]]["sha_raw"] == feats[o[j]]["sha_raw"] or feats[o[i]]["sha_z"] == feats[o[j]]["sha_z"]
                c = 1.0 if ex else max(cr, cz)
                if c >= T_SENS: pairs.append(dict(family=fam, a=o[i], b=o[j], c_raw=round(cr, 4), c_z=round(cz, 4), exact=bool(ex), c=round(c, 4)))
    P = pd.DataFrame(pairs, columns=["family", "a", "b", "c_raw", "c_z", "exact", "c"])
    is_read = dict(zip(df.oid, (df.split == "EVA") | df.read_e_expand_X))
    def maxc(o, pred, thr_only=False):
        sub = P[((P.a == o) & P.b.map(pred)) | ((P.b == o) & P.a.map(pred))]
        return float(sub.c.max()) if len(sub) else 0.0
    cand = lambda o: not is_read[o]
    df["max_c_vs_read"] = df.oid.map(lambda o: maxc(o, lambda x: is_read[x]))
    df["max_c_vs_cand"] = df.oid.map(lambda o: maxc(o, lambda x: cand(x) and x != o))
    # within-candidate near-dup clusters (union-find at T_NEAR), representative = smallest oid
    par = {o: o for o in df.oid}
    def fnd(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for _, p in P[P.c >= T_NEAR].iterrows():
        if cand(p.a) and cand(p.b): par[fnd(p.a)] = fnd(p.b)
    groups = collections.defaultdict(list)
    for o in df.oid:
        if cand(o): groups[fnd(o)].append(o)
    rep = {o: min(g) for g in groups.values() for o in g}
    df["dup_cluster"] = df.oid.map(lambda o: rep.get(o))
    contam = set(df[df.dup_cluster.notna() & (df.max_c_vs_read >= T_NEAR)].dup_cluster)   # cluster-level contamination
    df["cluster_touches_read"] = df.dup_cluster.isin(contam)
    # source cluster for statistics: UCR archive source token; WSD: content-dup cluster (no provenance names)
    df["stat_cluster"] = df.apply(lambda r: ("UCR:" + r.ucr_source) if (r.family == "UCR" and r.ucr_source) else ("C:" + str(r.dup_cluster)), axis=1)
    read_sources = set(df[(df.family == "UCR") & df.oid.map(is_read)].ucr_source.dropna())
    df["same_source_as_read"] = df.apply(lambda r: bool(r.family == "UCR" and r.ucr_source in read_sources), axis=1)
    def status(r):
        if r.split == "EVA": return "READ_EVA"
        if r.read_e_expand_X: return "EXCLUDED_READ"
        if r.split == "TUNING": return "EXCLUDED_TUNING_MODEL_SELECTION"
        if r.split == "UNLISTED": return "EXCLUDED_UNLISTED"
        if r.touched_on_disk: return "EXCLUDED_TOUCHED_ON_DISK"
        if r.n_nonfinite or r.const: return "EXCLUDED_NONFINITE_OR_CONST"
        if r["T"] < W: return "EXCLUDED_SHORT"
        if r.max_c_vs_read >= T_NEAR or r.cluster_touches_read: return "EXCLUDED_NEAR_DUP_OF_READ"
        if r.dup_cluster != r.oid: return "EXCLUDED_NEAR_DUP_WITHIN_CANDIDATES"
        return "ELIGIBLE"
    df["status"] = df.apply(status, axis=1)
    df["strict_eligible"] = (df.status == "ELIGIBLE") & ~df.same_source_as_read
    df["eligible_sens_t001"] = (df.status == "ELIGIBLE") & (df.max_c_vs_read < T_SENS) & (df.max_c_vs_cand < T_SENS)
    # private map + committed table
    df[["oid", "_b"]].rename(columns={"_b": "basename"}).to_csv(os.path.join(priv, "oid_to_basename.csv"), index=False)
    cols = ["oid", "family", "src_id", "domain", "split", "read_e_expand_X", "touched_on_disk", "T", "tr", "n_windows", "n_nonfinite", "const",
            "n_shingles", "ucr_source", "ucr_tr_match", "max_c_vs_read", "max_c_vs_cand", "dup_cluster", "cluster_touches_read", "stat_cluster", "same_source_as_read",
            "status", "strict_eligible", "eligible_sens_t001", "sha_raw"]
    df[cols].sort_values(["family", "src_id"]).to_csv(os.path.join(out, "p0_eligibility.csv"), index=False)
    P.to_csv(os.path.join(out, "p0_containment_pairs.csv"), index=False)
    summ = {"params": dict(W=W, S=S, K_SHINGLE=K_SHINGLE, MOD=MOD, MIN_DISTINCT=MIN_DISTINCT, T_NEAR=T_NEAR, T_SENS=T_SENS, MIN_CLUSTERS=MIN_CLUSTERS),
            "zip_sha256": sha(open(zp, "rb").read()), "ucr_central_directory": ucr_info,
            "private_map_sha256": sha(open(os.path.join(priv, "oid_to_basename.csv"), "rb").read()),
            "e_expand_X_n": len(xread), "smoke": smoke, "family": {}}
    for fam in FAMS:
        d = df[df.family == fam]; e = d[d.status == "ELIGIBLE"]; s = d[d.strict_eligible]
        summ["family"][fam] = dict(n_all=len(d), status=d.status.value_counts().to_dict(),
            n_eligible=len(e), n_eligible_clusters=int(e.stat_cluster.nunique()), n_strict=len(s), n_strict_clusters=int(s.stat_cluster.nunique()),
            n_eligible_sens_t001=int(d.eligible_sens_t001.sum()),
            encodes_eligible=int(e.n_windows.sum()), T_eligible=dict(min=int(e["T"].min()) if len(e) else 0, median=float(e["T"].median()) if len(e) else 0, max=int(e["T"].max()) if len(e) else 0),
            ucr_tr_match_rate=(float(d.ucr_tr_match.dropna().astype(bool).mean()) if fam == "UCR" and d.ucr_tr_match.notna().any() else None),
            verdict=("FAMILY_USABLE" if e.stat_cluster.nunique() >= MIN_CLUSTERS else "FAMILY_UNDERPOWERED"))
    json.dump(summ, open(os.path.join(out, "p0_summary.json"), "w"), indent=1, default=str)
    print(json.dumps({f: {k: v for k, v in summ["family"][f].items() if k in ("n_all", "status", "n_eligible", "n_eligible_clusters", "n_strict", "verdict")} for f in FAMS}, default=str))
    print("ucr_cd", ucr_info["n_names"], ucr_info["n_parsed"], "pairs>=T_SENS", len(P))

if __name__ == "__main__":
    main()
