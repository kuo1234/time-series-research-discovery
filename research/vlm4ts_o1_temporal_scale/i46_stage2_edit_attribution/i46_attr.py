"""Issue #46 — VLM4TS Stage 2 interval-edit attribution and safe fallback (zero-model-call counterfactual replay of PR #45).

Inputs (read-only): the PR #45 directory i44_stage2_paper_protocol/ at e32457c (requests.json, manifest.csv,
responses_local/*.json, responses_nim/*.json, i44_stage2.py parse()/schema(), results_*/i44_series_alpha_variant.csv).
Hard limits: 0 VLM / API / ollama generations, 0 ViT/CLIP encodes, 0 training, 0 downloads.

Modes
  preflight <I44> <OUT>        label-free: source hashes, 12x3x2 manifest, 4-way response taxonomy, index checks
  ledger    <I44> <OUT>        label-free: overlap-graph edit ledger + policy predictions (sealed BEFORE any GT)
  parity    <RUN> <I44> <OUT>  kuo, GT: re-run the UNCHANGED i44_stage2.evaluate on staged copies, compare to committed CSVs
  eval      <RUN> <I44> <OUT>  kuo, GT: policy metrics, ledger x GT attribution, paired boundary quality
GT is read ONLY in parity/eval. Matching never sees GT, event hits, F1 or confidence filtering results.
"""
import hashlib, json, pathlib, shutil, sys
import numpy as np, pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
ALPHAS = ["0.1", "0.01", "0.001"]
ARMS = {"LOCAL_Q4": "responses_local", "NIM": "responses_nim"}          # LOCAL_Q4 primary, NIM secondary
VALID = ("VALID", "VALID_EXTRA_KEYS")                                    # = #45 schema_invalid complement
I44_COMMIT = "e32457c72d04f522559658e65203c1faf6e26b93"
SIMPLE = ("KEEP", "BOUNDARY_EDIT", "DELETE", "ADD")
POLICIES = ["S1_ONLY", "FULL_RAW", "FULL_PAPER_CONF_STRICT", "FULL_PAPER_CONF_LENIENT", "SAFE_FALLBACK_RAW",
            "SAFE_FALLBACK_CONF", "DELETE_ONLY", "ADD_ONLY", "BOUNDARY_ONLY"]

def sha(b): return hashlib.sha256(b).hexdigest()
def fsha(p): return sha(pathlib.Path(p).read_bytes())
def ov(a, b): return not (a[1] < b[0] or b[1] < a[0])                  # 0-based inclusive; touching-but-disjoint = no overlap

def i44mod(I44):
    sys.path.insert(0, str(I44)); import i44_stage2 as m; return m

# ---------------------------------------------------------------- response classification (label-free)
def response_class(r, m):
    """(a) TRANSPORT_OR_HTTP_ERROR, (b) HTTP200_UNPARSEABLE, (c) PARSED_SCHEMA_INVALID, (d) SCHEMA_VALID."""
    raw = r.get("raw")
    res, how = m.parse(raw)
    if how == "NO_RESPONSE": return "A_TRANSPORT_OR_HTTP_ERROR", res, how, "NO_RESPONSE"
    sch = m.schema(res)
    if how in ("none", "invalid"): return "B_HTTP200_UNPARSEABLE", res, how, sch
    if sch not in VALID: return "C_PARSED_SCHEMA_INVALID", res, how, sch
    return "D_SCHEMA_VALID", res, how, sch

def clean_intervals(res, sch, T):
    """Identical to i44_stage2.evaluate cleaning. Returns [(id, (s,e), conf)] in response order + flags."""
    ii = res.get("interval_index") if isinstance(res, dict) and isinstance(res.get("interval_index"), list) else []
    cf = res.get("confidence") if isinstance(res, dict) else None
    conf_ok = sch in ("VALID", "VALID_EXTRA_KEYS", "MISSING_abnormal_description")
    fl = dict(n_raw=len(ii), n_bad_type=0, n_swapped=0, n_out_of_range=0, n_clipped=0)
    out = []
    for k, x in enumerate(ii):
        if not (isinstance(x, (list, tuple)) and len(x) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in x)):
            fl["n_bad_type"] += 1; continue
        s_, e_ = int(round(x[0])), int(round(x[1]))
        if s_ > e_: fl["n_swapped"] += 1; continue
        if e_ < 0 or s_ > T - 1: fl["n_out_of_range"] += 1; continue
        if s_ < 0 or e_ > T - 1: fl["n_clipped"] += 1; s_, e_ = max(0, s_), min(T - 1, e_)
        out.append((f"V{k}", (s_, e_), cf[k] if conf_ok else None))
    return out, fl, conf_ok

# ---------------------------------------------------------------- matching (label-free, order-insensitive)
def match(S, V):
    """S: list of (s,e) Stage-1 intervals. V: list of (id,(s,e),conf). Bipartite overlap graph S<->V;
    exact-duplicate V intervals are joined to each other (duplicate = ambiguity). Returns list of component dicts,
    sorted by (min start, min end, type) so the output does not depend on input order."""
    S = sorted(set(map(tuple, S)))
    assert len(S) == len(set(S))
    sid = [f"S{i}" for i in range(len(S))]
    nodes = [("S", sid[i], S[i], None) for i in range(len(S))] + [("V", v[0], tuple(v[1]), v[2]) for v in V]
    par = list(range(len(nodes)))
    def find(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    def uni(a, b): par[find(a)] = find(b)
    for i, a in enumerate(nodes):
        for j in range(i + 1, len(nodes)):
            b = nodes[j]
            if a[0] != b[0] and ov(a[2], b[2]): uni(i, j)
            elif a[0] == "V" and b[0] == "V" and a[2] == b[2]: uni(i, j)
    groups = {}
    for i in range(len(nodes)): groups.setdefault(find(i), []).append(nodes[i])
    comps = []
    for g in groups.values():
        s = sorted([n for n in g if n[0] == "S"], key=lambda n: n[2]); v = sorted([n for n in g if n[0] == "V"], key=lambda n: (n[2], n[1]))
        dup = len({n[2] for n in v}) < len(v)
        if dup: typ, sub = "COMPLEX", "DUPLICATE"
        elif len(s) == 1 and not v: typ, sub = "DELETE", ""
        elif not s and len(v) == 1: typ, sub = "ADD", ""
        elif len(s) == 1 and len(v) == 1: typ, sub = ("KEEP", "") if s[0][2] == v[0][2] else ("BOUNDARY_EDIT", "")
        elif len(s) == 1: typ, sub = "SPLIT", f"1->{len(v)}"
        elif len(v) == 1: typ, sub = "MERGE", f"{len(s)}->1"
        else: typ, sub = "COMPLEX", f"{len(s)}->{len(v)}"
        c = dict(type=typ, subtype=sub, s_ids=[n[1] for n in s], s_iv=[list(n[2]) for n in s],
                 v_ids=[n[1] for n in v], v_iv=[list(n[2]) for n in v], v_conf=[n[3] for n in v])
        if typ == "BOUNDARY_EDIT":
            (a0, a1), (b0, b1) = s[0][2], v[0][2]
            inter = max(0, min(a1, b1) - max(a0, b0) + 1); uni_ = max(a1, b1) - min(a0, b0) + 1
            c.update(d_start=b0 - a0, d_end=b1 - a1, len_s=a1 - a0 + 1, len_v=b1 - b0 + 1, iou_sv=inter / uni_)
        comps.append(c)
    key = lambda c: (min([x[0] for x in c["s_iv"] + c["v_iv"]]), min([x[1] for x in c["s_iv"] + c["v_iv"]]), c["type"])
    return sorted(comps, key=key)

def apply_policy(policy, S, comps):
    S = sorted(set(map(tuple, S)))
    if policy == "DELETE_ONLY":
        drop = {tuple(c["s_iv"][0]) for c in comps if c["type"] == "DELETE"}; return sorted(p for p in S if p not in drop)
    if policy == "ADD_ONLY":
        return sorted(set(S) | {tuple(c["v_iv"][0]) for c in comps if c["type"] == "ADD"})
    if policy == "BOUNDARY_ONLY":
        rep = {tuple(c["s_iv"][0]): tuple(c["v_iv"][0]) for c in comps if c["type"] == "BOUNDARY_EDIT"}
        return sorted(set(rep.get(p, p) for p in S))
    raise ValueError(policy)

def policies_for(S, rclass, Vc, conf_ok, comps):
    """All policy predictions for one (arm, series, alpha). Type policies are defined only on schema-valid responses;
    otherwise they return Stage 1 unchanged (so SAFE_+_TYPE == type policy by construction)."""
    S = sorted(set(map(tuple, S))); raw = sorted(set(p for _, p, _ in Vc))
    strict = sorted(set(p for _, p, c in Vc if c in (2, 3))) if conf_ok else []
    lenient = sorted(set(p for _, p, c in Vc if c in (2, 3))) if conf_ok else raw
    ok = rclass == "D_SCHEMA_VALID"
    P = {"S1_ONLY": S, "FULL_RAW": raw, "FULL_PAPER_CONF_STRICT": strict, "FULL_PAPER_CONF_LENIENT": lenient,
         "SAFE_FALLBACK_RAW": raw if ok else S, "SAFE_FALLBACK_CONF": strict if ok else S}
    for t in ("DELETE_ONLY", "ADD_ONLY", "BOUNDARY_ONLY"):
        P[t] = apply_policy(t, S, comps) if ok else S
    return {k: [list(x) for x in v] for k, v in P.items()}

def load_requests(I44):
    R = json.load(open(I44 / "prep" / "requests.json"))["requests"]
    man = pd.read_csv(I44 / "prep" / "manifest.csv").set_index("series")
    return R, man

# ---------------------------------------------------------------- preflight (label-free)
def preflight(I44, OUT):
    OUT.mkdir(parents=True, exist_ok=True); m = i44mod(I44); R, man = load_requests(I44)
    sums = {}
    for line in (I44 / "SHA256SUMS").read_text().splitlines():
        h, p = line.split(None, 1); sums[p.strip().lstrip("./")] = h
    checked = {}
    for p in ["prep/requests.json", "prep/manifest.csv", "prep/parity.json", "i44_stage2.py", "ec_sets.py", "g1_pilot_metrics.py",
              "i44_two_arm_aggregate.csv", "i44_per_series_compact.csv"]:
        checked[p] = dict(sha256=fsha(I44 / p), matches_SHA256SUMS=sums.get(p) == fsha(I44 / p))
    for d in ("results_local", "results_nim"):
        for f in sorted((I44 / d).glob("*.csv")): checked[f"{d}/{f.name}"] = dict(sha256=fsha(f), matches_SHA256SUMS=sums.get(f"{d}/{f.name}") == fsha(f))
    rows = []
    for arm, d in ARMS.items():
        for q in R:
            fn = I44 / d / (q["id"].replace("|", "__") + ".json"); r = json.load(open(fn))
            T = int(man.loc[q["series"], "T"]); rc, res, how, sch = response_class(r, m)
            Vc, fl, conf_ok = clean_intervals(res, sch, T)
            cf = res.get("confidence") if isinstance(res, dict) else None
            ivs = [p for _, p, _ in Vc]
            rows.append(dict(arm=arm, id=q["id"], series=q["series"], set=q["set"], role=q["role"], alpha=q["alpha"], T=T,
                             n_stage1=len(q["stage1"]), stage1_empty=len(q["stage1"]) == 0,
                             stage1_sorted_disjoint=all(q["stage1"][i][1] < q["stage1"][i + 1][0] for i in range(len(q["stage1"]) - 1)),
                             stage1_in_range=all(0 <= s <= e <= T - 1 for s, e in q["stage1"]),
                             stage1_source=q["stage1_source"], prompt_sha=q["prompt_sha"], image_sha=q["image_sha"],
                             resp_prompt_sha_match=r.get("prompt_sha") == q["prompt_sha"], resp_image_sha_match=r.get("image_sha") == q["image_sha"],
                             response_file_sha=fsha(fn), response_file_sha_in_SHA256SUMS=sums.get(f"{d}/{fn.name}") == fsha(fn),
                             http_class=r.get("http_class"), http_status=r.get("http_status"), parse=how, schema=sch, response_class=rc,
                             conf_len=len(cf) if isinstance(cf, list) else None, conf_len_match=(isinstance(cf, list) and len(cf) == fl["n_raw"]),
                             **fl, n_clean=len(Vc), n_exact_dup=len(ivs) - len(set(ivs)),
                             n_vlm_self_overlap=sum(ov(a, b) for i, a in enumerate(ivs) for b in ivs[i + 1:] if a != b),
                             vlm_empty_list=(rc == "D_SCHEMA_VALID" and fl["n_raw"] == 0)))
    P = pd.DataFrame(rows); P.to_csv(OUT / "preflight_manifest.csv", index=False)
    tax = P.groupby(["arm", "response_class"]).size().unstack(fill_value=0)
    info = dict(i44_commit=I44_COMMIT, files=checked, all_source_hashes_match=all(v["matches_SHA256SUMS"] for v in checked.values()),
                n_cells=len(P), cells_per_arm=P.groupby("arm").size().to_dict(),
                all_response_sha_in_SHA256SUMS=bool(P.response_file_sha_in_SHA256SUMS.all()),
                all_prompt_sha_match=bool(P.resp_prompt_sha_match.all()), all_image_sha_match=bool(P.resp_image_sha_match.all()),
                stage1_all_sorted_disjoint=bool(P.stage1_sorted_disjoint.all()), stage1_all_in_range=bool(P.stage1_in_range.all()),
                stage1_empty_cells=P[P.arm == "LOCAL_Q4"].query("stage1_empty").id.tolist(),
                stage1_variant="ORIG+causal (PR #45 requests.json; #43 FIXED not used)",
                taxonomy={a: tax.loc[a].to_dict() for a in tax.index},
                schema_valid_with_empty_list=P.query("vlm_empty_list")[["arm", "id"]].values.tolist(),
                index_flags=P.groupby("arm")[["n_bad_type", "n_swapped", "n_out_of_range", "n_clipped", "n_exact_dup", "n_vlm_self_overlap"]].sum().to_dict(),
                conf_len_mismatch_in_valid=int(((P.response_class == "D_SCHEMA_VALID") & ~P.conf_len_match).sum()))
    json.dump(info, open(OUT / "preflight.json", "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in info.items() if k != "files"}, indent=1, default=str))

# ---------------------------------------------------------------- ledger + policy predictions (label-free)
def ledger(I44, OUT):
    OUT.mkdir(parents=True, exist_ok=True); m = i44mod(I44); R, man = load_requests(I44)
    L, PP = [], []
    for arm, d in ARMS.items():
        for q in R:
            fn = I44 / d / (q["id"].replace("|", "__") + ".json"); r = json.load(open(fn)); rh = fsha(fn)[:16]
            T = int(man.loc[q["series"], "T"]); rc, res, how, sch = response_class(r, m)
            Vc, fl, conf_ok = clean_intervals(res, sch, T); S = [tuple(x) for x in q["stage1"]]
            base = dict(arm=arm, series=q["series"], set=q["set"], role=q["role"], alpha=q["alpha"], response_sha16=rh,
                        response_class=rc, schema_valid=rc == "D_SCHEMA_VALID", n_stage1=len(S), n_vlm=len(Vc))
            comps = match(S, Vc) if rc == "D_SCHEMA_VALID" else []
            if rc != "D_SCHEMA_VALID":       # failures never generate edit operations
                if S:
                    for i, s in enumerate(sorted(set(S))):
                        L.append(dict(base, comp=i, type="UNEVALUABLE_RESPONSE", subtype=rc, s_ids=json.dumps([f"S{i}"]), s_iv=json.dumps([list(s)]),
                                      v_ids="[]", v_iv="[]", v_conf="[]"))
                else:
                    L.append(dict(base, comp=0, type="UNEVALUABLE_RESPONSE", subtype=rc, s_ids="[]", s_iv="[]", v_ids="[]", v_iv="[]", v_conf="[]"))
            elif not comps:
                L.append(dict(base, comp=0, type="NO_INTERVALS_BOTH_EMPTY", subtype="", s_ids="[]", s_iv="[]", v_ids="[]", v_iv="[]", v_conf="[]"))
            for k, c in enumerate(comps):
                L.append(dict(base, comp=k, **{x: (json.dumps(c[x]) if isinstance(c[x], list) else c[x]) for x in c}))
            pol = policies_for(S, rc, Vc, conf_ok, comps)
            PP.append(dict(arm=arm, id=q["id"], series=q["series"], alpha=q["alpha"], response_class=rc, response_sha16=rh, policies=pol,
                           comps=comps))
    cols = ["arm", "series", "set", "role", "alpha", "response_sha16", "response_class", "schema_valid", "n_stage1", "n_vlm", "comp", "type", "subtype",
            "s_ids", "s_iv", "v_ids", "v_iv", "v_conf", "d_start", "d_end", "len_s", "len_v", "iou_sv"]
    D = pd.DataFrame(L).reindex(columns=cols); D.to_csv(OUT / "edit_ledger.csv", index=False)
    json.dump(PP, open(OUT / "policy_predictions.json", "w"), indent=0)
    summ = D[D.schema_valid].groupby(["arm", "type"]).size().unstack(fill_value=0)
    summ.to_csv(OUT / "edit_ledger_type_counts.csv")
    print(summ.to_string()); print("ledger rows", len(D), "| ledger sha256", fsha(OUT / "edit_ledger.csv"), "| predictions sha256", fsha(OUT / "policy_predictions.json"))

# ---------------------------------------------------------------- GT side (kuo)
def gt_loader(RUN, I44):
    sys.path.insert(0, str(I44)); import ec_sets, g1_pilot_metrics as gp
    co = RUN / "VLM4TS"; eu, oc, _, _ = gp.setup(co, co); cache = {}
    def get(f, S):
        if f not in cache:
            data = ec_sets.data_dir(RUN, S); an = pd.read_csv(data / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(json.loads)))
            T, iv, _ = gp.labels(data, f, an); cache[f] = (T, [tuple(map(int, e)) for e in iv])
        return cache[f]
    return eu, oc, get

def score(eu, oc, iv, pred, T, s1):
    """Exactly the i44_stage2.evaluate metric block."""
    pred = sorted(set(map(tuple, pred))); s1 = sorted(set(map(tuple, s1))); rec = eu.make_window_eval_record(iv, pred)
    if iv and pred: _, ofp, ofn, otp = oc.contextual_confusion_matrix(iv, pred, start=0, end=T - 1, weighted=False)
    elif iv: ofp, ofn, otp = 0, len(iv), 0
    else: ofp, ofn, otp = len(pred), 0, 0
    hit = [any(ov(e, p) for p in pred) for e in iv]; hit1 = [any(ov(e, p) for p in s1) for e in iv]
    return dict(n_pred=len(pred), ev_hit=int(sum(hit)), new_recall=int(sum(h and not g for h, g in zip(hit, hit1))),
                lost_recall=int(sum(g and not h for h, g in zip(hit, hit1))), cand_fp=sum(1 for p in pred if not any(ov(e, p) for e in iv)),
                orion_tp=int(otp), orion_fp=int(ofp), orion_fn=int(ofn), repo_tp=int(rec["TP"]), repo_fp=int(rec["FP"]), repo_fn=int(rec["FN"]))

def parity(RUN, I44, OUT):
    """Re-run the UNCHANGED i44 evaluate() on staged copies (OUT/stage_<arm>/) and compare to the committed CSVs."""
    OUT.mkdir(parents=True, exist_ok=True); m = i44mod(I44); res = {}
    for arm, d in ARMS.items():
        st = OUT / f"stage_{arm}"; (st / "responses").mkdir(parents=True, exist_ok=True)
        shutil.copy(I44 / "prep" / "requests.json", st / "requests.json")
        for f in (I44 / d).glob("*.json"): shutil.copy(f, st / "responses" / f.name)
        m.evaluate(RUN, st)
        new = pd.read_csv(st / "i44_series_alpha_variant.csv"); old = pd.read_csv(I44 / ("results_local" if arm == "LOCAL_Q4" else "results_nim") / "i44_series_alpha_variant.csv")
        drop = ["wall_s", "prompt_tokens", "completion_tokens"]
        a, b = new.drop(columns=drop), old.drop(columns=drop)
        eq = a.shape == b.shape and (a.astype(str).values == b.astype(str).values).all()
        na = pd.read_csv(st / "i44_aggregate.csv"); oa = pd.read_csv(I44 / ("results_local" if arm == "LOCAL_Q4" else "results_nim") / "i44_aggregate.csv")
        cnt = [c for c in oa.columns if c in ("orion_tp", "orion_fp", "orion_fn", "ev_hit", "n_pred", "cand_fp")]
        eqa = na.shape == oa.shape and (na[cnt].values == oa[cnt].values).all() and np.allclose(na.orion_F1.fillna(-1), oa.orion_F1.fillna(-1)) and np.allclose(na.repo_F1.fillna(-1), oa.repo_F1.fillna(-1))
        res[arm] = dict(series_alpha_variant_rows=len(new), series_alpha_variant_equal=bool(eq), aggregate_rows=len(na), aggregate_counts_F1_equal=bool(eqa))
    res["ATTRIBUTION_PREFLIGHT"] = "PASS" if all(v["series_alpha_variant_equal"] and v["aggregate_counts_F1_equal"] for v in res.values()) else "ATTRIBUTION_PREFLIGHT_BLOCKED"
    json.dump(res, open(OUT / "parity_i44_rerun.json", "w"), indent=1); print(json.dumps(res, indent=1))

def evaluate(RUN, I44, OUT):
    OUT.mkdir(parents=True, exist_ok=True); eu, oc, get = gt_loader(RUN, I44)
    PP = json.load(open(HERE / "policy_predictions.json")); R, _ = load_requests(I44); Q = {q["id"]: q for q in R}
    rows, crow, brow = [], [], []
    for p in PP:
        q = Q[p["id"]]; T, iv = get(q["series"], q["set"]); S = p["policies"]["S1_ONLY"]
        base = dict(arm=p["arm"], series=q["series"], set=q["set"], role=q["role"], alpha=q["alpha"], T=T, events=len(iv), response_class=p["response_class"])
        for pol, pred in p["policies"].items():
            rows.append(dict(base, policy=pol, **score(eu, oc, iv, pred, T, S)))
        Sset = [tuple(x) for x in S]
        for k, c in enumerate(p["comps"]):
            ev = lambda x: [j for j, e in enumerate(iv) if ov(e, x)]
            r = dict(base, comp=k, type=c["type"], subtype=c["subtype"], s_iv=json.dumps(c["s_iv"]), v_iv=json.dumps(c["v_iv"]), v_conf=json.dumps(c["v_conf"]))
            sev = sorted({j for x in c["s_iv"] for j in ev(x)}); vev = sorted({j for x in c["v_iv"] for j in ev(x)})
            other_s = [x for x in Sset if list(x) not in c["s_iv"]]
            cov_other = lambda j: any(ov(iv[j], x) for x in other_s)
            r.update(s_tp=int(len(sev) > 0), v_tp=int(len(vev) > 0), s_events=json.dumps(sev), v_events=json.dumps(vev),
                     events_only_this_s=sum(1 for j in sev if not cov_other(j)),                    # recall lost if this comp's S were removed
                     events_new_vs_s1=sum(1 for j in vev if not any(ov(iv[j], x) for x in Sset)))   # recall genuinely new vs ALL Stage 1
            crow.append(r)
            if c["type"] == "BOUNDARY_EDIT":
                (a0, a1), (b0, b1) = c["s_iv"][0], c["v_iv"][0]
                b = dict(base, comp=k, s=json.dumps([a0, a1]), v=json.dumps([b0, b1]), d_start=b0 - a0, d_end=b1 - a1, len_s=a1 - a0 + 1, len_v=b1 - b0 + 1,
                         v_conf=c["v_conf"][0], s_events=json.dumps(sev), v_events=json.dumps(vev))
                if len(sev) == 1 and sev == vev:
                    e0, e1 = iv[sev[0]]; iou = lambda x0, x1: max(0, min(x1, e1) - max(x0, e0) + 1) / (max(x1, e1) - min(x0, e0) + 1)
                    b.update(pair="SAME_SINGLE_EVENT", ev=json.dumps([e0, e1]), ev_len=e1 - e0 + 1, err_start_s=a0 - e0, err_start_v=b0 - e0, err_end_s=a1 - e1, err_end_v=b1 - e1,
                             abs_err_s=abs(a0 - e0) + abs(a1 - e1), abs_err_v=abs(b0 - e0) + abs(b1 - e1), iou_s=iou(a0, a1), iou_v=iou(b0, b1),
                             contains_s=int(a0 <= e0 and e1 <= a1), contains_v=int(b0 <= e0 and e1 <= b1))
                    b["direction"] = "TOWARD" if b["abs_err_v"] < b["abs_err_s"] else ("AWAY" if b["abs_err_v"] > b["abs_err_s"] else "SAME_ABS_ERR")
                elif not sev and not vev: b.update(pair="FP_TO_FP")
                elif sev and not vev: b.update(pair="HIT_LOST")
                elif vev and not sev: b.update(pair="HIT_GAINED")
                else: b.update(pair="MULTI_OR_SWITCHED_EVENT")
                brow.append(b)
    D = pd.DataFrame(rows); D.to_csv(OUT / "i46_series_alpha_policy.csv", index=False)
    C = pd.DataFrame(crow); C.to_csv(OUT / "i46_ledger_gt_attribution.csv", index=False)
    B = pd.DataFrame(brow); B.to_csv(OUT / "i46_boundary_quality.csv", index=False)
    # parity of S1_ONLY / FULL_RAW / CONF vs committed #45 rows
    par = {}
    vmap = {"S1_ONLY": "STAGE1", "FULL_RAW": "RAW", "FULL_PAPER_CONF_STRICT": "CONF_STRICT", "FULL_PAPER_CONF_LENIENT": "CONF_LENIENT"}
    k = ["n_pred", "ev_hit", "new_recall", "lost_recall", "cand_fp", "orion_tp", "orion_fp", "orion_fn", "repo_tp", "repo_fp", "repo_fn"]
    for arm, d in (("LOCAL_Q4", "results_local"), ("NIM", "results_nim")):
        old = pd.read_csv(I44 / d / "i44_series_alpha_variant.csv"); old["alpha"] = old.alpha.astype(str)
        mm = 0
        for pol, v in vmap.items():
            a = D[(D.arm == arm) & (D.policy == pol)].assign(alpha=lambda x: x.alpha.astype(str)).set_index(["series", "alpha"])[k].sort_index()
            b = old[old.variant == v].set_index(["series", "alpha"])[k].sort_index()
            b.index = b.index.set_levels([b.index.levels[0], b.index.levels[1].astype(str)])
            mm += int((a.values != b.loc[a.index].values).any(axis=1).sum())
        par[arm] = dict(mismatched_rows=mm)
    json.dump(par, open(OUT / "parity_policy_vs_i44.json", "w"), indent=1); print("parity", par)
    # pooled per group
    D["grp"] = np.where(D.role == "point_anomaly", "A3_point", np.where(D.role == "normal_control_declared", "NORMAL_CONTROL", "NAB_long"))
    f1 = lambda tp, fp, fn: 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")
    out = []
    for grp, G in list(D.groupby("grp")) + [("ALL_ANOMALOUS", D[D.grp != "NORMAL_CONTROL"])]:
        for (arm, pol, a), H in G.groupby(["arm", "policy", "alpha"]):
            s = H.sum(numeric_only=True)
            s1 = D[(D.arm == arm) & (D.policy == "S1_ONLY") & (D.alpha == a) & D.series.isin(H.series)].set_index("series")
            h = H.set_index("series")
            o = lambda X: X.apply(lambda r: f1(r.orion_tp, r.orion_fp, r.orion_fn), axis=1)
            dser = (o(h) - o(s1.loc[h.index])) if grp != "NORMAL_CONTROL" else -(h.orion_fp - s1.loc[h.index].orion_fp)
            out.append(dict(grp=grp, arm=arm, policy=pol, alpha=a, series=len(H), events=int(s.events), ev_hit=int(s.ev_hit), n_pred=int(s.n_pred),
                            cand_fp=int(s.cand_fp), orion_tp=int(s.orion_tp), orion_fp=int(s.orion_fp), orion_fn=int(s.orion_fn),
                            orion_P=s.orion_tp / (s.orion_tp + s.orion_fp) if s.orion_tp + s.orion_fp else float("nan"),
                            orion_R=s.orion_tp / (s.orion_tp + s.orion_fn) if s.orion_tp + s.orion_fn else float("nan"),
                            orion_F1=f1(s.orion_tp, s.orion_fp, s.orion_fn), repo_F1=f1(s.repo_tp, s.repo_fp, s.repo_fn),
                            new_recall=int(s.new_recall), lost_recall=int(s.lost_recall),
                            series_better_vs_s1=int((dser > 1e-12).sum()), series_worse_vs_s1=int((dser < -1e-12).sum()), series_same_vs_s1=int((dser.abs() <= 1e-12).sum())))
    A = pd.DataFrame(out); A.round(4).to_csv(OUT / "i46_policy_aggregate.csv", index=False)
    # ledger x GT summary per arm/type
    if len(C):
        T2 = C.groupby(["arm", "type"]).agg(n=("comp", "size"), s_tp=("s_tp", "sum"), v_tp=("v_tp", "sum"), events_only_this_s=("events_only_this_s", "sum"),
                                            events_new_vs_s1=("events_new_vs_s1", "sum")).reset_index()
        T2.to_csv(OUT / "i46_ledger_gt_type_summary.csv", index=False); print(T2.to_string())
    print(A[A.grp.isin(["A3_point", "NAB_long", "NORMAL_CONTROL"])][["grp", "arm", "policy", "alpha", "orion_tp", "orion_fp", "orion_fn", "orion_F1", "repo_F1",
                                                                     "new_recall", "lost_recall", "series_better_vs_s1", "series_worse_vs_s1"]].round(3).to_string())

if __name__ == "__main__":
    md = sys.argv[1]; P = pathlib.Path
    if md == "preflight": preflight(P(sys.argv[2]), P(sys.argv[3]))
    elif md == "ledger": ledger(P(sys.argv[2]), P(sys.argv[3]))
    elif md == "parity": parity(P(sys.argv[2]), P(sys.argv[3]), P(sys.argv[4]))
    elif md == "eval": evaluate(P(sys.argv[2]), P(sys.argv[3]), P(sys.argv[4]))
