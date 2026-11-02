"""Issue #44 — VLM4TS Stage 2 rebuilt on the PAPER protocol (arXiv 2506.06836 appendix prompt + main-text confidence=1
discard), with a FREE NVIDIA-hosted VLM as a declared substitute for GPT-4o (PAPER_PROTOCOL_REPRODUCTION_WITH_SUBSTITUTE_MODEL).
Stage 1 = ORIG+causal (author system as released, 0be0fc5), alpha in (0.1, 0.01, 0.001) = run_VLM4TS.sh order.
One call per (series, alpha): ONE full-series raw plot (upstream plot_time_series_with_anomalies, no GT/no candidates)
+ paper prompt + the upstream candidate line. No crops, no CoT, no few-shot, no prompt tuning.
Modes:
  prepare <RUN> <OUT>          (kuo)   label-free inputs, parity, requests.json (0 model calls)
  smoke   <OUT> <MODEL> <UPSRC> (local) 1 capability call on a synthetic label-free series (counts toward the cap)
  run     <OUT> <MODEL>        (local) the 36 frozen requests, fixed order, hard cap 40 generations incl. smoke
  eval    <RUN> <OUT>          (kuo)   parse / schema / RAW vs CONF-filtered / metrics (labels read ONLY here)
The API key is read from the environment (NVIDIA_API) and only sent in the Authorization header to
integrate.api.nvidia.com; it is never printed or written. Response headers are not stored.
"""
import ast, base64, hashlib, json, os, pathlib, re, shutil, sys, time, urllib.request, urllib.error
import numpy as np, pandas as pd

HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
ALPHAS = ["0.1", "0.01", "0.001"]                    # run_VLM4TS.sh alpha_list=(0.1 0.01 0.001); str(float) keys
ENDPOINT = "https://integrate.api.nvidia.com/v1/chat/completions"
DECODE = {"temperature": 1.0, "top_p": 1.0, "max_tokens": 2048, "stream": False}   # = OpenAI defaults (upstream sets none)
CAP = 40; SMOKE_CAP = 4; THROTTLE_S = 3.0
# Declared API deviation (decided after smokes 1-3, label-free): NIM constrained decoding to the paper's own 3-key schema.
# Prompt text, image and candidate line are unchanged. GPT-4o upstream had no output constraint.
GUIDED = os.environ.get("I44_GUIDED", "1") == "1"
PAPER_SCHEMA = {"type": "object", "properties": {
    "interval_index": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2}},
    "confidence": {"type": "array", "items": {"type": "integer", "minimum": 1, "maximum": 3}},
    "abnormal_description": {"type": "string"}},
    "required": ["interval_index", "confidence", "abnormal_description"], "additionalProperties": False}
PAPER_PROMPT_SHA = "94c70f4903cfb24eecb71841cd57e63f2ab7862343a947ae76a06425a15fec2b"

def sha(b): return hashlib.sha256(b).hexdigest()
def paper_prompt():
    p = (HERE / "paper_prompt.txt").read_text(encoding="utf-8")
    assert sha(p.encode()) == PAPER_PROMPT_SHA, "paper prompt hash mismatch"; return p
def vis_line(alpha, detected): return f"Vision-based model detected intervals (alpha={alpha}): {detected}"   # verbatim upstream

def upstream(src):
    """src = VLM4TS/src checkout (0be0fc5). Returns CODE base_prompt (AST, unmodified), plot fn, file hashes."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    s = (src / "models" / "VLM_inference.py").read_text(); main = [n for n in ast.parse(s).body if isinstance(n, ast.FunctionDef) and n.name == "main"][0]
    bp = [n.value.value for n in ast.walk(main) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "base_prompt"][0]
    vs = (src / "evaluation" / "visualization.py").read_text()
    fn = [n for n in ast.parse(vs).body if isinstance(n, ast.FunctionDef) and n.name == "plot_time_series_with_anomalies"][0]
    ns = {"np": np, "plt": plt, "pd": pd, "os": os}; exec(compile(ast.Module(body=[fn], type_ignores=[]), "visualization.py", "exec"), ns)
    return bp, ns["plot_time_series_with_anomalies"], sha(s.encode()), sha(vs.encode())

# ---------------------------------------------------------------- prepare (kuo, 0 calls)
def prepare(RUN, OUT):
    OUT.mkdir(parents=True, exist_ok=False); (OUT / "img").mkdir()
    I42 = RUN / "i42_stage2_pilot"; man42 = pd.read_csv(I42 / "work" / "manifest.csv")
    cands = json.load(open(I42 / "cands.json")); P = paper_prompt()
    code_bp, _, vh, vsh = upstream(RUN / "VLM4TS" / "src")
    rows, reqs, par = [], [], []
    for m in man42.itertuples():
        f, S = m.series, m.set
        src_img = I42 / "work" / "img" / f"{f}_timeseries_raw.png"; b = src_img.read_bytes()
        assert sha(b) == m.full_img_sha, f"image sha mismatch {f}"
        shutil.copy(src_img, OUT / "img" / src_img.name)
        pr = RUN / "VLM4TS" / "results" / m.dataset / f / f"{f}_vision_metrics_windowwise.json"
        pj = json.load(open(pr)) if pr.exists() else None
        for a in ALPHAS:
            rep = [list(map(int, x)) for x in cands[f"{S}/{f}"][f"ORIG|causal|{a}"]]
            if pj is not None:
                det = [list(map(int, x)) for x in pj[a]["detected_intervals"]]; source = "PHASE_R_UPSTREAM_JSON"
                par.append(dict(series=f, alpha=a, phase_r_vs_replay_equal=det == rep, n=len(det)))
            else:
                det = rep; source = "PR39_REPLAY_ORIG_CAUSAL"
                par.append(dict(series=f, alpha=a, phase_r_vs_replay_equal=None, n=len(det)))
            prompt = P + "\n" + vis_line(a, det)
            reqs.append(dict(id=f"{f}|{a}", series=f, set=S, dataset=m.dataset, role=m.role, alpha=a, stage1=det,
                             stage1_source=source, prompt=prompt, prompt_sha=sha(prompt.encode()),
                             code_prompt_sha=sha((code_bp + "\n" + vis_line(a, det)).encode()),
                             image=src_img.name, image_sha=m.full_img_sha))
        rows.append(dict(series=f, set=S, dataset=m.dataset, role=m.role, T=m.T, full_img_sha=m.full_img_sha,
                         stage1_source=reqs[-1]["stage1_source"], **{f"n_cand_{a}": len(r["stage1"]) for r in reqs[-3:] for a in [r["alpha"]]}))
    pd.DataFrame(rows).to_csv(OUT / "manifest.csv", index=False)
    json.dump({"requests": reqs, "order": list(range(len(reqs)))}, open(OUT / "requests.json", "w"), indent=1)
    info = dict(upstream_VLM_inference_sha=vh, upstream_visualization_sha=vsh, paper_prompt_sha=PAPER_PROMPT_SHA,
                n_requests=len(reqs), phase_r_replay_parity=par,
                phase_r_parity_all_equal=all(p["phase_r_vs_replay_equal"] for p in par if p["phase_r_vs_replay_equal"] is not None),
                n_phase_r=sum(p["phase_r_vs_replay_equal"] is not None for p in par), n_replay_only=sum(p["phase_r_vs_replay_equal"] is None for p in par),
                images_from_i42_sha_verified=True, gt_passed_to_renderer=False, empty_candidate_requests=sum(len(r["stage1"]) == 0 for r in reqs))
    json.dump(info, open(OUT / "parity.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k != "phase_r_replay_parity"}, indent=1)); print(pd.DataFrame(rows).to_string())

# ---------------------------------------------------------------- calls (local)
def counter(OUT, inc=False, kind="run"):
    p = OUT / "calls_used.json"; c = json.load(open(p)) if p.exists() else {"n": 0, "smoke": 0}
    if inc:
        if c["n"] >= CAP: raise SystemExit("CALL_CAP_REACHED")
        if kind == "smoke" and c["smoke"] >= SMOKE_CAP: raise SystemExit("SMOKE_CAP_REACHED")
        c["n"] += 1; c["smoke"] += kind == "smoke"; json.dump(c, open(p, "w"))
    return c

KEY_VARS = ["NVIDIA_API", "NVIDIA_API_1", "NVIDIA_API_2", "NVIDIA_API_3"]   # owner request: rotate keys (transport only)
def key_for(i):
    avail = [v for v in KEY_VARS if os.environ.get(v)]
    v = avail[i % len(avail)]; return v, os.environ[v]

def call(model, prompt, img_path, key_idx=0):
    key_var, key = key_for(key_idx); b64 = base64.b64encode(img_path.read_bytes()).decode()
    body = {"model": model, "messages": [{"role": "user", "content": [
        {"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]}], **DECODE}
    if GUIDED: body["nvext"] = {"guided_json": PAPER_SCHEMA}
    req = urllib.request.Request(ENDPOINT, data=json.dumps(body).encode(), method="POST",
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "Accept": "application/json"})
    t0 = time.time()
    try:
        r = json.load(urllib.request.urlopen(req, timeout=900)); st = 200
    except urllib.error.HTTPError as e:
        txt = e.read().decode(errors="ignore")[:300]; txt = re.sub(r"nvapi-[A-Za-z0-9_\-]+", "<redacted>", txt)
        return dict(raw=None, key_slot=KEY_VARS.index(key_var), http_status=e.code, http_class={401: "AUTH", 402: "PAYMENT", 403: "FORBIDDEN", 429: "RATE_LIMIT"}.get(e.code, f"HTTP_{e.code}"),
                    error=txt, wall_s=round(time.time() - t0, 2))
    except Exception as e:
        return dict(raw=None, key_slot=KEY_VARS.index(key_var), http_status=None, http_class="TRANSPORT", error=type(e).__name__, wall_s=round(time.time() - t0, 2))
    ch = r["choices"][0]
    return dict(raw=ch["message"].get("content"), finish_reason=ch.get("finish_reason"), http_status=st, http_class="OK", key_slot=KEY_VARS.index(key_var),
                model_returned=r.get("model"), usage=r.get("usage"), wall_s=round(time.time() - t0, 2), error=None)

def smoke(OUT, model, UPSRC):
    import matplotlib; matplotlib.use("Agg")
    OUT.mkdir(parents=True, exist_ok=True); d = OUT / "smoke"; d.mkdir(exist_ok=True)
    _, plotfn, _, _ = upstream(UPSRC)
    T = 600; t = np.arange(T); y = np.sin(2 * np.pi * t / 50); y[300] += 3.0; y[450:470] += 1.5   # synthetic, label-free
    base = d / "synthetic"
    plotfn(list(range(T)), y, aligned_anomaly_vector=None, anomaly_intervals=None, detection_intervals=None, file_name="synthetic",
           base_filename=str(base), show_labels=True, plot_indices=True, save_ts_with_window=False, dpi=100, max_width_px=1200, max_height_px=685)
    img = d / "synthetic_timeseries_raw.png"
    prompt = paper_prompt() + "\n" + vis_line("0.01", [[100, 112], [296, 305]])
    counter(OUT, True, "smoke"); r = call(model, prompt, img)
    r.update(model_requested=model, image_sha=sha(img.read_bytes()), prompt_sha=sha(prompt.encode()), decode=DECODE, guided_json=GUIDED)
    k = counter(OUT)["smoke"]; json.dump(r, open(d / f"smoke{k}_{model.replace('/', '_')}.json", "w"), indent=1)
    res, how = parse(r.get("raw")); print(json.dumps(dict(http=r["http_class"], parse=how, schema=schema(res), usage=r.get("usage"),
                                                         wall_s=r["wall_s"], finish=r.get("finish_reason"), raw=(r.get("raw") or "")[:600]), indent=1))

def run(OUT, model):
    R = json.load(open(OUT / "requests.json")); res = OUT / "responses"; res.mkdir(exist_ok=True)
    for i in R["order"]:
        q = R["requests"][i]; fn = res / (q["id"].replace("|", "__") + ".json")
        if fn.exists(): continue
        counter(OUT, True)
        r = call(model, q["prompt"], OUT / "img" / q["image"], key_idx=i)
        r.update(id=q["id"], order_pos=i, model_requested=model, prompt_sha=q["prompt_sha"], image_sha=q["image_sha"], decode=DECODE, guided_json=GUIDED,
                 t_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        json.dump(r, open(fn, "w"), indent=1)
        print(q["id"], r["http_class"], (r.get("usage") or {}).get("prompt_tokens"), (r.get("usage") or {}).get("completion_tokens"), r["wall_s"], flush=True)
        if r["http_class"] in ("AUTH", "PAYMENT", "FORBIDDEN", "RATE_LIMIT"):
            raise SystemExit(f"STOP_{r['http_class']}")           # no retry to evade limits / cap
        time.sleep(THROTTLE_S)
    print("calls_used", counter(OUT))

# ---------------------------------------------------------------- parse / schema (upstream parse logic)
def parse(raw):
    if raw is None: return None, "NO_RESPONSE"
    s = raw.strip()
    try: return json.loads(s), "json"
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", s, re.DOTALL)
        try: return (json.loads(m.group(0)), "regex") if m else ({}, "none")
        except json.JSONDecodeError: return {}, "invalid"

def schema(res):
    if not isinstance(res, dict): return "NO_OBJECT"
    ii, cf = res.get("interval_index"), res.get("confidence")
    if ii is None: return "MISSING_interval_index"
    if not isinstance(ii, list): return "BAD_interval_index"
    if cf is None: return "MISSING_confidence"
    if not isinstance(cf, list) or len(cf) != len(ii): return "CONF_LEN_MISMATCH"
    if not all(isinstance(c, int) and not isinstance(c, bool) and c in (1, 2, 3) for c in cf): return "CONF_BAD_VALUE"
    if not isinstance(res.get("abnormal_description"), str): return "MISSING_abnormal_description"
    extra = set(res) - {"interval_index", "confidence", "abnormal_description"}
    return "VALID_EXTRA_KEYS" if extra else "VALID"

# ---------------------------------------------------------------- eval (kuo; labels read only here)
def evaluate(RUN, OUT):
    import ec_sets, g1_pilot_metrics as gp
    co = RUN / "VLM4TS"; eu, oc, _, _ = gp.setup(co, co)
    R = json.load(open(OUT / "requests.json")); rows = []
    ov = lambda a, b: not (a[1] < b[0] or b[1] < a[0])
    for q in R["requests"]:
        f, S, a = q["series"], q["set"], q["alpha"]; data = ec_sets.data_dir(RUN, S)
        an = pd.read_csv(data / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(json.loads)))
        T, iv, _ = gp.labels(data, f, an); s1 = [tuple(x) for x in q["stage1"]]
        fn = OUT / "responses" / (q["id"].replace("|", "__") + ".json"); r = json.load(open(fn)) if fn.exists() else {"raw": None, "http_class": "NOT_CALLED"}
        res, how = parse(r.get("raw")); sch = schema(res) if how not in ("NO_RESPONSE",) else "NO_RESPONSE"
        ii = res.get("interval_index") if isinstance(res, dict) and isinstance(res.get("interval_index"), list) else []
        cf = res.get("confidence") if isinstance(res, dict) else None
        conf_ok = sch in ("VALID", "VALID_EXTRA_KEYS", "MISSING_abnormal_description")
        flags = dict(n_raw=len(ii), n_bad_type=0, n_swapped=0, n_out_of_range=0, n_clipped=0)
        raw_iv, conf_iv = [], []
        for k, x in enumerate(ii):
            if not (isinstance(x, (list, tuple)) and len(x) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in x)):
                flags["n_bad_type"] += 1; continue
            s_, e_ = int(round(x[0])), int(round(x[1]))
            if s_ > e_: flags["n_swapped"] += 1; continue
            if e_ < 0 or s_ > T - 1: flags["n_out_of_range"] += 1; continue
            if s_ < 0 or e_ > T - 1: flags["n_clipped"] += 1; s_, e_ = max(0, s_), min(T - 1, e_)
            raw_iv.append(((s_, e_), cf[k] if conf_ok else None))
        variants = {"STAGE1": s1, "RAW": [p for p, _ in raw_iv],
                    "CONF_STRICT": [p for p, c in raw_iv if c in (2, 3)] if conf_ok else [],   # schema-invalid -> nothing kept
                    "CONF_LENIENT": [p for p, c in raw_iv if c in (2, 3)] if conf_ok else [p for p, _ in raw_iv]}
        removed = [(p, c) for p, c in raw_iv if c == 1]
        base = dict(series=f, set=S, role=q["role"], alpha=a, T=T, events=len(iv), stage1_source=q["stage1_source"], http=r.get("http_class"),
                    parse=how, schema=sch, **flags, n_conf1_removed=len(removed),
                    conf1_removed_tp=sum(any(ov(e, p) for e in iv) for p, _ in removed),
                    conf_hist=json.dumps({c: sum(1 for _, x in raw_iv if x == c) for c in (1, 2, 3)}) if conf_ok else None,
                    has_description=isinstance(res, dict) and isinstance(res.get("abnormal_description"), str),
                    prompt_tokens=(r.get("usage") or {}).get("prompt_tokens", r.get("prompt_tokens")),   # NIM: usage{}; ollama: top level
                    completion_tokens=(r.get("usage") or {}).get("completion_tokens", r.get("completion_tokens")),
                    wall_s=r.get("wall_s"), finish=r.get("finish_reason"))
        for v, pred in variants.items():
            pred = sorted(set(pred)); rec = eu.make_window_eval_record(iv, pred)
            if iv and pred: _, ofp, ofn, otp = oc.contextual_confusion_matrix(iv, pred, start=0, end=T - 1, weighted=False)
            elif iv: ofp, ofn, otp = 0, len(iv), 0
            else: ofp, ofn, otp = len(pred), 0, 0
            hit = [any(ov(e, p) for p in pred) for e in iv]; hit1 = [any(ov(e, p) for p in s1) for e in iv]
            added = [p for p in pred if p not in s1]; deleted = [d for d in s1 if d not in pred]
            rows.append(dict(base, variant=v, n_pred=len(pred), echo_stage1=pred == sorted(set(s1)), kept=sum(p in s1 for p in pred),
                             n_deleted=len(deleted), deleted_tp=sum(any(ov(e, d) for e in iv) for d in deleted),
                             n_added=len(added), added_tp=sum(any(ov(e, p) for e in iv) for p in added),
                             n_edited_boundary=sum(1 for p in added if any(ov(p, d) for d in s1)),
                             ev_hit=int(sum(hit)), new_recall=int(sum(h and not g for h, g in zip(hit, hit1))),
                             lost_recall=int(sum(g and not h for h, g in zip(hit, hit1))),
                             cand_fp=sum(1 for p in pred if not any(ov(e, p) for e in iv)),
                             orion_tp=int(otp), orion_fp=int(ofp), orion_fn=int(ofn), repo_tp=int(rec["TP"]), repo_fp=int(rec["FP"]), repo_fn=int(rec["FN"])))
    D = pd.DataFrame(rows)
    for k in ("prompt_tokens", "completion_tokens", "wall_s"): D[k] = pd.to_numeric(D[k], errors="coerce")
    D.to_csv(OUT / "i44_series_alpha_variant.csv", index=False)
    D["grp"] = np.where(D.role == "point_anomaly", "A3_point", np.where(D.role == "normal_control_declared", "NORMAL_CONTROL", "NAB_long"))
    f1 = lambda tp, fp, fn: 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")
    out = []
    for grp, G in list(D.groupby("grp")) + [("ALL_ANOMALOUS", D[D.grp != "NORMAL_CONTROL"]), ("ALL12", D)]:
        for (v, a), H in G.groupby(["variant", "alpha"]):
            s = H.sum(numeric_only=True)
            out.append(dict(grp=grp, variant=v, alpha=a, series=H.series.nunique(), events=int(s.events), ev_hit=int(s.ev_hit), n_pred=int(s.n_pred),
                            cand_fp=int(s.cand_fp), orion_tp=int(s.orion_tp), orion_fp=int(s.orion_fp), orion_fn=int(s.orion_fn),
                            orion_P=s.orion_tp / (s.orion_tp + s.orion_fp) if s.orion_tp + s.orion_fp else float("nan"),
                            orion_R=s.orion_tp / (s.orion_tp + s.orion_fn) if s.orion_tp + s.orion_fn else float("nan"),
                            orion_F1=f1(s.orion_tp, s.orion_fp, s.orion_fn), repo_F1=f1(s.repo_tp, s.repo_fp, s.repo_fn),
                            kept=int(s.kept), deleted=int(s.n_deleted), deleted_tp=int(s.deleted_tp), added=int(s.n_added), added_tp=int(s.added_tp),
                            edited_boundary=int(s.n_edited_boundary), new_recall=int(s.new_recall), lost_recall=int(s.lost_recall), echo=int(s.echo_stage1),
                            conf1_removed=int(s.n_conf1_removed), conf1_removed_tp=int(s.conf1_removed_tp),
                            schema_invalid=int((~H.schema.isin(["VALID", "VALID_EXTRA_KEYS"])).sum()), parse_fail=int(H.parse.isin(["invalid", "none", "NO_RESPONSE"]).sum()),
                            prompt_tokens=s.prompt_tokens, completion_tokens=s.completion_tokens, wall_s=s.wall_s))
    A = pd.DataFrame(out); A.round(4).to_csv(OUT / "i44_aggregate.csv", index=False)
    # paper-rule F1-max: pooled repo pair-count F1 per alpha, max over the 3 alphas (TEST-LABEL-CHOSEN reference, not deployable)
    M = A.groupby(["grp", "variant"]).apply(lambda H: pd.Series(dict(repo_F1max=H.repo_F1.max(), argmax_alpha=H.loc[H.repo_F1.idxmax(), "alpha"],
                                                                     orion_F1max=H.orion_F1.max()))).reset_index()
    M.to_csv(OUT / "i44_f1max_paper_rule.csv", index=False)
    print(A[A.grp.isin(["A3_point", "NAB_long", "NORMAL_CONTROL", "ALL_ANOMALOUS"])][["grp", "variant", "alpha", "ev_hit", "events", "n_pred", "orion_tp", "orion_fp", "orion_fn", "orion_F1", "repo_F1", "added", "added_tp", "deleted", "deleted_tp", "conf1_removed", "echo", "schema_invalid"]].round(3).to_string())
    print(M.round(3).to_string())

if __name__ == "__main__":
    m = sys.argv[1]
    if m == "prepare": prepare(pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]))
    elif m == "smoke": smoke(pathlib.Path(sys.argv[2]), sys.argv[3], pathlib.Path(sys.argv[4]))
    elif m == "run": run(pathlib.Path(sys.argv[2]), sys.argv[3])
    elif m == "eval": evaluate(pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]))
