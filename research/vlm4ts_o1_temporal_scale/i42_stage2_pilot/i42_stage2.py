"""Issue #42 — Stage 2 (VLM) minimal pilot: B0 original vs B1 un-annotated zoom crops vs B2 index-aligned crops.
Fixed Stage 1 candidates (FIXED+causal, alpha=0.01) from the PR #39 replay; same model / decoding for all arms.
Everything runs on kuo; the VLM is a LOCAL ollama model (no paid API, no data leaves the host).
Modes:
  prepare <RUN> <CAND_JSON> <OUT>   label-free inputs: manifest, images, prompts, parity / mapping tests (0 model calls)
  smoke   <OUT>                     1 call on a synthetic label-free series (counts toward the 40-call cap)
  run     <OUT>                     the 36 manifest calls in a fixed shuffled order (hard cap 40 incl. smoke)
  eval    <RUN> <OUT>               parse + score against labels (labels are read ONLY here)
"""
import ast, base64, hashlib, io, json, os, pathlib, re, sys, time, urllib.request
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
MODEL = "mistral-small3.2:latest"; OLLAMA = "http://127.0.0.1:11434/api/chat"
OPTS = {"temperature": 0, "seed": 20261029, "num_ctx": 16384, "num_predict": 1024}
CAP = 40; ALPHA = "0.01"; ARM_SRC = "FIXED|causal|0.01"; K = 2; NORMAL_CONTROL = "ec2_cpu_utilization_c6585a"
B1_TXT = ("Additional images: the 2nd and following images are zoomed views of the same raw time series around the "
          "preliminary windows, in the order listed above.")
B2_TXT = (" In each zoomed view the x-axis shows the original 0-based time index of the full series, and red dashed "
          "lines mark the start and end index of that preliminary window.")

def sha(b): return hashlib.sha256(b).hexdigest()

def upstream(RUN):
    co = RUN / "VLM4TS" / "src"
    src = (co / "models" / "VLM_inference.py").read_text(); tree = ast.parse(src)
    main = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"][0]
    bp = [n.value.value for n in ast.walk(main) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "base_prompt"][0]
    vs = (co / "evaluation" / "visualization.py").read_text()
    fn = [n for n in ast.parse(vs).body if isinstance(n, ast.FunctionDef) and n.name == "plot_time_series_with_anomalies"][0]
    ns = {"np": np, "plt": plt, "pd": pd, "os": os}; exec(compile(ast.Module(body=[fn], type_ignores=[]), "visualization.py", "exec"), ns)
    return bp, ns["plot_time_series_with_anomalies"], sha(src.encode()), sha(vs.encode())

def crop_window(s, e, T):
    w = max(60, e - s + 1); return max(0, s - w), min(T - 1, e + w)

def render_crop(y, a, b, cand, annotate, path):
    fig, ax = plt.subplots(figsize=(6, 3), dpi=100); x = np.arange(a, b + 1); seg = y[a:b + 1]
    ax.plot(x, seg, color="black", lw=1.0); lo, hi = float(np.nanmin(seg)), float(np.nanmax(seg)); pad = 0.05 * ((hi - lo) or 1.0)
    ax.set_xlim(a - 0.5, b + 0.5); ax.set_ylim(lo - pad, hi + pad); ax.tick_params(labelsize=8)
    if annotate:
        ax.axvline(cand[0], color="#ff0000", ls="--", lw=1.2); ax.axvline(cand[1], color="#ff0000", ls="--", lw=1.2)
        ax.set_xlabel(f"original time index (zoom of [{a}, {b}]); window [{cand[0]}, {cand[1]}]", fontsize=8)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=8, integer=True))
    else:
        ax.set_xticks([]); ax.set_xlabel("zoomed view", fontsize=8)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.95, bottom=0.18)
    px = [float(ax.transData.transform((v, 0))[0]) for v in (cand[0], cand[1])] if annotate else None
    fig.savefig(path, dpi=100); plt.close(fig)
    return px

def red_columns(path):
    im = plt.imread(path)[:, :, :3]; m = (im[:, :, 0] > 0.9) & (im[:, :, 1] < 0.2) & (im[:, :, 2] < 0.2)
    cols = np.where(m.sum(0) > 20)[0]; return cols

def select(RUN):
    import ec_sets
    h = lambda f: sha(f"{f}|i42".encode())
    a3 = sorted([f for _, f in ec_sets.members(RUN, "A3")], key=h)[:8]
    nd = ec_sets.members(RUN, "NABDEV")
    art = sorted([f for d, f in nd if d == "artificialWithAnomaly"], key=h)[:1]; adx = sorted([f for d, f in nd if d == "realAdExchange"], key=h)[:1]
    nu = ec_sets.members(RUN, "NABU"); nub = sorted([f for d, f in nu if f != NORMAL_CONTROL], key=h)[:1]
    ds = {f: d for g in ("A3", "NABDEV", "NABU") for d, f in ec_sets.members(RUN, g)}
    sel = [("A3", f, "point_anomaly") for f in a3] + [("NABDEV", f, "long_event") for f in art + adx] + \
          [("NABU", f, "long_event") for f in nub] + [("NABU", NORMAL_CONTROL, "normal_control_declared")]
    return sel, ds

def prepare(RUN, CJ, OUT):
    import ec_sets
    OUT.mkdir(parents=True, exist_ok=False); (OUT / "img").mkdir(); cand = json.load(open(CJ))
    bp, plotfn, vh, vsh = upstream(RUN); sel, ds = select(RUN); rows, reqs, tests = [], [], []
    for S, f, role in sel:
        data = ec_sets.data_dir(RUN, S); df = pd.read_csv(data / f"{f}.csv"); y = df["value"].to_numpy(float); T = len(y)
        c = [list(map(int, x)) for x in cand[f"{S}/{f}"][ARM_SRC]]
        base = OUT / "img" / f
        plotfn(df["timestamp"].tolist(), y, aligned_anomaly_vector=None, anomaly_intervals=None, detection_intervals=None,
               file_name=f, base_filename=str(base), show_labels=True, plot_indices=True, save_ts_with_window=False,
               dpi=100, max_width_px=1200, max_height_px=685)          # anomaly_intervals=None: GT never reaches the renderer
        full = OUT / "img" / f"{f}_timeseries_raw.png"; fb = full.read_bytes()
        vis_line = f"Vision-based model detected intervals (alpha={ALPHA}): {c}"
        p0 = bp + "\n" + vis_line; crops = []
        for k, cc in enumerate(c[:K]):
            a, b = crop_window(cc[0], cc[1], T)
            p1 = OUT / "img" / f"{f}_crop{k}_B1.png"; p2 = OUT / "img" / f"{f}_crop{k}_B2.png"
            render_crop(y, a, b, cc, False, p1); px = render_crop(y, a, b, cc, True, p2)
            rc = red_columns(p2); ok = all(np.min(np.abs(rc - v)) <= 1.5 for v in px) if len(rc) else False
            tests.append(dict(series=f, crop=k, window=[a, b], cand=cc, expected_px=px, red_cols=rc.tolist()[:12], mapping_ok=bool(ok)))
            crops.append(dict(k=k, a=a, b=b, B1=p1.name, B2=p2.name, B1_sha=sha(p1.read_bytes()), B2_sha=sha(p2.read_bytes())))
        arms = {"B0": (p0, [full.name])}
        if crops:
            arms["B1"] = (p0 + "\n" + B1_TXT, [full.name] + [x["B1"] for x in crops])
            arms["B2"] = (p0 + "\n" + B1_TXT + B2_TXT, [full.name] + [x["B2"] for x in crops])
        else:  # no candidate -> no crop; B1/B2 receive exactly the B0 input (declared rule)
            arms["B1"] = arms["B0"]; arms["B2"] = arms["B0"]
        for arm, (txt, imgs) in arms.items():
            reqs.append(dict(id=f"{f}|{arm}", series=f, set=S, arm=arm, prompt=txt, images=imgs, prompt_sha=sha(txt.encode()),
                             images_sha=[sha((OUT / "img" / i).read_bytes()) for i in imgs]))
        rows.append(dict(series=f, set=S, dataset=ds[f], role=role, T=T, n_cand=len(c), n_crops=len(crops), cand_sha=sha(json.dumps(c).encode()),
                         full_img_sha=sha(fb), crops=json.dumps(crops), selection="sha256(name|i42) ascending; see select()",
                         previously_read=True))
    pd.DataFrame(rows).to_csv(OUT / "manifest.csv", index=False)
    order = np.random.default_rng(20261029).permutation(len(reqs)).tolist()
    json.dump({"requests": reqs, "order": order}, open(OUT / "requests.json", "w"), indent=1)
    par = {"upstream_VLM_inference_sha": vh, "upstream_visualization_sha": vsh, "B0_prompt_is_upstream_base_plus_vis_line": True,
           "same_candidates_all_arms": all(r["prompt"].startswith(bp + "\n" + f"Vision-based model detected intervals (alpha={ALPHA}): ") for r in reqs),
           "full_image_identical_all_arms": all(len({tuple(r["images_sha"][:1]) for r in reqs if r["series"] == s}) == 1 for s in {r["series"] for r in reqs}),
           "crop_mapping_tests": tests, "mapping_all_ok": all(t["mapping_ok"] for t in tests),
           "gt_passed_to_any_renderer": False, "n_requests": len(reqs)}
    json.dump(par, open(OUT / "parity.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in par.items() if k != "crop_mapping_tests"}, indent=1)); print(pd.DataFrame(rows)[["series", "set", "role", "T", "n_cand", "n_crops"]].to_string())

def call(prompt, img_paths):
    msg = {"role": "user", "content": prompt, "images": [base64.b64encode(p.read_bytes()).decode() for p in img_paths]}
    body = {"model": MODEL, "messages": [{"role": "system", "content": ""}, msg], "stream": False, "options": OPTS}
    t0 = time.time(); r = json.load(urllib.request.urlopen(urllib.request.Request(OLLAMA, data=json.dumps(body).encode(),
                                    headers={"Content-Type": "application/json"}), timeout=600))
    return dict(raw=r["message"]["content"], prompt_tokens=r.get("prompt_eval_count"), output_tokens=r.get("eval_count"),
                wall_s=round(time.time() - t0, 2), done_reason=r.get("done_reason"))

def counter(OUT, inc=False):
    p = OUT / "calls_used.json"; n = json.load(open(p))["n"] if p.exists() else 0
    if inc:
        if n >= CAP: raise SystemExit("CALL_CAP_REACHED")
        json.dump({"n": n + 1}, open(p, "w"))
    return n

def smoke(OUT):
    T = 600; t = np.arange(T); y = np.sin(2 * np.pi * t / 50); y[300] += 3.0   # synthetic, label-free
    d = OUT / "smoke"; d.mkdir(exist_ok=True); full = d / "full.png"
    fig, ax = plt.subplots(figsize=(12, 3.42), dpi=100); ax.plot(t, y, color="black"); fig.savefig(full); plt.close(fig)
    a, b = crop_window(298, 305, T); cp = d / "crop.png"; render_crop(y, a, b, [298, 305], True, cp)
    bp, _, _, _ = upstream(pathlib.Path(sys.argv[3]))
    prompt = bp + "\n" + "Vision-based model detected intervals (alpha=0.01): [[298, 305]]" + "\n" + B1_TXT + B2_TXT
    counter(OUT, True); r = call(prompt, [full, cp]); json.dump(r, open(d / "smoke_response.json", "w"), indent=1); print(json.dumps(r, indent=1))

def run(OUT):
    R = json.load(open(OUT / "requests.json")); res = OUT / "responses"; res.mkdir(exist_ok=True)
    for i in R["order"]:
        q = R["requests"][i]; fn = res / (q["id"].replace("|", "__") + ".json")
        if fn.exists(): continue
        counter(OUT, True)
        try: r = call(q["prompt"], [OUT / "img" / x for x in q["images"]]); r["error"] = None
        except Exception as ex: r = dict(raw=None, error=repr(ex))
        r.update(id=q["id"], order_pos=R["order"].index(i)); json.dump(r, open(fn, "w"), indent=1)
        print(q["id"], r.get("prompt_tokens"), r.get("output_tokens"), r.get("wall_s"), r.get("error"), flush=True)
    print("calls_used", counter(OUT))

def parse(raw):
    if raw is None: return None, "NO_RESPONSE"
    s = raw.strip()
    try: res = json.loads(s); how = "json"
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", s, re.DOTALL)
        try: res = json.loads(m.group(0)) if m else {}; how = "regex" if m else "none"
        except json.JSONDecodeError: res, how = {}, "invalid"
    return res, how

def evaluate(RUN, OUT):
    import ec_sets, g1_pilot_metrics as gp
    co = RUN / "VLM4TS"; eu, oc, _, _ = gp.setup(co, co)
    R = json.load(open(OUT / "requests.json")); man = pd.read_csv(OUT / "manifest.csv").set_index("series")
    rows, evs = [], []
    for q in R["requests"]:
        f, S, arm = q["series"], q["set"], q["arm"]; data = ec_sets.data_dir(RUN, S)
        an = pd.read_csv(data / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(json.loads)))
        T, iv, lab = gp.labels(data, f, an)
        stage1 = json.loads(re.search(r"\(alpha=0\.01\): (\[.*\])", q["prompt"]).group(1))
        fn = OUT / "responses" / (q["id"].replace("|", "__") + ".json"); r = json.load(open(fn)) if fn.exists() else {"raw": None}
        res, how = parse(r.get("raw")); ii = res.get("interval_index", None) if isinstance(res, dict) else None
        flags = dict(parse=how, missing_key=ii is None, n_raw=0, n_bad_type=0, n_swapped=0, n_out_of_range=0, n_clipped=0)
        pred = []
        for x in (ii or []):
            flags["n_raw"] += 1
            if not (isinstance(x, (list, tuple)) and len(x) == 2 and all(isinstance(v, (int, float)) for v in x)): flags["n_bad_type"] += 1; continue
            s_, e_ = int(round(x[0])), int(round(x[1]))
            if s_ > e_: flags["n_swapped"] += 1; continue
            if e_ < 0 or s_ > T - 1: flags["n_out_of_range"] += 1; continue
            if s_ < 0 or e_ > T - 1: flags["n_clipped"] += 1; s_, e_ = max(0, s_), min(T - 1, e_)
            pred.append((s_, e_))
        pred = sorted(set(pred))
        if iv and pred: _, ofp, ofn, otp = oc.contextual_confusion_matrix(iv, pred, start=0, end=T - 1, weighted=False)
        elif iv: ofp, ofn, otp = 0, len(iv), 0
        else: ofp, ofn, otp = len(pred), 0, 0
        ov = lambda a, b: not (a[1] < b[0] or b[1] < a[0])
        s1 = [tuple(x) for x in stage1]
        kept = sum(1 for p in pred if p in s1); deleted = [d for d in s1 if d not in pred]; added = [p for p in pred if p not in s1]
        hit = [any(ov(e, p) for p in pred) for e in iv]; hit1 = [any(ov(e, p) for p in s1) for e in iv]
        rows.append(dict(series=f, set=S, role=man.loc[f, "role"], arm=arm, T=T, events=len(iv), n_pred=len(pred), **flags,
                         echo_stage1=pred == sorted(set(s1)), kept=kept, n_deleted=len(deleted), n_added=len(added),
                         deleted_tp=sum(1 for d in deleted if any(ov(e, d) for e in iv)), deleted_fp=sum(1 for d in deleted if not any(ov(e, d) for e in iv)),
                         added_tp=sum(1 for a in added if any(ov(e, a) for e in iv)), added_fp=sum(1 for a in added if not any(ov(e, a) for e in iv)),
                         ev_hit=int(sum(hit)), ev_hit_stage1=int(sum(hit1)), new_recall=int(sum(h and not g for h, g in zip(hit, hit1))),
                         lost_recall=int(sum(g and not h for h, g in zip(hit, hit1))), cand_fp=sum(1 for p in pred if not any(ov(e, p) for e in iv)),
                         orion_tp=int(otp), orion_fp=int(ofp), orion_fn=int(ofn), width_sum=int(sum(p[1] - p[0] + 1 for p in pred)),
                         prompt_tokens=r.get("prompt_tokens"), output_tokens=r.get("output_tokens"), wall_s=r.get("wall_s"), error=r.get("error")))
        for k, e in enumerate(iv):  # signed boundary offsets of the best-overlapping prediction (pred - GT)
            m = [p for p in pred if ov(e, p)]
            near = min(((p[0] - e[1]) if p[0] > e[1] else -(e[0] - p[1]) for p in pred if not ov(e, p)), key=abs, default=None)
            evs.append(dict(series=f, arm=arm, event=k, ev_len=e[1] - e[0] + 1, hit=bool(m), stage1_hit=hit1[k],
                            d_start=(m[0][0] - e[0]) if m else None, d_end=(m[0][1] - e[1]) if m else None, nearest_gap=near))
    D = pd.DataFrame(rows); D.to_csv(OUT / "i42_series_arm.csv", index=False); E = pd.DataFrame(evs); E.to_csv(OUT / "i42_events_private.csv", index=False)
    f1 = lambda tp, fp, fn: 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")
    D["grp"] = np.where(D.role == "point_anomaly", "A3_point", np.where(D.role == "normal_control_declared", "NORMAL_CONTROL", "NAB_long"))
    A = D.groupby(["grp", "arm"]).agg(series=("series", "nunique"), events=("events", "sum"), ev_hit=("ev_hit", "sum"),
          ev_hit_stage1=("ev_hit_stage1", "sum"), n_pred=("n_pred", "sum"), cand_fp=("cand_fp", "sum"), otp=("orion_tp", "sum"),
          ofp=("orion_fp", "sum"), ofn=("orion_fn", "sum"), added=("n_added", "sum"), added_tp=("added_tp", "sum"), deleted=("n_deleted", "sum"),
          deleted_tp=("deleted_tp", "sum"), new_recall=("new_recall", "sum"), lost_recall=("lost_recall", "sum"), echo=("echo_stage1", "sum"),
          invalid=("parse", lambda s: int((s.isin(["invalid", "none", "NO_RESPONSE"])).sum())), prompt_tokens=("prompt_tokens", "sum"),
          output_tokens=("output_tokens", "sum"), wall_s=("wall_s", "sum")).reset_index()
    A["orion_F1"] = [f1(r.otp, r.ofp, r.ofn) for r in A.itertuples()]; A.round(4).to_csv(OUT / "i42_aggregate.csv", index=False)
    print(A.to_string()); print(D[["series", "arm", "parse", "n_pred", "echo_stage1", "n_added", "n_deleted", "ev_hit", "ev_hit_stage1", "cand_fp", "orion_F1" if False else "orion_tp"]].to_string())

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "prepare": prepare(pathlib.Path(sys.argv[2]), sys.argv[3], pathlib.Path(sys.argv[4]))
    elif mode == "smoke": smoke(pathlib.Path(sys.argv[2]))
    elif mode == "run": run(pathlib.Path(sys.argv[2]))
    elif mode == "eval": evaluate(pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]))
