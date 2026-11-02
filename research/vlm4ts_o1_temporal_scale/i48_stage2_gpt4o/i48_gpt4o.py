"""Issue #48 — GPT-4o (owner-provided relay api.chatanywhere.org, backed by the official endpoint per owner) replay of the
36 frozen PR #45 Stage 2 requests, plus #46 label-free edit attribution.

Arms (fixed before any call): CODE (author VLM_inference.py base_prompt, 36), PAPER (paper appendix prompt = #45, 36),
CODE_REP (CODE re-sampled at alpha=0.01, 12). Hard cap CAP=84 generations. Same image, same ORIG+causal candidate line.
Upstream sends NO decoding parameters -> none sent here. Declared deviations: model alias 'gpt-4o' (relay has no
gpt-4o-2024-08-06 snapshot) and chat.completions instead of the Responses API.
Modes
  freeze <I44> <IMG> <OUT>        label-free: verify prompt/image hashes, write calls.json (0 calls)
  run    <I44> <IMG> <OUT>        the 84 calls, fixed order, stop rules, key from env GITHUBFREEKEY (never written)
  ledger <I44> <OUT>              label-free: response taxonomy, #46 edit ledger + policy predictions, CODE vs CODE_REP agreement
  eval   <RUN> <I44> <OUT>        kuo, GT only here: policy metrics (same scorer as #46), ledger x GT, boundary summary
"""
import base64, hashlib, json, os, pathlib, sys, time
import numpy as np, pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
for p in (HERE.parent / "i46_stage2_edit_attribution", HERE.parent / "i44_stage2_paper_protocol"):
    sys.path.insert(0, str(p))
import i46_attr as A46

ENDPOINT = "https://api.chatanywhere.org/v1/chat/completions"
MODEL = "gpt-4o"
CAP = 84; THROTTLE_S = 1.5
ARMS = ["CODE", "PAPER", "CODE_REP"]
CODE_ARMS = ("CODE", "CODE_REP")

def sha(b): return hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()
def vis_line(q): return f"Vision-based model detected intervals (alpha={q['alpha']}): {q['stage1']}"

def build(I44):
    R = json.load(open(I44 / "prep" / "requests.json"))["requests"]
    cp = (I44 / "code_prompt.txt").read_text(encoding="utf-8"); pp = (I44 / "paper_prompt.txt").read_text(encoding="utf-8"); calls = []
    for arm in ARMS:
        for q in R:
            if arm == "CODE_REP" and q["alpha"] != "0.01": continue
            pr = (cp if arm in CODE_ARMS else pp) + "\n" + vis_line(q)
            want = q["code_prompt_sha"] if arm in CODE_ARMS else q["prompt_sha"]
            assert sha(pr) == want, (arm, q["id"])
            calls.append(dict(order=len(calls), arm=arm, id=q["id"], series=q["series"], set=q["set"], role=q["role"], alpha=q["alpha"],
                              prompt_sha=want, image=q["image"], image_sha=q["image_sha"], _prompt=pr))
    assert len(calls) == CAP
    return calls

def freeze(I44, IMG, OUT):
    OUT.mkdir(parents=True, exist_ok=True); calls = build(I44)
    for c in calls: assert sha((IMG / c["image"]).read_bytes()) == c["image_sha"], c["image"]
    json.dump([{k: v for k, v in c.items() if k != "_prompt"} for c in calls], open(OUT / "calls.json", "w"), indent=0)
    info = dict(n_calls=len(calls), per_arm=pd.Series([c["arm"] for c in calls]).value_counts().to_dict(), images_verified=len({c["image"] for c in calls}),
                prompt_sha_verified=len(calls), endpoint=ENDPOINT, model_requested=MODEL, decode_params="none (= upstream VLM_inference.py)", cap=CAP,
                upstream_model="gpt-4o-2024-08-06 via client.responses.create", deviation="relay /v1/models lists only alias gpt-4o; chat.completions used")
    json.dump(info, open(OUT / "freeze.json", "w"), indent=1); print(json.dumps(info, indent=1))

def counter(OUT, inc=False):
    p = OUT / "calls_used.json"; c = json.load(open(p)) if p.exists() else {"n": 0}
    if inc:
        if c["n"] >= CAP: raise SystemExit("CALL_CAP_REACHED")
        c["n"] += 1; json.dump(c, open(p, "w"))
    return c

def call(prompt, img_bytes):
    import requests
    key = os.environ["GITHUBFREEKEY"]
    body = {"model": MODEL, "messages": [{"role": "user", "content": [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(img_bytes).decode()}}]}]}
    t0 = time.time()
    try:
        r = requests.post(ENDPOINT, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"}, json=body, timeout=300)
    except Exception as e:
        return dict(raw=None, http_status=None, http_class="TRANSPORT", error=type(e).__name__, wall_s=round(time.time() - t0, 2))
    w = round(time.time() - t0, 2)
    if r.status_code != 200:
        return dict(raw=None, http_status=r.status_code, http_class=f"HTTP_{r.status_code}", error=r.text[:300].replace(key, "<redacted>"), wall_s=w)
    j = r.json(); ch = (j.get("choices") or [{}])[0]
    return dict(raw=(ch.get("message") or {}).get("content"), finish_reason=ch.get("finish_reason"), http_status=200, http_class="OK",
                model_returned=j.get("model"), usage=j.get("usage"), wall_s=w, error=None)

def run(I44, IMG, OUT):
    calls = build(I44); res = OUT / "responses"
    for arm in ARMS: (res / arm).mkdir(parents=True, exist_ok=True)
    for c in calls:
        fn = res / c["arm"] / (c["id"].replace("|", "__") + ".json")
        if fn.exists(): continue
        counter(OUT, True)
        r = call(c["_prompt"], (IMG / c["image"]).read_bytes())
        r.update(id=c["id"], arm=c["arm"], order_pos=c["order"], model_requested=MODEL, prompt_sha=c["prompt_sha"], image_sha=c["image_sha"],
                 decode="none", t_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        json.dump(r, open(fn, "w"), indent=1)
        print(c["order"], c["arm"], c["id"], r["http_class"], (r.get("usage") or {}).get("prompt_tokens"), (r.get("usage") or {}).get("completion_tokens"), r["wall_s"], flush=True)
        if r["http_status"] is not None and 400 <= r["http_status"] < 500:
            raise SystemExit(f"STOP_{r['http_class']}")           # quota/auth/rate: never retry around the cap
        time.sleep(THROTTLE_S)
    print("calls_used", counter(OUT))

# ---------------------------------------------------------------- label-free ledger
def rclass(r, m, arm):
    rc, res, how, sch = A46.response_class(r, m)
    if rc == "C_PARSED_SCHEMA_INVALID" and arm in CODE_ARMS and sch == "MISSING_abnormal_description":
        rc = "D_SCHEMA_VALID"                                     # the CODE prompt never asks for abnormal_description
    return rc, res, how, sch

def ledger(I44, OUT):
    m = A46.i44mod(I44); R, man = A46.load_requests(I44); Q = {q["id"]: q for q in R}
    calls = json.load(open(OUT / "calls.json")); L, PP, TX = [], [], []
    for c in calls:
        q = Q[c["id"]]; fn = OUT / "responses" / c["arm"] / (c["id"].replace("|", "__") + ".json")
        r = json.load(open(fn)) if fn.exists() else {"raw": None, "http_class": "NOT_CALLED"}
        T = int(man.loc[q["series"], "T"]); rc, res, how, sch = rclass(r, m, c["arm"])
        Vc, fl, conf_ok = A46.clean_intervals(res, sch, T); S = [tuple(x) for x in q["stage1"]]
        comps = A46.match(S, Vc) if rc == "D_SCHEMA_VALID" else []
        TX.append(dict(arm=c["arm"], id=c["id"], series=q["series"], role=q["role"], alpha=q["alpha"], http_class=r.get("http_class"), parse=how, schema=sch,
                       response_class=rc, model_returned=r.get("model_returned"), finish=r.get("finish_reason"),
                       prompt_tokens=(r.get("usage") or {}).get("prompt_tokens"), completion_tokens=(r.get("usage") or {}).get("completion_tokens"),
                       wall_s=r.get("wall_s"), response_sha16=A46.fsha(fn)[:16] if fn.exists() else None, **fl, n_clean=len(Vc),
                       vlm_intervals=json.dumps(sorted(set(p for _, p, _ in Vc))), echo_stage1=sorted(set(p for _, p, _ in Vc)) == sorted(set(S))))
        for k, cp in enumerate(comps):
            L.append(dict(arm=c["arm"], series=q["series"], role=q["role"], alpha=q["alpha"], response_class=rc, comp=k,
                          **{x: (json.dumps(cp[x]) if isinstance(cp[x], list) else cp[x]) for x in cp}))
        PP.append(dict(arm=c["arm"], id=c["id"], series=q["series"], alpha=q["alpha"], response_class=rc,
                       policies=A46.policies_for(S, rc, Vc, conf_ok, comps), comps=comps))
    X = pd.DataFrame(TX); X.to_csv(OUT / "response_taxonomy.csv", index=False)
    D = pd.DataFrame(L); D.to_csv(OUT / "edit_ledger.csv", index=False)
    json.dump(PP, open(OUT / "policy_predictions.json", "w"), indent=0)
    print(X.groupby(["arm", "response_class"]).size().unstack(fill_value=0).to_string())
    print(D[D.response_class == "D_SCHEMA_VALID"].groupby(["arm", "type"]).size().unstack(fill_value=0).to_string())
    a = X[(X.arm == "CODE") & (X.alpha == "0.01")].set_index("id"); b = X[X.arm == "CODE_REP"].set_index("id")
    ag = pd.DataFrame(dict(class_a=a.response_class, class_b=b.response_class, same_output=(a.vlm_intervals == b.vlm_intervals),
                           echo_a=a.echo_stage1, echo_b=b.echo_stage1)).loc[b.index]
    ag.to_csv(OUT / "code_rep_agreement.csv"); print("CODE vs CODE_REP identical outputs:", int(ag.same_output.sum()), "/", len(ag))
    print("ledger sha", A46.fsha(OUT / "edit_ledger.csv"), "pred sha", A46.fsha(OUT / "policy_predictions.json"))

# ---------------------------------------------------------------- GT eval (kuo)
def evaluate(RUN, I44, OUT):
    eu, oc, get = A46.gt_loader(RUN, I44); PP = json.load(open(OUT / "policy_predictions.json")); R, _ = A46.load_requests(I44)
    Q = {q["id"]: q for q in R}; rows, crow = [], []; ov = A46.ov
    for p in PP:
        q = Q[p["id"]]; T, iv = get(q["series"], q["set"]); S = p["policies"]["S1_ONLY"]
        base = dict(arm=p["arm"], series=q["series"], set=q["set"], role=q["role"], alpha=q["alpha"], T=T, events=len(iv), response_class=p["response_class"])
        for pol, pred in p["policies"].items(): rows.append(dict(base, policy=pol, **A46.score(eu, oc, iv, pred, T, S)))
        Sset = [tuple(x) for x in S]
        for k, c in enumerate(p["comps"]):
            ev = lambda x: [j for j, e in enumerate(iv) if ov(e, x)]
            sev = sorted({j for x in c["s_iv"] for j in ev(x)}); vev = sorted({j for x in c["v_iv"] for j in ev(x)})
            other = [x for x in Sset if list(x) not in c["s_iv"]]
            r = dict(base, comp=k, type=c["type"], subtype=c["subtype"], s_tp=int(bool(sev)), v_tp=int(bool(vev)),
                     events_only_this_s=sum(1 for j in sev if not any(ov(iv[j], x) for x in other)),
                     events_new_vs_s1=sum(1 for j in vev if not any(ov(iv[j], x) for x in Sset)))
            if c["type"] == "BOUNDARY_EDIT":
                (a0, a1), (b0, b1) = c["s_iv"][0], c["v_iv"][0]
                if len(sev) == 1 and sev == vev:
                    e0, e1 = iv[sev[0]]; es, ev_ = abs(a0 - e0) + abs(a1 - e1), abs(b0 - e0) + abs(b1 - e1)
                    r.update(pair="SAME_SINGLE_EVENT", abs_err_s=es, abs_err_v=ev_, direction="TOWARD" if ev_ < es else ("AWAY" if ev_ > es else "SAME"))
                else:
                    r.update(pair="FP_TO_FP" if not sev and not vev else ("HIT_LOST" if sev and not vev else ("HIT_GAINED" if vev and not sev else "MULTI_OR_SWITCHED")))
            crow.append(r)
    D = pd.DataFrame(rows); D.to_csv(OUT / "i48_series_alpha_policy.csv", index=False)
    C = pd.DataFrame(crow); C.to_csv(OUT / "i48_ledger_gt_attribution.csv", index=False)
    D["grp"] = np.where(D.role == "point_anomaly", "A3_point", np.where(D.role == "normal_control_declared", "NORMAL_CONTROL", "NAB_long"))
    f1 = lambda tp, fp, fn: 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")
    out = []
    for (grp, arm, pol, a), H in D.groupby(["grp", "arm", "policy", "alpha"]):
        s = H.sum(numeric_only=True); h = H.set_index("series")
        s1 = D[(D.arm == arm) & (D.policy == "S1_ONLY") & (D.alpha == a)].set_index("series").loc[h.index]
        o = lambda X: X.apply(lambda r: f1(r.orion_tp, r.orion_fp, r.orion_fn), axis=1)
        d = (o(h) - o(s1)) if grp != "NORMAL_CONTROL" else -(h.orion_fp - s1.orion_fp)
        out.append(dict(grp=grp, arm=arm, policy=pol, alpha=a, series=len(H), orion_tp=int(s.orion_tp), orion_fp=int(s.orion_fp), orion_fn=int(s.orion_fn),
                        orion_F1=f1(s.orion_tp, s.orion_fp, s.orion_fn), repo_F1=f1(s.repo_tp, s.repo_fp, s.repo_fn), new_recall=int(s.new_recall),
                        lost_recall=int(s.lost_recall), better=int((d > 1e-12).sum()), worse=int((d < -1e-12).sum())))
    Agg = pd.DataFrame(out); Agg.round(4).to_csv(OUT / "i48_policy_aggregate.csv", index=False)
    if len(C):
        C["grp"] = np.where(C.role == "point_anomaly", "A3", np.where(C.role == "normal_control_declared", "NORMAL", "NAB"))
        t = C.groupby(["arm", "grp", "type"]).agg(n=("comp", "size"), s_tp=("s_tp", "sum"), v_tp=("v_tp", "sum"), lost_ev=("events_only_this_s", "sum"),
                                                  new_ev=("events_new_vs_s1", "sum")).reset_index()
        t.to_csv(OUT / "i48_ledger_gt_type_summary.csv", index=False); print(t.to_string())
        if "pair" in C:
            C[C.type == "BOUNDARY_EDIT"].groupby(["arm", "grp", "pair"]).agg(n=("comp", "size"), toward=("direction", lambda x: int((x == "TOWARD").sum())),
                                                                             away=("direction", lambda x: int((x == "AWAY").sum()))).reset_index().to_csv(OUT / "i48_boundary_summary.csv", index=False)
    print(Agg[Agg.policy.isin(["S1_ONLY", "FULL_RAW", "FULL_PAPER_CONF_STRICT", "SAFE_FALLBACK_RAW", "DELETE_ONLY", "ADD_ONLY", "BOUNDARY_ONLY"])].round(3).to_string())

if __name__ == "__main__":
    md = sys.argv[1]; P = pathlib.Path
    if md == "freeze": freeze(P(sys.argv[2]), P(sys.argv[3]), P(sys.argv[4]))
    elif md == "run": run(P(sys.argv[2]), P(sys.argv[3]), P(sys.argv[4]))
    elif md == "ledger": ledger(P(sys.argv[2]), P(sys.argv[3]))
    elif md == "eval": evaluate(P(sys.argv[2]), P(sys.argv[3]), P(sys.argv[4]))
