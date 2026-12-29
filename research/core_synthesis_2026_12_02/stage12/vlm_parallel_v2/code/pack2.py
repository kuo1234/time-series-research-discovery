"""Assemble and check the public package (RETURN.md section 4). No model, no scoring, no upload.

    $PY -B pack2.py build --stages dev,confirm[,U] --lines R,P     writes $VWORK/release/ once
    $PY -B pack2.py check                                          privacy scan, digests, independent replay
"""
import argparse, csv, gzip, io, json, os, re, shutil, subprocess, sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import vp_common as C, veval as ev, vcheck_bundle as VC, zoom as Z, questions as Q

ROOT, OUT = C.WORK, C.WORK / "release"
BATCH = ("smoke", "R", "P", "L", "audit")
NOCOORD = ("seg", "anchor", "cands", "view", "B1", "B2", "ref_tiles", "I", "start", "end")


def put(df, name):
    p = OUT / name; p.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(df)
    for c in df.columns:
        if df[c].dtype == float and df[c].notna().any() and (df[c].dropna() % 1 == 0).all() and c not in ("value", "mean", "left", "right", "delta", "lo", "hi", "drop_min", "worst_delta", "only", "without", "rate", "q0"):
            df[c] = df[c].astype("Int64")
    ev.write_csv(df, p)


def cat(stages, f, **kw):
    x = [ev.read_csv(p).assign(stage=s) for s in stages if (p := ROOT / "private/eval" / s / f).exists()]
    return pd.concat(x) if x else None


def answers(stages):
    act, cons, n = [], [], 0
    for s in stages:
        main = {}
        for b in BATCH:
            if not (ROOT / "private/answers" / s / f"{b}.SEAL.json").exists(): continue
            for r in Q.index_of(ROOT, s, b):
                n += 1; a, L = r["answer"] or {}, r["task"][-1] == "L"
                o = dict(stage=s, batch=b, task=r["task"], variant=r["variant"], key=r.get("key") or r["question_id"], question=n, status=r["status"], detail=r["detail"], attempts=r["attempts"], n_shown=len(r["cands"]) if "cands" in r else "",
                         action=("added" if r["action"] is not None else "none") if L else r["action"], **{"answer_" + k: ("listed" if k == "choice" and v[:1] == "b" else v) for k, v in a.items()}, image_sha256=r["image_sha256"], cache_key=r["cache_key"], image_changed=r.get("image_changed", ""))
                act.append(o)
                if b == "audit":
                    m = main[r["task"], r["question_id"]]
                    cons.append(dict(stage=s, task=r["task"], kind=r["variant"], main_status=m["status"], alt_status=r["status"], image_changed=r.get("image_changed", 0), same_answer=int(m["answer"] == r["answer"]) if not (L and r["variant"] == "cycle") else "", same_action=int((m["action"] is None) == (r["action"] is None)) if L else int(m["action"] == r["action"]),
                                     same_point=int(m["action"] == r["action"]) if L else "", sign_reversed=int(r["task"] == "R2" and m["action"] * r["action"] == -1)))
                else: main[r["task"], r["question_id"]] = r
    return act, cons


def proposals(stages):
    rows, win = [], []
    for s in stages:
        p = ROOT / "private/queue" / s / "pool_R.csv"
        if p.exists():
            for i, r in enumerate(csv.DictReader(open(p))): rows.append(dict(stage=s, line="R", key=r["key"], proposal=f"{s}-R{i}", selection=r["selection"], sent=r["sendable"], reason=r["reason"], references=r["n_primary"]))
        d = ROOT / "private/cands" / s
        if (d / "cands.jsonl").exists():
            seg = {(r["key"], r["alarm_id"]): r for r in Z.jsonl(ROOT / "private/pseg" / s / "segments.jsonl")}
            for r in Z.jsonl(d / "cands.jsonl"):
                i = f"{r['key']}#{r['alarm_id']}"; w = seg[r["key"], r["alarm_id"]]["windows"]
                rows.append(dict(stage=s, line="P", key=r["key"], proposal=i, selection=r["how"], sent=int(bool(r["Z60"]["top"])), reason=r["Z60"]["reason"], in_v1_budget=r["in_v1_budget"], length=r["seg"][1] - r["seg"][0]))
                win += [dict(stage=s, key=r["key"], alarm_id=r["alarm_id"], source=x, maxima=len(r[x]["all"]), spaced=len(r[x]["spaced"]), kept=len(r[x]["top"]), at_edge=sum(r[x]["edge"]), first_score=r[x]["score"][0] if r[x]["score"] else "", reason=r[x]["reason"], centres=len(w), centres_without_reference=sum(not v for _, v in w), k_three=r["k3"], k_four=r["k4"]) for x in Z.SOURCES]
    return rows, win


def costs(stages):
    rows = []
    for s in stages:
        p = ROOT / "logs" / f"n0_{s}.jsonl"
        if p.exists():
            x = [json.loads(l) for l in open(p)]; x = [r for r in x if r.get("event") == "series"]; rows.append(dict(stage=s, item="N0", images=sum(r["windows"] for r in x) if s != "U" else 0, wall_s=round(sum(r["seconds"] for r in x), 1)))
        p = ROOT / "private/zoom" / s / "SEAL.json"
        if p.exists():
            for w, c in json.loads(p.read_text()).get("cost", {}).items(): rows.append(dict(stage=s, item="Z" + w, requested=c["windows_requested"], images=c["images"], comparisons=c["comparisons"], encode_s=round(c["encode_s"], 1), match_s=round(c["match_s"], 1)))
        p = ROOT / "private/answers" / s / "runs.jsonl"
        if p.exists():
            for l in open(p): r = json.loads(l); rows.append(dict(stage=s, item="model:" + r["batch"], requested=r["attempts"], wall_s=r["wall_s"], p50_s=r["p50_s"], p95_s=r["p95_s"], image_tokens="|".join(map(str, r["image_tokens"]))))
    p = ROOT / "logs/serve_cost.csv"
    if p.exists(): rows += [dict(stage=r[0], item="model start", wall_s=r[2]) for r in csv.reader(open(p))]
    return rows


def build(stages, lines):
    if OUT.exists(): raise SystemExit("release/ exists")
    OUT.mkdir(mode=0o700); syn = [s for s in stages if s != "U"]
    put(cat(stages, "agg_paired.csv"), "paired.csv"); put(cat(stages, "agg_drop_one.csv.gz"), "drop_one.csv.gz"); put(cat(stages, "agg_tech.csv"), "tech.csv"); put(cat(stages, "agg_fixed.csv"), "synth/fixed.csv")
    if "R" in lines:
        put(cat(stages, "series.csv.gz"), "series.csv.gz"); put(cat(stages, "agg_metrics.csv"), "metrics.csv"); put(cat(stages, "agg_risk.csv"), "risk.csv"); put(cat(stages, "risk.csv.gz"), "risk_files.csv.gz"); put(cat(stages, "events.csv.gz"), "events.csv.gz")
        s = cat(stages, "segments.csv.gz"); q = ["stage", "key", "direction", "alpha", "method", "threshold"]; t = ["value", "q0", "down_only", "on_unchanged", "off_unchanged", "on_changed", "off_changed"]
        put(s[q + t], "r/thresholds.csv.gz"); put(s[[c for c in s.columns if c not in t]], "r/segments.csv.gz"); put(cat(stages, "agg_segments.csv"), "r/segment_totals.csv"); put(cat(stages, "peaks.csv.gz"), "r/peaks.csv.gz"); put(cat(stages, "agg_peaks.csv"), "r/peak_totals.csv")
        put(cat(stages, "agg_matched.csv"), "r/matched.csv"); put(cat(stages, "matched.csv.gz"), "r/matched_files.csv.gz")
        p = ev.read_csv(OUT / "paired.csv"); put(p[p.contrast.str.contains("R1") | (p.scope == "R1_subset")], "r/prompt_pairs.csv")
    if "P" in lines:
        put(cat(stages, "points.csv.gz"), "p/marks.csv.gz"); put(cat(stages, "pairs.csv.gz"), "p/pairs.csv.gz"); put(cat(stages, "marks.csv.gz"), "p/marks_files.csv.gz"); m = cat(stages, "agg_marks_total.csv"); one = m.method.str.startswith("One_") | (m.method == "N0")
        put(m[one], "p/one_peak.csv"); put(m[~one | (m.method == "N0")], "p/controls.csv"); put(cat(stages, "agg_pair_total.csv"), "p/pair_totals.csv")
        ce, fu = [], []
        for s in syn:
            f = ROOT / "private/eval" / s / "zgate.json"
            if f.exists():
                z = json.loads(f.read_text()); ce += [dict(r, stage=s, variant="ALL") for r in z["ceilings"]] + [dict(r, stage=s) for r in z["ceilings_by_variant"]]; fu += [dict(r, stage=s) for r in Z.jsonl(f.with_name("zgate_pairs.jsonl"))]
        put(ce, "p/ceiling.csv"); put(fu, "p/funnel.csv")
    act, cons = answers(stages); put(act, "actions.csv.gz"); put(cons, "consistency.csv"); rows, win = proposals(stages); put(rows, "proposals.csv.gz"); put(costs(stages), "cost.csv")
    if win: put(win, "p/windows.csv.gz")
    put(pd.concat([pd.read_csv(ROOT / "private/synth" / s / "manifest.csv").assign(stage=s) for s in syn]), "synth/manifest.csv")
    pr = pd.concat([pd.read_csv(ROOT / "private/synth" / s / "pairs_T.csv").assign(stage=s) for s in syn]); put(pr[["stage", "group_id", "family", "base", "slot", "cycle", "gap", "late", "polarity", "mode", "jitter", "key_T4", "key_T5"]], "synth/strata.csv")
    f = ev.read_csv(OUT / "synth/fixed.csv"); cf = []
    for k, g in f.groupby(["stage", "task", "family", "base"]):
        for c, h in g.groupby("has_peak" if k[1][:2] == "FR" else "gap"):
            d = {r["background"] if k[1][:2] == "FR" else r["kind"]: r for r in h.to_dict("records")}; cf.append(dict(zip(("stage", "task", "family", "base"), k), level=c, **{f"{n}_{x}": r[x] for n, r in d.items() for x in ("action", "status")}))
    put(cf, "synth/counterfactual.csv")
    import eval2
    ro = []
    for s in stages:
        for r in eval2.roster(ROOT, s): z = C.load_npz(ROOT / "private/n0" / s / f"{r['key']}.npz"); ro.append(dict(r, stage=s, length=int(z["T"]), n0_alarms=len(z["seg__Bi__0.1"])))
    put(ro, "roster.csv"); shutil.copytree(ROOT / "history/public", OUT / "history")
    if "U" in stages:
        import veval_u
        P = veval_u.paths(); ov = pd.read_csv(P["prev_pub"] / "overlap.csv", dtype={"key": str}, keep_default_na=False); put(ov, "u/overlap.csv")
        if "R" in lines:
            s = ev.read_csv(ROOT / "private/eval/U/series.csv.gz"); s = s[s["mode"].isin(["rank", "oracle"])]
            for (m, d), g in s.groupby(["method", "direction"]): put(g.pivot(index="key", columns="metric", values="value").reset_index().rename(columns={"key": "file"}), f"u/official/Uni_{m}_{d}.csv")
        if "P" in lines:
            p = ev.read_csv(ROOT / "private/eval/U/pairs.csv.gz"); put(p[p.events_in_segment >= 3].groupby(["method", "gap"])[["hits", "same_segment_both"]].sum().reset_index(), "u/dense.csv")
    dec = {}
    for s in stages:
        a = json.loads((ROOT / "private/eval" / s / "agg.json").read_text()); dec[s] = {k: a[k] for k in ("utc", "lines", "decision", "values", "fixed", "tech", "bootstrap")}
    f = ROOT / "private/eval/release.json"; dec["release"] = json.loads(f.read_text()) if f.exists() else None
    (OUT / "decision.json").write_bytes(C.dump(dec)); (OUT / "protocol.json").write_bytes((C.env("VPLAN") / "protocol.json").read_bytes()); (OUT / "freeze.json").write_bytes(VC.publish((ROOT / "public/freeze.json").read_bytes()))
    rc = []
    for p in sorted((ROOT / "private").rglob("*SEAL.json")) + [ROOT / "public/freeze.json"]:
        rel = p.relative_to(ROOT).as_posix(); rc.append(dict(item=rel.replace("/", ":"), utc=json.loads(p.read_text()).get("utc", ""), sha256=C.sha_file(p)))
    put(sorted(rc, key=lambda r: r["utc"]), "receipts.csv")
    fz = json.loads((ROOT / "public/freeze.json").read_text()); man = []
    for n in fz["code"]:
        p = ROOT / n; rel = n[5:]
        if rel in ("BRIEF.md", "PACKAGING.md", "FORMATS.md") : continue
        q = OUT / ("prompts/" + rel.split("/")[1] if rel.startswith("prompts2/") else "code/" + rel); q.parent.mkdir(parents=True, exist_ok=True); b = p.read_bytes(); pub = b if rel.startswith("prompts2/") else VC.publish(b); q.write_bytes(pub)
        man.append(dict(file=q.relative_to(OUT).as_posix(), original_sha256=C.sha(b), public_sha256=C.sha(pub), frozen_sha256=fz["code"][n]["sha256"]))
    put(man, "code/MANIFEST.csv")
    for n in ("commands.txt", "tests.csv", "errors.csv", "README.md"): (OUT / n).write_bytes(VC.publish((ROOT / "logs/public" / n).read_bytes()))
    (OUT / "environment.txt").write_text("".join(f"{k}: {v}\n" for k, v in {**fz["software"], "model": "Qwen/Qwen4-35B-A3B-FP8", "revision": fz["serving"]["revision"], "vllm": fz["serving"]["vllm"]["version"], "image": fz["serving"]["image"], **{"pinned " + k: v for k, v in fz["outside"].items()}}.items()))
    print("BUILT", sum(p.is_file() for p in OUT.rglob("*")), "files")


def check():
    words, errs = VC.private_words(), []
    for p in sorted(OUT.rglob("*")):
        if p.is_dir(): continue
        rel = p.relative_to(OUT).as_posix(); b = p.read_bytes(); t = (gzip.decompress(b) if p.suffix == ".gz" else b).decode("utf-8")
        if VC.PATH.search(t) or VC.QUAD.search(t) or any(w in t or w in rel for w in words) or re.search(r"(?:iVBORw0KGgo|/9j/4AAQ)[A-Za-z0-9+/]{60}", t): errs.append("private text: " + rel)
        if rel.endswith((".csv", ".csv.gz")):
            h = next(csv.reader([t.split("\n", 1)[0]])); bad = set(h) & (set(NOCOORD) | {"T_start", "position", "e1", "e2", "s1", "s2", "id_map", "raw_text"})
            if bad or len(set(h)) != len(h): errs.append(f"column: {rel} {bad}")
    fz = json.loads(VC.restore((OUT / "freeze.json").read_bytes())); ok = VC.restore((OUT / "freeze.json").read_bytes()) == (ROOT / "public/freeze.json").read_bytes()
    for r in csv.DictReader(open(OUT / "code/MANIFEST.csv")):
        b = (OUT / r["file"]).read_bytes(); o = b if r["file"].startswith("prompts/") else VC.restore(b); n = "code/" + (("prompts2/" + r["file"][8:]) if r["file"].startswith("prompts/") else r["file"][5:]); f = fz["code"][n]
        if C.sha(o) != r["original_sha256"] or C.sha(o[:f["bytes"]] if n.endswith(".md") else o) != f["sha256"]: errs.append("source differs from the freeze: " + n)
    if not ok: errs.append("freeze copy")
    r = subprocess.run([sys.executable, "-B", str(ROOT / "code/replay2.py"), str(OUT)], capture_output=True, text=True)
    if r.returncode: errs.append("replay: " + r.stdout[-400:] + r.stderr[-600:])
    if errs: raise SystemExit("\n".join(errs))
    (OUT / "checks.json").write_bytes(C.dump(dict(utc=C.utc(), privacy="PASS", sources="PASS", replay=r.stdout.strip().split("\n"), freeze_original_sha256=C.sha_file(ROOT / "public/freeze.json"), restore="In code/ and freeze.json, ASCII 7E 56 31 7E followed by s is a slash and followed by d is a full stop.",
                                                      files={p.relative_to(OUT).as_posix(): C.sha_file(p) for p in sorted(OUT.rglob("*")) if p.is_file() and p.name != "checks.json"})))
    print("CHECK_OK\n" + r.stdout)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=("build", "check")); ap.add_argument("--stages", default="dev,confirm"); ap.add_argument("--lines", default="R,P"); a = ap.parse_args()
    build(a.stages.split(","), a.lines.split(",")) if a.step == "build" else check()
