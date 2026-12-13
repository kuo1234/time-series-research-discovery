"""#114 G0-a. On kuo, beside copies of S8 g0_ledger.py and
03a8f41 stage10/agents/S10_LOOP/vlm_loop.py. S9 pilot.py supplies S7 paths.
"""
import os
import sys
import time
import socket
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import g0_ledger as s8
import vlm_loop as v3

work = Path(__file__).resolve().parent
fps = Path.home() / "core2612/S9_FPS_PILOT"
sys.path.insert(0, str(fps))
import pilot as p
from pilot import read, save, s7, s4_metrics as metrics

seeds = list(range(202712131001, 202712131101))
status_file = work / "STATUS.json"
report_file = work / "S10_G0A_REPORT.json"
pid = int(os.environ.get("G0A_PID", os.getpid()))


def guard():
    step = read(p.root / "S7_P2_RUN_20261212/STATUS.json")["step"]
    mem = p.enc.free_available_gib()
    try:
        fraction = sum(float(read(f / "owner.json")["memory_fraction"])
                       for f in p.ledger.glob("gpu_slot*.lock"))
    except (OSError, ValueError, KeyError):
        fraction = 1.
    return dict(p2=step, available_GiB=float(mem), gpu_total=round(fraction, 6))


def status(stage, **kw):
    state = dict(pid=pid, updated=time.strftime("%F %T %z"), stage=stage, **kw)
    save(status_file, state)
    print(state, flush=True)


@contextmanager
def slot():
    g = guard()
    if g["gpu_total"] <= .85 and g["available_GiB"] >= 6:
        for n in (9, 6, 7, 8):
            lock = p.ledger / f"gpu_slot{n}.lock"
            try:
                lock.mkdir()
            except FileExistsError:
                continue
            owner = lock / "owner.json"
            try:
                save(owner, dict(agent="S10_G0A", slot=n, pid=os.getpid(),
                                 host=socket.gethostname(), run_id=f"g0a-{pid}",
                                 memory_fraction=.10, started_utc=p.enc.utc_now()))
                yield "cuda"
            finally:
                if owner.exists() and read(owner)["pid"] == os.getpid():
                    owner.unlink()
                    lock.rmdir()
            return
    yield "cpu"


def model_for(device):
    # Pinned S7 encode_s7_tokens.load_encoder contract, CPU fallback supported.
    import torch
    import open_clip
    import s4_vit4ts as vit
    if device == "cuda":
        if guard()["gpu_total"] > .95 or guard()["available_GiB"] < 6:
            raise RuntimeError("GPU guard")
        p.enc.assert_runtime_gate(s4_vit4ts=vit)
        torch.cuda.set_per_process_memory_fraction(.10)
    torch.manual_seed(202712060001)
    np.random.seed(202712060001 % 2**32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    _, clip, preprocess, draw, _ = vit.load_source(
        Path.home() / "vlm4ts_phase_r/VLM4TS/src", "0be0fc5")
    weights = Path.home() / ".claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
    assert p.enc.file_sha256(weights) == vit.WEIGHTS_SHA256
    create = open_clip.create_model_and_transforms

    def pinned(name, *args, **kwargs):
        assert name == "ViT-B-16-plus-240" and kwargs["pretrained"] == "laion400m_e31"
        kwargs["pretrained"] = str(weights)
        return create(name, *args, **kwargs)

    open_clip.create_model_and_transforms = pinned
    try:
        model = clip(model_name="ViT-B-16-plus-240", device=torch.device(device),
                     image_size=(240, 240)).eval()
    finally:
        open_clip.create_model_and_transforms = create
    os.chdir(work)
    return model, vit, preprocess, draw


def encode_prefix(x, path, encoder, device):
    import torch
    model, vit, preprocess, draw = encoder
    front, _ = v3.temporal_split(len(x))
    with tempfile.TemporaryDirectory(dir=work) as tmp, torch.no_grad():
        _, images = vit.render_views(x[front].copy(), preprocess, draw, .1, Path(tmp))
        tok = np.lib.format.open_memmap(path, "w+", np.float32, (len(images), 225, 896))
        for i in range(0, len(images), 32):
            if device == "cuda":
                g = guard()
                if g["gpu_total"] > .95 or g["available_GiB"] < 6:
                    raise RuntimeError("GPU guard changed")
            batch = torch.from_numpy(np.ascontiguousarray(images[i:i+32])).to(device)
            tok[i:i+32] = model.encode_image(batch, vit.PATCH)[2].squeeze(2).float().cpu().numpy()
        tok.flush()
        return p.stream.token_sha256(tok)


def encode_all(device):
    encoder = model_for(device)
    for i, r in enumerate(read(work / "cohort.json")["included"], 1):
        d = work / r["key"]
        if (d / "encoded.json").exists():
            continue
        status("encode", index=i, id=r["id"], device=device, **guard())
        x = metrics.load_record(p.data, r["id"])["x"].astype(float)
        digest = encode_prefix(x, d / "prefix.npy", encoder, device)
        x[r["cut"]:] = np.resize([1e30, -1e30], len(x)-r["cut"])
        changed = encode_prefix(x, d / "extreme.npy", encoder, device)
        assert digest == changed, "prefix token mismatch"
        save(d / "encoded.json", dict(device=device, original=digest, extreme=changed))
        status("prefix_pair_encoded", index=i, id=r["id"], device=device, sha256=digest)


def pcw(tok, fit, path):
    """S4 center_positions + fit_zca(.1), fit subset, transform ALL queries."""
    import torch
    n, positions, dim = tok.shape
    batches = range(0, n, 8)
    pos = np.zeros((positions, dim), np.float64)
    for i in batches:
        pos += tok[i:i+8][fit[i:i+8]].astype(np.float64).sum(axis=0)
    pos = (pos / fit.sum()).astype(np.float32)

    def block(i, subset=True):
        b = tok[i:i+8] - pos
        if subset:
            b = b[fit[i:i+8]]
        return torch.from_numpy(b).double()

    sums = torch.zeros((positions, dim), dtype=torch.float64)
    for i in batches:
        sums += block(i).sum(dim=0)
    count = int(fit.sum()) * positions
    mean = sums.sum(dim=0) / count
    cov = torch.zeros((dim, dim), dtype=torch.float64)
    for i in batches:
        b = block(i).reshape(-1, dim) - mean
        cov.addmm_(b.T, b)
    cov /= count
    shrunk = .9 * cov
    shrunk.diagonal().add_(.1 * torch.trace(cov) / dim)
    val, vec = torch.linalg.eigh(shrunk)
    inv = (vec * val.clamp_min(max(1e-12, val[-1].item()*1e-8)).rsqrt()) @ vec.T
    out = np.lib.format.open_memmap(path, "w+", np.float32, tok.shape)
    for i in batches:
        b = block(i, False).reshape(-1, dim)
        out[i:i+8] = ((b-mean) @ inv).float().reshape(-1, positions, dim).numpy()
    return out


def score(tok, length, candidate=None):
    starts = np.arange(len(tok))*60
    refs = s7.reference_ids(len(tok))
    kept = refs
    fit = np.ones(len(tok), dtype=bool)
    if candidate:
        interval = [(candidate["start"], candidate["end"])]
        kept = v3.purge_refs(refs, starts, interval)
        legal = v3.purge_refs(np.arange(len(tok)), starts, interval)
        fit[:] = False
        fit[legal] = True
        assert np.array_equal(refs[fit[refs]], kept) and not fit.all() and len(kept)
    audit = dict(refs_before=len(refs), refs_after=len(kept), refs_removed=len(refs)-len(kept),
                 fit_before=len(tok), fit_after=int(fit.sum()), fit_removed=int((~fit).sum()))
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        features = pcw(tok, fit, Path(tmp) / "pcw.npy")
        points = s7.score_visual_component(
            tok, starts, kept, series_length=length, reference_component=None, use_t7=False,
            harness_dir=p.harness, query_batch=8, ref_batch=64, device="cpu",
            prepared_scale_features={1: features})
    return points, audit


def freeze(r, d):
    path = d / "candidates.json"
    if not path.exists():
        pairs = []
        for name in ("prefix", "extreme"):
            points, _ = score(np.load(d / (name+".npy"), mmap_mode="r"), r["cut"])
            pairs.append([vars(c) for c in s8.select_fixed_candidates(points)])
        assert pairs[0] == pairs[1], "candidate leakage test failed"
        save(path, dict(candidates=pairs[0], extreme_equal=True, encode=read(d/"encoded.json")))
    return read(path)


def evaluate(r, rec, points, audit):
    cut = r["cut"]
    y = rec["label"][cut:].astype(np.uint8)
    events = s8.event_spans(y)
    post = np.asarray(points[cut:], np.float64)
    alarms = [c.start for c in s8.select_fixed_candidates(post)]
    hit = [i for i, (a,b) in enumerate(events) if any(s < b and s+240 > a for s in alarms)]
    false = sum(not any(s < b and s+240 > a for a,b in events) for s in alarms)
    recall = vus = None
    if events:
        recall = v3.posthalf_recall(np.asarray(points, np.float64), s8.event_spans(rec["label"]),
                                    cut, len(alarms))
        assert recall == len(hit)/len(events)
        row = SimpleNamespace(**dict(r, train_end=len(y)))
        vals = metrics.evaluate_one(row, y, rec["x"][cut:].astype(float), {"post":post})
        vus = next(v["value"] for v in vals if v["metric"]=="VUS-PR" and v["scope"]=="whole_series")
        assert np.isfinite(vus), vals
    return dict(audit, alarms=alarms, false_alarms=false, hits=hit, n_hit=len(hit),
                recall=recall, vus_pr=vus)


def run_series(r, index):
    d = work / r["key"]
    frozen = read(d / "candidates.json")
    rec = metrics.load_record(p.data, r["id"])
    src = fps / d.name
    tok = np.load(src/"P.npy", mmap_mode="r")
    meta = read(p.store/d.name/"meta.json")
    assert p.stream.token_sha256(tok) == meta["token_sha256"]
    assert str(rec["sha256"].item()) == meta["raw_series_sha256"]
    b0 = np.load(p.store/d.name/"B0.npy")
    assert np.array_equal(b0, np.load(src/"B0.npy"))
    refs = len(s7.reference_ids(len(tok)))
    baseline = dict(refs_before=refs, refs_after=refs, refs_removed=0,
                    fit_before=len(tok), fit_after=len(tok), fit_removed=0)
    results = {"B0":evaluate(r, rec, b0, baseline)}
    for c in frozen["candidates"]:
        cid = c["candidate_id"]
        path = d / (cid+".json")
        if not path.exists():
            status("refit_cpu", index=index, id=r["id"], candidate=cid, **guard())
            pts, audit = score(tok, r["T"], c)
            save(path, evaluate(r, rec, pts, audit))
        results[cid] = read(path)
    opts = list(results)[1:]
    assert len({len(v["alarms"]) for v in results.values()}) == 1
    best = max(opts, key=lambda k:results[k]["n_hit"])
    picks = {str(s):opts[int(np.random.default_rng([s,index]).integers(len(opts)))] for s in seeds}
    arms = dict(B0="B0", L2P_TOP=opts[0], POSTHOC=best, RAND=picks)
    return dict(r, **frozen, results=results, arms=arms,
                effective=sum(results[k]["refs_removed"]>0 for k in opts))


def report(cohort, rows):
    def aggregate(arm, seed=None):
        def arm_value(r):
            key = r["arms"][arm]
            if seed is not None:
                key = key[str(seed)]
            return r["results"][key]
        vals = [arm_value(r) for r in rows]
        return {k:float(np.mean([v[k] for v in vals if v[k] is not None]))
                for k in ("recall","vus_pr","refs_removed","fit_removed","fit_after","false_alarms")} | {
                    "hits":sum(v["n_hit"] for v in vals)}
    summary = {a:aggregate(a) for a in ("B0","L2P_TOP","POSTHOC")}
    rand = {s:aggregate("RAND",s) for s in seeds}
    summary["RAND"] = {k:float(np.mean([v[k] for v in rand.values()])) for k in summary["B0"]}
    gaps = {a:{k:summary["POSTHOC"][k]-summary[a][k] for k in ("hits","recall","vus_pr")}
            for a in ("L2P_TOP","RAND")}
    decision = "G0A_ROOM" if gaps["L2P_TOP"]["hits"]>0 else "G0A_STOP_NO_ROOM"
    comparable = [r for r in rows if r["post_events"] and r["effective"]>=2]
    groups = len({r["group_id"] for r in comparable})
    npost = sum(bool(r["post_events"]) for r in rows)
    save(report_file, dict(decision=decision, design="離線回饋", excluded=cohort["excluded"],
         included=len(rows), groups=len(rows), post_event_groups=npost, comparable_groups=groups,
         comparable_series=len(comparable), vlm_calls=0, fallback=None, summary=summary,
         random_by_seed=rand, posthoc_minus=gaps, rows=rows))
    lines = [f"# #114 G0-a：{decision}", "",
             f"#113 的 24 組中納入 {len(rows)} 條／{len(rows)} 組。先只依長度排除超過 100,000 點者，不看標籤："
             + "、".join(f"{r['id']}（{r['T']:,} 點）" for r in cohort["excluded"] if r["reason"]=="length_gt_100000"),
             "其餘再排除跨切點事件：" + ("、".join(r["id"] for r in cohort["excluded"] if r["reason"]=="cross_cut") or "無"),
             f"後段有事件 {npost} 組，且至少兩個有效移除選項 {len(comparable)} 條／{groups} 組。"
             "零 VLM，無機率 fallback；有效指實際移除 refs 及擬合窗。無事件者僅計誤報。",
             "離線回饋：前段獨立 detrend、縮放、渲染、編碼與 PCW_x30；後段換成 ±1e30 後候選完全相同。"
             "全段沿用 #113 P，按 03a8f41 purge_refs 排除所有重疊視窗，同步排除於逐位置平均與 ZCA；"
             "保留全部查詢。B0 取 S7 store，重估使用 S7 CPU。後段先切，S8 240/60、1%、NMS 120，"
             "組等權；VUS-PR 用 S4 OFF。RAND 為 100 seeds 平均；各次實際數量見 JSON arms → results。",
             "", "|臂|命中數|召回|VUS-PR|平均移出 refs|平均排除擬合窗|平均擬合窗|平均誤報|",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for a,v in summary.items():
        lines.append(f"|{a}|"+ "".join(f"{v[k]:.6f}|" for k in
                     ("hits","recall","vus_pr","refs_removed","fit_removed","fit_after","false_alarms")))
    lines += [""]+[f"事後最佳 − {a}：命中 {v['hits']:+.3f}，召回 {v['recall']:+.6f}。" for a,v in gaps.items()]
    lines += ["只代表選窗有空間，不代表 VLM 能選對。" if decision=="G0A_ROOM"
              else "事後最佳未比 L2P_TOP 多救事件，停止，不花 VLM。"]
    (work/"S10_G0A_REPORT.md").write_text("\n".join(lines)+"\n")
    status("done", decision=decision)


def main():
    cohort = dict(included=[], excluded=[])
    sample = read(fps/"sample.json")
    assert len(sample)==len({r["group_id"] for r in sample})==24
    for r in sorted(sample, key=lambda r:r["T"]):
        key = p.stream.score_store_key(r["id"])
        with np.load(p.data / (key + ".npz"), allow_pickle=False) as record:
            length = len(record["x"])
        assert length == r["T"]
        if length > 100000:
            cohort["excluded"].append(dict(id=r["id"], group_id=r["group_id"],
                                           T=length, reason="length_gt_100000"))
            continue
        y = metrics.load_record(p.data, r["id"])["label"]
        cut = v3.temporal_split(len(y))[1].start
        events = s8.event_spans(y)
        r.update(key=p.stream.score_store_key(r["id"]), cut=cut,
                 post_events=sum(a>=cut for a,b in events))
        if v3.crosses_cut(events, cut):
            cohort["excluded"].append(dict(r, reason="cross_cut"))
        else:
            (work/r["key"]).mkdir(exist_ok=True)
            cohort["included"].append(r)
    save(work/"cohort.json", cohort)
    rows = cohort["included"]
    status("cohort", included=len(rows), **guard())
    if any(not (work/r["key"]/"encoded.json").exists() for r in rows):
        with slot() as device:
            env = dict(os.environ, G0A_PID=str(pid))
            if device=="cpu":
                env["CUDA_VISIBLE_DEVICES"] = ""
            rc = subprocess.call([sys.executable,"-Bu",__file__,device], env=env)
        if rc and device=="cuda":
            status("fallback_cpu", rc=rc)
            subprocess.check_call([sys.executable,"-Bu",__file__,"cpu"],
                                  env=dict(env,CUDA_VISIBLE_DEVICES=""))
        elif rc:
            raise RuntimeError(f"encoder exit {rc}")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for i,r in enumerate(rows,1):
        status("freeze_cpu", index=i, id=r["id"], **guard())
        freeze(r,work/r["key"])
    completed = []
    for i,r in enumerate(rows,1):
        status("evaluate_cpu", index=i, id=r["id"], **guard())
        completed.append(run_series(r,i))
        save(work/r["key"]/"result.json", completed[-1])
    report(cohort,completed)


if __name__=="__main__":
    if len(sys.argv)>1:
        encode_all(sys.argv[1])
    else:
        try:
            main()
        except Exception as exc:
            status("failed", error=repr(exc))
            raise
