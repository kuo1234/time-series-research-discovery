"""vlm_parallel_v2 localisation proposals (PEAKS.md sections 1, 2 and 5). No truth, no model answers.

    $PY -B zoom.py plan   {dev,confirm,U}    segments, intervals I, window and reference lists   (CPU)
    $PY -B zoom.py encode {dev,confirm,U}    local ViT scores for W = 30, 60, 240                 (GPU)
    $PY -B zoom.py cands  {dev,confirm,U}    local maxima and candidate lists for A and each Z    (CPU)

Every step writes a SHA-256 seal that the next step checks. Drawing, encoding and column read-out are
imported unchanged from the pinned run350 sources ($ZOOM_CODE); their digests are fixed below.
"""
import argparse, importlib.util, json, math, os, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vp_common as C

WS, STEP, NREF, RADIUS, MINDIST, MAXC, SALT2 = (30, 60, 240), 15, 64, 96, 2, 3, 62202
SOURCES = ("A", "Z240", "Z60", "Z30")
PINNED = {"eng.py": "e094cead6ac3a0bba3a764b2433219b34688133d61d85bf688bf9fa83b748bee",
          "af350.py": "a2b4655f92cee59614c4491960c9efd93077384a6776350544e328ce4d548c36",
          "readout.py": "b2959176cd50832ff7153d7dbf33327de34917e44aa0fa2a2c2fd30e4da72938",
          "frame.npy": "276b3d28a66870ae179373a3cb4f602c1a9fe638b6f2722756e4f4e51a3b4ae9"}


def pinned(name):
    d = C.env("ZOOM_CODE")
    for f, h in PINNED.items():
        if C.sha_file(d / f) != h:
            raise ValueError("pinned source changed: " + f)
    if str(d) not in sys.path:
        sys.path.append(str(d))
    return __import__(name)


# ------------------------------------------------------------------ section 1: segments first
def interval(a, b, p):
    return max(a, p - RADIUS), min(b, p + RADIUS + 1)


def schedule(key, A, segs, peaks):
    """Up to two segments by A[p], then two by hash; decided before any local maximum is looked at."""
    pool = []
    for i, ((a, b), p) in enumerate(zip(segs, peaks)):
        lo, hi = interval(a, b, p)
        if lo <= p - MINDIST or p + MINDIST < hi:
            pool.append(i)
    top = sorted(pool, key=lambda i: (-A[peaks[i]], i))[:2]
    rest = sorted((i for i in pool if i not in top), key=lambda i: (C.sha_key(f"P2|{key}|{i}|{SALT2}"), i))[:2]
    return pool, [(i, "top") for i in top] + [(i, "hash") for i in rest]


def refs_of(T):
    return np.unique(np.floor(np.linspace(120, T - 120, NREF)).astype(int))


def start(c, W, T):
    return int(min(max(c - W // 2, 0), T - W))


def windows(lo, hi, p, T):
    """Shared centres with their admissible reference centres (240-point windows must not intersect)."""
    r = refs_of(T)
    s240 = np.array([start(c, 240, T) for c in r])
    out = []
    for c in sorted({*range(lo, hi, STEP), p, hi - 1}):
        out.append((c, r[np.abs(s240 - start(c, 240, T)) >= 240].tolist()))
    return out


def seal(d, files, **kw):
    s = dict(utc=C.utc(), plan="ebc827ce", code_sha256=C.sha_file(__file__), files={f: C.sha_file(d / f) for f in files}, **kw)
    C.atomic_bytes(d / "SEAL.json", C.dump(s))
    for f in files + ["SEAL.json"]:
        os.chmod(d / f, 0o400)
    return s


def jsonl(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines()]


def write_jsonl(p, rows):
    C.atomic_bytes(p, "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode())


def fresh(d):
    if (d / "SEAL.json").exists():
        raise FileExistsError("already sealed: " + d.name)
    d.mkdir(parents=True, exist_ok=True)
    return d


def plan(stage, root):
    import propose
    n0 = root / "private/n0" / stage
    C.check_seal(n0 / "SEAL.json", root / "private")
    rows, stat = [], dict(files=0, segments=0, in_pool=0, scheduled=0, short_series=0)
    for key in propose.keys_for(stage):
        n = C.load_npz(n0 / f"{key}.npz")
        A, T, segs, peaks = n["a"], len(n["a"]), n["seg__Bi__0.1"].tolist(), n["peak__Bi__0.1"].tolist()
        pool, chosen = schedule(key, A, segs, peaks)
        old = sorted((i for i, ((a, b), p) in enumerate(zip(segs, peaks)) if propose.p_candidates(A, a, b, p)),
                     key=lambda i: (C.sha_key(f"P|{key}|{i}|{C.SALT}"), i))[:4]
        stat["files"] += 1; stat["segments"] += len(segs); stat["in_pool"] += len(pool); stat["scheduled"] += len(chosen); stat["short_series"] += T < 240
        for i, how in chosen:
            (a, b), p = segs[i], peaks[i]
            lo, hi = interval(a, b, p)
            rows.append(dict(key=key, alarm_id=i, T=T, seg=[a, b], anchor=p, I=[lo, hi], how=how, in_v1_budget=int(i in old),
                             windows=windows(lo, hi, p, T) if T >= 240 else []))
    d = fresh(root / "private/pseg" / stage)
    write_jsonl(d / "segments.jsonl", rows)
    print(json.dumps(stat)); seal(d, ["segments.jsonl"], stage=stage, n0_seal=C.sha_file(n0 / "SEAL.json"), counts=stat)


# ------------------------------------------------------------------ section 2: local re-encoding
def distances(q, R):
    """q [b,225,D], R [r,225,D], L2-normalised float32 -> (1 - max cosine)/2 over each reference window, [b,225,r]."""
    import torch
    b, n, D = q.shape
    return torch.cat([0.5 * (1 - (q.reshape(-1, D) @ x.reshape(-1, D).T).reshape(b, n, -1, n).amax(-1)) for x in R.split(64)], -1)


def nearest30(d):
    k = math.ceil(0.3 * d.shape[-1])
    return d.topk(k, dim=-1, largest=False).values.mean(-1)


def encode_file(z, rows, W, enc, device, columns):
    """Scores on I for each scheduled segment of one file at one width -> ({alarm_id: array or None}, cost)."""
    import torch
    T = len(z)
    want, asked = {}, 0
    for r in rows:
        w = want[r["alarm_id"]] = []
        for c, refs in r["windows"]:
            asked += 1
            if refs:
                k = (start(c, W, T), tuple(sorted({start(x, W, T) for x in refs})))
                if k not in w:
                    w.append(k)
    reads = sorted({k for w in want.values() for k in w})
    starts = sorted({s for s, _ in reads} | {x for _, rs in reads for x in rs})
    out, cost = {}, dict(windows_requested=asked, reads=len(reads), images=len(starts), comparisons=0, encode_s=0.0, match_s=0.0)
    if starts:
        t = time.perf_counter(); tok = enc(z, np.array(starts), W); cost["encode_s"] = time.perf_counter() - t
        t = time.perf_counter()
        f = torch.nn.functional.normalize(tok.to(device).float(), dim=-1); at = {s: i for i, s in enumerate(starts)}
        maps = {}
        for s, rs in reads:
            maps[s, rs] = columns(nearest30(distances(f[at[s]][None], f[[at[x] for x in rs]])).cpu().numpy(), W)[0]
            cost["comparisons"] += 225 * 225 * len(rs)
        cost["match_s"] = time.perf_counter() - t
    for r in rows:
        lo, hi = r["I"]
        o, n = np.zeros(T), np.zeros(T)
        for k in want[r["alarm_id"]]:
            o[k[0]:k[0] + W] += maps[k]; n[k[0]:k[0] + W] += 1
        ok = n[lo:hi].all() and hi > lo
        out[r["alarm_id"]] = o[lo:hi] / n[lo:hi] if ok else None
    return out, cost


def encode(stage, root):
    import propose, torch
    if not (root / "GPU_OK").exists():
        raise SystemExit("GPU_OK missing")
    p = root / "private/pseg" / stage
    C.check_seal(p / "SEAL.json", p)
    eng, af, ro = pinned("eng"), pinned("af350"), pinned("readout")
    from render import normalize
    by = {}
    for r in jsonl(p / "segments.jsonl"):
        by.setdefault(r["key"], []).append(r)
    d = root / "private/zoom" / stage
    fresh(d)
    log = root / "logs" / f"zoom_{stage}.jsonl"
    model = C.env("VIT_MODEL"); weights = C.sha_file(model); eng.model()
    state = eng.model().model.state_dict()
    fp = C.sha(b"".join(k.encode() + v.detach().float().cpu().numpy().tobytes() for k, v in sorted(state.items()) if k.startswith("visual.")))

    def enc(z, st, W):
        tok = torch.empty((len(st), 225, 896), dtype=torch.float16)
        af.encode(z, st, W, tok)
        return tok
    files, tot = [], {W: {} for W in WS}
    for key in sorted(by):
        if (d / f"{key}.npz").exists():
            raise SystemExit("unsealed partial output present; move it away before a new run")
        rows, out = by[key], {}
        x = np.load(propose.x_source(stage, key)[1]); z = normalize(x)
        for W in WS:
            tic = time.perf_counter(); s, cost = encode_file(z, rows, W, enc, eng.DEV, ro.columns)
            for i, v in s.items():
                if v is not None:
                    out[f"W{W}__{i}"] = v
            for k, v in cost.items():
                tot[W][k] = tot[W].get(k, 0) + v
            with open(log, "a") as fh:
                fh.write(json.dumps(dict(cost, key=key, W=W, unavailable=sum(v is None for v in s.values()), seconds=time.perf_counter() - tic, utc=C.utc())) + "\n")
        C.atomic_npz(d / f"{key}.npz", out); files.append(f"{key}.npz")
    info = dict(stage=stage, weights_sha256=weights, visual_state_sha256=fp, pinned=PINNED, batch=64, autocast="fp16", torch=torch.__version__,
                gpu_fraction=os.environ.get("GPU_FRAC"), gpu_peak_bytes=int(torch.cuda.max_memory_allocated()), cost={str(k): v for k, v in tot.items()},
                pseg_seal=C.sha_file(p / "SEAL.json"))
    seal(d, files, **info)
    print(json.dumps(info["cost"]))


# ------------------------------------------------------------------ candidates
def maxima(v):
    """Local maxima inside I: earliest point of a plateau, outside is -inf, a constant I has none. -> [(offset, at_edge)]."""
    n, out, t = len(v), [], 0
    if n == 0 or (v == v[0]).all():
        return out
    while t < n:
        u = t
        while u + 1 < n and v[u + 1] == v[t]:
            u += 1
        if (t == 0 or v[t - 1] < v[t]) and (u + 1 == n or v[u + 1] < v[t]):
            out.append((t, int(t == 0 or u + 1 == n)))
        t = u + 1
    return out


def candidates(v, lo, p):
    """-> dict(all legal maxima, spaced maxima, top three), each ordered by score then time."""
    m = [(lo + t, e) for t, e in maxima(v) if abs(lo + t - p) >= MINDIST]
    m.sort(key=lambda x: (-v[x[0] - lo], x[0]))
    spaced = []
    for t, e in m:
        if all(abs(t - u) >= MINDIST for u, _ in spaced):
            spaced.append((t, e))
    return dict(all=[t for t, _ in m], spaced=[t for t, _ in spaced], top=[t for t, _ in spaced[:MAXC]],
                score=[float(v[t - lo]) for t, _ in spaced[:MAXC]], edge=[e for _, e in spaced[:MAXC]])


def cands(stage, root):
    p, zd, n0 = root / "private/pseg" / stage, root / "private/zoom" / stage, root / "private/n0" / stage
    C.check_seal(p / "SEAL.json", p); C.check_seal(zd / "SEAL.json", zd)
    rows, cache = [], {}
    for r in jsonl(p / "segments.jsonl"):
        k = r["key"]
        if k not in cache:
            cache = {k: (C.load_npz(n0 / f"{k}.npz")["a"], C.load_npz(zd / f"{k}.npz"))}
        a, z = cache[k]
        lo, hi = r["I"]
        o = {x: r[x] for x in ("key", "alarm_id", "seg", "anchor", "I", "how", "in_v1_budget")}
        for s in SOURCES:
            v = a[lo:hi] if s == "A" else z.get(f"W{s[1:]}__{r['alarm_id']}")
            if v is None:
                o[s] = dict(all=[], spaced=[], top=[], score=[], edge=[], reason="unavailable"); continue
            o[s] = candidates(v, lo, r["anchor"]); o[s]["reason"] = "" if o[s]["top"] else "no_candidate"
            far = [t for t in range(lo, hi) if abs(t - r["anchor"]) >= MINDIST]
            const = bool((v == v[0]).all())
            o[s]["best_any"] = r["anchor"] if const else lo + int(np.argmax(v))
            o[s]["best_far"] = min(far, key=lambda t: (-v[t - lo], t))
        n = {s: len(o[s]["top"]) for s in SOURCES}
        o["k3"], o["k4"] = min(n["A"], n["Z240"], n["Z60"]), min(n.values())
        rows.append(o)
    d = fresh(root / "private/cands" / stage)
    write_jsonl(d / "cands.jsonl", rows)
    cnt = dict(segments=len(rows), **{s: dict(with_candidates=sum(bool(r[s]["top"]) for r in rows), candidates=sum(len(r[s]["top"]) for r in rows),
                                              unavailable=sum(r[s]["reason"] == "unavailable" for r in rows)) for s in SOURCES})
    seal(d, ["cands.jsonl"], stage=stage, zoom_seal=C.sha_file(zd / "SEAL.json"), counts=cnt)
    print(json.dumps(cnt))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=("plan", "encode", "cands")); ap.add_argument("stage", choices=("dev", "confirm", "U"))
    a = ap.parse_args(); globals()[a.step](a.stage, C.WORK)
