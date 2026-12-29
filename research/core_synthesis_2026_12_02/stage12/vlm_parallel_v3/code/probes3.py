"""New fixed probes for v3 (PROBES.md sections 1 to 3): curves, pictures, unlabeled question lists, separate truth.

    $PY -B probes3.py {SMOKE,PILOT,LOCK} [--tasks L3,G3,R3]

LOCK is refused until public/freeze.json exists. The question list holds anonymous ids, the row or letter map and
image digests. Case names, families and expected answers are written to private/truth only.
"""
import argparse, hashlib, itertools, json, math, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vp_common as C, panels3 as PN
from probe_gate import CASES

ROOT = {"SMOKE": 6233299, "PILOT": 6233201, "LOCK": 6233202}
BASES = {"SMOKE": 1, "PILOT": 4, "LOCK": 16}
SMOKE = {"L3": ("s3", "quiet", "blank", "edge"), "G3": ("two12", "joined12", "blank", "edge"), "R3": ("100", "110", "blank", "edge")}
N, MID, SALT = 360, 180, 6233101
s, c = np.sin, np.cos
F = {"PILOT": (s, c, lambda v: abs(s(v)) - .5, lambda v: s(v) + .15 * c(2 * v)),
     "LOCK": (lambda v: s(v + .20 * s(2 * v)), lambda v: .8 * c(v) + .18 * s(3 * v),
              lambda v: .65 * np.tanh(2 * s(v)) + .22 * c(2 * v), lambda v: .75 * c(v) + .20 * s(4 * v))}
F["SMOKE"] = F["PILOT"]


def rng(stage, f, b, stream):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([ROOT[stage], f, b, stream])))


def mother(stage, f, b):
    r = rng(stage, f, b, 0)
    phi, a, sd = r.uniform(0, 2 * math.pi), r.uniform(.06, .12), r.uniform(.002, .007)
    t = np.arange(N)
    clean = .5 + a * F[stage][f](2 * math.pi * (t - MID) / 90 + phi)
    return clean, [rng(stage, f, b, k).normal(0, sd, N) for k in (1, 2, 3)], 1 if b % 2 == 0 else -1


def curves(stage, f, b):
    """{task: {case: drawing input}} for one base. Every variant changes only its registered support."""
    clean, noise, h = mother(stage, f, b)
    x = clean + noise[0]

    def add(idx, val, src=x):
        y = src.copy(); y[idx] = y[idx] + val
        return y
    A, w0 = .24 * h, MID - 2
    L = {f"s{i}": add(w0 + i, A) for i in range(5)}
    L.update(quiet=x.copy(), outside=add(MID + 4, A), wide=add(np.arange(MID - 4, MID + 5), A))
    L = {k: dict(z=v, s=w0) for k, v in L.items()}; L["blank"] = L["s0"]
    bump = h * (.12 + .14 * np.sin(np.pi * (np.arange(5) + .5) / 5)); i = MID - 20; G = {}
    for g in (1, 4, 12, 32):
        j = i + 5 + g
        two = add(np.r_[i:i + 5, j:j + 5], np.r_[bump, bump])
        G[f"two{g}"] = dict(z=two, p=i + 2, q=j + 2)
        G[f"joined{g}"] = dict(z=add(np.arange(i + 5, j), .12 * h, two), p=i + 2, q=j + 2)
    G["wrong"] = dict(z=G["two12"]["z"], p=i + 8, q=i + 17 + 8); G["quiet"] = dict(z=x.copy(), p=i + 2, q=i + 17 + 2); G["blank"] = G["two4"]
    w = (1, 5, 11, 19)[(f + b) % 4]; at = MID - w // 2 + np.arange(w); peak = .22 * h * np.sin(np.pi * (np.arange(w) + .5) / w)
    row = {(r, k): (add(at, peak, clean + noise[r]) if k else clean + noise[r])[MID - 90:MID + 90] for r in range(3) for k in (0, 1)}
    R = {k: {n: row[r, int(k[r])] for r, n in enumerate("Q12")} for k in ("111", "100", "000", "011", "110", "010")}; R["blank"] = R["100"]
    if stage == "SMOKE":
        cut = x[:MID + 30].copy()
        L["edge"], G["edge"] = dict(z=cut, s=MID + 25), dict(z=cut, p=MID + 10, q=MID + 28)
        R["edge"] = dict(R["100"], Q=np.r_[R["100"]["Q"][:140], np.full(40, np.nan)])
    for d in [*L.values(), *G.values()]:
        assert np.isfinite(d["z"]).all() and -.1 < d["z"].min() and d["z"].max() < 1.1
    assert stage == "SMOKE" or all(np.isfinite(v).all() and -.1 < v.min() and v.max() < 1.1 for d in R.values() for v in d.values())
    return dict(L3=L, G3=G, R3=R), dict(polarity=h, width=w)


def layout(stage, key, task, unit=0):
    """Registered display order: SHA-256 of the UTF-8 text, big endian, modulo the lexicographic permutations."""
    if task == "G3":
        return ""
    p = list(itertools.permutations(sorted("ABCDE" if task == "L3" else "Q12")))
    return "".join(p[int.from_bytes(hashlib.sha256(f"v3|{stage}|{key}|{task}|{unit}|{SALT}".encode()).digest(), "big") % len(p)])


def picture(task, d, order, view, blank=False):
    if task == "L3":
        return PN.l3(d["z"], d["s"], order if view == 1 else order[2:] + order[:2], blank)
    if task == "G3":
        return PN.g3(d["z"], d["p"], d["q"], view == 2, blank)
    o = order if view == 1 else order[1:] + order[:1]
    return PN.r3([d[k] for k in o], blank)


def base(a):
    root, stage, tasks, f, b = a
    data, info = curves(stage, f, b); r = rng(stage, f, b, 4)
    ident = lambda: r.bytes(10).hex()
    key, q, truth = ident(), [], []
    for task in ("L3", "G3", "R3"):
        order = layout(stage, key, task)
        for case in SMOKE[task] if stage == "SMOKE" else CASES[task]:
            pid, names = ident(), (ident(), ident())
            if task not in tasks:
                continue
            truth.append(dict(stage=stage, task=task, family=f, base=b, case=case, order=order, probe=pid, group=key, **info))
            for view, name in enumerate(names, 1):
                png = picture(task, data[task][case], order, view, case == "blank")
                p = root / "private/panels" / stage / f"{name}.png"; p.write_bytes(png)
                q.append(dict(stage=stage, task=task, question_id=name, probe=pid, view=view, order=order, path=p.relative_to(root).as_posix(), image_sha256=C.sha(png), layout=PN.LAYOUT))
    z = {f"{t}__{k}__{n}": np.asarray(v) for t in tasks for k, d in data[t].items() for n, v in d.items()}
    C.atomic_npz(root / "private/inputs" / stage / f"{key}.npz", z)
    return q, truth


def jsonl(path, rows):
    C.atomic_bytes(path, "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()); os.chmod(path, 0o400)


def build(root, stage, tasks, procs=8):
    if stage == "LOCK" and not (root / "public/freeze.json").exists():
        raise SystemExit("LOCK needs public/freeze.json")
    qd = root / "private/queue" / stage
    if qd.exists():
        raise SystemExit("already built: " + stage)
    for d in ("panels", "inputs", "truth"):
        (root / "private" / d / stage).mkdir(parents=True)
    fam = 1 if stage == "SMOKE" else 4
    jobs = [(root, stage, tasks, f, b) for f in range(fam) for b in range(BASES[stage])]
    if procs > 1:
        with ProcessPoolExecutor(procs) as ex:
            res = list(ex.map(base, jobs))
    else:
        res = [base(j) for j in jobs]
    rows, truth = [x for q, _ in res for x in q], [x for _, t in res for x in t]
    assert len({x["question_id"] for x in rows}) == len(rows) == 2 * len(truth)
    qd.mkdir(parents=True); files = {}
    for t in tasks:
        o = sorted((x for x in rows if x["task"] == t), key=lambda x: hashlib.sha256(f"send|v3|{stage}|{x['question_id']}".encode()).hexdigest())
        jsonl(qd / f"{t}.jsonl", o); files[f"{t}.jsonl"] = C.sha_file(qd / f"{t}.jsonl")
    jsonl(root / "private/truth" / stage / "design.jsonl", truth)
    C.atomic_bytes(qd / "SEAL.json", C.dump(dict(utc=C.utc(), stage=stage, tasks=list(tasks), counts={t: sum(x["task"] == t for x in rows) for t in tasks}, files=files,
        truth_sha256=C.sha_file(root / "private/truth" / stage / "design.jsonl"), inputs={p.stem: C.sha_file(p) for p in sorted((root / "private/inputs" / stage).glob("*.npz"))}, code=C.code_sha(("probes3.py", "panels3.py", "render.py", "vp_common.py")))))
    print("BUILT", stage, len(rows), "questions", (qd / "SEAL.json").read_text().split('"counts"')[1][:80].replace("\n", " "))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=tuple(ROOT)); ap.add_argument("--tasks", default="L3,G3,R3"); a = ap.parse_args()
    build(C.WORK, a.stage, tuple(a.tasks.split(",")))
