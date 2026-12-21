"""C0 inputs/identity and C5 isolation (RUN.md B). CPU only, read-only inputs.

python audit_c0.py --zipdir DIR [--zipdir DIR ...] [--exposed MANIFEST.csv ...]
Writes $NF_WORK/archives/<batch>/, $NF_WORK/labels/<batch>.json.gz and
$NF_WORK/cpu/{archive_manifest.csv, split_manifest.csv.gz, isolation.json, c0.json}.
"""
import argparse
import gzip
import json
import os
from multiprocessing import Pool
from pathlib import Path
import shutil
import zipfile

import numpy as np
import pandas as pd

import legacy
import nf
import nf_cohorts

HERE = Path(__file__).resolve().parent
EXP = json.loads((HERE / "archives.json").read_bytes())
NAMES29 = tuple(("A A00 A01 A10 A11 B B00 B01 B10 B11 C D D000 D001 D010 D011 "
                 "D100 D101 D110 D111 v3_P align_MS within000 within111 "
                 "local_P overview_P rot1 rot2 rot3").split())
V2_SEEDS = {"SMOKE2": 2026122300, "S7": 2026122301, "S8": 2026122302, "S9": 2026122303,
            "CLOSE2": 2026122304, "Q3": 2026122305}
V2_EXPECTED = {"SMOKE2": 9, "S7": 576, "S8": 576, "S9": 576, "CLOSE2": 672, "Q3": 544}


def find(zipdirs, name):
    hits = [Path(d) / name for d in zipdirs if (Path(d) / name).is_file()]
    if len(hits) != 1:
        raise FileNotFoundError(name)
    return hits[0]


def verify_sums(root):
    bad, n = [], 0
    for line in (root / "SHA256SUMS").read_text().splitlines():
        h, rel = line.split(None, 1)
        rel = rel.lstrip("*")
        n += 1
        if nf.digest(root / rel) != h:
            bad.append(rel)
    return n, bad


def check_series(args):
    batch, root, rec = args
    path = Path(root) / "local" / (rec["key"] + ".npz")
    out = dict(batch=batch, key=rec["key"], npz=path.is_file())
    try:
        out["npz_sha256"] = nf.digest(path)
        out["npz_ok"] = out["npz_sha256"] == rec["npz_sha256"]
        with np.load(path, allow_pickle=False) as f:
            names = tuple(f.files)
            arrs = {k: f[k] for k in names}
        out["names_ok"] = set(names) == set(NAMES29) and len(names) == 29
        T = rec["T"]
        out["arrays_ok"] = all(a.shape == (T,) and a.dtype.str == "<f8" and a.flags.c_contiguous
                               and np.isfinite(a).all() for a in arrs.values())
        out["scores_ok"] = all(nf.array_sha(arrs[k]) == rec["scores"][k] for k in NAMES29)
        out["alias_ok"] = all(np.array_equal(arrs[a], arrs[b])
                              for a, b in (("A", "A11"), ("B", "B11"), ("D", "D111")))
        out["const_channels"] = ";".join(k for k in nf.CHANNELS if arrs[k].min() == arrs[k].max())
        out["nonfinite_receipt"] = json.dumps(rec.get("nonfinite", {}), sort_keys=True)
        out["channel_sha"] = json.dumps({k: rec["scores"][k] for k in nf.CHANNELS}, sort_keys=True)
    except Exception as exc:  # recorded, gate fails below
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def gz_json(path, obj):
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    with gzip.GzipFile(path, "wb", mtime=0) as g:
        g.write(raw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zipdir", action="append", required=True)
    ap.add_argument("--exposed", action="append", default=[],
                    help="exposed real manifests (input_sha256 column), aggregate use only")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    work = legacy.work()
    arch, labels, cpu = work / "archives", work / "labels", work / "cpu"
    for d in (arch, labels, cpu):
        d.mkdir(exist_ok=True)
    gates, rows = {}, []

    # 1. outer packages against public digests
    for rel, spec in EXP["releases"].items():
        for name, (h, size) in spec["assets"].items():
            p = find(a.zipdir, name)
            got, sz = nf.digest(p), p.stat().st_size
            side = (p.with_name(name + ".sha256").read_text().split()[0]
                    if p.with_name(name + ".sha256").is_file() else "")
            with zipfile.ZipFile(p) as z:
                test = z.testzip()
            rows.append(dict(kind="package", release=rel, impl=spec["impl"], name=name, bytes=sz,
                             sha256=got, expected=h, sidecar=side, zip_test="ok" if test is None else test,
                             ok=got == h and sz == size and side == h and test is None))
    gates["packages"] = all(r["ok"] for r in rows)

    # 2. unpack points and per-batch result members; inner SHA256SUMS
    split, checks = [], {}
    for batch, (rel, pts, res) in EXP["batches"].items():
        dest = arch / batch
        if not (dest / "SHA256SUMS").is_file():
            tmp = arch / (batch + ".part")
            shutil.rmtree(tmp, ignore_errors=True)
            with zipfile.ZipFile(find(a.zipdir, pts)) as z:
                z.extractall(tmp)
            tmp.replace(dest)
        n, bad = verify_sums(dest)
        rdir = dest / "results"
        if not rdir.is_dir():
            rdir.mkdir()
            with zipfile.ZipFile(find(a.zipdir, res)) as z:
                sums = {l.split(None, 1)[1].lstrip("*"): l.split()[0]
                        for l in z.read("SHA256SUMS").decode().splitlines()}
                for m in z.namelist():
                    if m.startswith(batch + "/") and not m.endswith("/") and (
                            m.endswith(("seal.json", "seal.json.sha256", "manifest.csv", "checks.json"))
                            or "/predictions/" in m):
                        data = z.read(m)
                        assert nf.sha(data) == sums[m], m
                        out = rdir / m[len(batch) + 1:]
                        out.parent.mkdir(parents=True, exist_ok=True)
                        out.write_bytes(data)
        seal_bytes = (rdir / "seal.json").read_bytes()
        seal = json.loads(seal_bytes)
        seal_sha = nf.sha(seal_bytes)
        published = EXP["releases"][rel]["seals"][batch]
        sidecar = (rdir / "seal.json.sha256").read_text().split()[0] if (rdir / "seal.json.sha256").is_file() else ""
        rows.append(dict(kind="seal", release=rel, impl=EXP["releases"][rel]["impl"], name=batch + "/seal.json",
                         bytes=len(seal_bytes), sha256=seal_sha, expected=published, sidecar=sidecar,
                         zip_test="", ok=seal_sha == published and sidecar in ("", published)))
        rows.append(dict(kind="points_inner", release=rel, impl=EXP["releases"][rel]["impl"], name=pts,
                         bytes=n, sha256="", expected="", sidecar="", zip_test=";".join(bad[:5]),
                         ok=not bad and n >= len(seal["receipts"])))
        for k, v in seal["predictions"].items():
            got = nf.digest(rdir / "predictions" / k)
            rows.append(dict(kind="prediction", release=rel, impl=EXP["releases"][rel]["impl"],
                             name=f"{batch}/predictions/{k}", bytes=(rdir / "predictions" / k).stat().st_size,
                             sha256=got, expected=v, sidecar="", zip_test="", ok=got == v))
        # roster from the original version
        ro = legacy.roster(batch).reset_index(drop=True)
        sm = pd.DataFrame(seal["manifest"]).drop(columns="status")
        cols = list(ro.columns)
        sm = sm[cols]
        ro_cmp = ro.astype(str).sort_values("key").reset_index(drop=True)
        sm_cmp = sm.astype(str).sort_values("key").reset_index(drop=True)
        roster_ok = ro_cmp.equals(sm_cmp)
        status_ok = all(m["status"] == "ok" for m in seal["manifest"])
        recs = {r["key"]: r for r in seal["receipts"]}
        rec_ok = set(recs) == set(ro.key) and all(recs[k]["input_sha256"] == s for k, s in zip(ro.key, ro.input_sha256))
        with Pool(a.workers) as pool:
            res_rows = pool.map(check_series, [(batch, str(dest), recs[k]) for k in ro.key], chunksize=8)
        res_df = pd.DataFrame(res_rows)
        series_ok = (res_df.get("error") is None or res_df["error"].isna().all()) and \
            res_df[["npz_ok", "names_ok", "arrays_ok", "scores_ok", "alias_ok"]].all().all()
        nonfinite = int(sum(1 for r in recs.values() if r.get("nonfinite")))
        # truth from the original version
        tr = legacy.truth(batch)
        assert set(tr) == set(ro.key)
        role_of = {}
        lab = {}
        for m in ro.to_dict("records"):
            t = tr[m["key"]]
            side = t["side"]
            if side == "normal":
                assert t["events"] == [], m["key"]
            else:
                assert t["events"], m["key"]
            if batch in nf.ROLES["TRAIN"]:
                role = "TRAIN"
            elif batch in nf.ROLES["VAL"]:
                role = "VAL"
            else:
                role = "CAL" if side == "normal" else "EXCLUDED_S6_injected"
            role_of[m["key"]] = role
            block = str(t.get("block") or t["pair"])
            lab[m["key"]] = dict(events=t["events"], side=side, T=int(m["T"]), role=role)
            r = res_df.set_index("key").loc[m["key"]]
            split.append(dict(batch=batch, role=role, key=m["key"], T=int(m["T"]), seed=int(m["seed"]),
                              pair=m["pair"], block=block, source=m["source"], group=m["group"], side=side,
                              n_events=len(t["events"]), widths=";".join(map(str, t["widths"])),
                              input_sha256=m["input_sha256"], npz_sha256=r["npz_sha256"],
                              channel_sha=r["channel_sha"], const_channels=r["const_channels"],
                              windows=int(m["windows"]), source_version=EXP["releases"][rel]["impl"],
                              package=pts))
        if batch == "CLOSE":
            inj = [t for t in tr.values() if t["side"] == "injected"]
            assert all(len(t["events"]) == len(t["pattern"]) for t in inj)
        gz_json(labels / f"{batch}.json.gz", lab)
        checks[batch] = dict(series=len(ro), roster_ok=bool(roster_ok), status_ok=status_ok, receipts_ok=bool(rec_ok),
                             series_ok=bool(series_ok), inner_files=n, inner_bad=len(bad), nonfinite_receipts=nonfinite,
                             const_channel_series=int((res_df.const_channels != "").sum()),
                             roles={r: sum(1 for v in role_of.values() if v == r) for r in sorted(set(role_of.values()))},
                             events=int(sum(len(t["events"]) for t in tr.values())),
                             seal_sha256=seal_sha)
    gates["batches"] = all(c["roster_ok"] and c["status_ok"] and c["receipts_ok"] and c["series_ok"] and c["inner_bad"] == 0
                           for c in checks.values())
    am = pd.DataFrame(rows)
    nf.write_csv(am, cpu / "archive_manifest.csv")
    sp = pd.DataFrame(split)
    nf.write_csv(sp, cpu / "split_manifest.csv.gz")
    gates["archive_rows"] = bool(am.ok.all())
    gates["cal_288"] = int((sp.role == "CAL").sum()) == 288
    gates["train_3520"] = int((sp.role == "TRAIN").sum()) == 3520
    gates["val_1120"] = int((sp.role == "VAL").sum()) == 1120

    # 3. isolation: every role vs every other role and reserved/excluded/test rosters
    pools = {r: sp[sp.role == r] for r in ("TRAIN", "VAL", "CAL", "EXCLUDED_S6_injected")}
    extra = []
    for b in nf.TEST + (nf.SMOKE,):
        d = nf_cohorts.roster(b)
        d["role"] = "TEST" if b != nf.SMOKE else "SMOKE_NF"
        d["batch"] = b
        extra.append(d)
    for b, s in V2_SEEDS.items():
        d = nf_cohorts.roster(b, seed=s, tag="tri-v2", expected=V2_EXPECTED)
        d["role"] = "RESERVED_V2"
        d["batch"] = b
        extra.append(d)
    for kind, b in (("ad", "SMOKE"), ("tri", "SMOKE")):
        d = legacy.cohorts(kind).manifest(b).drop(columns="status")
        d["role"] = "EXCLUDED_SMOKE"
        d["batch"] = f"{kind}_SMOKE"
        extra.append(d)
    ex = pd.concat(extra, ignore_index=True)
    ex["block"] = ex.group.where(~ex.group.isin(["sin", "square", "chirp", "ar"]), ex.pair)
    allrows = pd.concat([sp[["role", "batch", "key", "input_sha256", "pair", "block", "seed"]],
                         ex[["role", "batch", "key", "input_sha256", "pair", "block", "seed"]]], ignore_index=True)
    roles = sorted(allrows.role.unique())
    inter = []
    for i, r1 in enumerate(roles):
        for r2 in roles[i + 1:]:
            A, B = allrows[allrows.role == r1], allrows[allrows.role == r2]
            for col in ("key", "input_sha256", "pair", "block", "seed"):
                sa = set(A[col].astype(str)) - {""}
                sb = set(B[col].astype(str)) - {""}
                same_unit = {r1, r2} == {"CAL", "EXCLUDED_S6_injected"}  # two sides of S6 pairs
                inter.append(dict(role_a=r1, role_b=r2, field=col, overlap=len(sa & sb),
                                  expected="same S6 lock unit; injected side follows CAL isolation"
                                  if same_unit else ""))
    inter = pd.DataFrame(inter)
    within = {}
    for r in roles:
        x = allrows[allrows.role == r]
        within[r] = dict(n=len(x), dup_key=int(x.key.duplicated().sum()),
                         dup_input=int(x.input_sha256.duplicated().sum()))
    exposed = []
    for path in a.exposed:
        e = pd.read_csv(path, dtype=str, keep_default_na=False)
        col = "input_sha256" if "input_sha256" in e else "input_sha"
        s = set(e[col])
        exposed.append(dict(n=len(e), overlap_with_synthetic=len(s & set(allrows.input_sha256))))
    collisions = int(inter[inter.expected == ""].overlap.sum())
    gates["isolation"] = collisions == 0 and all(v["dup_key"] == 0 and v["dup_input"] == 0 for v in within.values()) \
        and all(e["overlap_with_synthetic"] == 0 for e in exposed)
    iso = dict(plan_sha=nf.PLAN_SHA, utc=nf.utc(), roles_count={r: v["n"] for r, v in within.items()},
               within=within, cross_role_overlaps=int(collisions),
               cross_role_table=inter.to_dict("records"), exposed_real_aggregate=exposed,
               training_whitelist=dict(TRAIN=list(nf.ROLES["TRAIN"]), VAL=list(nf.ROLES["VAL"]),
                                       CAL="S6 normal side only"),
               test_rosters={b: dict(n=int((ex.batch == b).sum()),
                                     manifest_sha256=nf.sha(ex[ex.batch == b].drop(columns=["role", "batch", "block"])
                                                            .to_csv(index=False, lineterminator="\n").encode()))
                             for b in nf.TEST + (nf.SMOKE,)},
               gates=gates)
    nf.atomic(cpu / "isolation.json", json.dumps(iso, indent=1, sort_keys=True).encode())
    nf.atomic(cpu / "c0.json", json.dumps(dict(gates=gates, batches=checks, utc=nf.utc()), indent=1,
                                          sort_keys=True).encode())
    print(json.dumps(gates))
    if not all(gates.values()):
        raise SystemExit("C0/C5 gate failed")


if __name__ == "__main__":
    main()
