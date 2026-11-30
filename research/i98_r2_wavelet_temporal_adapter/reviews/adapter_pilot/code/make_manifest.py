"""split_manifest.json + hashes.sha256 for the pilot (run on kuo after training, before scoring).
usage: python make_manifest.py <pilot_dir> <out_dir>"""
import hashlib
import json
import sys
from pathlib import Path

import pilot_events as pe

HOME = Path.home()


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    pilot, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    T = HOME / "i96_r1" / "teacher"
    meta = {sp: json.loads((T / f"{sp}_meta.json").read_text())["series"] for sp in ("train", "val")}
    sel = pe.choose_event_bases()
    man = dict(protocol="reviews/adapter_pilot/PILOT_PROTOCOL.md", train_gens=list(pe.TRAIN_GENS))
    man["train_normal"] = [dict(gen=g, seed=s, base_index=i, rows=meta["train"][i]["rows"], img_sha1=meta["train"][i]["img_sha1"]) for g, s, i in pe.teacher_plan("train")]
    man["val_normal"] = [dict(gen=g, seed=s, base_index=i, rows=meta["val"][i]["rows"], img_sha1=meta["val"][i]["img_sha1"]) for g, s, i in pe.teacher_plan("val")]
    em = json.loads((pilot / "data" / "events_meta.json").read_text())
    man["events"] = [dict(index=m["index"], split=m["split"], gen=m["gen"], seed=m["seed"], base_index=m["base_index"], event_id=m["event_id"], family=m["family"],
                          spec=m["spec"], events=m["labels"]["events"], raw_sha256=m["raw_sha256"], z_sha256=m["z_sha256"], img_sha256=m["img_sha256"]) for m in em]
    assert [(m["split"], m["gen"], m["seed"], m["event_id"]) for m in em] == [(s["split"], s["gen"], s["seed"], s["event_id"]) for s in sel]
    p1 = json.loads((HOME / "i96_r1" / "p1" / "run" / "plan.json").read_text())["cases"]
    man["E1"] = [dict(index=c["index"], base=c["base"], cond=c["cond"], raw_sha256=c["raw_sha256"]) for c in p1]
    fp = json.loads((HOME / "i98_r2" / "out" / "frequency_clip" / "plan.json").read_text())["fixture"]
    man["E2"] = [dict(base=f["base"], cond=f["cond"], raw_sha256=f["raw_sha256"]) for f in fp]
    tr = {(m["gen"], m["seed"]) for m in man["train_normal"]}
    va = {(m["gen"], m["seed"]) for m in man["val_normal"]}
    e1b = {c["base"] for c in man["E1"]}
    e2b = {c["base"] for c in man["E2"]}
    man["checks"] = dict(train_val_disjoint=not (tr & va), train_gens_in_E1_gens=sorted({g for g, _ in tr} & {b.split("_")[0] for b in e1b}),
                         train_seeds_in_E1=sorted({s for _, s in tr | va} & {int(b.split("_")[1]) for b in e1b}),
                         train_seeds_in_E2=sorted({s for _, s in tr | va} & {int(b.split("_")[1]) for b in e2b}))
    (out / "split_manifest.json").write_text(json.dumps(man, indent=1))
    lines = []
    files = [T / f"{s}_{k}" for s in ("train", "val") for k in ("coarse.npy", "z.npy", "meta.json")]
    files += [pilot / "data" / n for n in ("events_tokens.npy", "events_z.npy", "events_meta.json", "z_repro.json", "encode_ledger.json")]
    files += sorted((pilot / "runs").glob("*.pt")) + sorted((pilot / "runs").glob("*.json"))
    files += sorted((HOME / "i96_r1" / "p1" / "run" / "tokens").glob("*.npz"))
    files += sorted((HOME / "i98_r2" / "out" / "frequency_clip" / "tokens").glob("*.npy")) + [HOME / "i98_r2" / "out" / "frequency_clip" / "plan.json"]
    files += sorted((pilot / "code").glob("*.py")) + [pilot / "code" / "run_all.sh"]
    for f in files:
        lines.append(f"{sha(f)}  {str(f).replace(str(HOME), '~')}")
    (out / "hashes.sha256").write_text("\n".join(lines) + "\n")
    print(len(lines), man["checks"])


if __name__ == "__main__":
    main()
