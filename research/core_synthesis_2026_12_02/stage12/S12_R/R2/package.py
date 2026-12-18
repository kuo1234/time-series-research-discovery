"""Build G60 v3 after the G60 evaluator exits successfully; never alter G120."""
import csv
import json
import shutil
from pathlib import Path
import numpy as np
import engine as e
from identity import b0, require
from preprocessing_id import sha


def build(root):
    for name in ("verify_G60","evaluate"):
        require(Path(name+".status").read_text().strip()=="0",name)
    info = json.loads(Path("g60/evaluation.json").read_text())
    require(info["entrypoint_sha"]==e.L.sha_file("evaluate.py") and info["code_sha"]==e.code_sha,"code")
    meta_sha = e.L.sha_file("g60/evaluation.json")
    with open("g60/series.csv") as f:
        results = [r for r in csv.DictReader(f) if r["E"]=="0"]
    require(len(results)==1350 and all(r["evaluation_sha"]==meta_sha and
            r["entrypoint_sha"]==info["entrypoint_sha"] for r in results),"G60 series")
    with (root/"series.csv").open("w") as f:
        writer = csv.DictWriter(f,fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    for sid in sorted(e.cost):
        key,r = e.L.key(sid),e.rows[sid]
        src = Path("full/points")/key/"G60.npz"
        m = json.loads(src.with_suffix(".json").read_text())
        require(m["id"]==sid and m["train_end"]==r["cut"] and m["code_sha"]==e.code_sha,sid)
        folder = root/"points"/key
        folder.mkdir(parents=True)
        npz = Path(shutil.copyfile(src,folder/src.name))
        require(m["npz_sha256"]==e.L.sha_file(npz),sid)
        on,extra = e.L.grid(r["T"],60,15)
        starts = np.union1d(on,extra)
        refs = on[b0.reference_ids(len(on))]
        legal = len(refs)-np.searchsorted(refs,starts+60)+np.searchsorted(refs,starts-60,side="right")
        require(sha(starts)==m["starts_sha256"] and
                int(((starts+60>r["cut"]) & (legal<3)).sum())==m["legal_test_lt3"],sid)
        with np.load(npz) as data:
            require(sha(data["points"])==m["points_sha256"],sid)
            m.update(coverage_sha=sha(data["coverage"]),finite_sha=sha(np.isfinite(data["points"])))
        m.update(stride=15,offset=0,tail=extra.tolist(),legal_reference_counts=legal.tolist(),
                 host="lab2" if sid in e.e1 else "lab",entrypoint_sha=info["entrypoint_sha"],evaluation_sha=meta_sha)
        npz.with_suffix(".json").write_text(json.dumps(m,sort_keys=True)+"\n")
    for p in [e.V/"evaluation_metadata.csv",Path("g60/evaluation.json"),Path("lab2_z.json"),
              Path("verify_G60.log"),Path("verify_G60.status"),Path("evaluate.status"),
              Path("verify_shard.py"),Path("evaluate.py"),Path("engine.py"),Path("identity.py"),
              Path("provenance.py"),Path("package.py")]:
        shutil.copyfile(p,root/p.name)
    paths = sorted(p for p in root.rglob("*") if p.is_file())
    manifest = root/"SHA256SUMS"
    manifest.write_text("".join(f"{e.L.sha_file(p)}  {p.relative_to(root)}\n" for p in paths))
    print(len(paths)+1,sum(p.stat().st_size for p in paths)+manifest.stat().st_size,e.L.sha_file(manifest))


if __name__ == "__main__":
    tmp = Path("v3_G60.partial")
    tmp.mkdir()
    build(tmp)
    tmp.rename("v3_G60")
