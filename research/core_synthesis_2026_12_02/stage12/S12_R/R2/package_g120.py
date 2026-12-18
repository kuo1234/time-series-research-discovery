"""Build the standalone v3 G120 input tree, checking every score against primary."""
import json
import shutil
from pathlib import Path
from engine import rows, e1, preprocess, expected_z, checked, require, L, V
import hashlib
from preprocessing_id import sha

root = Path("v3_G120")
root.mkdir(exist_ok=False)
for name in ("verify_G120","primary"):
    require(Path(name+".status").read_text().strip()=="0",name)
primary = json.loads(Path("primary.json").read_text())["rows"]
code_sha = hashlib.sha256(json.dumps(json.loads(Path("g120/code.json").read_text()),sort_keys=True).encode()).hexdigest()
require(len(primary)==450 and {r["id"] for r in primary}=={s for s in rows if not rows[s]["E"]},"roster")
for p in primary:
    sid = p["id"]
    r,key = rows[sid],L.key(sid)
    x,_ = L.load(sid)
    z = expected_z(sid,r,x,e1,preprocess)
    pts,m = checked(Path("full/points"),sid,key,r["T"],r["cut"],z,"G120",120,30)
    require(p["local_points_sha"]==m["points_sha256"] and p["z"]==z and p["code_sha"]==code_sha,sid)
    folder = root/"points"/key
    folder.mkdir(parents=True)
    npz = folder/"G120.npz"
    shutil.copyfile(Path("full/points")/key/npz.name,npz)
    metadata = dict(m,train_end=r["cut"],x_sha256=sha(x),code_sha=code_sha,
                    npz_sha256=L.sha_file(npz),host="lab2" if sid in e1 else "lab")
    (folder/"G120.json").write_text(json.dumps(metadata,sort_keys=True,indent=2)+"\n")
for path in [V/"evaluation_metadata.csv",Path("g120/code.json"),Path("primary.json"),
             Path("primary.status"),Path("verify_G120.status"),Path("verify_G120.log"),
             Path("lab2_z.json"),Path("verify_shard.py"),Path("primary.py"),Path("identity.py")]:
    original = Path("frozen_G120")/path.name
    shutil.copyfile(original if original.exists() else path,root/path.name)
paths = sorted(p for p in root.rglob("*") if p.is_file())
manifest = root/"SHA256SUMS"
manifest.write_text("".join(f"{L.sha_file(p)}  {p.relative_to(root)}\n" for p in paths))
print(len(paths),sum(p.stat().st_size for p in paths),manifest.stat().st_size,L.sha_file(manifest))
