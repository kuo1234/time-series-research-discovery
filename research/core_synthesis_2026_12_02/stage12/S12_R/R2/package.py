"""Index the fixed lab score tree without modifying any NPZ."""
from evaluate import rows, L, V, code_sha
from pathlib import Path
import json
import shutil

root = Path("full")
paths = []
for sid,r in rows.items():
    if r["E"]:
        continue
    for arm in ("G120","G60"):
        npz = root/"points"/L.key(sid)/(arm+".npz")
        sidecar = npz.with_suffix(".json")
        m = json.loads(sidecar.read_text())
        assert m["id"] == sid and m["train_end"] == r["cut"] and m["code_sha"] == code_sha
        assert m["npz_sha256"] == L.sha_file(npz)
        paths.extend((npz,sidecar))
assert len(paths) == 1800 and set(paths) == set(p for p in (root/"points").rglob("*") if p.is_file())
for p in [V/"evaluation_metadata.csv",Path("code.json")]:
    paths.append(Path(shutil.copyfile(p,root/p.name)))
manifest = root/"SHA256SUMS"
manifest.write_text("".join(f"{L.sha_file(p)}  {p.relative_to(root)}\n" for p in sorted(paths)))
print(len(paths),sum(p.stat().st_size for p in paths),L.sha_file(manifest))
