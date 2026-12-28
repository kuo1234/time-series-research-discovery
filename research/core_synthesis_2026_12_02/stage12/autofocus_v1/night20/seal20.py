"""Original-host verification, unique archive creation and clean extraction."""
import os,sys,subprocess,hashlib,json,zipfile,stat
from pathlib import Path
os.umask(0o077)
base=Path(__file__).resolve().parent
dest=base/sys.argv[1]
assert dest.parent==base and dest.name.startswith("release_") and not dest.is_symlink()
name="night20_results_v1"
root=dest/name
src=base/sys.argv[3]
assert src.parent==base and src.name.startswith("public")
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(root/"SHA256SUMS")==sys.argv[2]
audit=json.loads((root/"audit.json").read_bytes())
assert sha(src/"audit.json")==sha(root/"audit.json")
for f,h in audit["tables"].items():
    assert Path(f).name==f and sha(src/f)==sha(root/f)==h
for f,h in audit["code"].items():
    assert sha(root/"code/night20"/f)==sha(base/f)==h
files={p.relative_to(dest).as_posix() for p in root.rglob("*") if p.is_file()}
assert not any(p.is_symlink() for p in root.rglob("*"))
def run(root):
    subprocess.run(["sha256sum","-c","--quiet","SHA256SUMS"],cwd=root,check=True)
    subprocess.run(["bash","../night10/run.sh",str(root/"verify_public.py")],check=True)
run(root)
archive=name+".zip"
assert not (dest/archive).exists()
subprocess.run(["zip","-X","-qr",archive,name],cwd=dest,check=True)
with (dest/(archive+".sha256")).open("xb") as out:
    subprocess.run(["sha256sum",archive],cwd=dest,stdout=out,check=True)
subprocess.run(["sha256sum","-c",archive+".sha256"],cwd=dest,check=True)
subprocess.run(["unzip","-tq",archive],cwd=dest,check=True)
with zipfile.ZipFile(dest/archive) as z:
    assert len(z.namelist())==len(set(z.namelist())) and not z.testzip()
    assert all(not stat.S_ISLNK(i.external_attr>>16) for i in z.infolist())
    assert {i.filename for i in z.infolist() if not i.is_dir()}==files
    assert all(z.read(f)==(dest/f).read_bytes() for f in files)
    assert all(i.filename.startswith(name+"/") and ".." not in i.filename.split("/") for i in z.infolist())
    z.extractall(dest/"unpacked")
run(dest/"unpacked"/name)
print("RELEASE",sha(dest/archive),len(files))
