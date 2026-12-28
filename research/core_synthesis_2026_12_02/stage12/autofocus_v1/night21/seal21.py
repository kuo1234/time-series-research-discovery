"""Run on the original host. Validate the clean tree and both sides of ZIP creation."""
from pathlib import Path
import sys,json,os,stat,zipfile,subprocess as sp,hashlib,re

H=Path(__file__).resolve().parent
NAME="night21_results_v1"

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def verify(root):
    sp.run(["sha256sum","-c","--quiet","SHA256SUMS"],cwd=root,check=True)
    sp.run(["bash",H.parent/"night20/run20.sh","1",root/"verify_public.py",root],check=True)

def seal(folder,pin,source):
    assert re.fullmatch(r"release_[a-f0-9]{12}",folder)
    assert re.fullmatch("public[0-9]+",source)
    dest=H/folder
    root=dest/NAME
    assert not dest.is_symlink() and not root.is_symlink()
    assert not any(p.is_symlink() for p in root.rglob("*"))
    assert sha(root/"SHA256SUMS")==pin
    manifest=json.loads((root/"manifest.json").read_bytes())
    assert folder=="release_"+manifest["revision"][:12]
    assert sha(root/"audit.json")==sha(H/source/"audit.json")
    audit=json.loads((root/"audit.json").read_bytes())
    for name,h in audit["tables"].items():
        assert Path(name).name==name and sha(root/name)==sha(H/source/name)==h
    for name,h in audit["code"].items():
        assert Path(name).name==name and sha(root/"code/night21"/name)==sha(H/name)==h
    assert sha(H/"opened.json")==audit["s2"] and sha(H/"ledger.json")==audit["ledger"]
    verify(root)
    archive=dest/(NAME+".zip")
    external=archive.with_suffix(".zip.sha256")
    assert not archive.exists() and not external.exists() and not (dest/"unpacked").exists()
    files={p.relative_to(dest).as_posix() for p in root.rglob("*") if p.is_file()}
    with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name in sorted(files):
            z.writestr(name,(dest/name).read_bytes())
    with external.open("x") as f:
        f.write(sha(archive)+"  "+archive.name+"\n")
    sp.run(["sha256sum","-c",external.name],cwd=dest,check=True)
    sp.run(["unzip","-tq",archive],check=True)
    with zipfile.ZipFile(archive) as z:
        assert not z.testzip() and len(z.namelist())==len(files) and set(z.namelist())==files
        assert all(not stat.S_ISLNK(i.external_attr>>16) for i in z.infolist())
        assert all(z.read(f)==(dest/f).read_bytes() for f in files)
        z.extractall(dest/"unpacked")
    verify(dest/"unpacked"/NAME)
    print("RELEASE",sha(archive),archive.stat().st_size,len(files))

if __name__=="__main__":
    os.umask(0o077)
    seal(*sys.argv[1:])
