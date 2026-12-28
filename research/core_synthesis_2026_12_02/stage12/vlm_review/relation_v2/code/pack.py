"""Package an audited PUBLIC staging directory, never a runner's working directory."""
from hashlib import sha256
from pathlib import Path
import sys
import zipfile
from legacy import require

REQUIRED = set(("README.md freeze.json runs.csv files.csv counts.csv paired.csv losses.csv "
                "supply.csv guard.csv cost.csv receipts.csv checks.json deviations.md "
                "environment.txt reproduce.sh gap.csv matching.csv bounds.csv "
                "allocation.csv relations.csv localization.csv effects.csv eligibility.csv "
                "source.csv opportunities.csv twins.csv factorial.csv").split())
OPTIONAL = {"errors.csv", "thresholds.csv"}


def package(root, target):
    require(root.is_dir() and not root.is_symlink(), "check public root")
    require(target.suffix == ".zip" and not target.exists()
            and not target.resolve().is_relative_to(root.resolve()), "use new external zip")
    side = Path(str(target)+".sha256")
    require(not side.exists(), "sidecar exists")
    entries = {}
    for path in sorted(root.rglob("*")):
        name = path.relative_to(root).as_posix()
        require(not path.is_symlink(), "no symlinks")
        if path.is_dir():
            require(name == "code", "only flat code subdirectory")
            continue
        ok = name in REQUIRED | OPTIONAL or path.parent == root/"code" and path.suffix in {".py", ".sh", ".md"}
        require(ok and path.is_file() and path.stat().st_size, "unknown or empty file: "+name)
        data = path.read_bytes()
        require(b"\x00" not in data and data.decode("utf-8").strip(), "text only")
        entries[name] = data
    missing = (REQUIRED | {"code/reproduce.py","code/legacy.py","code/protocol.py","code/metrics.py","code/views.py"}) - entries.keys()
    require(not missing, "missing: "+str(sorted(missing)))
    manifest = "".join(f"{sha256(data).hexdigest()}  {name}\n" for name, data in entries.items())
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for name, content in entries.items():
            z.writestr(name, content)
        z.writestr("SHA256SUMS", manifest)
    with zipfile.ZipFile(target) as z:
        require(z.testzip() is None and z.read("SHA256SUMS").decode() == manifest, "ZIP verification")
        require(all(z.read(n) == d for n, d in entries.items()), "content differs")
    with side.open("x") as f:
        f.write(f"{sha256(target.read_bytes()).hexdigest()}  {target.name}\n")
    print(side.read_text().strip())


if __name__ == "__main__":
    package(*map(Path, sys.argv[1:]))
