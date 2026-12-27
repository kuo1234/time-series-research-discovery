"""Pinned lab-side input adapters. No opening modules or truth in this file."""
from pathlib import Path
from hashlib import file_digest
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def pins():
    manifest = HERE/"parents.sha256"
    for line in manifest.read_text(encoding="ascii").splitlines():
        pin, name = line.split()
        require(digest(ROOT/name) == pin, "upstream changed: "+name)


pins()
sys.path.insert(0, str(ROOT/"night15_plan"))
import rank15 as old
import seal15 as io
import shared12 as shared

for module, folder in [(old, "night15_plan"), (io, "night15_plan"), (shared, "night13_plan")]:
    require(Path(module.__file__).resolve().parent == ROOT/folder, "shadowed upstream module")
