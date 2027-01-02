"""Import only the pinned, label-free NIGHT13 prediction modules."""
import hashlib
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/"night13_plan"
PINS = {
    "rank13.py":"853d9e897d813fefccd1074cae1ac1db036dc6265bc259664e4bb619f73f0956",
    "shared12.py":"c6740f905e5c6bd20f574e27c6d83a965001df5116dc9c1f03d68011fbad5419",
    "branches13.py":"569c5528ff80d6d2a9e309b92e617091ddd9499c0a01e39081e3b800cd2856af",
    "seal13.py":"ade28e760bb3beca97b13b3ab586f1b8d58c8e9d5cff2c971796acbcbbc82792",
    "cf13.py":"ff28b518ad172f779d9ceb2b1bf200d2e082e9da8e76f415c6151347fd9f9fc2",
}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def verify():
    for name,pin in PINS.items():
        if digest(OLD/name)!=pin:
            raise ValueError(f"Unexpected NIGHT13 dependency: {name}")


verify()
sys.path.insert(0,str(OLD))
import rank13 as rank
import branches13 as old
import seal13 as io13
import cf13 as cf

for name in PINS:
    if Path(sys.modules[name[:-3]].__file__).resolve()!=OLD/name:
        raise ImportError(name)
