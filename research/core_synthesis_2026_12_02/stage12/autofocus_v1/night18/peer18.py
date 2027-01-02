"""Reuse the pinned VP4 endpoint with the new opening and one array per request."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import peer17
assert __debug__ and peer17.digest(Path(peer17.__file__))=="1f9e198c89cacf5d15c59ae2e172dab5bb3135e60a8a0b911df6dd4535c7e2eb"
assert peer17.digest(Path(__file__))==sys.argv[2]
peer17.NEW=["curve"]
peer17.OPEN=sys.argv[3]
peer17.main(sys.argv[1],peer17.digest(Path(peer17.__file__)))
