"""Collect initial run only: upstream preprocessing changed cwd on import."""
import os
import select
import sys
from pathlib import Path

from pilot import read, stream

work = Path(__file__).resolve().parent
os.chdir(work)
try:
    fd = os.pidfd_open(int(sys.argv[1]))
except ProcessLookupError:
    pass
else:
    select.select([fd], [], [])
    os.close(fd)

names = ["probes.npy", "basis.npy", "random.npy", "probe.json"]
names += [stream.score_store_key(r["id"]) for r in read("sample.json")]
for name in names:
    src = work.parent / name
    if src.exists():
        assert not (work / name).exists()
        assert src.stat().st_mtime >= Path("sample.json").stat().st_mtime
        src.rename(work / name)
if "GPU DONE" not in Path("pilot.log").read_text():
    raise SystemExit("GPU stopped early: inspect pilot.log")
os.execv(sys.executable, [sys.executable, "-Bu", "evaluate.py"])
