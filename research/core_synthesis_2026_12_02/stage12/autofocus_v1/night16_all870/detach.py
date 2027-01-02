"""Run one named batch on the host. The SSH observer can disconnect safely."""
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def launch(name, command):
    if not re.fullmatch("[a-z0-9_]+",name) or not command:
        raise ValueError("expected a fresh log name and command")
    os.umask(0o077)
    with (HERE/(name+".log")).open("xb") as stream:
        proc = subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=stream,
                                stderr=subprocess.STDOUT,start_new_session=True,
                                env=dict(os.environ,NUMPY_MADVISE_HUGEPAGE="0"))
    print("detached",name,proc.pid,flush=True)
    return proc.wait()


if __name__=="__main__":
    sys.exit(launch(sys.argv[1],sys.argv[2:]))
