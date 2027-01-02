"""Attach to a running Linux batch, then start the independent repeat and oracle checks."""
import os,select,subprocess,sys
from pathlib import Path

home=Path(__file__).resolve().parent
pid=int(sys.argv[1])
pin=sys.argv[2]
fd=os.pidfd_open(pid)
assert b"run17.sh\0native\0"+pin.encode() in Path(f"/proc/{pid}/cmdline").read_bytes()
select.select([fd],[],[])
os.close(fd)
assert (home/"native1.log").read_text().count("DONE native")==8
assert len(list((home/"native").glob("*.json")))==870
jobs=[subprocess.Popen(["bash",str(home/"run17.sh"),job,pin,n,d]) for job,n,d in
      (("repeat","6","logs6"),("oracle","2","logs7"))]
assert [p.wait() for p in jobs]==[0,0]
