"""Validate three blind receipts and their smoke subsets. No opening imports."""
from controls import HERE, ROOT, io, roster, seal16, PRIOR, require
import sys
import time
from datetime import datetime
import numpy as np

PRE = "83f3e73c446a4087e430bfd47096328a5e6be28c70d5f37809cf5c2c3f9ee2df"
SMOKE = dict(rank="smoke_r",outside="smoke_b",controls="smoke_x")


def check_all(pre,lanes):
    keys = io.blind(ROOT/"night11")
    files,times = {},{}
    require(pre["plan_files"]==seal16.code(),"plan")
    for lane,sm in SMOKE.items():
        path = HERE/lane
        rec = io.read(path/"sealed.json",lanes[lane])
        cfg = io.read(path/"freeze.json",rec["freeze"])
        require(cfg["lane"]==lane and not cfg["smoke"] and cfg["code"]==pre["plan_files"]
                and cfg["n11"]==pre["n11"] and rec["replayed"]==396,"seal")
        if lane=="controls":
            require(cfg["prior"]==PRIOR and cfg["driver"]==pre["controls_sha256_or_reason"]
                    and cfg["n14"]==pre["n14"],"control pin")
        else:
            seal16.verify(path,lanes[lane],lane,keys)
        roster(rec["files"],keys)
        require(datetime.fromisoformat(pre["precommit_utc"]).timestamp()<cfg["at"]<rec["at"]<=time.time(),"clock")
        times[lane] = dict(freeze=rec["freeze"],start=cfg["at"],end=rec["at"])
        sample = io.read(HERE/sm/"sealed.json",pre["smoke"][sm])["files"]
        roster(sample,sorted(keys)[:4])
        files[lane] = rec["files"]
        for k,pins in rec["files"].items():
            io.check(path/f"{k}.json",pins["meta"])
            if lane=="rank":
                io.check(path/f"{k}.npz",pins["pred"])
            if k in sample:
                require(sample[k]["meta"]==pins["meta"],"smoke drift")
                if lane=="rank":
                    with np.load(io.check(HERE/sm/f"{k}.npz",sample[k]["pred"])) as ref, np.load(path/f"{k}.npz") as cur:
                        require(cur.files==ref.files and all(cur[a].tobytes()==ref[a].tobytes()
                                                             for a in ref.files),"rank drift")
    for k in keys:
        extra = io.read(HERE/f"controls/{k}.json",files["controls"][k]["meta"])
        require(extra["rank_meta"]==files["rank"][k]["meta"],"rank decisions")
        base = io.read(HERE/f"outside/{k}.json",files["outside"][k]["meta"])
        for field,value in extra["supply"].items():
            if field=="output":
                require(all(base[field][a]==v for a,v in value.items()),"marks")
            else:
                require(base[field]==value,field)
    return times,files


def publish(rank,outside,controls):
    pre = io.read(HERE/"precommit.json",PRE)
    for name,key in (("controls.py","controls_sha256_or_reason"),("protocol.md","protocol_sha256"),
                     ("environment.txt","environment_sha256")):
        io.check(HERE/name,pre[key])
    lanes = dict(rank=rank,outside=outside,controls=controls)
    times,_ = check_all(pre,lanes)
    public = dict(precommit=PRE,lanes=lanes,times=times,replayed=396,smoke=4,
                  checker=io.sha(HERE/"commitment.py"),at=time.time())
    print("PUBLIC",io.save(HERE/"freeze_public.json",public))


if __name__=="__main__":
    require(__debug__,"assertions required")
    publish(*sys.argv[1:])
