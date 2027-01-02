"""Private post-opening loader. Pin old generic and platform-specific records separately."""
import os,sys,time
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
P=H.parent
sys.path[:0]=[str(H),str(P/"night17")]
import score17 as m
from blind18 import NEW,read,s,sha,signature,PRIMARY
from peer17 import PINS
from collections import defaultdict
from report870 import panels,save

OLDPIN="320068e9b472db75821bd257a4fd3117d214e4b0517dadaccd543fb6190e3ce3"
LEDGER="cf775b2a787e0fbca40862557c5aa68f40e653951de44498d8b86eb95d369122"
ARMS=list(m.ARMS)+NEW

class Batch:
    def __init__(self,pin):
        self.pin=pin
        op=read(H/"opened.json",pin)
        self.root=H/op["batch"]
        cfg=read(self.root/"freeze.json",op["s0"])
        sealed=read(self.root/"sealed.json",op["s1"])
        assert cfg["code"]==signature() and sealed["freeze"]==op["s0"] and op["primary"]==PRIMARY
        assert cfg["utc"]<sealed["utc"]<op["utc"]<=time.time()
        self.files=sealed["files"]
        self.items=m.setup(OLDPIN)
        led=read(m.H/"public3_ledger.json",LEDGER)
        assert led["pin"]==OLDPIN and self.items.keys()==self.files.keys()==led["files"]["native"].keys()
        self.old=led["files"]
        self.keys=sorted(self.items)
        reg=m.prior.registry()
        self.panels,self.src=panels(reg,self.keys)
        owner=[set(read(P/f"vit_parallel4/private/REAL/jobs/{i}/manifest.json",h)["truth"].values()) for i,h in enumerate(PINS)]
        sources=defaultdict(list)
        self.owners={}
        for k,d in self.items.items():
            self.owners[k]=[i for i,u in enumerate(owner) if d["truth"] in u]
            assert self.owners[k] and d["n"]==self.files[k]["n"]
            sources[reg[k]["source"]].append(k)
        self.repeat={min(keys,key=lambda k:(self.items[k]["n"],k)) for keys in sources.values()}
        assert len(self.repeat)>=23

    def previous(self,k,job="native"):
        r=read(m.H/job/(k+".json"),self.old[job][k])
        assert r["pin"]==OLDPIN and r["truth"]==self.items[k]["truth"] and r["key"]==k
        return r

    def meta(self,k):
        return read(self.root/(k+".json"),self.files[k]["meta"])

    def new(self,k):
        return m.op.array(self.root/(k+".npz"),self.files[k]["pred"])

    def labels(self,k):
        d=self.items[k]
        lab=m.op.array(m.op.VP/f"private/REAL/labels/{d['name']}.npz",d["truth"])
        y=lab["y"].astype(int)
        assert np.array_equal(y,lab["y"]) and len(y)==d["n"] and np.isin(y,[0,1]).all()
        return y,int(lab["w"])

    def write(self,folder,k,data,start):
        root=H/folder
        root.mkdir(exist_ok=True)
        m.prior.write(root/(k+".json"),dict(pin=self.pin,key=k,truth=self.items[k]["truth"],
                     meta=self.files[k]["meta"],seconds=time.monotonic()-start,data=data))

    def get(self,folder,k):
        path=H/folder/(k+".json")
        r=read(path,s.digest(path))
        assert r["pin"]==self.pin and r["key"]==k and r["truth"]==self.items[k]["truth"]
        assert r["meta"]==self.files[k]["meta"]
        return r
