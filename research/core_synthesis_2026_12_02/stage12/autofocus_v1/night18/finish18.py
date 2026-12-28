"""Wait on kernel events for complete atomic receipts; never publish a partial batch."""
import sys,os,ctypes,subprocess,json,hashlib
from pathlib import Path
H=Path(__file__).resolve().parent

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main(pin,workpin,name):
    assert digest(H/"work.json")==workpin and digest(H/"opened.json")==pin
    work=json.loads((H/"work.json").read_bytes())
    pending={k+"-"+a+".json" for k,a,_,_ in work["jobs"]}
    assert len(pending)==len(work["jobs"])
    root=H/"scores"
    lib=ctypes.CDLL(None,use_errno=True)
    fd=lib.inotify_init1(os.O_CLOEXEC)
    assert fd>=0 and lib.inotify_add_watch(fd,os.fsencode(root),0x100|0x80)>0
    pending.difference_update(os.listdir(root))
    while pending:
        data=os.read(fd,65536)
        pos=0
        while pos<len(data):
            n=int.from_bytes(data[pos+12:pos+16],sys.byteorder)
            pending.discard(os.fsdecode(data[pos+16:pos+16+n].rstrip(b"\0")))
            pos+=16+n
    os.close(fd)
    for job,args in (("rankcheck18",[pin,workpin]),("report18",[pin,name,"loc","alarm","rank"])):
        subprocess.run(["bash","../night10/run.sh",str(H/(job+".py")),*args],check=True)
    preview=H/"preview1_ledger.json"
    assert digest(preview)=="9013c386992361155e8481a8009c3ee7c9a7eb3b90cf1480430c0d4506c2038f"
    old=json.loads(preview.read_bytes())
    final=json.loads((H/(name+"_ledger.json")).read_bytes())
    assert all(final["files"][k]==v for k,v in old["files"].items())
    assert all(final["tables"][k]==v for k,v in old["tables"].items() if k not in ("cluster.csv","paired.csv"))
    op=json.loads((H/"opened.json").read_bytes())
    spec=json.loads((H/op["batch"]/"sealed.json").read_bytes())
    import collections
    groups=collections.Counter()
    for f in root.glob("*.json"):
        r=json.loads(f.read_bytes())
        groups[(r["peer"],r["env"])]+=1
    assert len(groups)==3
    summary=dict(opening=op,s2=pin,work=workpin,ledger=digest(H/(name+"_ledger.json")),
                 costs=final["cost"],tables=final["tables"],workers=[dict(peer=i,env=e,n=c) for (i,e),c in sorted(groups.items())],
                 replay=spec["replayed"],lanes={})
    for lane in ("h","ctx","alarm","pairs","pred"):
        b=json.dumps([r[lane] for _,r in sorted(spec["files"].items())],separators=(",",":")).encode()
        summary["lanes"][lane]=hashlib.sha256(b).hexdigest()
    assert summary["lanes"]["h"]=="da32d89c1b35e64a5d19573e338a6e2f49536ef18ecf2eba4a2deabc20d11def"
    path=H/(name+"_audit.json")
    with path.open("x") as f:
        json.dump(summary,f,indent=2,sort_keys=True)
    print("AUDIT",digest(path))

if __name__=="__main__":
    assert __debug__
    os.umask(0o077)
    main(*sys.argv[1:])
