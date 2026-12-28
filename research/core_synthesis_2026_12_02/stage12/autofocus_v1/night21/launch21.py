"""Host orchestration for pre-opening tasks. Invoke via detach.py from night14."""
import os,sys,time,subprocess as sp,json,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

H=Path(__file__).resolve().parent
os.umask(0o077)

def pin(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def run(label,slots,script,*args):
    cmd=["bash",H/"gpu21.sh",script+".py"] if slots==0 else [
         "bash",H.parent/"night20/run20.sh",str(slots),H/(script+".py")]
    with (H/(label+".log")).open("xb") as out:
        print(label,"start",time.time(),flush=True)
        sp.run([*cmd,*map(str,args)],stdout=out,stderr=sp.STDOUT,check=True)
        print(label,"finish",time.time(),flush=True)

def done(folder):
    return pin(H/folder/"done.json")

def gpu(stage,folder,key,*extra):
    run(folder,0,"extract21",stage,folder,s0,cfg[key],*extra)
    print("GPU",folder,done(folder),flush=True)

def unpack(folder,n):
    run(folder+"_read",n,"read21",folder,done(folder),s0,n)
    return done(folder+"_read")

def rank():
    r=unpack("g21",10)
    run("supply",9,"pay21","supply",s0,cfg["geometry"],9,r)
    crop=pin(H/"supply/crops.json")
    assert json.loads((H/"supply/done.json").read_bytes())["crop"]==crop
    os.link(H/"supply/crops.json",H/"z1_crops.json")
    return r,crop

def fixed(r,b):
    run("fixed",5,"pay21","fixed",s0,cfg["geometry"],5,r,b)

def transfer(r,b):
    z=unpack("extra21",8)
    run("transfer",6,"pay21","transfer",s0,cfg["geometry"],6,r,b,done("supply"),done("fixed"),z)

def primary():
    gpu("global","g21","render")
    with ThreadPoolExecutor(3) as pool:
        a=pool.submit(rank)
        gpu("phase","phase21","render",cfg["sample"])
        phase=pool.submit(unpack,"phase21",1)
        gpu("z0","base21","render",cfg["crops"])
        r,crop=a.result()
        b=pool.submit(unpack,"base21",8)
        def finish_base():
            fixed(r,b.result())
        fixed_task=pool.submit(finish_base)
        gpu("z1","extra21","render",crop)
        fixed_task.result()
        pay=pool.submit(transfer,r,b.result())
        gpu("synth_local","local21","local")
        unpack("local21",9)
        phase.result()
        pay.result()
    print("PRIMARY COMPLETE",time.time(),flush=True)

if __name__=="__main__":
    action,s0=sys.argv[1:]
    assert pin(H/"freeze.json")==s0
    cfg=json.loads((H/"freeze.json").read_bytes())
    assert all(pin(H.parent/n)==h for n,h in cfg["code"].items())
    if action=="primary":
        primary()
    else:
        assert action=="peer"
        print("PEER READ",unpack("peer21",8))
