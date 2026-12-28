"""Host-side S2 and subsequent jobs under the shared VP4 budget. No GitHub credentials."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,os,sys,subprocess as sp,time

H=Path(__file__).resolve().parent
os.umask(0o077)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def stage(label,n,script,*args):
    command=["bash",H.parent/"night20/run20.sh",str(n),H/(script+".py"),*map(str,args)]
    with (H/(label+".log")).open("xb") as log:
        print(label,"start",time.time(),flush=True)
        sp.run(command,stdout=log,stderr=sp.STDOUT,check=True)
        print(label,"end",time.time(),flush=True)

def native(s2,slots):
    a,c,n=slots
    assert 0<a<=24 and 0<c<=20 and 0<n<=11
    stage("prepare1",1,"native21","prepare",s2)
    work=sha(H/"work.json")
    with ThreadPoolExecutor(n+1) as pool:
        peers=pool.submit(stage,"peers1",1,"native21","peers",s2,work,a,c)
        list(pool.map(lambda i:stage(f"native1_{i}",1,"native21","local",s2,work),range(n)))
        peers.result()
    rows=json.loads((H/"work.json").read_bytes())["jobs"]
    assert {k+"-"+a for k,a,*_ in rows}=={f.stem for f in (H/"scores").glob("*.json")}
    stage("ledger1",8,"native21","ledger",s2,work,8)
    print("NATIVE",work,sha(H/"ledger.json"),flush=True)

def evaluate(s2,slots):
    assert sha(H/"opened.json")==s2
    def secondary():
        for label,n,script in (("alarm1",3,"alarm21"),("location1",3,"location21"),
                               ("diagnose1",3,"diagnose21"),("synthetic1",3,"counterfactual21")):
            stage(label,n,script,s2,n)
    with ThreadPoolExecutor(2) as pool:
        scoring=pool.submit(native,s2,slots)
        rest=pool.submit(secondary)
        scoring.result()
        rest.result()
    stage("upper1",10,"upper21",s2,10)
    stage("witness1",8,"witness21",s2,8)
    print("OPEN JOBS COMPLETE",sha(H/"upper/done.json"),sha(H/"witness/done.json"),flush=True)

if __name__=="__main__":
    action,*args=sys.argv[1:]
    if action=="open":
        s1,notice=args
        assert sha(H/"S1.json")==s1 and sha(H/"announcement.json")==notice
        stage("check_open1",8,"seals21","open",8,s1,notice)
        print("S2",sha(H/"opened.json"))
    else:
        assert action=="evaluate"
        evaluate(args[0],tuple(map(int,args[1:])))
