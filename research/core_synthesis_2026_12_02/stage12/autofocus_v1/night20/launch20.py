"""Host orchestration. Each named launch gets a fresh private log."""
import os,sys,subprocess as sp,hashlib,json,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
H=Path(__file__).resolve().parent
os.umask(0o077)


def pin(name):
    return hashlib.sha256((H/(name+".json")).read_bytes()).hexdigest()


def stage(name,workers,script,*args):
    with (H/(name+".log")).open("xb") as f:
        print(name,"start",time.time(),flush=True)
        sp.run(["bash",H/"run20.sh",str(workers),H/(script+".py"),*map(str,args)],stdout=f,stderr=sp.STDOUT,check=True)
    print(name,"finish",time.time(),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="predict":
        s0=sys.argv[2]
        assert pin("freeze")==s0
        index=json.loads((H/"freeze.json").read_bytes())["index"]
        stage("blind1",12,"blind20",s0,index,12)
        stage("open1",1,"open20",s0,pin("curves/blind"))
        stage("work1",1,"native20","prepare",pin("opened"))
        print("PINS",pin("curves/blind"),pin("opened"),pin("work"))
    elif sys.argv[1]=="score":
        a,b,n=map(int,sys.argv[2:])
        assert 0<n<12 and 0<a<=24 and 0<b<=20
        pins=pin("opened"),pin("work")
        with ThreadPoolExecutor(n+1) as pool:
            peers=pool.submit(stage,"peers1",1,"native20","peers",*pins,a,b)
            list(pool.map(lambda i:stage(f"local{i}",1,"native20","local",*pins),range(n)))
            peers.result()
        expected={k+"-"+a for k,a,*_ in json.loads((H/"work.json").read_bytes())["jobs"]}
        assert expected=={f.stem for f in (H/"scores").glob("*.json")}
        print("COMPLETE",len(expected))
