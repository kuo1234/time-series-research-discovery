"""Hard-timeout launcher for bounded P07 preflight stages."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

HERE=Path(__file__).resolve().parent

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=("prepare-only","mock-preflight","normal-eligibility","execute-once"),required=True)
    p.add_argument("--out",type=Path,required=True); p.add_argument("--model",type=Path)
    p.add_argument("--source-seal",type=Path); p.add_argument("--authorization",type=Path); p.add_argument("--normal-receipt",type=Path)
    p.add_argument("--mock-bad-scale",action="store_true"); p.add_argument("--mock-confirm-bad-scale",action="store_true")
    p.add_argument("--_worker",action="store_true",help=argparse.SUPPRESS)
    a=p.parse_args(argv); out=a.out.resolve()
    if a.stage in ("prepare-only","normal-eligibility","execute-once") and not a.source_seal:
        raise SystemExit("TECH_INPUT_BLOCK: --source-seal is mandatory")
    if a.stage in ("normal-eligibility","execute-once") and not a.authorization:
        raise SystemExit("TECH_INPUT_BLOCK: --authorization and --source-seal are mandatory")
    if a.stage=="execute-once" and not a.normal_receipt:
        raise SystemExit("TECH_INPUT_BLOCK: explicit --normal-receipt is mandatory for execute-once")
    if a.stage in ("prepare-only","normal-eligibility","execute-once") and not a.model:
        raise SystemExit("TECH_INPUT_BLOCK: explicit --model is mandatory")
    if a._worker:
        if os.environ.get("P07_INTERNAL_WORKER")!="1": raise SystemExit("internal worker invocation denied")
        from p07_pipeline import prepare, mock_preflight, scientific_stage, StageFailure, authorized_worker_budget, authorized_threads, BudgetWatchdog
        watchdog=None
        try:
            if a.stage=="prepare-only": result=prepare(out,a.model,a.source_seal)
            elif a.stage=="mock-preflight": result=mock_preflight(out,a.mock_bad_scale,a.mock_confirm_bad_scale)
            else:
                budget=authorized_worker_budget(a.stage,a.authorization,a.normal_receipt,a.source_seal,a.model)
                authorized_threads(a.authorization)
                if budget<=0:
                    result={"status":"TECH_INCOMPLETE_COST_CAP"}
                    (out/"execution_receipt.json").write_text(json.dumps({"schema":"p07.worker.v1","stage":a.stage,"status":result["status"],"scientific_execution":True},indent=2)+"\n",encoding="utf-8")
                    print("P07_STATUS="+result["status"]); return 0
                watchdog=BudgetWatchdog(out,budget,a.stage).start()
                result=scientific_stage(a.stage,out,a.model,a.authorization,a.source_seal,a.normal_receipt)
        except StageFailure as e:
            print("P07_STATUS="+e.status); return 0
        finally:
            if watchdog: watchdog.close()
        print("P07_STATUS="+str(result.get("status","COMPLETED")))
        return 0
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists() and (not out.is_dir() or any(out.iterdir())): raise SystemExit("Refusing to overwrite nonempty output directory")
    out.mkdir(parents=True,exist_ok=True)
    cap=60 if a.stage in ("prepare-only","mock-preflight") else 600
    threads=4
    if a.authorization:
        from p07_pipeline import authorized_worker_budget, authorized_threads
        auth_data=json.loads(a.authorization.read_text(encoding="utf-8")); threads=int(auth_data.get("max_threads",4))
        cap=min(cap,authorized_worker_budget(a.stage,a.authorization,a.normal_receipt,a.source_seal,a.model))
        threads=authorized_threads(a.authorization)
        if cap<=0:
            receipt_data={"schema":"p07.launcher.v1","stage":a.stage,"status":"TECH_INCOMPLETE_COST_CAP","wall_seconds":0,"cap_seconds":0,"threads":threads,"detail":"normal eligibility consumed the authorized total budget"}
            with (out/"phase_journal.jsonl").open("a",encoding="utf-8") as f: f.write(json.dumps(receipt_data)+"\n")
            (out/"execution_receipt.json").write_text(json.dumps(receipt_data,indent=2)+"\n",encoding="utf-8")
            print("TECH_INCOMPLETE_COST_CAP"); return 1
    cmd=[sys.executable,str(Path(__file__).resolve()),"--_worker","--stage",a.stage,"--out",str(out)]
    for flag,value in (("--model",a.model),("--source-seal",a.source_seal),("--authorization",a.authorization),("--normal-receipt",a.normal_receipt)):
        if value: cmd += [flag,str(value.resolve())]
    if a.mock_bad_scale: cmd.append("--mock-bad-scale")
    if a.mock_confirm_bad_scale: cmd.append("--mock-confirm-bad-scale")
    env=os.environ.copy()
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): env[key]=str(threads)
    env["P07_THREADS"]=str(threads)
    env["P07_INTERNAL_WORKER"]="1"
    start=time.time(); status="COMPLETED"; log=""
    try:
        r=subprocess.run(cmd,env=env,timeout=cap,capture_output=True,text=True); log=r.stdout+r.stderr
        marker=next((line.split("=",1)[1] for line in log.splitlines() if line.startswith("P07_STATUS=")),None)
        if r.returncode==124: status="TECH_INCOMPLETE_COST_CAP"
        else: status=marker or ("COMPLETED" if r.returncode==0 else "TECH_BLOCKED")
    except subprocess.TimeoutExpired as e:
        status="TECH_INCOMPLETE_COST_CAP"
        def decode(x): return x.decode("utf-8",errors="replace") if isinstance(x,bytes) else (x or "")
        log=decode(e.stdout)+decode(e.stderr)
    receipt={"schema":"p07.launcher.v1","stage":a.stage,"status":status,"started_unix":start,"finished_unix":time.time(),"wall_seconds":time.time()-start,"cap_seconds":cap,"threads":threads,"command":cmd}
    if a.source_seal and a.source_seal.is_file(): receipt["source_seal_sha256"]=__import__("hashlib").sha256(a.source_seal.read_bytes()).hexdigest()
    if a.model and a.model.is_file(): receipt["model_sha256"]=__import__("hashlib").sha256(a.model.read_bytes()).hexdigest()
    normal_path=out/"normal_eligibility_receipt.json"
    if a.stage=="normal-eligibility" and normal_path.is_file(): receipt["normal_receipt_sha256"]=__import__("hashlib").sha256(normal_path.read_bytes()).hexdigest()
    # Keep worker receipts and append an immutable launcher journal entry.
    with (out/"phase_journal.jsonl").open("a",encoding="utf-8") as f: f.write(json.dumps(receipt,allow_nan=False)+"\n")
    (out/"launcher.log").write_text(log,encoding="utf-8")
    fd,tmp=__import__("tempfile").mkstemp(prefix=".p07-launcher-",dir=out)
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as f: json.dump(receipt,f,indent=2,allow_nan=False); f.write("\n")
        os.replace(tmp,out/"execution_receipt.json")
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
    print(status); return 0 if status in ("COMPLETED","PREPARED_ONLY","MOCK_ONLY","NORMAL_ELIGIBILITY_COMPLETE","SCALE_NOT_ELIGIBLE","SCIENTIFIC_EXECUTION_COMPLETE") else 1

if __name__=="__main__": raise SystemExit(main())
