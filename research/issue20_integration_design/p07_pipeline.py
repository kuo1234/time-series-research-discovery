"""Guarded P07 preflight/state pipeline. Scientific stages require a human-recorded receipt."""
from __future__ import annotations

import hashlib, json, os, platform, tempfile, time
from collections import Counter
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
EXPECTED_MODEL = "68eb90baa63cf6473d761f070913c5fba92c97350292e9d30558ada040ef8483"
PRIMARY_OPERATORS=("candidate","mean","max","hardgate","fusion_only","local_only")
AUX_OPERATORS=("legacy_local_hgb","legacy_local_global_hgb","legacy_continuous_max")
ALL_OPERATORS=PRIMARY_OPERATORS+AUX_OPERATORS
CONTRACT = HERE / "p07_contract_draft.py"
GENERATOR = HERE / "p07_generator_draft.py"
PROTOCOL = HERE / "P07_EXECUTION_PROTOCOL.md"
SEALED_SOURCES=("research/issue20_integration_design/run_p07.py","research/issue20_integration_design/p07_pipeline.py","research/issue20_integration_design/p07_backend.py","research/issue20_integration_design/p07_statistics.py","research/issue20_integration_design/p07_contract_draft.py","research/issue20_integration_design/p07_generator_draft.py","research/issue20_integration_design/p06_transfer.py","research/issue20_integration_design/simulate.py","research/issue20_integration_design/pointwise_fusion.py","research/issue20_integration_design/P07_EXECUTION_PROTOCOL.md")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".p07-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(value, f, indent=2, allow_nan=False); f.write("\n")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def check_out(out):
    out = Path(out).resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("Refusing to overwrite nonempty output directory")
    out.mkdir(parents=True, exist_ok=True)
    return out


def prepare(out, model, source_seal):
    out = check_out(out)
    seal=json.loads(Path(source_seal).read_text(encoding="utf-8")); verify_source_seal(seal)
    model = Path(model)
    if not model.is_file(): raise ValueError("ARTIFACT_UNAVAILABLE: explicit --model is required")
    model_hash = sha(model)
    if model_hash != EXPECTED_MODEL: raise ValueError("model SHA-256 mismatch")
    # Import only the pure descriptor module; check plans without constructing streams.
    import importlib.util
    spec = importlib.util.spec_from_file_location("p07_generator_preflight", GENERATOR)
    gen = importlib.util.module_from_spec(spec); spec.loader.exec_module(gen)
    validation, confirm = gen.plan("validation"), gen.plan("confirm")
    if (len(validation), len(confirm)) != (12, 24): raise ValueError("generator plan count mismatch")
    validation_seeds=[int(x["seed"]) for x in validation]; confirm_seeds=[int(x["seed"]) for x in confirm]
    counts=Counter(int(x["stratum"]) for x in confirm)
    if len(set(validation_seeds))!=12 or len(set(confirm_seeds))!=24 or set(validation_seeds)&set(confirm_seeds) or set(counts)!=(set(range(12))) or any(n!=2 for n in counts.values()): raise ValueError("generator seed/stratum plan invalid")
    plan_bytes=json.dumps({"validation":validation,"confirm":confirm},sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    receipt = {"schema":"p07.prepare.v1", "status":"PREPARED_ONLY", "scientific_execution":False,"source_seal_sha256":sha(source_seal),
      "model_sha256":model_hash, "protocol_sha256":sha(PROTOCOL), "contract_sha256":sha(CONTRACT),
      "generator_sha256":sha(GENERATOR), "python":platform.python_version(), "numpy":np.__version__,
      "plans":{"validation_count":12,"confirm_count":24,"validation_seeds":validation_seeds,
      "confirm_seeds":confirm_seeds,"strata_confirm_counts":{str(k):counts[k] for k in sorted(counts)},"plan_sha256":hashlib.sha256(plan_bytes).hexdigest()},
      "model_unpickled":False,"prediction_called":False}
    atomic_json(out/"prepare_receipt.json", receipt)
    return receipt


def validate_authorization(path, stage, model_hash, source_seal):
    if not path or not source_seal: raise ValueError("authorization and --source-seal are required")
    auth=json.loads(Path(path).read_text(encoding="utf-8")); seal=json.loads(Path(source_seal).read_text(encoding="utf-8"))
    if auth.get("approved") is not True or stage not in auth.get("allowed_stages",[]): raise ValueError("authorization does not approve stage")
    if auth.get("model_sha256") != model_hash: raise ValueError("authorization model hash mismatch")
    if auth.get("protocol_sha256") != sha(PROTOCOL): raise ValueError("authorization protocol hash mismatch")
    if auth.get("source_seal_sha256") != sha(source_seal): raise ValueError("authorization source seal hash mismatch")
    if int(auth.get("max_seconds",0)) > 600 or int(auth.get("max_seconds",0)) < 1 or int(auth.get("max_threads",0)) > 4 or int(auth.get("max_threads",0)) < 1:
        raise ValueError("authorization cost bounds invalid")
    if stage == "execute-once" and not auth.get("normal_receipt_sha256"): raise ValueError("normal eligibility receipt required")
    verify_source_seal(seal)
    return auth


def verify_source_seal(seal):
    if seal.get("status") != "IMPLEMENTATION_SOURCE_IDENTITY": raise ValueError("source seal status mismatch")
    sources=seal.get("sources")
    if not isinstance(sources,dict) or not set(SEALED_SOURCES).issubset(sources): raise ValueError("source seal misses critical source hashes")
    root=HERE.parents[1]
    for rel,expected in sources.items():
        path=(root/rel).resolve()
        try: path.relative_to(root.resolve())
        except ValueError: raise ValueError("source seal path escapes repository: "+str(rel))
        if not path.is_file() or sha(path)!=expected: raise ValueError("source hash mismatch: "+str(rel))
    if seal.get("model_sha256")!=EXPECTED_MODEL or seal.get("protocol_sha256")!=sha(PROTOCOL): raise ValueError("source seal model/protocol identity mismatch")
    runtime=seal.get("runtime")
    if not isinstance(runtime,dict): raise ValueError("source seal runtime missing")
    import scipy, sklearn
    actual={"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,"scikit-learn":sklearn.__version__}
    if not all(key in runtime and runtime[key]==value for key,value in actual.items()): raise ValueError("pinned runtime mismatch")
    return actual


def _journal(out,record):
    with (Path(out)/"phase_journal.jsonl").open("a",encoding="utf-8") as f:
        f.write(json.dumps(_jsonable(record),allow_nan=False,separators=(",",":"))+"\n")


def authorized_worker_budget(stage,authorization,normal_receipt=None,source_seal=None,model=None):
    auth=json.loads(Path(authorization).read_text(encoding="utf-8"))
    if auth.get("approved") is not True or stage not in auth.get("allowed_stages",[]): raise ValueError("authorization does not approve stage")
    seconds=int(auth.get("max_seconds",0)); threads=int(auth.get("max_threads",0))
    if not 1<=seconds<=600 or not 1<=threads<=4: raise ValueError("authorization cost bounds invalid")
    if stage!="execute-once": return seconds
    receipt=Path(normal_receipt) if normal_receipt else None
    if receipt is None or not receipt.is_file() or sha(receipt)!=auth.get("normal_receipt_sha256"): raise ValueError("execute-once requires the pinned normal receipt")
    parent=receipt.parent/"execution_receipt.json"
    if not parent.is_file(): raise ValueError("normal parent execution receipt unavailable")
    completed=json.loads(parent.read_text(encoding="utf-8"))
    if (completed.get("stage")!="normal-eligibility" or completed.get("status")!="NORMAL_ELIGIBILITY_COMPLETE"
        or completed.get("normal_receipt_sha256")!=sha(receipt)
        or completed.get("source_seal_sha256")!=sha(source_seal)
        or completed.get("model_sha256")!=sha(model)):
        raise ValueError("normal parent execution receipt identity/status mismatch")
    normal=json.loads(receipt.read_text(encoding="utf-8"))
    elapsed=max(float(normal.get("wall_seconds",0)),float(completed.get("wall_seconds",0)))
    return int(seconds-elapsed)


def _hard_exit(code):
    os._exit(code)


def authorized_threads(authorization):
    auth=json.loads(Path(authorization).read_text(encoding="utf-8"))
    threads=int(auth.get("max_threads",0))
    if not 1<=threads<=4: raise ValueError("authorization thread bound invalid")
    for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","P07_THREADS"):
        os.environ[name]=str(threads)
    return threads


class BudgetWatchdog:
    def __init__(self,out,seconds,stage,timer_factory=None):
        import threading
        self.out=Path(out); self.seconds=max(0.01,float(seconds)); self.stage=stage
        self.finished=threading.Event()
        factory=timer_factory or threading.Timer
        self.timer=factory(self.seconds,self.expire); self.timer.daemon=True

    def start(self): self.timer.start(); return self

    def expire(self):
        if self.finished.is_set(): return
        receipt={"schema":"p07.worker.v1","stage":self.stage,"status":"TECH_INCOMPLETE_COST_CAP","scientific_execution":True,"detail":"in-process hard budget expired; partial receipts preserved"}
        try:
            atomic_json(self.out/"execution_receipt.json",receipt)
            _journal(self.out,{"event":"WORKER_BUDGET_EXPIRED","stage":self.stage,"status":receipt["status"]})
        finally:
            _hard_exit(124)

    def close(self):
        self.finished.set(); self.timer.cancel()


def mock_preflight(out, bad_scale=False, bad_confirm_scale=False):
    """Full mocked state-machine exercise using no generator/model inputs."""
    return mock_full(out,bad_validation=bad_scale,bad_confirm=bad_confirm_scale)


def scientific_stage(stage, out, model, auth_path, source_seal, normal_receipt=None):
    # Validation and source identity must finish before importing/constructing backend.
    if not Path(model).is_file(): raise ValueError("explicit --model required")
    if sha(model) != EXPECTED_MODEL: raise ValueError("model SHA-256 mismatch")
    auth=validate_authorization(auth_path,stage,sha(model),source_seal)
    if stage=="normal-eligibility": return normal_eligibility(out,model,source_seal)
    if normal_receipt: auth={**auth,"normal_receipt_path":str(normal_receipt)}
    return execute_once(out,model,source_seal,auth)


def _backend(real, model, mock_bad_seed=None):
    import importlib.util
    spec=importlib.util.spec_from_file_location("p07_backend_runtime",HERE/"p07_backend.py")
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.FrozenP06Backend(model) if real else mod.MockBackend(bad_scale_seed=mock_bad_seed)


def _jsonable(v):
    if isinstance(v,dict): return {str(k):_jsonable(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)): return [_jsonable(x) for x in v]
    if isinstance(v,np.ndarray): return _jsonable(v.tolist())
    if isinstance(v,(np.integer,)): return int(v)
    if isinstance(v,(np.floating,float)):
        return float(v) if np.isfinite(v) else None
    if isinstance(v,(str,int,bool)) or v is None: return v
    return str(v)


def _plans(mock=False):
    if mock:
        def descriptors(split, seeds):
            result=[]
            for i,seed in enumerate(seeds):
                stratum=i if split=="validation" else i%12
                replica=i//12 if split=="confirm" else 0
                periods=(20,40,80) if split=="validation" else (24,48,96)
                noises=(.10,.20) if split=="validation" else (.08,.25)
                result.append({"split":split,"index":i,"stratum":stratum,"seed":seed,
                    "period":periods[stratum%3],"noise_sigma":noises[(stratum//3)%2],
                    "point_severity_band":((3.,5.5),(5.5,8.))[(stratum//6)%2],
                    "replica":replica,"dwell":((128,256)[stratum%2] if split=="validation" else (96,192)[replica%2]),
                    "point_sign":(-1)**(stratum+replica)})
            return result
        return (descriptors("validation",range(910000,910012)),
                descriptors("confirm",range(900000,900024)))
    import importlib.util
    sp=importlib.util.spec_from_file_location("p07_plan",GENERATOR); g=importlib.util.module_from_spec(sp); sp.loader.exec_module(g)
    return list(g.plan("validation")),list(g.plan("confirm"))


def _normal_record(backend,spec):
    return backend.normal(spec)


def normal_eligibility(out,model,source_seal,mock=False,bad_validation=False,bad_confirm=False,backend=None):
    started=time.time(); out=check_out(out)
    if backend is None: backend=_backend(not mock,model,910004 if bad_validation else (900006 if bad_confirm else None))
    validation,confirm=_plans(mock); checks=[]; cache_records=[]; technical_failure=False
    for phase,plan in (("validation",validation),("confirm",confirm)):
        if phase=="confirm" and any(x["status"]!="ELIGIBLE" for x in checks): break
        phase_failed=False
        for idx,spec in enumerate(plan):
            try:
                result=_normal_record(backend,spec)
                cache=result["cache_payload"]
                required={"reference","feature_mean","feature_std","local_scale","fusion_scale","local_alarm","fusion_alarm"}
                if not isinstance(cache,dict) or not required.issubset(cache): raise ValueError("backend cache payload incomplete")
                if cache["reference"].shape!=(2048,) or cache["feature_mean"].shape!=(7,) or cache["feature_std"].shape!=(7,) or any(np.asarray(cache[k]).shape!=(896,) for k in ("local_scale","fusion_scale","local_alarm","fusion_alarm")) or any(not np.isfinite(np.asarray(v,dtype=float)).all() for v in cache.values()): raise ValueError("backend cache schema or numeric validation failed")
                context,thresholds=result["context"],result["thresholds"]
                if set(thresholds)!=set(ALL_OPERATORS): raise ValueError("backend thresholds incomplete")
                if any(not np.isfinite(float(v)) for v in thresholds.values()): raise ValueError("backend thresholds nonfinite")
                if context.get("version")!="P07_MAD_REJECT_V2": raise ValueError("normal context version mismatch")
                context_json=_jsonable(context)
                threshold_json=_jsonable(thresholds)
                metadata_json=_jsonable(result.get("metadata",{}))
                seed=int(spec["seed"]); cache_path=out/f"normal_{phase}_{seed}.npz"
                fd,tmp=tempfile.mkstemp(prefix=".p07-cache-",suffix=".npz",dir=out); os.close(fd)
                try:
                    np.savez_compressed(tmp,**{k:np.asarray(v,dtype=np.float64) for k,v in cache.items()})
                    os.replace(tmp,cache_path)
                finally:
                    if os.path.exists(tmp): os.unlink(tmp)
                record={"phase":phase,"seed":seed,"status":"ELIGIBLE","cache_file":cache_path.name,"cache_sha256":sha(cache_path),"context":context_json,"context_sha256":hashlib.sha256(json.dumps(context_json,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest(),"thresholds":threshold_json,"thresholds_sha256":hashlib.sha256(json.dumps(threshold_json,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest(),"backend_metadata":metadata_json,"backend_metadata_sha256":hashlib.sha256(json.dumps(metadata_json,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest(),"generator_spec":_jsonable(spec),"audits":_jsonable(result.get("audits",{}))}
                cache_records.append(record); checks.append(record)
            except Exception as e:
                eligibility_error=hasattr(e,"reason") and hasattr(e,"audit")
                checks.append({"phase":phase,"seed":int(spec["seed"]),"status":"SCALE_NOT_ELIGIBLE" if eligibility_error else "TECH_BLOCKED","reason":getattr(e,"reason",str(e)),"audit":_jsonable(getattr(e,"audit",None))})
                phase_failed=True
                technical_failure |= not eligibility_error
                _journal(out,{"event":"NORMAL_CALIBRATION_CHECK","phase":phase,"seed":int(spec["seed"]),"status":checks[-1]["status"],"reason":checks[-1]["reason"]})
                if technical_failure: break
            _journal(out,{"event":"NORMAL_CALIBRATION_CHECK","phase":phase,"seed":int(spec["seed"]),"status":checks[-1]["status"]})
        if phase=="validation" and phase_failed: break
    confirm_checks=[x for x in checks if x["phase"]=="confirm"]
    eligible=(len(confirm_checks)==24 and all(x["status"]=="ELIGIBLE" for x in checks))
    calls=getattr(backend,"query_calls",0)
    if isinstance(calls,list): calls=len(calls)
    if calls:
        technical_failure=True; eligible=False
        checks.append({"phase":"runner","seed":None,"status":"TECH_BLOCKED","reason":"query called during normal eligibility"})
    receipt={"schema":"p07.normal-eligibility.v1","status":"NORMAL_ELIGIBILITY_COMPLETE" if eligible else ("TECH_INCOMPLETE" if technical_failure or not any(x["status"]=="SCALE_NOT_ELIGIBLE" for x in checks) else "SCALE_NOT_ELIGIBLE"),"scientific_execution":not mock,"mock_only":mock,"source_seal_sha256":sha(source_seal) if source_seal else None,"model_sha256":sha(model) if model and Path(model).is_file() else None,"runtime":_runtime(),"checks":checks,"complete_confirm_24":eligible,"query_calls":calls,"wall_seconds":time.time()-started}
    path=out/("mock_normal_receipt.json" if mock else "normal_eligibility_receipt.json"); atomic_json(path,receipt)
    return receipt


def _runtime():
    import scipy,sklearn
    return {"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,"scikit-learn":sklearn.__version__}


class StageFailure(RuntimeError):
    def __init__(self,status,message): self.status=status; super().__init__(message)


class QueryValidationFailure(StageFailure):
    pass


def _collect_query_impl(generated,families):
    if not isinstance(generated,dict) or set(generated)!=set(families):
        raise QueryValidationFailure("TECH_INCOMPLETE","query family set malformed")
    vals={}; audits={}
    for family in families:
        item=generated[family]
        if not isinstance(item,dict) or not isinstance(item.get("scores"),dict) or set(item["scores"])!=set(ALL_OPERATORS):
            raise QueryValidationFailure("TECH_INCOMPLETE",f"query operator set malformed for {family}")
        for key in ("D","w"):
            if key not in item: raise QueryValidationFailure("TECH_INCOMPLETE",f"query {key} audit missing for {family}")
            audit_array=np.asarray(item[key],dtype=np.float64)
            if audit_array.shape!=(880,) or not np.isfinite(audit_array).all(): raise QueryValidationFailure("QUERY_NUMERICAL_INELIGIBLE",f"query {key} audit invalid for {family}")
        try: labels=np.asarray(item["labels"])
        except Exception as e: raise QueryValidationFailure("TECH_INCOMPLETE",f"query labels malformed for {family}") from e
        if labels.shape!=(880,) or labels.dtype.kind not in "biuf" or not np.isfinite(labels).all() or not np.isin(labels,(0,1)).all():
            raise QueryValidationFailure("TECH_INCOMPLETE",f"query labels malformed for {family}")
        labels=labels.astype(np.uint8)
        metadata=item.get("metadata")
        if not isinstance(metadata,dict) or metadata.get("family")!=family:
            raise QueryValidationFailure("TECH_INCOMPLETE",f"query metadata family mismatch for {family}")
        spans=metadata.get("event_spans")
        if not isinstance(spans,(list,tuple)):
            raise QueryValidationFailure("TECH_INCOMPLETE",f"query event spans malformed or missing for {family}")
        normalized=[]
        for span in spans:
            if not isinstance(span,(list,tuple)) or len(span)!=2 or any(type(x) is not int for x in span):
                raise QueryValidationFailure("TECH_INCOMPLETE",f"query event spans malformed for {family}")
            lo,hi=span
            if not (128<=lo<hi<=896): raise QueryValidationFailure("TECH_INCOMPLETE",f"query event span bounds invalid for {family}")
            normalized.append((lo,hi))
        if normalized!=sorted(normalized) or any(a[1]+32>b[0] for a,b in zip(normalized,normalized[1:])):
            raise QueryValidationFailure("TECH_INCOMPLETE",f"query event spans overlap or violate gap for {family}")
        controls={"clean","regime","unseen_regime","drift"}
        if family in controls:
            if normalized or np.any(labels): raise QueryValidationFailure("TECH_INCOMPLETE",f"control labels/spans must be empty for {family}")
        else:
            if family=="point": valid=len(normalized)==1 and normalized[0][1]-normalized[0][0]==1
            elif family=="repeated": valid=len(normalized)==3 and all(16<=hi-lo<=48 for lo,hi in normalized)
            else: valid=len(normalized)==1 and 16<=normalized[0][1]-normalized[0][0]<=96
            if not valid: raise QueryValidationFailure("TECH_INCOMPLETE",f"query event span structure invalid for {family}")
        expected=np.zeros(1024,dtype=np.uint8)
        for lo,hi in normalized: expected[lo:hi]=1
        if not np.array_equal(labels,expected[72:952]):
            raise QueryValidationFailure("TECH_INCOMPLETE",f"label/event positions mismatch for {family}")
        for op in ALL_OPERATORS:
            try: score=np.asarray(item["scores"][op],dtype=np.float64)
            except Exception as e: raise QueryValidationFailure("TECH_INCOMPLETE",f"query score malformed for {family}/{op}") from e
            if score.shape!=(880,) or not np.isfinite(score).all():
                raise QueryValidationFailure("QUERY_NUMERICAL_INELIGIBLE",f"query score ineligible for {family}/{op}")
            vals[f"{family}__{op}"]=score
        vals[family+"__labels"]=labels
        audits[family]={"raw_audit":_jsonable(item.get("raw_audit",{})),"normalization_audit":_jsonable(item.get("normalization_audit",{})),"D_audit":_distribution_audit(item.get("D")),"w_audit":_distribution_audit(item.get("w")),"metadata":_jsonable(item.get("metadata",{}))}
    return vals,audits


def _collect_query(generated,families):
    try:
        return _collect_query_impl(generated,families)
    except QueryValidationFailure:
        raise
    except (TypeError,KeyError,ValueError,IndexError,OverflowError) as e:
        raise QueryValidationFailure("TECH_INCOMPLETE",f"malformed query payload: {e}") from e


def execute_once(out,model,source_seal,auth,backend=None,mock=False):
    out=check_out(out); receipt_path=Path(auth.get("normal_receipt_path",Path(out).parent/"normal_eligibility_receipt.json"))
    if not receipt_path.is_file() or sha(receipt_path)!=auth.get("normal_receipt_sha256"): raise ValueError("normal eligibility receipt hash mismatch")
    normal=json.loads(receipt_path.read_text(encoding="utf-8"))
    if normal.get("status")!="NORMAL_ELIGIBILITY_COMPLETE" or normal.get("complete_confirm_24") is not True: raise ValueError("normal eligibility is incomplete")
    if bool(normal.get("mock_only")) != bool(mock): raise ValueError("mock/real receipt scope mismatch")
    if normal.get("source_seal_sha256")!=(sha(source_seal) if source_seal else None) or normal.get("model_sha256")!=(sha(model) if model else None) or normal.get("runtime")!=_runtime(): raise ValueError("normal receipt identity mismatch")
    expected_validation,expected_confirm=_plans(mock)
    expected_by_phase={"validation":{int(x["seed"]):_jsonable(x) for x in expected_validation},
                       "confirm":{int(x["seed"]):_jsonable(x) for x in expected_confirm}}
    checks=normal.get("checks")
    if not isinstance(checks,list) or len(checks)!=36 or any(not isinstance(x,dict) or x.get("phase") not in {"validation","confirm"} for x in checks):
        raise ValueError("normal receipt phase/row count mismatch")
    validation_rows=[x for x in checks if x["phase"]=="validation"]
    confirm_rows=[x for x in normal["checks"] if x["phase"]=="confirm"]
    for phase,rows,count in (("validation",validation_rows,12),("confirm",confirm_rows,24)):
        if len(rows)!=count or {int(x["seed"]) for x in rows}!=set(expected_by_phase[phase]):
            raise ValueError(f"{phase} receipt seed set mismatch")
        if any(x.get("generator_spec")!=expected_by_phase[phase].get(int(x["seed"])) for x in rows):
            raise ValueError(f"{phase} receipt generator spec mismatch")
    verified_cache={}
    for row in normal["checks"]:
        if row.get("status")!="ELIGIBLE": raise ValueError("normal receipt contains ineligible calibration")
        p=receipt_path.parent/row["cache_file"]
        if not p.is_file() or sha(p)!=row["cache_sha256"]: raise ValueError("normal cache hash mismatch")
        if hashlib.sha256(json.dumps(row["context"],sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()!=row["context_sha256"]: raise ValueError("normal context hash mismatch")
        if hashlib.sha256(json.dumps(row["thresholds"],sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()!=row["thresholds_sha256"]: raise ValueError("normal thresholds hash mismatch")
        if hashlib.sha256(json.dumps(row["backend_metadata"],sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()!=row["backend_metadata_sha256"]: raise ValueError("normal backend metadata hash mismatch")
        if set(row["thresholds"])!=set(ALL_OPERATORS) or any(v is None or not np.isfinite(float(v)) for v in row["thresholds"].values()): raise ValueError("normal receipt thresholds invalid")
        if row["context"].get("version")!="P07_MAD_REJECT_V2": raise ValueError("normal context version mismatch")
        with np.load(p,allow_pickle=False) as z: cache={k:z[k] for k in z.files}
        required={"reference","feature_mean","feature_std","local_scale","fusion_scale","local_alarm","fusion_alarm"}
        if set(cache)!=required or cache["reference"].shape!=(2048,) or cache["feature_mean"].shape!=(7,) or cache["feature_std"].shape!=(7,) or any(cache[k].shape!=(896,) for k in ("local_scale","fusion_scale","local_alarm","fusion_alarm")) or any(not np.isfinite(v).all() for v in cache.values()): raise ValueError("normal cache schema or numeric validation failed")
        verified_cache[int(row["seed"])]=cache
    claim_path=receipt_path.parent/"execute_once_claim.json"
    claim={"schema":"p07.execute-once.claim.v1","normal_receipt_sha256":sha(receipt_path),
           "source_seal_sha256":sha(source_seal) if source_seal else None,
           "output_directory":str(Path(out).resolve()),"mock_only":mock,"scientific_execution":not mock}
    try:
        fd=os.open(claim_path,os.O_WRONLY|os.O_CREAT|os.O_EXCL)
    except FileExistsError as e:
        atomic_json(out/"execution_failure.json",{"status":"EXECUTION_ALREADY_CLAIMED","metrics_written":False,"mock_only":mock})
        raise StageFailure("EXECUTION_ALREADY_CLAIMED","normal receipt already consumed by an execute-once attempt") from e
    with os.fdopen(fd,"w",encoding="utf-8") as f:
        json.dump(claim,f,allow_nan=False); f.flush(); os.fsync(f.fileno())
    # The claim survives error/timeout. A fresh output path cannot silently retry this receipt.
    if backend is None: backend=_backend(not mock,model)
    confirm=expected_confirm; rows={int(x["seed"]):x for x in confirm_rows}; scores=[]; families=("point","level","inversion","frequency","repeated","omission","clean","regime","unseen_regime","drift")
    for spec in confirm:
        seed=int(spec["seed"]); row=rows[seed]
        cache=verified_cache[seed]
        try:
            generated=backend.query(spec,cache,row["context"])
        except Exception as e:
            status="QUERY_NUMERICAL_INELIGIBLE" if hasattr(e,"reason") else "TECH_INCOMPLETE"
            atomic_json(out/"execution_failure.json",{"schema":"p07.execution.v1","status":status,"scientific_execution":not mock,"failing_seed":seed,"reason":getattr(e,"reason",str(e)),"partial_episode_files":[x["file"] for x in scores],"metrics_written":False})
            raise StageFailure(status,str(e)) from e
        try: vals,family_audits=_collect_query(generated,families)
        except StageFailure as e:
            atomic_json(out/"execution_failure.json",{"schema":"p07.execution.v1","status":e.status,"scientific_execution":not mock,"failing_seed":seed,"reason":str(e),"partial_episode_files":[x["file"] for x in scores],"metrics_written":False})
            _journal(out,{"event":"QUERY_EPISODE_FAILED","seed":seed,"status":e.status,"reason":str(e)})
            raise
        file=out/f"episode_{seed}.npz"; fd,tmp=tempfile.mkstemp(prefix=".p07-episode-",suffix=".npz",dir=out); os.close(fd)
        try: np.savez_compressed(tmp,**vals); os.replace(tmp,file)
        finally:
            if os.path.exists(tmp): os.unlink(tmp)
        scores.append({"seed":seed,"stratum":int(spec["stratum"]),"file":file.name,"sha256":sha(file),"families":family_audits})
        _journal(out,{"event":"QUERY_EPISODE_SCORES_SAVED","seed":seed,"file":file.name,"sha256":sha(file)})
    manifest={"schema":"p07.scores.v1","status":"ALL_SCORES_LABELS_SEALED","mock_only":mock,"scientific_execution":not mock,"methods":list(ALL_OPERATORS),"primary_methods":list(PRIMARY_OPERATORS),"auxiliary_methods":list(AUX_OPERATORS),"source_seal_sha256":sha(source_seal) if source_seal else None,"model_sha256":sha(model) if model else None,"normal_receipt_sha256":sha(receipt_path),"episodes":scores}
    atomic_json(out/"scores_manifest.json",manifest)
    _write_metrics(out,manifest,normal,confirm,mock)
    metrics=json.loads((out/"metrics.json").read_text(encoding="utf-8"))
    return {"status":"MOCK_ONLY" if mock else "SCIENTIFIC_EXECUTION_COMPLETE",
            "scientific_verdict":metrics["aggregate"].get("status"),"mock_only":mock,
            "scientific_execution":not mock,"scores_manifest_sha256":sha(out/"scores_manifest.json"),
            "metrics_sha256":sha(out/"metrics.json")}


def _distribution_audit(values):
    if values is None: return None
    x=np.asarray(values,dtype=np.float64).reshape(-1)
    finite=np.isfinite(x)
    if not finite.all(): return {"count":int(len(x)),"nonfinite_count":int((~finite).sum()),"max_abs":None}
    unique,counts=np.unique(x,return_counts=True)
    return {"count":int(len(x)),"nonfinite_count":0,"unique_count":int(len(unique)),"unique_fraction":float(len(unique)/len(x)),"max_equal_fraction":float(counts.max()/len(x)),"q05":float(np.quantile(x,.05)),"q95":float(np.quantile(x,.95)),"max_abs":float(np.max(np.abs(x)))}


def _write_metrics(out,manifest,normal,confirm,mock=False):
    import importlib.util
    sp=importlib.util.spec_from_file_location("p07_stats_runtime",HERE/"p07_statistics.py"); st=importlib.util.module_from_spec(sp); sp.loader.exec_module(st)
    rows={x["seed"]:x for x in normal["checks"] if x["phase"]=="confirm"}; records=[]
    required_keys={f+"__"+op for f in st.FAMILIES for op in ALL_OPERATORS}|{f+"__labels" for f in st.FAMILIES}
    for episode in manifest["episodes"]:
        path=Path(out)/episode["file"]
        if not path.is_file() or sha(path)!=episode["sha256"]: raise ValueError("score NPZ hash mismatch before metrics")
        with np.load(path,allow_pickle=False) as z:
            if set(z.files)!=required_keys: raise ValueError("score NPZ schema mismatch before metrics")
            for family in st.FAMILIES:
                labels=z[family+"__labels"]
                if labels.shape!=(880,) or not np.isin(labels,(0,1)).all(): raise ValueError("score labels invalid before metrics")
                for op in ALL_OPERATORS:
                    score=z[family+"__"+op]
                    if score.shape!=(880,) or not np.isfinite(score).all(): raise ValueError("score array invalid before metrics")
    for episode in manifest["episodes"]:
        seed=episode["seed"]; nr=rows[seed]
        with np.load(Path(out)/episode["file"],allow_pickle=False) as z:
            for family in st.FAMILIES:
                labels=z[family+"__labels"]
                for method in st.OPERATORS:
                    metrics=st.metrics_for(z[family+"__"+method],labels,nr["thresholds"][method])
                    records.append({"seed":seed,"family":family,"method":method,**metrics})
    auxiliary=[]
    for episode in manifest["episodes"]:
        seed=episode["seed"]; nr=rows[seed]
        with np.load(Path(out)/episode["file"],allow_pickle=False) as z:
            for family in st.FAMILIES:
                labels=z[family+"__labels"]
                for method in AUX_OPERATORS:
                    auxiliary.append({"seed":seed,"family":family,"method":method,**st.metrics_for(z[family+"__"+method],labels,nr["thresholds"][method])})
    aggregate,draws=st.aggregate(records,confirm,eligibility_complete=True)
    if mock:
        aggregate={**aggregate,"raw_mock_verdict":aggregate.get("status"),"scope":"MOCK_ONLY","status":"MOCK_ONLY"}
    draw_path=Path(out)/"bootstrap_indices.npz"
    fd,tmp=tempfile.mkstemp(prefix=".p07-bootstrap-",suffix=".npz",dir=out); os.close(fd)
    try: np.savez_compressed(tmp,indices=draws); os.replace(tmp,draw_path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
    receipt={"schema":"p07.metrics.v1","scope":"MOCK_ONLY" if mock else "HELD_OUT_ARTIFICIAL_REALIZATIONS_ON_THIS_DESIGN","mock_only":mock,"scientific_execution":not mock,"aggregate":_jsonable(aggregate),"records":records,"auxiliary_records":auxiliary,"bootstrap_indices_sha256":sha(draw_path),"bootstrap_indices_shape":list(draws.shape),"scores_manifest_sha256":sha(Path(out)/"scores_manifest.json")}
    atomic_json(Path(out)/"metrics.json",receipt)


def mock_full(out,bad_validation=False,bad_confirm=False):
    # A wholly synthetic full state flow, with no generator/model access.
    out=check_out(out); prep=out/"normal"; prep.mkdir(); normal=normal_eligibility(prep,None,None,mock=True,bad_validation=bad_validation,bad_confirm=bad_confirm)
    if normal["status"]!="NORMAL_ELIGIBILITY_COMPLETE":
        result={"schema":"p07.mock.v1","status":"MOCK_ONLY","normal_status":normal["status"],"query_calls":normal["query_calls"],"validation_ids":list(range(910000,910012)),"confirm_fake_ids":list(range(900000,900024)),"checks":normal["checks"],"metrics":None,"scientific_execution":False,"mock_only":True}
        atomic_json(out/"mock_preflight_receipt.json",result); return result
    auth={"normal_receipt_path":str(prep/"mock_normal_receipt.json"),"normal_receipt_sha256":sha(prep/"mock_normal_receipt.json")}
    score_out=out/"scores"; score_out.mkdir(); backend=_backend(False,None); manifest=execute_once(score_out,None,None,auth,backend=backend,mock=True)
    result={"schema":"p07.mock.v1","status":"MOCK_ONLY","normal_status":normal["status"],"query_calls":backend.query_calls,"validation_ids":list(range(910000,910012)),"confirm_fake_ids":list(range(900000,900024)),"scores_manifest_sha256":sha(score_out/"scores_manifest.json"),"metrics":json.loads((score_out/"metrics.json").read_text(encoding="utf-8")),"scientific_execution":False,"mock_only":True}
    atomic_json(out/"mock_preflight_receipt.json",result); return result
