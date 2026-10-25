import importlib.util
import json
from pathlib import Path

import pytest
import numpy as np

ROOT=Path(__file__).parents[1]/"research/issue20_integration_design"

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def test_scientific_cli_requires_auth_before_model_or_backend(tmp_path,monkeypatch):
    runner=load("run_p07_test",ROOT/"run_p07.py")
    with pytest.raises(SystemExit,match="authorization|source-seal"):
        runner.main(["--stage","normal-eligibility","--out",str(tmp_path/"out"),"--model",str(tmp_path/"absent.pkl")])
    assert not (tmp_path/"out").exists()

def test_mock_bad_scale_records_checks_and_never_generates_query(tmp_path):
    pipe=load("p07_pipeline_test",ROOT/"p07_pipeline.py")
    result=pipe.mock_preflight(tmp_path/"mock",bad_scale=True)
    assert result["status"]=="MOCK_ONLY"
    assert result["normal_status"]=="SCALE_NOT_ELIGIBLE"
    assert result["query_calls"]==0
    checks=json.loads((tmp_path/"mock"/"normal"/"mock_normal_receipt.json").read_text())["checks"]
    assert len(checks)==12
    assert any(x["status"]=="SCALE_NOT_ELIGIBLE" for x in checks)
    assert not any(x["phase"]=="confirm" for x in checks)
    assert result["scientific_execution"] is False and result["metrics"] is None
    assert json.loads((tmp_path/"mock"/"mock_preflight_receipt.json").read_text())["mock_only"]

def test_mock_preflight_success_is_explicitly_mock_only(tmp_path):
    pipe=load("p07_pipeline_test_ok",ROOT/"p07_pipeline.py")
    result=pipe.mock_preflight(tmp_path/"mock")
    assert result["status"]=="MOCK_ONLY"
    assert result["normal_status"]=="NORMAL_ELIGIBILITY_COMPLETE"
    assert result["query_calls"]==24
    assert result["metrics"]["scope"]=="MOCK_ONLY"
    assert len(result["metrics"]["records"])==24*10*6
    with np.load(tmp_path/"mock"/"scores"/"episode_900000.npz",allow_pickle=False) as arrays:
        assert arrays["point__candidate"].shape==(880,)
        assert arrays["point__legacy_local_hgb"].shape==(880,)
    manifest=json.loads((tmp_path/"mock"/"scores"/"scores_manifest.json").read_text())
    assert [row["seed"] for row in manifest["episodes"]]==list(range(900000,900024))
    assert manifest["status"]=="ALL_SCORES_LABELS_SEALED"
    assert result["status"]=="MOCK_ONLY"

def test_confirm_scale_failure_checks_all_confirm_without_query(tmp_path):
    pipe=load("p07_pipeline_test_confirm",ROOT/"p07_pipeline.py")
    result=pipe.mock_preflight(tmp_path/"mock",bad_confirm_scale=True)
    assert result["status"]=="MOCK_ONLY"
    assert result["normal_status"]=="SCALE_NOT_ELIGIBLE"
    checks=json.loads((tmp_path/"mock"/"normal"/"mock_normal_receipt.json").read_text())["checks"]
    assert len([x for x in checks if x["phase"]=="validation"])==12
    assert len([x for x in checks if x["phase"]=="confirm"])==24
    assert result["query_calls"]==0

def test_refuses_nonempty_output_directory(tmp_path):
    pipe=load("p07_pipeline_test_out",ROOT/"p07_pipeline.py")
    out=tmp_path/"used"; out.mkdir(); (out/"keep").write_text("x")
    with pytest.raises(ValueError,match="nonempty"):
        pipe.check_out(out)
    assert (out/"keep").read_text()=="x"

def test_query_error_preserves_partial_state_without_metrics(tmp_path):
    pipe=load("p07_pipeline_queryerror",ROOT/"p07_pipeline.py")
    normal_dir=tmp_path/"normal"; normal_dir.mkdir()
    normal=pipe.normal_eligibility(normal_dir,None,None,mock=True)
    receipt=normal_dir/"mock_normal_receipt.json"
    class BrokenQuery:
        query_calls=0
        def query(self,*_):
            self.query_calls+=1
            raise RuntimeError("fixture query error")
    out=tmp_path/"partial"
    auth={"normal_receipt_path":str(receipt),"normal_receipt_sha256":pipe.sha(receipt)}
    with pytest.raises(pipe.StageFailure,match="fixture query error"):
        pipe.execute_once(out,None,None,auth,backend=BrokenQuery(),mock=True)
    failure=json.loads((out/"execution_failure.json").read_text())
    assert failure["status"]=="TECH_INCOMPLETE"
    assert failure["metrics_written"] is False
    assert not (out/"scores_manifest.json").exists()
    assert not (out/"metrics.json").exists()

def test_source_seal_requires_every_critical_source_and_runtime():
    pipe=load("p07_pipeline_seal",ROOT/"p07_pipeline.py")
    seal={"status":"IMPLEMENTATION_SOURCE_IDENTITY","sources":{name:pipe.sha(pipe.HERE.parents[1]/name) for name in pipe.SEALED_SOURCES},"runtime":pipe._runtime(),"model_sha256":pipe.EXPECTED_MODEL,"protocol_sha256":pipe.sha(pipe.PROTOCOL)}
    assert pipe.verify_source_seal(seal)==pipe._runtime()
    del seal["sources"][pipe.SEALED_SOURCES[0]]
    with pytest.raises(ValueError,match="critical source"):
        pipe.verify_source_seal(seal)

def test_invalid_authorization_denies_backend_construction(tmp_path,monkeypatch):
    pipe=load("p07_pipeline_auth",ROOT/"p07_pipeline.py")
    model=tmp_path/"model"; model.write_bytes(b"placeholder")
    seal=tmp_path/"seal.json"; seal.write_text("{}")
    auth=tmp_path/"auth.json"; auth.write_text('{"approved": false}')
    monkeypatch.setattr(pipe,"sha",lambda _:pipe.EXPECTED_MODEL)
    monkeypatch.setattr(pipe,"_backend",lambda *_:pytest.fail("backend constructed before authorization"))
    with pytest.raises(ValueError,match="does not approve"):
        pipe.scientific_stage("normal-eligibility",tmp_path/"out",model,auth,seal)

def test_execute_verifies_all_caches_before_any_query_and_rejects_mock_receipt_for_real(tmp_path):
    pipe=load("p07_pipeline_cache",ROOT/"p07_pipeline.py")
    normal_dir=tmp_path/"normal"; normal_dir.mkdir()
    pipe.normal_eligibility(normal_dir,None,None,mock=True)
    receipt=normal_dir/"mock_normal_receipt.json"
    auth={"normal_receipt_path":str(receipt),"normal_receipt_sha256":pipe.sha(receipt)}
    first=json.loads(receipt.read_text())["checks"][0]
    (normal_dir/first["cache_file"]).write_bytes(b"modified")
    class Spy:
        query_calls=0
        def query(self,*_): self.query_calls+=1
    spy=Spy()
    with pytest.raises(ValueError,match="cache hash"):
        pipe.execute_once(tmp_path/"out",None,None,auth,backend=spy,mock=True)
    assert spy.query_calls==0
    with pytest.raises(ValueError,match="mock/real"):
        pipe.execute_once(tmp_path/"real-out",None,None,auth,backend=spy,mock=False)
    assert spy.query_calls==0

def test_launcher_timeout_writes_execution_receipt_and_decodes_bytes(tmp_path,monkeypatch):
    runner=load("run_p07_timeout",ROOT/"run_p07.py")
    def timeout(*args,**kwargs):
        raise runner.subprocess.TimeoutExpired(args[0],kwargs["timeout"],output=b"partial-\xff",stderr=b"timeout")
    monkeypatch.setattr(runner.subprocess,"run",timeout)
    out=tmp_path/"timeout"
    assert runner.main(["--stage","mock-preflight","--out",str(out)])==1
    receipt=json.loads((out/"execution_receipt.json").read_text())
    assert receipt["status"]=="TECH_INCOMPLETE_COST_CAP"
    assert "partial-" in (out/"launcher.log").read_text()
    assert len((out/"phase_journal.jsonl").read_text().splitlines())==1

def test_launcher_exit_124_is_cost_cap_status(tmp_path,monkeypatch):
    from types import SimpleNamespace
    runner=load("run_p07_exit124",ROOT/"run_p07.py")
    def exited(*args,**kwargs):
        out=Path(args[0][args[0].index("--out")+1])
        (out/"execution_receipt.json").write_text('{"status":"TECH_INCOMPLETE_COST_CAP"}')
        return SimpleNamespace(returncode=124,stdout="",stderr="")
    monkeypatch.setattr(runner.subprocess,"run",exited)
    out=tmp_path/"exit124"
    assert runner.main(["--stage","mock-preflight","--out",str(out)])==1
    assert json.loads((out/"execution_receipt.json").read_text())["status"]=="TECH_INCOMPLETE_COST_CAP"

@pytest.mark.parametrize("malformation",["family","operator","labels","audit","event_spans"])
def test_malformed_query_output_writes_failure_receipt_without_metrics(tmp_path,malformation):
    pipe=load("p07_pipeline_malformed_"+malformation,ROOT/"p07_pipeline.py")
    normal_dir=tmp_path/"normal"; normal_dir.mkdir()
    pipe.normal_eligibility(normal_dir,None,None,mock=True)
    receipt=normal_dir/"mock_normal_receipt.json"
    class Broken:
        query_calls=0
        def __init__(self): self.delegate=pipe._backend(False,None)
        def query(self,spec,cache,context):
            self.query_calls+=1; data=self.delegate.query(spec,cache,context)
            if malformation=="family": data.pop("point")
            elif malformation=="operator": data["point"]["scores"].pop("candidate")
            elif malformation=="labels": data["point"]["labels"]=np.full(880,.5)
            if malformation=="audit": data["point"]["D"]="not numeric"
            if malformation=="event_spans": data["point"]["metadata"]["event_spans"]=7
            return data
    backend=Broken(); out=tmp_path/"query-out"
    auth={"normal_receipt_path":str(receipt),"normal_receipt_sha256":pipe.sha(receipt)}
    with pytest.raises(pipe.StageFailure,match="malformed"):
        pipe.execute_once(out,None,None,auth,backend=backend,mock=True)
    failure=json.loads((out/"execution_failure.json").read_text())
    assert failure["status"]=="TECH_INCOMPLETE" and failure["metrics_written"] is False
    assert failure["partial_episode_files"]==[]
    assert not (out/"scores_manifest.json").exists() and not (out/"metrics.json").exists()

def test_worker_budget_uses_verified_parent_receipt_and_watchdog_is_testable(tmp_path,monkeypatch):
    pipe=load("p07_pipeline_watchdog",ROOT/"p07_pipeline.py")
    model=tmp_path/"model"; model.write_bytes(b"m")
    seal=tmp_path/"seal"; seal.write_bytes(b"s")
    normal=tmp_path/"normal_eligibility_receipt.json"
    normal.write_text(json.dumps({"wall_seconds":20.0}))
    parent={"stage":"normal-eligibility","status":"NORMAL_ELIGIBILITY_COMPLETE","wall_seconds":24.0,
      "normal_receipt_sha256":pipe.sha(normal),"source_seal_sha256":pipe.sha(seal),"model_sha256":pipe.sha(model)}
    (tmp_path/"execution_receipt.json").write_text(json.dumps(parent))
    auth=tmp_path/"auth.json"
    auth.write_text(json.dumps({"approved":True,"allowed_stages":["execute-once"],"max_seconds":100,"max_threads":2,"normal_receipt_sha256":pipe.sha(normal)}))
    assert pipe.authorized_worker_budget("execute-once",auth,normal,seal,model)==76
    assert pipe.authorized_threads(auth)==2
    assert __import__("os").environ["P07_THREADS"]=="2"
    parent["model_sha256"]="wrong"; (tmp_path/"execution_receipt.json").write_text(json.dumps(parent))
    with pytest.raises(ValueError,match="identity/status"):
        pipe.authorized_worker_budget("execute-once",auth,normal,seal,model)

    class FakeTimer:
        def __init__(self,seconds,callback): self.seconds=seconds; self.callback=callback; self.daemon=False
        def start(self): pass
        def cancel(self): pass
    exits=[]; monkeypatch.setattr(pipe,"_hard_exit",lambda code:exits.append(code))
    guard=pipe.BudgetWatchdog(tmp_path,5,"normal-eligibility",timer_factory=FakeTimer).start()
    guard.expire(); guard.close()
    assert exits==[124]
    assert json.loads((tmp_path/"execution_receipt.json").read_text())["status"]=="TECH_INCOMPLETE_COST_CAP"

    class WatchdogExit(Exception): pass
    monkeypatch.setattr(pipe,"atomic_json",lambda *_:(_ for _ in ()).throw(OSError("receipt write failed")))
    monkeypatch.setattr(pipe,"_journal",lambda *_:(_ for _ in ()).throw(OSError("journal write failed")))
    monkeypatch.setattr(pipe,"_hard_exit",lambda code:(_ for _ in ()).throw(WatchdogExit(code)))
    guard=pipe.BudgetWatchdog(tmp_path,5,"execute-once",timer_factory=FakeTimer).start()
    with pytest.raises(WatchdogExit) as exc: guard.expire()
    guard.close(); assert exc.value.args==(124,)


def test_consumed_normal_receipt_cannot_be_retried_after_query_failure(tmp_path):
    pipe=load("p07_once_claim",ROOT/"p07_pipeline.py")
    normal_dir=tmp_path/"normal"
    pipe.normal_eligibility(normal_dir,None,None,mock=True)
    receipt=normal_dir/"mock_normal_receipt.json"
    auth={"normal_receipt_path":str(receipt),"normal_receipt_sha256":pipe.sha(receipt)}
    class Broken:
        query_calls=0
        def query(self,*args):
            self.query_calls+=1
            raise RuntimeError("handmade fixture failure")
    backend=Broken()
    with pytest.raises(pipe.StageFailure):
        pipe.execute_once(tmp_path/"first",None,None,auth,backend=backend,mock=True)
    assert (normal_dir/"execute_once_claim.json").exists()
    with pytest.raises(pipe.StageFailure,match="consumed"):
        pipe.execute_once(tmp_path/"second",None,None,auth,backend=backend,mock=True)
    assert backend.query_calls==1
    assert not (tmp_path/"second"/"metrics.json").exists()


def test_same_event_count_shifted_label_is_rejected_with_failure_receipt(tmp_path):
    pipe=load("p07_pipeline_shifted_labels",ROOT/"p07_pipeline.py")
    normal_dir=tmp_path/"normal"; normal_dir.mkdir()
    pipe.normal_eligibility(normal_dir,None,None,mock=True)
    receipt=normal_dir/"mock_normal_receipt.json"
    class Shifted:
        query_calls=0
        def __init__(self): self.delegate=pipe._backend(False,None)
        def query(self,spec,cache,context):
            self.query_calls+=1; data=self.delegate.query(spec,cache,context)
            data["point"]["labels"]=np.roll(data["point"]["labels"],1)
            return data
    backend=Shifted(); out=tmp_path/"shifted"
    auth={"normal_receipt_path":str(receipt),"normal_receipt_sha256":pipe.sha(receipt)}
    with pytest.raises(pipe.StageFailure,match="positions mismatch"):
        pipe.execute_once(out,None,None,auth,backend=backend,mock=True)
    failure=json.loads((out/"execution_failure.json").read_text())
    assert failure["status"]=="TECH_INCOMPLETE" and failure["metrics_written"] is False
    assert failure["partial_episode_files"]==[]
    assert backend.query_calls==1
    assert not (out/"metrics.json").exists() and not (out/"scores_manifest.json").exists()


@pytest.mark.parametrize("phase",["validation","confirm"])
@pytest.mark.parametrize("tamper",["period","severity"])
def test_execute_rejects_rewritten_normal_receipt_generator_spec_before_backend(tmp_path,monkeypatch,tamper,phase):
    pipe=load("p07_pipeline_spec_tamper_"+tamper,ROOT/"p07_pipeline.py")
    normal_dir=tmp_path/"normal"; normal_dir.mkdir()
    pipe.normal_eligibility(normal_dir,None,None,mock=True)
    receipt=normal_dir/"mock_normal_receipt.json"
    payload=json.loads(receipt.read_text())
    row=next(x for x in payload["checks"] if x["phase"]==phase)
    if tamper=="period": row["generator_spec"]["period"]=999
    else: row["generator_spec"]["point_severity_band"]=[2.,9.]
    receipt.write_text(json.dumps(payload))
    auth={"normal_receipt_path":str(receipt),"normal_receipt_sha256":pipe.sha(receipt)}
    monkeypatch.setattr(pipe,"_backend",lambda *_:pytest.fail("backend constructed before generator spec verification"))
    out=tmp_path/"rejected"
    with pytest.raises(ValueError,match="generator spec mismatch"):
        pipe.execute_once(out,None,None,auth,mock=True)
    assert not (normal_dir/"execute_once_claim.json").exists()
    assert not (out/"execution_failure.json").exists()


def test_execute_rejects_unknown_phase_before_backend(tmp_path,monkeypatch):
    pipe=load("p07_pipeline_unknown_phase",ROOT/"p07_pipeline.py")
    normal_dir=tmp_path/"normal"
    pipe.normal_eligibility(normal_dir,None,None,mock=True)
    receipt=normal_dir/"mock_normal_receipt.json"
    payload=json.loads(receipt.read_text())
    payload["checks"].append(dict(payload["checks"][0],phase="unknown"))
    receipt.write_text(json.dumps(payload))
    auth={"normal_receipt_path":str(receipt),"normal_receipt_sha256":pipe.sha(receipt)}
    monkeypatch.setattr(pipe,"_backend",lambda *_:pytest.fail("backend constructed before phase verification"))
    with pytest.raises(ValueError,match="phase/row count mismatch"):
        pipe.execute_once(tmp_path/"rejected",None,None,auth,mock=True)
    assert not (normal_dir/"execute_once_claim.json").exists()
