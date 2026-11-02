"""Synthetic metadata, source AST and paid-work mocks; no model or GT fixtures."""
from __future__ import annotations
import ast
import copy
import json
from pathlib import Path
import sys
import types

import numpy as np
import pytest

from gx_geometry import p2_readiness as r
from gx_geometry.geometry import GX_PAD_28, make_mapping, project_pixel_scores


def receipt():
    m = json.loads((r.HERE / "GX_P2_PENDING_METADATA.json").read_text())
    # A consistent SYNTHETIC receipt is not underlying-byte verification.
    m.update(checkpoint_sha256=r.CHECKPOINT, transform_sha256="a"*64, checkpoint_audit_receipt_sha256="b"*64)
    for unit, row in m["units"].items():
        row.update(data_sha256="c"*64, normalized_series_sha256="d"*64,
                   preprocessing_sha256=r.preprocessing_fingerprint(), source_url="https://example.invalid/mock",
                   lawful_basis="SYNTHETIC_UNIT_TEST_ONLY", audit_receipt_sha256="e"*64,
                   observed_length=r.SERIES[unit])
    return m


def test_exact_matrix_caps_and_no_source_query_content_in_reference_contexts():
    matrix = r.build_matrix()
    assert json.loads((r.HERE/"GX_P2_MATRIX.json").read_text()) == matrix
    assert len(matrix["images"]) == 198 and len(matrix["scoring_pairs"]) == 144
    assert {f: sum(p["family"] == f for p in matrix["scoring_pairs"]) for f in ("G_M","POSITION","SHAPE_FULL_ONLY","CONTEXT")} == {"G_M":108,"POSITION":12,"SHAPE_FULL_ONLY":6,"CONTEXT":18}
    for spec in matrix["units"].values():
        for s in spec["reference_starts"]:
            assert all(s+134 <= q or s-106 >= q+28 for q in spec["query_starts"])
    assert "SHAPE_X_GEOMETRY_NOT_ASSESSED" in matrix["estimand"]


def test_short_source_does_not_silently_substitute_references():
    with pytest.raises(ValueError): r.window_indices(960)
    with pytest.raises(ValueError): r.window_indices(True)


def test_pending_metadata_blocks_and_even_consistent_mock_never_authorizes():
    pending = json.loads((r.HERE/"GX_P2_PENDING_METADATA.json").read_text())
    report = r.assess(pending, source_blockers=[])
    assert report["status"] == "BLOCKED_PROVENANCE"
    assert any("lawful_basis" in b for b in report["blockers"])
    good = r.assess(receipt(), source_blockers=[])
    assert good["status"] == "METADATA_CONSISTENT_ONLY"
    assert good["underlying_private_bytes_verified"] is False
    assert good["model_execution_authorized"] is False


@pytest.mark.parametrize("key", ["labels","raw_series","tokens","embeddings","scores"])
def test_receipt_rejects_payloads_even_nested(key):
    m = receipt();m["units"]["A3Benchmark-TS2"][key] = None
    with pytest.raises(ValueError, match="payload"): r.assess(m,source_blockers=[])


def test_bindings_length_normalizer_and_source_fail_closed():
    m = receipt();m.update(matrix_sha256="0"*64,renderer_sha256="1"*64,checkpoint_sha256="2"*64)
    m["units"]["A3Benchmark-TS2"].update(observed_length=1,preprocessing_sha256="3"*64)
    out = r.assess(m,source_blockers=["PUBLIC_SOURCE_HASH_MISMATCH"])
    assert out["status"] == "BLOCKED_PROVENANCE"
    assert len(out["blockers"]) >= 6


def test_public_source_gate_cannot_succeed_on_missing_checkout(tmp_path):
    assert len(r.verify_public_checkout(tmp_path)) == 5


def test_ledger_requires_all_owned_images_before_score_and_counts_exactly():
    matrix = r.build_matrix();images = r.PaidWork(matrix,"images")
    scores = r.PaidWork(matrix,"scoring_pairs",image_owner=images)
    with pytest.raises(ValueError,match="unpaid"):scores.acquire(matrix["scoring_pairs"][0]["id"],lambda _: True)
    for image in matrix["images"]: images.acquire(image["id"],lambda _: True)
    for pair in matrix["scoring_pairs"]: scores.acquire(pair["id"],lambda _: True)
    assert len(images.events) == 198 and len(scores.events) == 144
    assert all(e["status"] == "COMPLETE" for e in images.events + scores.events)
    with pytest.raises(ValueError): images.acquire(matrix["images"][0]["id"],lambda _: True)
    with pytest.raises(ValueError): images.acquire("unowned",lambda _: True)


def test_failure_is_paid_terminal_preserved_and_not_retryable(tmp_path):
    matrix=r.build_matrix();ledger=r.PaidWork(matrix,"images")
    def fail(_): raise RuntimeError("mock failure")
    with pytest.raises(RuntimeError):ledger.acquire(matrix["images"][0]["id"],fail)
    assert ledger.events[0]["status"] == "FAILED" and len(ledger.spent)==1
    for image in matrix["images"][:2]:
        with pytest.raises(ValueError,match="terminal"):ledger.acquire(image["id"],lambda _:True)
    out=tmp_path/"failed.json";r.write_exclusive(out,{"events":ledger.events})
    with pytest.raises(FileExistsError):r.write_exclusive(out,{"events":[]})
    assert json.loads(out.read_text())["events"][0]["status"]=="FAILED"


def test_shared_deadline_and_no_late_completed_work():
    now=[0.0];m=r.build_matrix();i=r.PaidWork(m,"images",clock=lambda:now[0])
    now[0]=899.0;s=r.PaidWork(m,"scoring_pairs",image_owner=i)
    assert s.deadline==i.deadline==900.0
    def late(_):now[0]=901;return True
    with pytest.raises(TimeoutError):i.acquire(m["images"][0]["id"],late)
    assert i.events[0]["status"]=="FAILED"
    with pytest.raises(ValueError,match="terminal"):s.acquire(m["scoring_pairs"][0]["id"],lambda _:True)


def test_repacked_matrix_or_changed_caps_is_not_owned():
    m=r.build_matrix();m["images"][0]["source_start"]+=1
    with pytest.raises(ValueError):r.PaidWork(m,"images")
    m=r.build_matrix();m["caps"]["wall_seconds"]=901
    with pytest.raises(ValueError):r.validate_matrix(m)


class Tensor:
    def __init__(self,x):self.x=np.asarray(x)
    def __array__(self,dtype=None):return np.asarray(self.x,dtype=dtype)
    def __getitem__(self,key):return Tensor(self.x[key])
    def __add__(self,other):return Tensor(self.x+np.asarray(other))
    def __truediv__(self,other):return Tensor(self.x/other)
    def reshape(self,shape):return Tensor(self.x.reshape(shape))
    def unsqueeze(self,dim):return Tensor(np.expand_dims(self.x,dim))
    def squeeze(self,dim=None):return Tensor(np.squeeze(self.x,axis=dim))
    def cpu(self):return self
    def numpy(self):return self.x.copy()


def native_mock():
    # Extract only the unchanged source scorer bodies. No module import, models,
    # raw input, embeddings or labels. The backend is explicitly NumPy-mocked.
    root=r.HERE.parent
    file=root/"g2/g2_p0_harness.py"
    assert r.digest_bytes(file.read_bytes())=="8f66b96a61401f72873ece58b63a60d43d9d708db486e01f974b7dcbd54e0954"
    nodes=[n for n in ast.parse(file.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in ("score_windows","window_vectors")]
    env={"np":np,"IMG":240,"PS":16};exec(compile(ast.Module(nodes,type_ignores=[]),str(file),"exec"),env)
    # Independent existing no-model bilinear backend from historical tests;
    # select only the algebra function, never execute the module or its fixtures.
    old=root/"h5/test_h5_recovery_integration.py"
    node=next(n for n in ast.parse(old.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=="_bilinear_align_corners_false")
    algebra={"np":np,"_Tensor":Tensor};exec(compile(ast.Module([node],type_ignores=[]),str(old),"exec"),algebra)
    bilinear=algebra[node.name];capture={};branches={}
    def interpolate(x,size,mode):
        assert mode=="bilinear";capture["fused_sanitized"]=np.asarray(x).copy()
        out=bilinear(x,size);capture["bilinear"]=np.asarray(out).squeeze(1);return out
    torch=types.SimpleNamespace(nn=types.SimpleNamespace(functional=types.SimpleNamespace(interpolate=interpolate)),
        nan_to_num=lambda x,**kw:Tensor(np.nan_to_num(np.asarray(x),**kw)),
        cat=lambda xs,dim:Tensor(np.concatenate([np.asarray(x) for x in xs],axis=dim)))
    class MU:
        calls=0
        def few_shot(self,mem,query,names):
            key=("large","mid","patch")[self.calls%3];self.calls+=1
            out=np.asarray(query).copy();branches[key]=out.reshape(1,15,15);return Tensor(out)
        def harmonic_aggregation(self,shape,raw,mask):
            a=np.asarray(raw).reshape(shape).copy();a[0,-1,-1]=np.nan
            key="large" if len([v for v in branches.values() if np.isnan(v).any()])==0 else "mid"
            branches[key]=a;return Tensor(a)
        def aggregate_anomaly_map(self,a,frac):return np.sort(np.asarray(a),axis=0)[-int(np.ceil(240*frac)):].mean(axis=0)
    cache={key:Tensor(np.tile(np.linspace(0.2+k*.1,0.8+k*.1,225),(13,1))) for k,key in enumerate(("large","mid","patch"))}
    mu=MU();maps=env["score_windows"](cache,None,None,list(range(12)),[12],torch,mu)
    vectors=env["window_vectors"](maps,mu);mapping=make_mapping(GX_PAD_28,"CENTER")
    pixels=vectors[0].copy();pixels[~mapping.valid_pixel_columns]=np.nan
    projected=project_pixel_scores(pixels,mapping.valid_pixel_columns,mapping).values
    reference={**branches,**capture,"column_top25":vectors,"gx_time":projected}
    # Candidate independently reexpresses fuse then sanitize before interpolation.
    fused=np.nan_to_num((branches["large"]+branches["mid"]+branches["patch"])/3,nan=0,posinf=0,neginf=0)[:,None]
    resized=np.asarray(bilinear(Tensor(fused),(240,240))).squeeze(1)
    col=np.sort(resized,axis=1)[:,-60:,:].mean(axis=1)
    pix=col[0].copy();pix[~mapping.valid_pixel_columns]=np.nan
    candidate={**{k:v.copy() for k,v in branches.items()},"fused_sanitized":fused,"bilinear":resized,
               "column_top25":col,"gx_time":project_pixel_scores(pix,mapping.valid_pixel_columns,mapping).values}
    support={k:np.isfinite(v) for k,v in branches.items()}
    return reference,candidate,support


def test_independent_native_source_parity_precedes_gx_mask():
    reference,candidate,support=native_mock()
    result=r.compare_parity(reference,candidate,support)
    assert result["pass"] and len(result["checks"])==7
    # This native-pixel difference would be hidden by the central GX mask.
    candidate["bilinear"][0,0,0]+=0.1
    assert np.array_equal(reference["gx_time"],candidate["gx_time"])
    assert r.compare_parity(reference,candidate,support)["pass"] is False


@pytest.mark.parametrize("fault",["inf","raw_support","dtype","empty_time"])
def test_parity_rejects_unexplained_nonfinite_dtype_and_unobserved_overlap(fault):
    a,b,s=native_mock()
    if fault=="inf":b["large"][0,0,0]=np.inf
    if fault=="raw_support":b["large"][0,0,0]=np.nan
    if fault=="dtype":b["column_top25"]=b["column_top25"].astype(np.float32)
    if fault=="empty_time":a["gx_time"]=np.full(28,np.nan);b["gx_time"]=np.full(28,np.nan)
    assert r.compare_parity(a,b,s)["pass"] is False


def test_scoring_failure_stops_future_image_work():
    m=r.build_matrix();images=r.PaidWork(m,"images");scores=r.PaidWork(m,"scoring_pairs",image_owner=images)
    pair=m["scoring_pairs"][0]
    deps={pair["query"],*m["reference_banks"][pair["reference_bank"]]}
    for identity in deps:images.acquire(identity,lambda _:True)
    def fail(_):raise RuntimeError("mock scorer failure")
    with pytest.raises(RuntimeError):scores.acquire(pair["id"],fail)
    remaining=next(i["id"] for i in m["images"] if i["id"] not in deps)
    with pytest.raises(ValueError,match="terminal"):images.acquire(remaining,lambda _:True)


def test_cli_metadata_rejection_is_saved_without_payload_echo(tmp_path,monkeypatch):
    source=tmp_path/"metadata.json";source.write_text(json.dumps({"labels":"OPAQUE_FORBIDDEN_SENTINEL"}))
    out=tmp_path/"rejected.json"
    monkeypatch.setattr(sys,"argv",["p2_readiness","--metadata",str(source),"--out",str(out)])
    assert r.main()==4
    report=json.loads(out.read_text());assert report["status"]=="READINESS_REJECTED"
    assert "OPAQUE_FORBIDDEN_SENTINEL" not in out.read_text()
    with pytest.raises(FileExistsError):r.main()


def test_metadata_gate_opens_no_subject_data_or_checkpoint(tmp_path,monkeypatch):
    original=Path.read_bytes
    def protected(path):
        assert path.suffix not in (".csv",".pt",".npy",".safetensors")
        return original(path)
    monkeypatch.setattr(Path,"read_bytes",protected)
    out=r.assess(receipt(),source_blockers=[])
    assert out["underlying_private_bytes_verified"] is False
