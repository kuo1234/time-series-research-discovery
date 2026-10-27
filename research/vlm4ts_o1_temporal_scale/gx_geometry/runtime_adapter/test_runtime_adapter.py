"""Synthetic-only runtime/code-path tests. No private subjects, grants or models."""
from __future__ import annotations
import copy
import json
import os
from pathlib import Path
import sys
import types
from unittest import mock

import matplotlib
import numpy as np
import pytest

from .. import p2_readiness as plan
from ..geometry import GX_PAD_28,make_mapping
from ..renderer import render_window
from . import core,backend,pipeline,safety,runner
from . import target_admission


@pytest.mark.parametrize('shape',['slope','constant','tiny','peak'])
def test_true_context_keeps_exact_central_pixels_and_same_source_coordinates(shape):
    x=np.linspace(.1,.9,240)
    if shape=='constant':x[:]=.4
    if shape=='tiny':x=.5+x*.0001
    if shape=='peak':x[:]=.3;x[120]=.9
    actual=core.render_true_context(x,196)
    pad=render_window(x[106:134],mode=GX_PAD_28,window_start=196)
    mask=pad.mapping.valid_pixel_columns
    assert np.array_equal(actual.rgb[:,mask],pad.image_rgb[:,mask])
    assert actual.mapping.window_indices.tolist()==list(range(196,224))
    assert actual.mapping.raw_point_x.tolist()==list(np.arange(106.5,134))
    assert actual.content_columns.all() and mask.sum()==28
    assert not np.array_equal(actual.rgb[:,~mask],pad.image_rgb[:,~mask])


def test_context_ignores_hostile_ambient_rc():
    values=np.linspace(.2,.8,240);expected=core.render_true_context(values,0)
    with matplotlib.rc_context({'figure.autolayout':True,'axes.linewidth':8,'axes.spines.left':False}):
        result=core.render_true_context(values,0)
    assert np.array_equal(result.rgb,expected.rgb)


@pytest.mark.parametrize('fault',['dtype','shape','clipnorm','resize'])
def test_checkpoint_free_format_rejects_non_source_preprocessing(fault):
    def bad(image):
        out=core.numpy_to_tensor_format(np.asarray(image))
        if fault=='dtype':return out.astype(np.float64)
        if fault=='shape':return out.transpose(1,2,0)
        if fault=='clipnorm':return (out-.5)/.25
        return out[:,:200,:200]
    with pytest.raises(core.RuntimeBlocked):core.admit_to_tensor(bad)
    assert core.admit_to_tensor(lambda p:core.numpy_to_tensor_format(np.asarray(p)))['max_abs']==0


def image_dependencies(ledger):
    p=ledger.matrix['scoring_pairs'][0]
    for identity in [p['query'],*ledger.matrix['reference_banks'][p['reference_bank']]]:
        ledger.call('image',identity,lambda:True)
    return p


def test_native_calls_require_an_active_pair_and_are_individually_paid():
    l=core.Ledger(plan.build_matrix());p=image_dependencies(l)
    with pytest.raises(core.RuntimeBlocked):l.call('native',p['id']+'/SOURCE',lambda:True)
    def run():
        l.call('native',p['id']+'/SOURCE',lambda:True)
        l.call('native',p['id']+'/ADAPTER',lambda:True)
    l.call('pair',p['id'],run)
    assert l.snapshot()['attempts']=={'image':13,'pair':1,'native':2}
    with pytest.raises(core.RuntimeBlocked):l.call('native',p['id']+'/SOURCE',lambda:True)
    with pytest.raises(core.RuntimeBlocked):l.call('image','unowned',lambda:True)


def test_paid_failure_is_durable_before_callback_and_stops_all_work(tmp_path):
    path=tmp_path/'ledger.json';l=core.Ledger(plan.build_matrix(),save=lambda x:core.atomic_json(path,x));identity=l.matrix['images'][0]['id']
    def failure():
        stored=json.loads(path.read_text());assert stored['events'][0]['status']=='PAID'
        raise RuntimeError('injected')
    with pytest.raises(RuntimeError):l.call('image',identity,failure)
    assert json.loads(path.read_text())['events'][0]['status']=='FAILED'
    assert l.stopped
    with pytest.raises(core.RuntimeBlocked):l.call('image',l.matrix['images'][1]['id'],lambda:True)


def test_shared_deadline_rejects_late_work():
    now=[0.0];l=core.Ledger(plan.build_matrix(),clock=lambda:now[0]);identity=l.matrix['images'][0]['id']
    def late():now[0]=901
    with pytest.raises(TimeoutError):l.call('image',identity,late)
    assert l.events[0]['status']=='FAILED'


def test_runtime_blocks_all_missing_rights_before_grant_or_live_claim(tmp_path,monkeypatch):
    pending=json.loads((safety.HERE/'evidence/RIGHTS_RECORD_BEFORE_PILOT_AUTHORIZATION.json').read_text())
    original=safety.check_rights
    monkeypatch.setattr(safety,'check_rights',lambda _:original(pending))
    with mock.patch.object(safety,'consume_claim',side_effect=AssertionError('no live claim')):
        with pytest.raises(core.RuntimeBlocked,match='RIGHTS_PENDING'):
            runner.execute(tmp_path/'never-opened-grant.json')
    assert not list(tmp_path.iterdir())
    with pytest.raises(core.RuntimeBlocked):backend.RealBackend(None,Path('/never-private-source'),Path('/never-weight'))


def valid_grant(head='a'*40):
    return {'schema':safety.AUTH_SCHEMA,'authorized':True,'expected_git_sha':head,'runtime_seal_sha256':'b'*64,
            'matrix_sha256':plan.canonical_hash(plan.build_matrix()),'image_attempts':198,'logical_pairs':144,'native_calls':288,
            'watchdog_seconds':900,'kill_grace_seconds':10,'branch':safety.BRANCH,'label_free':True,'new_downloads':False,'no_retry':True,
            'owner_authorization_text':'UNIT_TEST_ONLY_NO_LIVE_AUTHORITY','authorization_id':'UNIT_TEST_ONLY',
            'scope':'FIXED_GX_LABEL_FREE_PILOT_WITH_AUTHORIZED_REPAIRS',
            'repairs_and_new_attempts_authorized':True,'max_total_attempts':3,'attempt_index':1,
            'provenance_receipt_sha256':safety.sha(safety.GX/'evidence/APPROVED_NO_GT_PROVENANCE_AUDIT.json'),
            'rights_record_sha256':safety.sha(safety.HERE/'rights_record.json'),'runtime_profile_sha256':safety.sha(safety.HERE/'runtime_profile.json')}


@pytest.mark.parametrize('field',['native_calls','watchdog_seconds','runtime_seal_sha256','expected_git_sha','scope','provenance_receipt_sha256'])
def test_separate_grant_binding_mismatches_refuse(field):
    g=valid_grant();safety.validate_grant(g,'b'*64,'a'*40)
    g[field]='wrong'
    with pytest.raises(core.RuntimeBlocked):safety.validate_grant(g,'b'*64,'a'*40)


def test_watchdog_claim_collision_and_profile_are_strict(tmp_path):
    safety.check_parent_watchdog(b'/usr/bin/timeout\0--signal=TERM\0--kill-after=10s\0900s\0python\0')
    for bad in (b'python\0',b'timeout\0--signal=TERM\0--kill-after=10s\0901s\0'):
        with pytest.raises(core.RuntimeBlocked):safety.check_parent_watchdog(bad)
    marker=tmp_path/'unit-test-only.claim';safety.consume_claim(marker,{'authorization_id':'UNIT_TEST_ONLY'},'a'*40)
    before=marker.read_bytes()
    with pytest.raises(FileExistsError):safety.consume_claim(marker,{'authorization_id':'UNIT_TEST_ONLY'},'a'*40)
    assert marker.read_bytes()==before
    with pytest.raises(core.RuntimeBlocked):safety.check_profile({'python':'expected'},{'python':'different'})


def prepared_pair():
    b=backend.SyntheticBackend();l=core.Ledger(plan.build_matrix());series=pipeline.synthetic_series();p=l.matrix['scoring_pairs'][0]
    image_jobs={x['id']:x for x in l.matrix['images']};bundles={};qimage=None
    for identity in [p['query'],*l.matrix['reference_banks'][p['reference_bank']]]:
        job=image_jobs[identity];image=core.render_job(job,series[job['unit']]);bundles[identity]=b.encode(image)
        if identity==p['query']:qimage=image
    scorer=backend.NativeScorer(b);q=bundles[p['query']];refs=[bundles[x] for x in l.matrix['reference_banks'][p['reference_bank']]]
    return b,scorer,scorer.cache(q,refs),(q.lm,q.mm),qimage


def test_native_before_roi_parity_detects_error_that_roi_would_hide():
    _,scorer,cache,masks,image=prepared_pair();a=scorer.source(cache,masks);b=scorer.adapter(cache,masks)
    assert scorer.compare_project(a,b,masks,image)['max_abs']==0
    b['maps'][0,0,0]+=.1
    with pytest.raises(core.RuntimeBlocked,match='before GX'):scorer.compare_project(a,b,masks,image)


def test_unexpected_inf_nan_and_reference_support_stop():
    b,scorer,cache,masks,_=prepared_pair()
    original=b.mu.few_shot
    def bad(*args,**kw):
        out=original(*args,**kw);out.x[0,0]=np.inf;return out
    b.mu.few_shot=bad
    with pytest.raises(core.RuntimeBlocked,match='unexpected'):scorer.source(cache,masks)


def test_full_fixed_engine_synthetic_only(tmp_path):
    result=runner.offline(tmp_path/'synthetic')
    assert result['attempts']=={'image':198,'pair':144,'native':288}
    assert result['parity_pairs']==144 and result['max_abs_native_and_projection']==0
    assert result['real_runtime_parity']=='NOT_ASSESSED' and result['model_forwards']==0
    assert len(result['pair_records'])==144
    assert all(r['native_before_gx'] and r['observed_time_count']>0 for r in result['pair_records'])
    right=[r for r in result['pair_records'] if '/PAD_RIGHT/' in r['query']]
    assert right and all(r['observed_time_count']<28 for r in right)  # preserve source-supported missingness
    assert not any('native_median' in r for r in result['pair_records'])  # no fake model effect results
    receipts=json.loads((tmp_path/'synthetic/ledger.json').read_text())['events']
    assert len([e for e in receipts if 'render_receipt' in e])==198
    with pytest.raises(FileExistsError):runner.offline(tmp_path/'synthetic')


def test_execute_failure_preserves_only_temp_claim_and_partial(tmp_path,monkeypatch):
    # Entire admitted context is synthetic; never uses a live grant/private path.
    g=valid_grant();g['output_path']=str(tmp_path/'gx_p2_unit')
    permit=safety.ExecutionPermit(True,'a'*40,'UNIT_TEST_ONLY','b'*64)
    monkeypatch.setattr(safety,'admission',lambda _: (g,permit))
    monkeypatch.setattr(runner,'RUN_BASE',tmp_path);monkeypatch.setattr(safety,'CLAIM',tmp_path/'UNIT_TEST_ONLY.claim')
    monkeypatch.setattr(safety,'load_verified_series',lambda *_:pipeline.synthetic_series())
    monkeypatch.setattr(safety,'verify_checkpoint',lambda *_:None)
    metadata=json.loads((safety.GX/'evidence/CURRENT_AUDITED_METADATA.json').read_text())
    monkeypatch.setattr(safety.audit,'transform_identity',lambda _: {'sha256':metadata['transform_sha256']})
    # Fake admission bypasses the real pre-claim CPU gate in this isolated test.
    # Stop at the deferred backend import without touching any weight bytes.
    monkeypatch.setitem(sys.modules,'torch',None)
    assert runner.execute(tmp_path/'not-a-real-grant')==4
    assert (tmp_path/'UNIT_TEST_ONLY.claim').exists()
    partial=json.loads((tmp_path/'gx_p2_unit/partial_failure.json').read_text())
    assert partial['claim_consumed'] and partial['retry_allowed'] is False
    assert partial['ledger']['attempts']=={'image':0,'pair':0,'native':0}
    assert partial['stage']=='model_factory'


def test_actual_cpu_torchvision_format_when_available():
    pytest.importorskip('torch',reason='actual Torch CPU format NOT_ASSESSED; NumPy stand-in is separate')
    transforms=pytest.importorskip('torchvision.transforms')
    assert core.admit_to_tensor(transforms.ToTensor())['max_abs']==0


def test_dtype_support_and_reference_mismatch_stop():
    b,scorer,cache,masks,image=prepared_pair()
    a=scorer.source(cache,masks);alternate=scorer.adapter(cache,masks)
    alternate['fused']=alternate['fused'].astype(np.float32)
    with pytest.raises(core.RuntimeBlocked,match='before GX'):scorer.compare_project(a,alternate,masks,image)
    a['raw']['large'][0,0,0]=np.nan
    with pytest.raises(core.RuntimeBlocked,match='unexpected raw'):scorer.compare_project(a,scorer.adapter(cache,masks),masks,image)
    q=b.encode(image);ref=b.encode(image);ref.lm=ref.lm.copy();ref.lm[0,0]=2
    with pytest.raises(core.RuntimeBlocked,match='query/reference'):scorer.cache(q,[ref]*12)


def test_output_setup_failure_keeps_permanent_temp_claim(tmp_path,monkeypatch):
    g=valid_grant();g['output_path']=str(tmp_path/'gx_p2_injected_failure')
    permit=safety.ExecutionPermit(True,'a'*40,'UNIT_TEST_ONLY','b'*64)
    marker=tmp_path/'UNIT_TEST_ONLY.claim'
    monkeypatch.setattr(safety,'admission',lambda _: (g,permit))
    monkeypatch.setattr(runner,'RUN_BASE',tmp_path);monkeypatch.setattr(safety,'CLAIM',marker)
    original=Path.mkdir
    original_claim=[]
    def fail(path,*args,**kwargs):
        if str(path)==g['output_path']:
            original_claim.append(marker.read_bytes())
            raise OSError('UNIT_TEST_ONLY')
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,'mkdir',fail)
    with pytest.raises(OSError):runner.execute(tmp_path/'not-a-grant')
    assert marker.read_bytes()==original_claim[0]
    assert json.loads(marker.read_text())['status']=='CONSUMED'
    sidecar=Path(str(marker)+'.setup_failure.json')
    failure=json.loads(sidecar.read_text())
    assert failure['status']=='SETUP_FAILED' and failure['claim_sha256']==safety.sha(marker)
    before=sidecar.read_bytes()
    with pytest.raises(FileExistsError):safety.record_setup_failure(marker,g,permit.head,OSError())
    assert sidecar.read_bytes()==before and marker.read_bytes()==original_claim[0]
    with pytest.raises(FileExistsError):safety.consume_claim(marker,g,permit.head)


def test_pinned_source_constructor_with_mocked_dependencies_only(tmp_path,monkeypatch):
    # Public source only. Executes the original constructor with doubles; does
    # not import real Torch, open weights, create CUDA contexts or encode images.
    source=os.environ.get('GX_UPSTREAM_CHECKOUT')
    if not source:pytest.skip('optional hash-verified public checkout absent')
    source=Path(source)
    if not (source/'src/models/clip_vision.py').exists():pytest.skip('public clip_vision source absent')
    class Module:
        def eval(self):return self
    class Model:
        def to(self,device):assert device=='cuda';return self
    torch=types.ModuleType('torch');nn=types.ModuleType('torch.nn');f=types.ModuleType('torch.nn.functional')
    nn.Module=Module;nn.functional=f;torch.nn=nn;torch.Tensor=backend.ArrayTensor;torch.device=lambda x:x
    factory=types.ModuleType('open_clip.factory');factory.__file__=str(tmp_path/'factory.py')
    Path(factory.__file__).write_text('# UNIT_TEST_ONLY factory double\n')
    def forbidden(*a,**k):raise AssertionError('unhooked downloader')
    factory.download_pretrained=forbidden;factory.download_pretrained_from_hf=forbidden
    clip=types.ModuleType('open_clip');clip.factory=factory;calls=[]
    checkpoint=tmp_path/'NEVER_CREATED_CHECKPOINT'
    def create(name,pretrained,vision_cfg):
        assert name=='ViT-B-16-plus-240' and pretrained=='laion400m_e31'
        assert vision_cfg==dict(output_tokens=True,width=896,image_size=240,layers=12,patch_size=16)
        calls.append(factory.download_pretrained({'hf_hub':'timm/vit_base_patch16_plus_clip_240.laion400m_e31/'}))
        with pytest.raises(core.RuntimeBlocked):factory.download_pretrained({'hf_hub':'wrong/model'})
        with pytest.raises(core.RuntimeBlocked):factory.download_pretrained_from_hf('anything')
        return Model(),None,None
    clip.create_model_and_transforms=create
    tv=types.ModuleType('torchvision');transforms=types.ModuleType('torchvision.transforms')
    transforms.ToTensor=lambda:lambda p:core.numpy_to_tensor_format(np.asarray(p));tv.transforms=transforms
    for name,value in {'torch':torch,'torch.nn':nn,'torch.nn.functional':f,'open_clip':clip,
                       'open_clip.factory':factory,'torchvision':tv,'torchvision.transforms':transforms}.items():
        monkeypatch.setitem(sys.modules,name,value)
    permit=safety.ExecutionPermit(True,'a'*40,'UNIT_TEST_ONLY',safety.sha(factory.__file__))
    b=backend.RealBackend(permit,source,checkpoint)
    assert calls==[str(checkpoint)] and not checkpoint.exists()
    assert b.model.mask.h==240
    assert factory.download_pretrained is forbidden  # scoped hook restored


@pytest.mark.parametrize('fault',['build','receipt','receipt_hash'])
def test_target_cpu_admission_failure_precedes_claim_and_private_inputs(tmp_path,monkeypatch,fault):
    profile=json.loads((safety.HERE/'runtime_profile.json').read_text())
    receipt=json.loads((safety.HERE/profile['checkpoint_free_admission_receipt']['relative_path']).read_text())
    if fault=='receipt':receipt['status']='BLOCKED'
    path=tmp_path/'receipt.json';path.write_text(json.dumps(receipt))
    profile['checkpoint_free_admission_receipt']={'relative_path':str(path),'sha256':safety.sha(path)}
    if fault=='receipt_hash':profile['checkpoint_free_admission_receipt']['sha256']='0'*64
    fake=types.SimpleNamespace(__version__='different',version=types.SimpleNamespace(cuda='13.0'))
    monkeypatch.setitem(sys.modules,'torch',fake)
    monkeypatch.setattr(safety,'admission',lambda _:safety.admit_target_before_claim(profile,Path('/never-private-source')))
    with mock.patch.object(safety,'consume_claim',side_effect=AssertionError('claim must not be consumed')),\
         mock.patch.object(safety,'load_verified_series',side_effect=AssertionError('no subjects')),\
         mock.patch.object(safety,'verify_checkpoint',side_effect=AssertionError('no checkpoint')),\
         mock.patch.object(safety,'checkpoint_free_source_admission',side_effect=AssertionError('build must refuse first')):
        with pytest.raises(core.RuntimeBlocked):runner.execute(tmp_path/'not-a-grant')
    assert list(tmp_path.iterdir())==[path]


def test_evidence_bound_build_has_no_guessed_literal_and_cpu_proof_is_before_claim(monkeypatch):
    profile=json.loads((safety.HERE/'runtime_profile.json').read_text())
    receipt=json.loads((safety.HERE/profile['checkpoint_free_admission_receipt']['relative_path']).read_text())
    assert profile['torch_build']==receipt['observed_torch_build']
    fake=types.SimpleNamespace(__version__=profile['torch_build']['torch_version'],
        version=types.SimpleNamespace(cuda=profile['torch_build']['cuda_build']),cuda=types.SimpleNamespace(is_initialized=lambda:False))
    monkeypatch.setitem(sys.modules,'torch',fake)
    monkeypatch.setitem(sys.modules,'torchvision.transforms',types.SimpleNamespace(ToTensor=lambda:None))
    monkeypatch.setattr(safety,'checkpoint_free_source_admission',lambda *a: {'model_forwards':0})
    result=safety.admit_target_before_claim(profile,Path('/UNIT_TEST_ONLY'))
    assert result['host_receipt_sha256']==safety.sha(safety.HERE/profile['checkpoint_free_admission_receipt']['relative_path'])
    assert result['torch_build']==profile['torch_build']


def test_public_cpu_admission_preserves_profile_mismatch(monkeypatch):
    profile=json.loads((safety.HERE/'runtime_profile.json').read_text())
    fake=types.SimpleNamespace(__version__=profile['torch_build']['torch_version'],
        version=types.SimpleNamespace(cuda=profile['torch_build']['cuda_build']),cuda=types.SimpleNamespace(
            is_initialized=lambda:False,_lazy_init=lambda:None,init=lambda:None),load=lambda:None,jit=types.SimpleNamespace(load=lambda:None))
    monkeypatch.setitem(sys.modules,'torch',fake)
    monkeypatch.setitem(sys.modules,'torchvision.transforms',types.SimpleNamespace(ToTensor=lambda:None))
    monkeypatch.setattr(safety,'actual_profile',lambda:{'MISMATCH':'UNIT_TEST_ONLY'})
    monkeypatch.setattr(safety,'checkpoint_free_source_admission',lambda *a:{'UNIT_TEST_ONLY':True})
    result=target_admission.run(Path('/UNIT_TEST_ONLY'),safety.HERE/'runtime_profile.json')
    assert result['status']=='BLOCKED' and result['errors']==['DISTRIBUTION_PROFILE_MISMATCH']
    assert result['checks']['source_rgb_actual_tensor'] and not result['checks']['distribution_profile']


def test_authorized_repair_uses_new_exclusive_claim_without_recycling(tmp_path,monkeypatch):
    monkeypatch.setattr(safety,'CLAIM',tmp_path/'attempt01.claim')
    g=valid_grant();first=safety.claim_for(g);safety.consume_claim(first,g,'a'*40);before=first.read_bytes()
    g['attempt_index']=2;second=safety.claim_for(g)
    assert first!=second and second.name=='attempt02.claim'
    safety.consume_claim(second,g,'a'*40)
    assert first.read_bytes()==before
    with pytest.raises(FileExistsError):safety.consume_claim(second,g,'a'*40)
    g['attempt_index']=4
    with pytest.raises(core.RuntimeBlocked):safety.validate_grant(g,'b'*64,'a'*40)


def test_projection_exports_derived_scores_with_missing_support_preserved():
    _,scorer,cache,masks,image=prepared_pair()
    record=scorer.compare_project(scorer.source(cache,masks),scorer.adapter(cache,masks),masks,image,export_projection=True)
    assert len(record['projected_scores'])==len(record['source_indices'])==28
    assert sum(v is not None for v in record['projected_scores'])==record['observed_time_count']
