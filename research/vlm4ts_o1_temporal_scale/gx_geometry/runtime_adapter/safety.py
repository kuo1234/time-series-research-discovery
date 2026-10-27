"""Evidence-bound label-free admission, with separately owned repair attempts."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

from .. import p2_readiness as plan
from .. import no_gt_provenance_audit as audit
from .core import RuntimeBlocked

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
GX=HERE.parent
SOURCE=Path('/home/p76141495/vlm4ts_phase_r/VLM4TS')
CLAIM=Path('/home/p76141495/vlm4ts_phase_r/gx_p2_20261027_owner_attempt01.claim')
CANONICAL_REMOTE='https://github.com/kuo1234/time-series-research-discovery.git'
BRANCH='codex/o1-x-geometry-audit'
AUTH_SCHEMA='o1-gx-label-free-p2-repair-grant-v2'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def git(*args):return subprocess.check_output(['git','-C',str(ROOT),*args],text=True,timeout=20).strip()


def check_rights(record):
    if set(record.get('subjects',{}))!=set(plan.SERIES):raise RuntimeBlocked('exact three rights subjects required')
    for unit,row in record['subjects'].items():
        if row.get('status')!='OWNER_CONFIRMED_FOR_THIS_EXACT_LABEL_FREE_PROBE' or not row.get('owner_eligibility_attestation') or not row.get('probe_forward_authorization'):
            raise RuntimeBlocked('RIGHTS_PENDING:'+unit)
        if not row.get('source_terms_permalink') or not row.get('use_restrictions'):raise RuntimeBlocked('rights provenance missing')


def validate_grant(grant,seal_sha,head):
    expected={'schema':AUTH_SCHEMA,'authorized':True,'expected_git_sha':head,'runtime_seal_sha256':seal_sha,
              'matrix_sha256':plan.canonical_hash(plan.build_matrix()),'image_attempts':198,'logical_pairs':144,
              'native_calls':288,'watchdog_seconds':900,'kill_grace_seconds':10,'branch':BRANCH,
              'label_free':True,'new_downloads':False,'no_retry':True,
              'scope':'FIXED_GX_LABEL_FREE_PILOT_WITH_AUTHORIZED_REPAIRS',
              'repairs_and_new_attempts_authorized':True,'max_total_attempts':3,
              'provenance_receipt_sha256':sha(GX/'evidence/APPROVED_NO_GT_PROVENANCE_AUDIT.json'),
              'rights_record_sha256':sha(HERE/'rights_record.json'),
              'runtime_profile_sha256':sha(HERE/'runtime_profile.json')}
    if any(type(grant.get(k)) is not type(v) or grant.get(k)!=v for k,v in expected.items()):raise RuntimeBlocked('separate exact owner probe grant absent/mismatch')
    if not isinstance(grant.get('owner_authorization_text'),str) or not grant['owner_authorization_text'].strip():raise RuntimeBlocked('owner evidence absent')
    if not isinstance(grant.get('authorization_id'),str) or not grant['authorization_id'].strip():raise RuntimeBlocked('grant ID absent')
    if type(grant.get('attempt_index')) is not int or not 1<=grant['attempt_index']<=3:raise RuntimeBlocked('attempt outside bounded repair allowance')


def claim_for(grant):
    index=grant['attempt_index']
    return CLAIM if index==1 else CLAIM.with_name(CLAIM.name.replace('attempt01',f'attempt{index:02d}'))


def check_parent_watchdog(cmdline):
    args=[p.decode() for p in cmdline.split(b'\0') if p]
    if not args or Path(args[0]).name!='timeout' or args[1:4]!=['--signal=TERM','--kill-after=10s','900s']:
        raise RuntimeBlocked('outer GNU TERM900/KILL10 watchdog required')


def verify_source_seal(seal,path):
    if seal.get('schema')!='o1-gx-runtime-offline-source-seal-v1':raise RuntimeBlocked('runtime seal schema')
    if not seal.get('files'):raise RuntimeBlocked('empty source manifest')
    for relative,expected in seal['files'].items():
        target=ROOT/relative
        if sha(target)!=expected:raise RuntimeBlocked('sealed code/hash mismatch')
        if subprocess.check_output(['git','-C',str(ROOT),'show','HEAD:'+relative])!=target.read_bytes():raise RuntimeBlocked('working code differs from immutable HEAD')
    if subprocess.check_output(['git','-C',str(ROOT),'show','HEAD:'+str(path.relative_to(ROOT))])!=path.read_bytes():raise RuntimeBlocked('seal differs from committed HEAD')


def actual_profile():
    return {'python':platform.python_version(),'machine':platform.machine(),'system':platform.system(),
            'distributions':{k:md.version(k) for k in ('numpy','scipy','pillow','matplotlib','torch','torchvision','open_clip_torch','timm')}}


def check_profile(expected,actual):
    if expected!=actual:raise RuntimeBlocked('REAL_RUNTIME_NOT_ADMITTED: target profile differs; no auto reconciliation')


@dataclass(frozen=True)
class ExecutionPermit:
    admitted: bool
    head: str
    authorization_id: str
    openclip_factory_sha256: str
    cpu_admission: dict|None=None


def admission(grant_path):
    # Pending rights reject before grant/private path/output/claim/model access.
    check_rights(json.loads((HERE/'rights_record.json').read_text()))
    seal_path=GX/'GX_P2_PILOT_EXECUTION_SEAL.json';seal=json.loads(seal_path.read_text())
    grant=json.loads(Path(grant_path).read_text());head=git('rev-parse','HEAD')
    validate_grant(grant,sha(seal_path),head)
    rights=json.loads((HERE/'rights_record.json').read_text())
    if any(r['probe_forward_authorization']!=grant['authorization_id'] for r in rights['subjects'].values()):raise RuntimeBlocked('rights/grant ID mismatch')
    if grant['attempt_index']>1:
        previous=claim_for(dict(grant,attempt_index=grant['attempt_index']-1))
        if sha(previous)!=grant.get('previous_attempt_claim_sha256'):raise RuntimeBlocked('previous immutable attempt receipt mismatch')
        old=Path(grant['previous_output_path'])
        if (old/'terminal.json').exists() and json.loads((old/'terminal.json').read_text()).get('status')=='COMPLETE':raise RuntimeBlocked('successful pilot cannot be rerun')
        if not (old/'partial_failure.json').exists() and not Path(str(previous)+'.setup_failure.json').exists():raise RuntimeBlocked('repair requires preserved failed prior attempt')
    if git('status','--porcelain','--untracked-files=no'):raise RuntimeBlocked('tracked checkout not clean')
    if git('branch','--show-current')!=BRANCH:raise RuntimeBlocked('runtime branch mismatch')
    verify_source_seal(seal,seal_path)
    remote=subprocess.check_output(['git','ls-remote',CANONICAL_REMOTE,'refs/heads/'+BRANCH],text=True,timeout=20).split()[0]
    if remote!=head:raise RuntimeBlocked('immutable pushed SHA mismatch')
    check_parent_watchdog(Path(f'/proc/{os.getppid()}/cmdline').read_bytes())
    profile=json.loads((HERE/'runtime_profile.json').read_text())
    check_profile(profile['target_profile'],actual_profile())
    # CPU-only source/build admission must precede permanent claim consumption,
    # all subject/checkpoint reads and model construction.
    cpu_proof=admit_target_before_claim(profile,SOURCE)
    return grant,ExecutionPermit(True,head,grant['authorization_id'],profile['openclip_factory_sha256'],cpu_proof)


def admit_target_before_claim(profile,source):
    from .target_admission import torch_build,check_build
    evidence=profile['checkpoint_free_admission_receipt']
    path=HERE/evidence['relative_path']
    if sha(path)!=evidence['sha256']:raise RuntimeBlocked('target admission receipt hash differs')
    receipt=json.loads(path.read_text())
    if receipt.get('status')!='CHECKPOINT_FREE_CPU_ADMISSION_PASS':raise RuntimeBlocked('no successful target CPU admission')
    check_profile(profile['target_profile'],receipt['actual_profile'])
    if profile.get('torch_build')!=receipt.get('observed_torch_build'):raise RuntimeBlocked('build expectation lacks actual host evidence')
    import torch
    check_build(profile['torch_build'],torch_build(torch))
    if torch.cuda.is_initialized():raise RuntimeBlocked('CUDA initialized before CPU admission')
    from torchvision.transforms import ToTensor
    proof=checkpoint_free_source_admission(source,torch,ToTensor())
    if torch.cuda.is_initialized():raise RuntimeBlocked('CUDA initialized during CPU admission')
    proof['torch_build']=torch_build(torch);proof['host_receipt_sha256']=evidence['sha256']
    return proof


def consume_claim(path,grant,head):
    # No unlink, stale lock recovery or retry. Only tests call with temp paths.
    descriptor=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    with os.fdopen(descriptor,'w') as out:
        json.dump({'status':'CONSUMED','authorization_id':grant['authorization_id'],'git_sha':head,'retry_allowed':False},out)
        out.flush();os.fsync(out.fileno())


def record_setup_failure(claim,grant,head,error):
    """Independent exclusive sidecar; the consumed marker is never rewritten."""
    path=Path(str(claim)+'.setup_failure.json')
    descriptor=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    with os.fdopen(descriptor,'w') as out:
        json.dump({'status':'SETUP_FAILED','authorization_id':grant['authorization_id'],
            'git_sha':head,'retry_allowed':False,'claim_sha256':sha(claim),
            'error_type':type(error).__name__},out,allow_nan=False)
        out.flush();os.fsync(out.fileno())
    return path


def load_verified_series(source,metadata):
    normalize=audit.pinned_normalizer(source/'src/preprocessing/preprocess.py')
    output={}
    for unit,n in plan.SERIES.items():
        owned=metadata['units'][unit];saved=[]
        def capture(values):
            arr=normalize(values);saved.append(arr);return arr
        proof=audit.signal_audit(source/'data/raw'/(unit+'.csv'),owned['data_sha256'],n,capture)
        if proof['normalized_sha256']!=owned['normalized_series_sha256']:raise RuntimeBlocked('normalized subject digest mismatch')
        output[unit]=saved[0]
    return output


def verify_checkpoint(source_metadata,checkpoint):
    if str(checkpoint)!=str(Path('/home/p76141495/.cache/huggingface/hub')/audit.CHECKPOINT_SUFFIX):raise RuntimeBlocked('checkpoint path not fixed')
    if source_metadata['checkpoint_sha256']!=audit.CHECKPOINT_SHA:raise RuntimeBlocked('checkpoint metadata drift')
    audit.checkpoint_audit(checkpoint,audit.CHECKPOINT_SHA,audit.CHECKPOINT_BYTES)


def checkpoint_free_source_admission(source,torch,to_tensor):
    # Future target CPU check: actual ToTensor, no checkpoint/model construction.
    from PIL import Image
    from io import BytesIO
    import matplotlib.pyplot as plt
    import matplotlib
    import numpy as np
    import types
    import tempfile
    from ..renderer import render_window,_fixed_render_rc
    from ..make_synthetic_evidence import synthetic_windows
    from .backend import load_source_ast
    from .core import admit_to_tensor
    format_proof=admit_to_tensor(to_tensor)
    env=load_source_ast(source/'src/preprocessing/draw_image.py',{'draw_image'},
                        {'np':np,'os':os,'plt':plt,'Image':Image,'BytesIO':BytesIO,
                         'transforms':types.SimpleNamespace(ToTensor=lambda:to_tensor)},
                        '7838a40d69a7a5ff5efde70d73f58f8315d0f1798ea105ddc1a474d2d0221432')
    cases=[]
    for name,values in synthetic_windows().items():
        with tempfile.TemporaryDirectory() as temp,matplotlib.rc_context(_fixed_render_rc()):
            chw,_=env['draw_image'](name,temp,values,np.arange(28),anomaly_intervals=None,
                    save_image=False,image_size=(240,240),dpi=100,plot_params=('-',1,'*',0.1,'black',(0,1)),transform_type='line')
        reference=np.rint(chw.transpose(1,2,0)*255).astype(np.uint8)
        rendered=render_window(values).image_rgb
        converted=to_tensor(Image.fromarray(rendered)).cpu().numpy()
        ok=np.array_equal(reference,rendered) and np.array_equal(chw,converted)
        cases.append({'fixture':name,'pass':bool(ok),'rgb_sha256':hashlib.sha256(rendered.tobytes()).hexdigest(),
            'source_rgb_sha256':hashlib.sha256(reference.tobytes()).hexdigest(),
            'tensor_sha256':hashlib.sha256(converted.tobytes()).hexdigest(),
            'source_tensor_sha256':hashlib.sha256(chw.tobytes()).hexdigest()})
    if not all(c['pass'] for c in cases):raise RuntimeBlocked('target FULL renderer source RGB/tensor parity failed:'+json.dumps(cases))
    return {'checkpoint_free_cpu_format':'ACTUAL_TORCHVISION_TOTENSOR_PASS','format':format_proof,
        'renderer_source_cases':len(cases),'cases':cases,'model_forwards':0}
