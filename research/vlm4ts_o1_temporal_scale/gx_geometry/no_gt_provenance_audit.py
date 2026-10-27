"""Owner-approved four-subject provenance audit; never an inference runner.

No network/downloader, tensor/checkpoint loader, model, image/cache/GT reader.
Only receipt-selected hashes and exact two-column signal CSVs are admitted.
"""
from __future__ import annotations
import ast
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata as md
import json
import math
from pathlib import Path
import sys

UNITS = {"A3Benchmark-TS2":1680,"A3Benchmark-TS4":1680,"art_daily_flatmiddle":4032}
CHECKPOINT_SHA = "f65b63daa30d38e9c4afe87ebd40140cee700cf0a1091711248f512f48706840"
CHECKPOINT_BYTES = 833543412
CHECKPOINT_SUFFIX = "models--timm--vit_base_patch16_plus_clip_240.laion400m_e31/snapshots/6dbe024bee4f13f90ad3676d92957e68868a616d/open_clip_model.safetensors"
SOURCE_PINS = {
 "src/preprocessing/preprocess.py":"ea28f2da6a2722de4b4f5841ad959c719177f1b6dba5f9dc5aa80cc66085c6b3",
 "src/preprocessing/draw_image.py":"7838a40d69a7a5ff5efde70d73f58f8315d0f1798ea105ddc1a474d2d0221432",
 "src/preprocessing/vision_ts_dataset.py":"1a43d1730c0ea1a9c47293669471b9e23e26a254c9e1bbacd5344be531db4783",
 "src/models/clip_vision.py":"4bdedd3cc63b21b0c2f8735e7f46e8170a43a3fa9b2e3a23be11d890ea21313f",
}

class Blocked(RuntimeError):
    def __init__(self, code, evidence=None):
        super().__init__(code)
        self.evidence=evidence or {}


def sha_file(path: Path) -> str:
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def stamp(path: Path) -> tuple:
    st=path.stat();return st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns


def signal_audit(path: Path, expected_sha: str, expected_length: int, normalize) -> dict:
    """Header before body/hash; reject rather than select around extra columns."""
    before=stamp(path)
    with path.open(newline='') as stream:
        reader=csv.reader(stream)
        if next(reader,None)!=['timestamp','value']:
            raise Blocked('SIGNAL_HEADER_NOT_EXACT_TWO_COLUMN')
    observed_sha=sha_file(path)
    if observed_sha!=expected_sha:
        raise Blocked('SIGNAL_SHA_DIFFERS_FROM_EXISTING_RECEIPT',{'expected_sha256':expected_sha,'observed_sha256':observed_sha,'bytes':before[2]})
    values=[];previous=None
    with path.open(newline='') as stream:
        reader=csv.reader(stream)
        if next(reader,None)!=['timestamp','value']:raise Blocked('SIGNAL_HEADER_CHANGED')
        for row in reader:
            if len(row)!=2:raise Blocked('SIGNAL_ROW_NOT_TWO_COLUMN')
            try:t,v=map(float,row)
            except ValueError:raise Blocked('SIGNAL_NONNUMERIC') from None
            if not math.isfinite(t) or not math.isfinite(v):raise Blocked('SIGNAL_NONFINITE')
            if previous is not None and t<=previous:raise Blocked('SIGNAL_TIMESTAMP_ORDER')
            previous=t;values.append(v)
    if len(values)!=expected_length:raise Blocked('SIGNAL_LENGTH_DIFFERS_FROM_FROZEN_MATRIX',{'expected_length':expected_length,'observed_length':len(values),'sha256':observed_sha})
    if stamp(path)!=before:raise Blocked('SIGNAL_CHANGED_DURING_AUDIT')
    import numpy as np
    normalized=np.ascontiguousarray(normalize(values),dtype='<f8')
    if normalized.shape!=(expected_length,) or not np.isfinite(normalized).all() or (normalized<0).any() or (normalized>1).any():
        raise Blocked('NORMALIZATION_CONTRACT')
    return {'sha256':observed_sha,'bytes':before[2],'length':len(values),'columns':['timestamp','value'],
            'receipt_sha_match':True,'timestamp_order_valid':True,'normalized_sha256':hashlib.sha256(normalized.tobytes(order='C')).hexdigest(),
            'normalized_dtype':'<f8','normalized_shape':[expected_length],'numeric_payload_exported':False}


def checkpoint_audit(path: Path, expected_sha: str, expected_bytes: int) -> dict:
    before=stamp(path)
    if before[2]!=expected_bytes:raise Blocked('CHECKPOINT_SIZE_MISMATCH',{'expected_bytes':expected_bytes,'observed_bytes':before[2]})
    observed=sha_file(path)
    if observed!=expected_sha:raise Blocked('CHECKPOINT_SHA_MISMATCH',{'expected_sha256':expected_sha,'observed_sha256':observed})
    if stamp(path)!=before:raise Blocked('CHECKPOINT_CHANGED_DURING_AUDIT')
    return {'path':str(path),'sha256':observed,'bytes':before[2],'receipt_sha_match':True,'tensor_deserialization':False}


def pinned_normalizer(source: Path):
    if sha_file(source)!=SOURCE_PINS['src/preprocessing/preprocess.py']:raise Blocked('NORMALIZER_SOURCE_MISMATCH')
    import numpy as np
    from scipy.signal import detrend
    tree=ast.parse(source.read_text())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='preprocess_time_series')
    env={'np':np,'detrend':detrend}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),env)
    return env['preprocess_time_series']


def transform_identity(source: Path) -> dict:
    hashes={}
    for relative,expected in SOURCE_PINS.items():
        actual=sha_file(source/relative)
        if actual!=expected:raise Blocked('PINNED_TRANSFORM_SOURCE_MISMATCH:'+relative,{'expected_sha256':expected,'observed_sha256':actual})
        hashes[relative]=actual
    installed={}
    distribution=md.distribution('torchvision')
    for relative,names in {
      'torchvision/transforms/transforms.py':['ToTensor'],
      'torchvision/transforms/functional.py':['to_tensor'],
    }.items():
        path=Path(distribution.locate_file(relative))
        nodes=[n for n in ast.parse(path.read_text()).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
        if len(nodes)!=len(names):raise Blocked('TRANSFORM_DEFINITION_ABSENT')
        installed[relative]={'file_sha256':sha_file(path),'definitions_sha256':hashlib.sha256(ast.dump(ast.Module(nodes,type_ignores=[]),include_attributes=False).encode()).hexdigest()}
    versions={k:md.version(k) for k in ('numpy','scipy','pillow','torch','torchvision','open_clip_torch')}
    if versions['numpy']!='1.26.4' or versions['scipy']!='1.16.3':raise Blocked('NORMALIZATION_RUNTIME_CHANGED')
    identity={'source_files':hashes,'installed_transform_code':installed,'distribution_versions':versions,
              'pipeline':'PIL RGB -> torchvision ToTensor -> savedCHW -> from_numpy.float -> direct model.encode_image; factory transforms discarded',
              'verification_level':'STATIC_APPLIED_CODE_PATH_AND_INSTALLED_METADATA_ONLY','tensor_execution':False,
              'torch_runtime_version_queried':False,'cuda_queried':False}
    return {**identity,'sha256':hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(',',':')).encode()).hexdigest()}


def audit(base: Path, owner_text: str, scope_sha256: str) -> dict:
    result={'schema':'o1-gx-approved-no-gt-provenance-audit-v1','started_utc':datetime.now(timezone.utc).isoformat(),
            'owner_authorization_text':owner_text,'scope_proposal_sha256':scope_sha256,'scope':'FOUR_SUBJECT_NO_GT_PROVENANCE_ONLY',
            'status':'STARTED','subjects':{},'checkpoint':None,'transform_identity':None,
            'gt_reads':0,'cache_embedding_reads':0,'scoring_array_reads':0,'model_constructions':0,'model_forwards':0,
            'gpu_access':False,'new_downloads':0,'image_encodes':0,'grant_created':False,'claim_created':False,'model_execution_authorized':False}
    stage='existing_receipts'
    try:
        mp=base/'data_manifest.json';pp=base/'preflight.json'
        manifest=json.loads(mp.read_text());preflight=json.loads(pp.read_text())
        checkpoint=preflight['checks']['checkpoint']
        if checkpoint.get('pass') is not True:raise Blocked('EXISTING_CHECKPOINT_RECEIPT_NOT_PASS')
        detail=checkpoint['detail']
        if detail.get('sha256')!=CHECKPOINT_SHA or detail.get('bytes')!=CHECKPOINT_BYTES:raise Blocked('EXISTING_CHECKPOINT_IDENTITY_MISMATCH')
        cp=Path(detail['path'])
        if not str(cp).endswith('/'+CHECKPOINT_SUFFIX):raise Blocked('CHECKPOINT_PATH_NOT_FIXED_SNAPSHOT')
        if manifest.get('hf_commit')!='02e73028fe7a5fe9253585115bcbace6acbc2db5' or manifest.get('orion_bucket')!='https://sintel-orion.s3.us-east-2.amazonaws.com':
            raise Blocked('EXISTING_SOURCE_RECEIPT_BINDING_MISMATCH')
        selected={'outputs':{u:manifest.get('outputs',{}).get(u+'.csv') for u in UNITS},
                  'inputs':{u:{k:v for k,v in manifest.get('inputs',{}).items() if k in ('yahoo/'+u+'.csv','orion/'+u+'.csv')} for u in UNITS},
                  'source_metadata':{k:manifest.get(k) for k in ('hf_dataset','hf_commit','orion_bucket')},'checkpoint_detail':detail}
        if any(not isinstance(v,str) or len(v)!=64 for v in selected['outputs'].values()):raise Blocked('SIGNAL_RECEIPT_DIGEST_ABSENT')
        result['existing_receipts']={'data_manifest_sha256':sha_file(mp),'preflight_sha256':sha_file(pp),'selected_fields':selected,'gt_or_counts_exported':False}
        source=base/'VLM4TS';stage='transform_source_runtime'
        result['transform_identity']=transform_identity(source)
        normalize=pinned_normalizer(source/'src/preprocessing/preprocess.py')
        stage='signal_only_subjects'
        for unit,length in UNITS.items():
            result['active_subject']=unit
            result['subjects'][unit]=signal_audit(source/'data/raw'/(unit+'.csv'),selected['outputs'][unit],length,normalize)
        stage='fixed_checkpoint_hash'
        result['checkpoint']=checkpoint_audit(cp,CHECKPOINT_SHA,CHECKPOINT_BYTES)
        result.pop('active_subject',None)
        result.update(status='FOUR_SUBJECT_TECHNICAL_PROVENANCE_VERIFIED',verified_signal_subjects=3,verified_checkpoint_subjects=1,
                      rights_adjudication='SOURCE_TERMS_AND_HISTORICAL_RECEIPTS_RECORDED; NO_BLANKET_FUTURE_USE_OR_GPU_APPROVAL',
                      real_model_runtime_parity='NOT_ASSESSED')
    except Exception as exc:
        result.update(status='BLOCKED_PROVENANCE',failed_stage=stage,error_type=type(exc).__name__,
                      error_code=str(exc) if isinstance(exc,Blocked) else 'INPUT_ABSENT_OR_UNREADABLE',retry_performed=False,
                      failure_evidence=getattr(exc,'evidence',{}))
    result['normalization_recipe']={'source_sha256':SOURCE_PINS['src/preprocessing/preprocess.py'],
                                  'scope':'WHOLE_SERIES_BEFORE_WINDOWING','serialization':'contiguous little-endian float64 vector bytes; dtype/shape recorded'}
    result['torch_module_imported']='torch' in sys.modules
    result['completed_utc']=datetime.now(timezone.utc).isoformat()
    return result


def main() -> int:
    if len(sys.argv)!=4:raise SystemExit('usage: no_gt_provenance_audit.py OWNER_TEXT SCOPE_SHA OUTPUT')
    owner,scope,out=sys.argv[1:];path=Path(out)
    if path.exists():raise FileExistsError('audit output already exists; preservation required')
    result=audit(Path('/home/p76141495/vlm4ts_phase_r'),owner,scope)
    result['executed_audit_code_sha256']=sha_file(Path(__file__))
    with path.open('x') as stream:json.dump(result,stream,indent=2,sort_keys=True);stream.write('\n')
    print(json.dumps({'status':result['status'],'signals_completed':len(result['subjects']),'checkpoint_completed':result['checkpoint'] is not None,'model_forwards':0}))
    return 0 if result['status']=='FOUR_SUBJECT_TECHNICAL_PROVENANCE_VERIFIED' else 4

if __name__=='__main__':raise SystemExit(main())
