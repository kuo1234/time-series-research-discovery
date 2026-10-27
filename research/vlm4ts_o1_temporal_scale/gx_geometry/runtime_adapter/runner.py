"""Default-inert GX runner. offline=synthesis only; execute=separate future grant."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import signal
import sys
import time

from .. import p2_readiness as plan
from .core import Ledger,RuntimeBlocked,atomic_json
from .backend import SyntheticBackend,RealBackend
from .pipeline import run_pipeline,synthetic_series
from . import safety


def offline(out,*,backend=None,clock=time.monotonic):
    out=Path(out);out.mkdir(exist_ok=False,parents=False)
    ledger=Ledger(plan.build_matrix(),clock=clock,save=lambda x:atomic_json(out/'ledger.json',x))
    try:
        backend=backend or SyntheticBackend()
        if not backend.synthetic:raise RuntimeBlocked('offline rejects a real encoder')
        result=run_pipeline(synthetic_series(),backend,ledger)
        atomic_json(out/'result.json',result)
        return result
    except BaseException as exc:
        ledger.stopped=True;ledger.persist()
        atomic_json(out/'partial_failure.json',{'status':'SYNTHETIC_STOP','error_type':type(exc).__name__,
                    'retry_allowed':False,'model_forwards':0,'ledger':ledger.snapshot()})
        raise


RUN_BASE=Path('/home/p76141495/vlm4ts_phase_r')

def execute(grant_path):
    started=time.monotonic()
    grant,permit=safety.admission(grant_path)  # Current RIGHTS_PENDING => inert
    out=Path(grant['output_path'])
    base=RUN_BASE
    if out.parent!=base or not out.name.startswith('gx_p2_') or out.exists():raise RuntimeBlocked('output must be a new independent gx_p2 directory')
    safety.consume_claim(safety.CLAIM,grant,permit.head)
    try:
        out.mkdir()
    except BaseException as exc:
        # Claim is already permanent; preserve a setup failure even if no output
        # directory can be created. Never erase or reset it to permit a retry.
        atomic_json(safety.CLAIM,{'status':'SETUP_FAILED','authorization_id':permit.authorization_id,
            'git_sha':permit.head,'retry_allowed':False,'error_type':type(exc).__name__})
        raise
    ledger=Ledger(plan.build_matrix(),save=lambda x:atomic_json(out/'ledger.json',x));ledger.deadline=started+900
    stage='exact_private_byte_admission'
    def terminated(_signum,_frame):raise TimeoutError('external watchdog TERM; terminal STOP')
    previous=signal.signal(signal.SIGTERM,terminated)
    try:
        metadata=json.loads((safety.GX/'evidence/CURRENT_AUDITED_METADATA.json').read_text())
        source=safety.SOURCE
        transform=safety.audit.transform_identity(source)
        if transform['sha256']!=metadata['transform_sha256']:raise RuntimeBlocked('actual static transform digest changed')
        atomic_json(out/'static_transform_admission.json',transform)
        series=safety.load_verified_series(source,metadata)
        checkpoint=Path('/home/p76141495/.cache/huggingface/hub')/safety.audit.CHECKPOINT_SUFFIX
        safety.verify_checkpoint(metadata,checkpoint)
        # Static transform/source proof is pinned; live CPU Torch conversion is
        # checked below before actual weight construction and any image forward.
        stage='checkpoint_free_target_format_admission'
        import torch
        from torchvision.transforms import ToTensor
        if str(torch.__version__)!='2.13.0+cu130' or str(torch.version.cuda)!='13.0':raise RuntimeBlocked('target Torch/CUDA build identity differs')
        proof=safety.checkpoint_free_source_admission(source,torch,ToTensor())
        atomic_json(out/'cpu_format_admission.json',proof)
        ledger.check();stage='model_factory'
        backend=RealBackend(permit,source,checkpoint);backend.execution_admitted=True
        ledger.check();stage='fixed_matrix_scoring'
        result=run_pipeline(series,backend,ledger,emit_measurements=True,
              progress=lambda rows:atomic_json(out/'partial_pairs.json',{'status':'PARTIAL','pair_records':rows}))
        result.update(git_sha=permit.head,authorization_id=permit.authorization_id,quality='NOT_ASSESSED')
        atomic_json(out/'result.json',result)
        atomic_json(out/'terminal.json',{'status':'COMPLETE','claim_consumed':True,'retry_allowed':False})
        return 0
    except BaseException as exc:
        ledger.stopped=True;ledger.persist()
        atomic_json(out/'partial_failure.json',{'status':'GX_RUNTIME_STOP','stage':stage,'error_type':type(exc).__name__,
                    'ledger':ledger.snapshot(),'claim_consumed':True,'retry_allowed':False,'gt_reads':0})
        return 4
    finally:signal.signal(signal.SIGTERM,previous)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('offline');p.add_argument('--out',type=Path,required=True)
    p=sub.add_parser('execute');p.add_argument('--grant',type=Path,required=True)
    args=parser.parse_args()
    if args.command=='offline':
        result=offline(args.out);print(json.dumps({k:result[k] for k in ('status','attempts','max_abs_native_and_projection','model_forwards')}));return 0
    try:return execute(args.grant)
    except Exception as exc:
        print('REFUSED: '+type(exc).__name__+': '+str(exc),file=sys.stderr);return 2

if __name__=='__main__':raise SystemExit(main())
