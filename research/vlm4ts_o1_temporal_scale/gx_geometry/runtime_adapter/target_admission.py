"""One public/synthetic CPU admission; no subjects, weights or model entry point."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from . import safety
from .core import RuntimeBlocked


def torch_build(torch):
    # These are build metadata strings, not a CUDA device/runtime query.
    return {'torch_version':str(torch.__version__),'cuda_build':torch.version.cuda}


def check_build(expected,actual):
    if expected!=actual:raise RuntimeBlocked('Torch/CUDA build differs from sealed host evidence')


def run(source,profile_path):
    profile=json.loads(Path(profile_path).read_text())
    result={'schema':'o1-gx-checkpoint-free-target-admission-v1','scope':'PUBLIC_SOURCE_SYNTHETIC_CPU_ONLY',
        'status':'BLOCKED','subject_reads':0,'gt_reads':0,'checkpoint_reads':0,'model_forwards':0,
        'model_constructed':False,'cuda_allocated':False,'live_claim_or_grant_created':False,'retry_allowed':False,
        'expected_profile':profile['target_profile'],'checks':{},'errors':[]}
    result['profile_sha256']=safety.sha(profile_path)
    try:
        result['actual_profile']=safety.actual_profile()
        result['checks']['distribution_profile']=result['actual_profile']==profile['target_profile']
        import torch
        from torchvision.transforms import ToTensor
        result['observed_torch_build']=torch_build(torch)
        result['cuda_initialized_before']=torch.cuda.is_initialized()
        if result['cuda_initialized_before']:raise RuntimeBlocked('CUDA was already initialized')
        def denied(*args,**kwargs):raise RuntimeBlocked('checkpoint/CUDA action forbidden in CPU admission')
        with patch.object(torch,'load',denied),patch.object(torch.jit,'load',denied),\
             patch.object(torch.cuda,'_lazy_init',denied),patch.object(torch.cuda,'init',denied):
            result['format_proof']=safety.checkpoint_free_source_admission(source,torch,ToTensor())
        result['cuda_initialized_after']=torch.cuda.is_initialized()
        result['checks']['cuda_uninitialized']=not result['cuda_initialized_after']
        result['checks']['source_rgb_actual_tensor']=True
        expected=profile.get('torch_build')
        # The initial host inspection discovers build strings; it does not
        # promote an unverified guess into an expectation.
        result['checks']['build_matches_existing_evidence']=expected==result['observed_torch_build'] if expected is not None else None
        if expected is not None:check_build(expected,result['observed_torch_build'])
        if not result['checks']['distribution_profile']:result['errors'].append('DISTRIBUTION_PROFILE_MISMATCH')
        if all(v is not False for v in result['checks'].values()):result['status']='CHECKPOINT_FREE_CPU_ADMISSION_PASS'
    except Exception as exc:
        result['errors'].append(type(exc).__name__+':'+str(exc))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--public-source',type=Path,required=True)
    p.add_argument('--profile',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    # Reserve an exclusive result before inspecting the runtime. Never overwrite
    # an old attempt, and never use the real model pilot's permanent claim.
    with args.out.open('x') as out:
        result=run(args.public_source,args.profile)
        out.write(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps({'status':result['status'],'checks':result['checks'],'errors':result['errors']}))
    return 0 if result['status']=='CHECKPOINT_FREE_CPU_ADMISSION_PASS' else 3


if __name__=='__main__':raise SystemExit(main())
