"""One authorized execution. No download, fallback, hyperparameter search or retry."""
import argparse
import hashlib
import json
import os
import platform
import resource
import signal
import time
from pathlib import Path
import numpy as np


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


def save(path,data):path.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n')


def run(root,checkpoint):
    t=time.perf_counter();out=root/'output';out.mkdir(exist_ok=False)
    lock=json.loads((root/'execution_lock.json').read_text())
    def verify():
        for relative,expected in lock['files_sha256'].items():
            if sha(root/relative)!=expected:raise ValueError('Sealed file changed: '+relative)
        if sha(checkpoint)!=lock['checkpoint_sha256']:raise ValueError('Wrong checkpoint')
    verify()
    with (root/'one_shot_started.json').open('x') as marker:
        json.dump({'authorization_review':5631742619,'lock_sha256':sha(root/'execution_lock.json'),'started_unix':time.time()},marker)
    m=json.loads((root/'experiments/swat_p2/manifest.json').read_text())
    claimed=m['manifest_sha256'];fields={k:v for k,v in m.items() if k!='manifest_sha256'}
    if hashlib.sha256(json.dumps(fields,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()!=claimed:raise ValueError('P2 manifest invalid')
    if claimed!='55b60158cc646a9d9b69f23ddbf01dcd9bb4292f9948b299ba09c4972d04a0e4':raise ValueError('Unauthorized design')
    data=np.load(root/'private/pairs.npz',allow_pickle=False)
    normal=data['normal_pair'];attack=data['attack_pair'];nts=data['normal_ts'];ats=data['attack_ts']
    from tools.swat_p2_numeric import fit_score
    from tools.swat_p2_attempt2_vision import encode_arms
    from tools.swat_p2_metrics import evaluate
    numeric=json.loads((root/'prior_numeric.json').read_text())
    save(out/'numeric.json',numeric)
    # GPU clock includes cold model load + rendering/transfer/encoding/scoring.
    def timeout(*_):raise TimeoutError('1200-second GPU stage cap')
    signal.signal(signal.SIGALRM,timeout);signal.alarm(1200)
    gpu_started=time.perf_counter()
    vision=encode_arms(normal,attack,m,checkpoint,out/'private_features')
    signal.alarm(0);gpu_wall=time.perf_counter()-gpu_started
    if vision['image_equivalents']!=506:raise ValueError('Planned encode count mismatch')
    if gpu_wall>1200:raise TimeoutError('GPU stage exceeded cap')
    import torch,open_clip
    from PIL import __version__ as pillow_version
    if not all(np.isfinite(v) for a in numeric['case_scores'].values() for v in a):raise ValueError('Nonfinite numeric scores')
    metrics=evaluate(m,vision,numeric)
    metrics['status']='P2_RECOVERY_STOP_UNPROMISING' if metrics['status']=='P2_PILOT_STOP_UNPROMISING' else 'P2_RECOVERY_EXECUTED_RESULT_REVIEW'
    verify()
    save(out/'vision.json',vision)
    save(out/'metrics.json',metrics)
    save(out/'run.json',{'status':metrics['status'],'authorization_review':5631742619,'design_manifest_sha256':claimed,
        'execution_lock_sha256':sha(root/'execution_lock.json'),'whole_process_wall_seconds':time.perf_counter()-t,
        'gpu_stage_wall_seconds':gpu_wall,'peak_process_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'checkpoint_origin':'preexisting ~/.cache/clip/ViT-B-16.pt, OpenAI; no fetch',
        'checkpoint_sha256':sha(checkpoint),'checkpoint_size':Path(checkpoint).stat().st_size,
        'model_download_bytes':0,'evaluation_network_bytes':0,'training_calls':0,'vlm_calls':0,'vlm_tokens':0,
        'versions':{'python':platform.python_version(),'numpy':np.__version__,'torch':torch.__version__,
                    'open_clip':open_clip.__version__,'Pillow':pillow_version,'cuda':torch.version.cuda},
        'gpu':torch.cuda.get_device_name(0),'host':platform.node(),'batch_size':20,
        'input_shapes':{'normal_pair':list(normal.shape),'attack_pair':list(attack.shape)},
        'image_equivalents':vision['image_equivalents'],'forward_invocations':vision['forward_invocations'],
        'output_disk_bytes':sum(p.stat().st_size for p in out.rglob('*') if p.is_file()),
        'scope':'one exploratory balanced case-control pilot; no rerun'})
    print(metrics['status'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);a=p.parse_args()
    try:run(a.root.resolve(),a.checkpoint)
    except BaseException as exc:
        signal.alarm(0)
        save(a.root/'failure.json',{'status':'P2_RECOVERY_BLOCKED','type':type(exc).__name__,'error':str(exc),'no_retry':True})
        raise
