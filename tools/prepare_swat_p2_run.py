"""Verify old seals and export only the authorized same-pair input arrays."""
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
from tools.swat_p1c import ROOT,sha
from tools.swat_p1d import load_context
from tools.swat_p2_freeze import snapshot


def prepare():
    m=json.loads((ROOT/'experiments/swat_p2/manifest.json').read_text())
    if snapshot()!=m['old_artifact_sha256']:raise ValueError('Old artifacts changed')
    for p,h in m['input_sha256'].items():
        if sha(ROOT/p)!=h:raise ValueError('Design changed '+p)
    for p,h in m['code_sha256'].items():
        if sha(ROOT/'tools'/p)!=h:raise ValueError('Generator changed')
    c,parsed=load_context()
    out=ROOT/'experiments/swat_p2_run';private=out/'private';private.mkdir(parents=True,exist_ok=False)
    pack={}
    for name in ['normal','attack']:
        d=parsed[name];n=d['row_count']
        pack[name+'_pair']=np.array(np.load(d['numeric_path'],mmap_mode='r')[:n,[0,1]])
        pack[name+'_ts']=np.array(np.load(d['timestamps_path'],mmap_mode='r')[:n])
    np.savez_compressed(private/'pairs.npz',**pack)
    files=['tools/swat_p2_run.py','tools/swat_p2_vision.py','tools/swat_p2_numeric.py','tools/swat_p2_metrics.py',
           'tools/run_swat_p2_remote.sh','experiments/swat_p2/manifest.json','research/P2_frozen_clip_pair_pilot_design.md']
    config={'authorization_review':5631529311,'design_manifest_sha256':m['manifest_sha256'],
            'checkpoint_sha256':'5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f',
            'checkpoint_size':350837078,'checkpoint_fetches':0,'planned_encodes':506,'absolute_cap':800,
            'gpu_wall_cap_seconds':1200,'batch_size':20,'model':'ViT-B-16/openai','precision':'float32',
            'transform':'RGB PIL /255 only; no returned OpenCLIP normalization',
            'files_sha256':{p:sha(ROOT/p) for p in files},'local_old_seals_verified':True,
            'input_export':'numeric two same channels only, unchanged full fit history and case raw offsets; no labels or extra channels',
            'execution_network_bytes':0}
    config['files_sha256']['private/pairs.npz']=sha(private/'pairs.npz')
    (out/'execution_lock.json').write_text(json.dumps(config,indent=2,sort_keys=True)+'\n')
    (out/'input_export.json').write_text(json.dumps({'npz_sha256':sha(private/'pairs.npz'),'bytes':(private/'pairs.npz').stat().st_size,
        'source_sha256':c['source_sha256'],'scratch_sha256':c['scratch_sha256'],'old_snapshot_verified':True},indent=2)+'\n')
    print('LOCK',sha(out/'execution_lock.json'),'input bytes',(private/'pairs.npz').stat().st_size)


if __name__=='__main__':prepare()
