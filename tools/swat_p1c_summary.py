"""Independent label-free representation summary; never rerun the label audit."""
import json
import numpy as np
from tools.swat_p1c import OUT,ROOT,sha,verify_locked_inputs,distortion,grid,write


def summarize():
    m=json.loads((OUT/'frozen_manifest.json').read_text())
    parsed=verify_locked_inputs(m)
    for name,expected in m['scratch_sha256'].items():
        if sha(OUT/'scratch'/name)!=expected:raise ValueError('Changed scratch')
    seal=json.loads((OUT/'prelabel_seal.json').read_text())
    for name,expected in seal['files_sha256'].items():
        if sha(OUT/name)!=expected:raise ValueError('Changed prelabel configuration')
    a=parsed['attack']; n=a['row_count']
    x=np.load(a['numeric_path'],mmap_mode='r')[:n,m['pair_indices']]
    ts=np.load(a['timestamps_path'],mmap_mode='r')[:n]
    d=distortion(x,np.array(m['scaler']['center']),np.array(m['scaler']['half_width']))
    blocks=m['blocks'];selected=[s for b in blocks for s in b['sampled_starts']]
    mask=np.zeros(n,dtype=bool)
    for s in selected:mask[s:s+224]=True
    result={'manifest_sha256':m['manifest_sha256'],'prelabel_seal_verified':True,
            'attack_distortion':d,'attack_saturation_stop':max(d['saturation_abs_y_gt_0_99_fraction'])>.2,
            'normal_all_contiguous_grid_windows':len(grid(np.load(parsed['normal']['timestamps_path'],mmap_mode='r')[:parsed['normal']['row_count']])),
            'attack_all_contiguous_grid_windows':len(grid(ts)),
            'block_full_window_counts':[len(b['all_starts']) for b in blocks],
            'sampled_window_counts':[len(b['sampled_starts']) for b in blocks],
            'sampled_support_union_points':int(mask.sum()),'unscored_fraction':float(1-mask.mean()),
            'labels_read':False,'events_and_normal_affected_time_denominators':'NOT_OBSERVABLE_INVALID_LABEL_TOKENS',
            'model_calls':0,'status_upgrade':False,'images_generated':0}
    with (OUT/'representation_summary.json').open('x',encoding='utf8') as f:json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
    print(json.dumps(result))


if __name__=='__main__':summarize()
