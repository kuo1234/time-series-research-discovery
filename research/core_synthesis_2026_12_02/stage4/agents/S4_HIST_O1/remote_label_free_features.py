#!/usr/bin/env python3
"""Label-free X-series features for exposed E-EXPAND X only.
Run on the approved remote with TSB-AD's find_length_rank; writes only summary features.
"""
import hashlib, json, platform
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
import statsmodels
import inspect
from TSB_AD.utils.slidingWindows import find_length_rank

root=Path.home()/'vlm4ts_phase_r/e_expand/data/raw'
out=Path.home()/'core2612/S4_HIST_O1'
out.mkdir(parents=True,exist_ok=True)
files=sorted(root.glob('X_*.csv'))
rows=[]
for idx,p in enumerate(files,1):
    d=pd.read_csv(p)
    x=pd.to_numeric(d['value'],errors='coerce').to_numpy(dtype=np.float64)
    x=x[np.isfinite(x)]
    n=len(x)
    # TSB-AD official VUS window selector; implementation itself clips to first 20k points.
    m1=int(find_length_rank(x,rank=1))
    m2=int(find_length_rank(x,rank=2))
    m3=int(find_length_rank(x,rank=3))
    p99,p50,p01=np.percentile(x,[99,50,1])
    q75,q25=np.percentile(x,[75,25])
    dx=np.diff(x)
    mad_dx=float(np.median(np.abs(dx-np.median(dx)))) if len(dx) else 0.0
    robust_scale=float(q75-q25)
    # Coarse level-shift proxy, fixed non-overlapping 240-point blocks, label-free.
    nb=len(x)//240
    block_meds=np.median(x[:nb*240].reshape(nb,240),axis=1) if nb else np.array([])
    level_jump=float(np.max(np.abs(np.diff(block_meds)))) if len(block_meds)>1 else 0.0
    rows.append(dict(series=p.stem,T=n,find_length_rank1=m1,find_length_rank2=m2,find_length_rank3=m3,
                     period240_rank1=m1/240.0,period240_rank2=m2/240.0,period240_rank3=m3/240.0,
                     robust_iqr=robust_scale,robust_range_p99_p01=float(p99-p01),
                     diff_mad=mad_dx,level_jump_240=level_jump,
                     level_jump_over_iqr=level_jump/(robust_scale+1e-12),
                     raw_sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    if idx%25==0: print(f'processed {idx}/{len(files)}',flush=True)

outcsv=out/'eexpand_X_label_free_features.csv'
pd.DataFrame(rows).to_csv(outcsv,index=False)
script_path=Path(__file__).resolve()
selector_source=Path(inspect.getsourcefile(find_length_rank)).resolve()
manifest={'scope':'Only exposed E-EXPAND X files X_*.csv (188 series); raw values used only for label-free features. No label/annotation file was opened; no model/encode/scorer run.',
          'n_files':len(files),'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,
          'scipy':scipy.__version__,'statsmodels':statsmodels.__version__,'seed':20261206,
          'randomness':'none; deterministic feature extraction',
          'selector':'TSB_AD.utils.slidingWindows.find_length_rank(data, rank=1/2/3); source clips to first 20,000 observations and computes ACF nlags=400; period-ratio = returned m / 240.',
          'selector_source_path':str(selector_source),
          'selector_source_sha256':hashlib.sha256(selector_source.read_bytes()).hexdigest(),
          'raw_files_sha256':{p.stem:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
          'output_sha256':hashlib.sha256(outcsv.read_bytes()).hexdigest(),
          'runner_sha256':hashlib.sha256(script_path.read_bytes()).hexdigest()}
(out/'eexpand_X_feature_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps({'n':len(rows),'output':str(outcsv),'sha256':manifest['output_sha256'],'manifest':str(out/'eexpand_X_feature_manifest.json')},indent=2))
