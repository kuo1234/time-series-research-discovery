"""Two predeclared G0 repair smokes using official stage-one ViT4TS only."""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from run_g0 import series, phase_surrogate, fit_score, select
from provenance import image_windows, candidate_support


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_identity(cfg, official_root, checkpoint):
    expected=cfg['official_sha']
    actual=subprocess.check_output(['git','-C',str(official_root),'rev-parse','HEAD'],text=True).strip()
    if actual!=expected: raise ValueError('official source SHA mismatch')
    dirty=subprocess.run(['git','-C',str(official_root),'diff','--quiet','HEAD','--','src'],check=False)
    if dirty.returncode!=0: raise ValueError('official source tree has local edits')
    loader_cache=Path.home()/'.cache/clip/ViT-B-16.pt'
    if not Path(checkpoint).samefile(loader_cache):
        raise ValueError('checkpoint argument is not the OpenCLIP ViT-B-16 cache file')
    digest=file_sha(loader_cache)
    if digest!=cfg['checkpoint_sha256']: raise ValueError('OpenCLIP cache checkpoint SHA mismatch')
    return actual,digest


def make_data(cfg, case):
    seed=case['seed']; normal=case['normal']; mechanism=case['injection']
    train=series(cfg['train_points'],cfg,seed,normal)
    cal=series(cfg['calibration_points'],cfg,seed+100,normal)
    test=series(cfg['test_points'],cfg,seed+200,normal)
    events=[]; checks=[]
    for kind,key in [('relation','relation_event_starts'),('univariate','univariate_event_starts'),('sham','boundary_sham_starts')]:
        for i,start in enumerate(cfg[key]):
            end=start+cfg['event_length']; original=test[start:end].copy()
            if kind=='relation':
                if mechanism=='independent_segment':
                    test[start:end,1]=phase_surrogate(original[:,1],np.random.default_rng(seed+i+3000))
                else: test[start:end,1]=np.roll(original[:,1],cfg['relation_roll'])
                x=original[:,1]; y=test[start:end,1]
                checks.append({'start':start,
                    'marginal_sorted_max_abs':float(np.max(np.abs(np.sort(x)-np.sort(y)))),
                    'psd_relative_l2':float(np.linalg.norm(abs(np.fft.rfft(x))**2-abs(np.fft.rfft(y))**2)/(np.linalg.norm(abs(np.fft.rfft(x))**2)+1e-12))})
            elif kind=='univariate': test[start:end,1]+=5
            else: test[start:end]=np.roll(original,1,axis=0)
            events.append({'kind':kind,'start':start,'end':end})
    return train,cal,test,events,checks


def score_windows(scores, starts, width):
    return np.array([np.mean(scores[s:s+width]) for s in starts])


def scale(values, reference):
    median=np.median(reference)
    return (values-median)/(1.4826*np.median(abs(reference-median))+1e-8)


def run(cfg, official_root, checkpoint, out, device):
    out.mkdir(parents=True,exist_ok=True)
    actual,checkpoint_digest=validate_identity(cfg,official_root,checkpoint)
    sys.path.insert(0,str(Path(official_root)/'src'))
    from models.vit4ts import ViT4TS
    summaries=[]; candidates=[]; aligned_rows=[]; native_rows=[]
    width=cfg['window_size']; step=cfg['stride']; offset=cfg['train_points']+cfg['calibration_points']
    started=time.perf_counter()
    for case in cfg['conditions']:
        train,cal,test,events,checks=make_data(cfg,case)
        if any(x['marginal_sorted_max_abs']>1e-9 or x['psd_relative_l2']>.05 for x in checks):
            summaries.append({'condition':case,'status':'INVALID_INJECTION','checks':checks});continue
        full=np.concatenate([train,cal,test]); starts=np.arange(0,len(test)-width+1,step)
        cal_starts=cfg['train_points']+np.arange(0,len(cal)-width+1,step)
        channel_scores=[]; native=[]; durations=[]
        for channel in range(cfg['channels']):
            model=ViT4TS(window_size=width,window_step_ratio=4.,alpha=.01,device=device,verbose=False)
            df=pd.DataFrame({'timestamp':np.arange(len(full)),'value':full[:,channel]})
            tic=time.perf_counter(); aligned,timestamps=model.predict_scores(df)
            durations.append(time.perf_counter()-tic)
            aligned=np.asarray(aligned,dtype=float)
            intervals=model.get_intervals(aligned,timestamps)
            native.append(intervals[['start','end','severity']].to_dict('records'))
            for i,value in enumerate(aligned):
                aligned_rows.append({'seed':case['seed'],'normal':case['normal'],'injection':case['injection'],'channel':channel,'t':i,'score':float(value)})
            for interval in native[-1]:
                native_rows.append({'seed':case['seed'],'normal':case['normal'],'injection':case['injection'],'channel':channel,**interval})
            channel_scores.append(scale(score_windows(aligned,offset+starts,width),score_windows(aligned,cal_starts,width)))
        b0=np.max(np.stack(channel_scores),axis=0)
        _, numeric=fit_score(train,cal,test,cfg,case['seed'])
        scored={'B0':b0,'B2':numeric['B2'],'B0_B2':np.maximum(b0,numeric['B2'])}
        chosen=select(scored,starts,cfg['proposal_budget_per_test'],width)
        windows=image_windows(len(full),width,step)
        per_method={}
        for method, proposals in chosen.items():
            rows=[]
            for start in proposals:
                support=candidate_support(offset+start,width,windows)
                target=next((e for e in events if e['kind']=='relation' and support.start>=offset+e['start'] and support.end<=offset+e['end']),None)
                row={'seed':case['seed'],'normal':case['normal'],'injection':case['injection'],'method':method,
                    'start':int(start),'end':int(start+width),'support_start_global':support.start,'support_end_global':support.end,
                    'relation_interior_event':target['start'] if target else '',
                    'sham_overlap':int(any(start<e['end'] and start+width>e['start'] for e in events if e['kind']=='sham'))}
                rows.append(row);candidates.append(row)
            per_method[method]={'candidate_count':len(rows),'relation_support_hits':len(set(x['relation_interior_event'] for x in rows if x['relation_interior_event']!='')),
                'sham_candidate_overlaps':sum(x['sham_overlap'] for x in rows)}
        summaries.append({'condition':case,'status':'SMOKE_ONLY','checks':checks,'per_channel_seconds':durations,
            'native_interval_count_by_channel':[len(x) for x in native],'custom':per_method})
    for filename, rows in [('candidate_provenance.csv',candidates),('aligned_scores.csv',aligned_rows),('native_intervals.csv',native_rows)]:
        with (out/filename).open('w',newline='',encoding='utf-8') as handle:
            if rows:
                writer=csv.DictWriter(handle,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
            else: handle.write('seed,normal,injection,channel,start,end,severity\n')
    (out/'summary.json').write_text(json.dumps({'protocol_id':cfg['protocol_id'],'official_sha':actual,'checkpoint_sha256':checkpoint_digest,
        'conditions':summaries,'wall_seconds':time.perf_counter()-started,'scope':'Two smoke conditions only, no G0 gate promotion'},indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--official-root',required=True);parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--protocol',default='experiments/vlm4ts_g0/repair_smoke_protocol.json')
    parser.add_argument('--out',default='experiments/vlm4ts_g0/repair-smoke-results')
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    run(json.loads(Path(args.protocol).read_text()),args.official_root,args.checkpoint,Path(args.out),args.device)
