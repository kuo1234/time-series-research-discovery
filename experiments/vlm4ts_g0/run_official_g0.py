"""Run pinned official ViT4TS screening plus matched numeric controls (no VLM)."""
import argparse, csv, hashlib, importlib, json, subprocess, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).parent))
from run_g0 import series, phase_surrogate, fit_score, select, event_metrics, peak_rss_kb

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def robust_scale(x, ref):
    med=np.median(ref); return (np.asarray(x)-med)/(1.4826*np.median(abs(ref-med))+1e-8)

def official_aligned_scores(model, values):
    scores,_=model.predict_scores(pd.DataFrame({'timestamp':np.arange(len(values)), 'value':values}))
    scores=np.asarray(scores,dtype=float).reshape(-1)
    if len(scores)!=len(values) or not np.isfinite(scores).all(): raise ValueError('official aligned scores invalid')
    return scores


def window_means(scores, starts, w):
    return np.array([np.mean(scores[int(s):int(s)+w]) for s in starts])

def make_test(cfg, seed, normal, anomaly):
    test=series(cfg['test_points'],cfg,seed+200,normal); events=[]
    for typ, points in [('relation',cfg['relation_event_starts']),('univariate',cfg['univariate_event_starts']),('sham',cfg['boundary_sham_starts'])]:
        for ix,a in enumerate(points):
            a=int(a); b=a+cfg['event_length']; before=test[a:b].copy()
            if typ=='relation':
                if anomaly=='independent_segment': test[a:b,1]=phase_surrogate(before[:,1],np.random.default_rng(seed+ix+3000))
                else: test[a:b,1]=np.roll(test[a:b,1],cfg['relation_roll'])
            elif typ=='univariate': test[a:b,1]+=5
            else: test[a:b]=np.roll(test[a:b],1,axis=0)
            events.append({'kind':typ,'start':a,'end':b})
    return test,events

def run(cfg, official_root, out, device='cpu', limit_conditions=0, checkpoint_path=None):
    root=Path(official_root); sys.path.insert(0,str(root/'src'))
    actual_sha=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
    if actual_sha!=cfg['official_sha']: raise ValueError(f'official SHA mismatch: {actual_sha}')
    mod=importlib.import_module('models.vit4ts'); ViT4TS=mod.ViT4TS
    w=cfg['window_size']; stride=cfg['stride']; all_summaries=[]; traces=[]; count=0
    t0=time.perf_counter()
    for seed in cfg['seeds']:
      for normal in cfg['normal_mechanisms']:
       train=series(cfg['train_points'],cfg,seed,normal); calib=series(cfg['calibration_points'],cfg,seed+100,normal)
       for anomaly in cfg['relation_anomaly_mechanisms']:
        if limit_conditions and count>=limit_conditions: break
        count+=1; test,events=make_test(cfg,seed,normal,anomaly)
        starts=np.arange(0,len(test)-w+1,stride); full=np.concatenate([train,calib,test]); cal_start=len(train); offset=len(train)+len(calib)
        official=[]; model_times=[]
        for ch in range(cfg['channels']):
            t=time.perf_counter(); model=ViT4TS(window_size=w,window_step_ratio=4.0,device=device,verbose=False)
            aligned=official_aligned_scores(model,full[:,ch]); model_times.append(time.perf_counter()-t)
            cal_starts=cal_start+np.arange(0,len(calib)-w+1,stride)
            official.append(robust_scale(window_means(aligned,offset+starts,w),window_means(aligned,cal_starts,w)))
            del model
        b0=np.max(np.stack(official),axis=0); _,numeric=fit_score(train,calib,test,cfg,seed)
        # B0 and B2 union uses the same 16-slot selector; union is re-ranked under max score.
        scores={**numeric,'B0':b0,'B0_B2':np.maximum(b0,numeric['B2'])}
        proposals=select(scores,starts,cfg['proposal_budget_per_test'],w)
        metrics=event_metrics(proposals,events,w,cfg['boundary_guard'],len(test))
        all_summaries.append({'seed':seed,'normal':normal,'anomaly':anomaly,'metrics':metrics,'per_channel_runtime_seconds':model_times})
        for i,a in enumerate(starts): traces.append({'seed':seed,'normal':normal,'anomaly':anomaly,'start_test':int(a),**{f'score_{k}':float(v[i]) for k,v in scores.items()},**{f'candidate_{k}':int(int(a) in proposals[k]) for k in proposals}})
    out.mkdir(parents=True,exist_ok=True)
    with (out/'official_candidate_traces.csv').open('w',newline='',encoding='utf-8') as f:
        wr=csv.DictWriter(f,fieldnames=traces[0]);wr.writeheader();wr.writerows(traces)
    (out/'official_results.json').write_text(json.dumps({'protocol_id':cfg['protocol_id'],'official_sha':cfg['official_sha'],'checkpoint_sha256':sha256(checkpoint_path) if checkpoint_path else None,'official_code_sha256':sha256(root/'src/models/vit4ts.py'),'device':device,'conditions':all_summaries,'wall_seconds':time.perf_counter()-t0,'peak_rss_kb':peak_rss_kb(),'note':'Per-channel official ViT4TS only; no VLM/API/training. B0 sees whole-series data per official preprocessing/memory.'},indent=2),encoding='utf-8')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--official-root',required=True);p.add_argument('--protocol',default='experiments/vlm4ts_g0/protocol_official.json');p.add_argument('--out',default='experiments/vlm4ts_g0/official-results');p.add_argument('--device',default='cpu');p.add_argument('--checkpoint-path');p.add_argument('--limit-conditions',type=int,default=0);a=p.parse_args();run(json.loads(Path(a.protocol).read_text()),a.official_root,Path(a.out),a.device,a.limit_conditions,a.checkpoint_path)
