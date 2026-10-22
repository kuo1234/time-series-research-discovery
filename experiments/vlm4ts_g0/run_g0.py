"""Frozen-protocol CPU numeric proxy; does not implement/reproduce ViT4TS."""
import argparse, csv, json, time, os
from pathlib import Path
import numpy as np

def ar(n, phi, rng):
    e=rng.normal(scale=np.sqrt(1-phi**2),size=n); x=np.zeros(n)
    for t in range(1,n): x[t]=phi*x[t-1]+e[t]
    return x

def series(n, cfg, seed, mechanism):
    r=np.random.default_rng(seed); phi=cfg['ar_phi']; burn=256; c=ar(n+burn,phi,r); d=cfg['channels']; x=np.empty((n,d))
    x[:,0]=c[burn:]+.2*r.normal(size=n)
    for j in range(1,d):
        delay=cfg['normal_lag_per_channel']*j if mechanism=='lagged' else 0
        x[:,j]=cfg['coupling']*c[burn-delay:burn-delay+n]+.2*r.normal(size=n)
    return x

def windows(x,w,stride):
    starts=np.arange(0,len(x)-w+1,stride)
    return starts,np.stack([x[s:s+w] for s in starts])


def phase_surrogate(segment, rng, iterations=40):
    """Rank-preserving IAAFT surrogate of one channel's event interior."""
    target=np.sort(segment)
    amplitudes=np.abs(np.fft.rfft(segment))
    current=rng.permutation(segment)
    for _ in range(iterations):
        spectrum=np.fft.rfft(current)
        current=np.fft.irfft(amplitudes*np.exp(1j*np.angle(spectrum)),n=len(segment))
        ranked=np.empty_like(current)
        ranked[np.argsort(current,kind='stable')]=target
        current=ranked
    return current

def fit_score(train, calib, test, cfg, seed):
    w=cfg['window_size']; st=cfg['stride']; lag=cfg['normal_lag_per_channel']
    _,ca=windows(calib,w,st); te_s,te=windows(test,w,st)
    # B1 max univariate deviation; robust parameters use training only.
    med=np.median(train,axis=0); scale=1.4826*np.median(abs(train-med),axis=0)+1e-8
    def uni(z): return float(np.max(np.mean(abs((z-med)/scale),axis=0)))
    # B2 lagged regression residual, fit on training; B4 permutes relation mapping on train.
    X=np.column_stack([train[:-lag,0],np.ones(len(train)-lag)]);Y=train[lag:,1]
    beta=np.linalg.lstsq(X,Y,rcond=None)[0]
    # B4 learns a relation from a deterministically shuffled TRAIN source.
    shuffled=np.random.default_rng(seed+991).permutation(train[:-lag,0])
    beta4=np.linalg.lstsq(np.column_stack([shuffled,np.ones(len(shuffled))]),Y,rcond=None)[0]
    def rel(z):
        pred=np.column_stack([z[:-lag,0],np.ones(len(z)-lag)])@beta
        return float(np.mean((z[lag:,1]-pred)**2))
    def rel4(z):
        pred=np.column_stack([z[:-lag,0],np.ones(len(z)-lag)])@beta4
        return float(np.mean((z[lag:,1]-pred)**2))
    funcs={'B1':uni,'B2':rel,'B4':rel4}
    cal={k:np.array([f(z) for z in ca]) for k,f in funcs.items()}
    raw={k:np.array([f(z) for z in te]) for k,f in funcs.items()}
    score={k:(raw[k]-np.median(cal[k]))/(1.4826*np.median(abs(cal[k]-np.median(cal[k])))+1e-8) for k in raw}
    score['B3']=np.maximum(score['B1'],score['B2'])
    # B4 is a relation-only shuffled-training control at equal budget.
    return te_s,score

def select(scores, starts, budget, w):
    chosen={k:[] for k in scores}
    for k,s in scores.items():
        for i in np.argsort(-s,kind='stable'):
            a=int(starts[i]);
            if all(a+w<=b or a>=b+w for b in chosen[k]): chosen[k].append(a)
            if len(chosen[k])>=budget: break
    return chosen


def peak_rss_kb():
    if os.name!='nt':
        import resource
        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    import ctypes
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_=[('cb',wintypes.DWORD),('fault',wintypes.DWORD)]+[(name,ctypes.c_size_t) for name in ('peak','working','qpp','qp','qnp','qn','page','peak_page')]
    c=Counters();c.cb=ctypes.sizeof(c)
    proc=ctypes.windll.kernel32.GetCurrentProcess;proc.restype=wintypes.HANDLE
    query=ctypes.windll.psapi.GetProcessMemoryInfo
    query.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
    if not query(proc(),ctypes.byref(c),c.cb): raise ctypes.WinError()
    return c.peak/1024


def event_metrics(proposals, events, w, guard, test_points):
    metrics={}
    for name,ps in proposals.items():
        hits={}; delays=[]; credited=set()
        for kind in ('relation','univariate'):
            kind_events=[e for e in events if e['kind']==kind]
            successes=[]
            for e in kind_events:
                lo=e['start']+(guard if kind=='relation' else 0)
                hi=e['end']-(guard if kind=='relation' else 0)
                matches=([p for p in ps if p>=lo and p+w<=hi] if kind=='relation'
                         else [p for p in ps if max(0,min(p+w,hi)-max(p,lo))>=.25*w])
                successes.append(bool(matches))
                if matches:
                    first=min(matches)
                    credited.update(matches)
                    delays.append(max(0,first-lo))
            hits[kind]=int(sum(successes))
            hits[kind+'_recall']=sum(successes)/len(kind_events) if kind_events else None
        shams=[e for e in events if e['kind']=='sham']
        sham_hits=sum(any(p<e['end'] and p+w>e['start'] for p in ps) for e in shams)
        false=[p for p in ps if p not in credited]
        normal_false=[p for p in ps if all(p+w<=e['start'] or p>=e['end'] for e in events)]
        metrics[name]={**hits,'candidate_count':len(ps),'candidate_precision':len(credited)/len(ps) if ps else 0,
          'candidates_per_1k':len(ps)/test_points*1000,
          'normal_false_per_1k':len(normal_false)/test_points*1000,
          'uncredited_per_1k':len(false)/test_points*1000,
          'sham_boundary_hits':sham_hits,
          'first_proposal_delay_mean':float(np.mean(delays)) if delays else None}
    return metrics

def run(cfg,out):
    out.mkdir(parents=True,exist_ok=True); traces=[]; summaries=[]; w=cfg['window_size']; offset=cfg['train_points']+cfg['calibration_points']
    for seed in cfg['seeds']:
      for normal in cfg['normal_mechanisms']:
       train=series(cfg['train_points'],cfg,seed,normal); calib=series(cfg['calibration_points'],cfg,seed+100,normal)
       for anomaly in cfg['relation_anomaly_mechanisms']:
        t0=time.perf_counter(); test=series(cfg['test_points'],cfg,seed+200,normal); ev=[]; invariants=[]
        for typ,starts in [('relation',cfg['relation_event_starts']),('univariate',cfg['univariate_event_starts']),('sham',cfg['boundary_sham_starts'])]:
         for ix,a in enumerate(starts):
          a=int(a); b=a+cfg['event_length']; before=test[a:b].copy()
          if typ=='relation':
           if anomaly=='independent_segment': test[a:b,1]=phase_surrogate(before[:,1],np.random.default_rng(seed+ix+3000))
           else: test[a:b,1]=np.roll(test[a:b,1],cfg['relation_roll'])
          elif typ=='univariate': test[a:b,1]+=5
          else: test[a:b]=np.roll(test[a:b],1,axis=0)
          ev.append({'kind':typ,'start':a,'end':b,
            'left_boundary':bool(np.any(before[0]!=test[a])),
            'right_boundary':bool(np.any(before[-1]!=test[b-1])),
            'left_jump_l2':float(np.linalg.norm(test[a]-test[a-1])),
            'right_jump_l2':float(np.linalg.norm(test[b]-test[b-1]))})
          if typ=='relation':
           old=before[:,1]; new=test[a:b,1]
           amp_old=np.abs(np.fft.rfft(old));amp_new=np.abs(np.fft.rfft(new))
           nominal_lag=cfg['normal_lag_per_channel'] if normal=='lagged' else 0
           source=before[:len(old)-nominal_lag,0] if nominal_lag else before[:,0]
           old_target=old[nominal_lag:];new_target=new[nominal_lag:]
           old_corr=float(np.corrcoef(source,old_target)[0,1])
           new_corr=float(np.corrcoef(source,new_target)[0,1])
           invariants.append({'start':a,'marginal_sorted_max_abs':float(np.max(abs(np.sort(old)-np.sort(new)))),
             'psd_relative_difference':float(np.linalg.norm(amp_new**2-amp_old**2)/(np.linalg.norm(amp_old**2)+1e-12)),
             'relation_lag_corr_before':old_corr,'relation_lag_corr_after':new_corr,
             'boundary_jump_left':float(abs(test[a,1]-test[a-1,1])),
             'boundary_jump_right':float(abs(test[b,1]-test[b-1,1]))})
        starts,scores=fit_score(train,calib,test,cfg,seed); proposals=select(scores,starts,cfg['proposal_budget_per_test'],w)
        # Oracle uses labels only here, after all deployable scores/proposals are frozen.
        oracle=[]
        for e in ev:
         if e['kind'] in ('relation','univariate'):
          interior=e['start']+(cfg['boundary_guard'] if e['kind']=='relation' else 0)
          oracle.append(int(starts[np.argmin(abs(starts-interior))]))
        proposals['oracle_upper_bound']=oracle[:cfg['proposal_budget_per_test']]
        for j,a in enumerate(starts): traces.append({'seed':seed,'normal':normal,'anomaly':anomaly,'start_test':int(a),'start_global':offset+int(a),
          'label':int(any(e['kind']!='sham' and e['start']<a+w and e['end']>a for e in ev)),
          'sham_overlap':int(any(e['kind']=='sham' and e['start']<a+w and e['end']>a for e in ev)),
          **{f'score_{k}':float(v[j]) for k,v in scores.items()},**{f'candidate_{k}':int(int(a) in proposals[k]) for k in proposals}})
        metrics=event_metrics(proposals,ev,w,cfg['boundary_guard'],cfg['test_points'])
        summaries.append({'seed':seed,'normal':normal,'anomaly':anomaly,'events':ev,'invariants':invariants,'metrics':metrics,'elapsed_seconds':time.perf_counter()-t0})
    with (out/'candidate_traces.csv').open('w',newline='',encoding='utf-8') as f:
      wr=csv.DictWriter(f,fieldnames=traces[0]);wr.writeheader();wr.writerows(traces)
    (out/'results.json').write_text(json.dumps({'protocol_id':cfg['protocol_id'],'status':'NUMERIC_PROXY_ONLY','conditions':summaries,'wall_seconds_total':sum(x['elapsed_seconds'] for x in summaries),'peak_rss_kb':peak_rss_kb(),'note':'Proxy only; no official ViT4TS/VLM.'},indent=2),encoding='utf-8')
    return summaries

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--protocol',default='experiments/vlm4ts_g0/protocol.json');p.add_argument('--out',default='experiments/vlm4ts_g0/results');a=p.parse_args();run(json.loads(Path(a.protocol).read_text()),Path(a.out))
