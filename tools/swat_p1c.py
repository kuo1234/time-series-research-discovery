"""P1c data-only workflow. Prepare locks configuration before label audit."""
import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/swat_p1c'


def write(path,value):
    path.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf8')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


def verify_locked_inputs(m):
    if sha(OUT/'protocol.json')!=m['protocol_sha256']:raise ValueError('Protocol changed after lock')
    parsed={}
    for name in ['normal','attack']:
        path=OUT/(name+'_parse.json')
        if sha(path)!=m['parse_summary_sha256'][name]:raise ValueError('Parse summary changed after lock')
        parsed[name]=json.loads(path.read_text())
        if parsed[name]['row_count']!=m['row_counts'][name]:raise ValueError('Row count differs from manifest')
        for key in ['numeric_path','timestamps_path','label_refs_path']:
            local=Path(parsed[name][key]).resolve()
            if local.parent!=(OUT/'scratch').resolve() or local.name not in m['scratch_sha256']:
                raise ValueError('Artifact path outside frozen scratch')
        filename='SWaT_Dataset_Normal_v1.xlsx' if name=='normal' else 'SWaT_Dataset_Attack_v0.xlsx'
        if sha(ROOT/'experiments/swat_kaggle/inputs'/filename)!=m['source_sha256'][name]:
            raise ValueError('Raw source changed after lock')
    return parsed


def grid(ts,offset=0):
    cuts=np.r_[0,np.flatnonzero(np.diff(ts)!=1)+1,len(ts)]
    return [offset+s for a,b in zip(cuts[:-1],cuts[1:]) for s in range(int(a),int(b)-223,56)]


def uniform(values,n):
    if len(values)<n:raise ValueError(f'Need {n} complete windows, found {len(values)}')
    return [values[j*(len(values)-1)//(n-1)] for j in range(n)]


def equal_block_grid(ts):
    lo,hi=int(ts[0]),int(ts[-1])+1
    blocks=[]
    for i in range(4):
        # Integer timestamp membership is equivalent to comparison against the
        # exact rational equal-time boundary, with no sample loss at boundaries.
        a=lo+(i*(hi-lo)+3)//4; b=lo+((i+1)*(hi-lo)+3)//4
        ix=np.flatnonzero((ts>=a)&(ts<b))
        starts=grid(ts[ix],int(ix[0])) if len(ix) else []
        blocks.append({'time_start':a,'time_end':b,'all_starts':starts,
                       'sampled_starts':uniform(starts,24)})
    return blocks


def event_spans(labels,ts):
    out=[];start=None
    for i,label in enumerate(labels):
        if start is not None and (not label or ts[i]!=ts[i-1]+1):
            out.append((start,i));start=None
        if label and start is None:start=i
    if start is not None:out.append((start,len(labels)))
    return out


def coverage(spans,starts,window=224):
    event_ids=set();positive=0;normal=0;ambiguous=0
    for s in starts:
        overlap_any=False;hit=False
        for i,(a,b) in enumerate(spans):
            intersection=max(0,min(s+window,b)-max(s,a))
            overlap_any |= intersection>0
            if intersection/(window+b-a-intersection)>=.1:
                event_ids.add(i);hit=True
        positive+=int(hit);normal+=int(not overlap_any)
        ambiguous+=int(overlap_any and not hit)
    return {'eligible_event_ids':sorted(event_ids),'eligible_event_count':len(event_ids),
            'positive_windows_iou':positive,'zero_overlap_normal_windows':normal,
            'overlap_below_iou_windows':ambiguous,'window_count':len(starts)}


def distortion(values,c,h):
    z=(values-c)/h; y=np.tanh(z); derivative=(1-y*y)/h
    return {'rows':len(values),'missing_counts':np.sum(~np.isfinite(values),axis=0).tolist(),
            'outside_fit_q01_q99_fraction':np.mean(np.abs(z)>1,axis=0).tolist(),
            'abs_z_gt2_fraction':np.mean(np.abs(z)>2,axis=0).tolist(),
            'abs_z_gt4_fraction':np.mean(np.abs(z)>4,axis=0).tolist(),
            'saturation_abs_y_gt_0_99_fraction':np.mean(np.abs(y)>.99,axis=0).tolist(),
            'derivative_min':np.min(derivative,axis=0).tolist(),
            'derivative_median':np.median(derivative,axis=0).tolist(),
            'quantized_112px_unique_bins':[len(np.unique(np.rint((1-y[:,i])*111/2))) for i in range(2)],
            'quantized_224px_unique_bins':[len(np.unique(np.rint((1-y[:,i])*223/2))) for i in range(2)],
            'distinct_raw_values':[len(np.unique(values[:,i])) for i in range(2)],
            'adjacent_distinct_raw_same_pixel_fraction_112':[
                float(np.mean((np.diff(values[:,i])!=0)&(np.diff(np.rint((1-y[:,i])*111/2))==0))) for i in range(2)],
            'endpoint_pixel_fraction_112':np.mean((np.rint((1-y)*111/2)==0)|(np.rint((1-y)*111/2)==111),axis=0).tolist(),
            'not_a_lossless_transform':True}


def prepare():
    from tools.swat_stream import parse_workbook
    scratch=OUT/'scratch';scratch.mkdir(exist_ok=False)
    protocol=json.loads((OUT/'protocol.json').read_text())
    results={}
    for name,filename in [('normal','SWaT_Dataset_Normal_v1.xlsx'),('attack','SWaT_Dataset_Attack_v0.xlsx')]:
        results[name]=parse_workbook(ROOT/'experiments/swat_kaggle/inputs'/filename,
           scratch/name,protocol[name+'_sha256'],allow_labels=name=='normal')
        write(OUT/(name+'_parse.json'),results[name])
    normal,attack=results['normal'],results['attack']
    if normal['tags']!=attack['tags']:raise ValueError('Normal/Attack tag order mismatch')
    n=int(normal['row_count']);t=int(attack['row_count']);fit=int(n*.8)
    x=np.load(normal['numeric_path'],mmap_mode='r')[:n]
    at=np.load(attack['timestamps_path'],mmap_mode='r')[:t]
    nt=np.load(normal['timestamps_path'],mmap_mode='r')[:n]
    ix=[normal['tags'].index(tag) for tag in protocol['pair']]
    pair=np.array(x[:,ix]);fitpair=pair[:fit];calpair=pair[fit:]
    defects=[]
    if normal['label_counts'].get('attack',0):defects.append('Normal_v1 contains attack-labelled rows; no filtering')
    for name,ts in [('normal',nt),('attack',at)]:
        if np.any(np.diff(ts)<=0):defects.append(name+' duplicate/backwards timestamps; no dedup/sort')
    if not np.isfinite(pair).all():raise ValueError('Missing/nonfinite pair, representation undefined')
    q=np.quantile(fitpair,[.01,.99],axis=0,method='linear');c=q.mean(0);h=(q[1]-q[0])/2
    corr=float(np.corrcoef(fitpair.T)[0,1])
    if not np.isfinite(corr) or abs(corr)>=.995:defects.append('fit pair near-duplicate or invalid')
    if np.any(h<=0):raise ValueError('Invalid fit quantile half-width')
    refs=uniform(grid(nt[:fit]),32);cal=uniform(grid(nt[fit:],fit),20)
    blocks=equal_block_grid(at)
    dx={'fit':distortion(fitpair,c,h),'calibration':distortion(calpair,c,h)}
    if max(dx['calibration']['saturation_abs_y_gt_0_99_fraction'])>.05:defects.append('Normal calibration saturation >5%')
    rules={k:protocol[k] for k in protocol}
    manifest={'source':protocol['source'],'source_sha256':{k:protocol[k+'_sha256'] for k in ['normal','attack']},
      'code_sha256':{p.name:sha(p) for p in [Path(__file__),ROOT/'tools/swat_stream.py']},
      'protocol_sha256':sha(OUT/'protocol.json'),'rules':rules,'row_counts':{'normal':n,'attack':t},
      'fit_calibration_rows':[[0,fit],[fit,n]],'pair':protocol['pair'],'pair_indices':ix,
      'pair_fit_pearson':corr,'scaler':{'q01':q[0].tolist(),'q99':q[1].tolist(),'center':c.tolist(),'half_width':h.tolist()},
      'reference_starts':refs,'calibration_starts':cal,'blocks':blocks,'prelabel_defects':defects,
      'normal_distortion':dx,'attack_label_cells_resolved':False,'created_unix':time.time(),
      'parse_summary_sha256':{k:sha(OUT/(k+'_parse.json')) for k in ['normal','attack']},
      'scratch_sha256':{p.name:sha(p) for p in sorted(scratch.glob('*.npy'))}}
    encoded=json.dumps(manifest,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    manifest['manifest_sha256']=hashlib.sha256(encoded).hexdigest()
    with (OUT/'frozen_manifest.json').open('x',encoding='utf8') as f:json.dump(manifest,f,indent=2,sort_keys=True,allow_nan=False)
    print('LOCKED',manifest['manifest_sha256'],flush=True)


def audit():
    from tools.swat_stream import read_shared_strings
    if (OUT/'audit_started.json').exists():raise FileExistsError('Audit already attempted; no rerun')
    m=json.loads((OUT/'frozen_manifest.json').read_text());digest=m.pop('manifest_sha256')
    if hashlib.sha256(json.dumps(m,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()!=digest:
        raise ValueError('Manifest hash mismatch')
    for name,expected in m['code_sha256'].items():
        if sha(ROOT/'tools'/name)!=expected:raise ValueError('Code changed after lock')
    for name,expected in m['scratch_sha256'].items():
        if sha(OUT/'scratch'/name)!=expected:raise ValueError('Scratch changed after lock')
    parsed=verify_locked_inputs(m)
    with (OUT/'audit_started.json').open('x',encoding='utf8') as marker:
        json.dump({'manifest_sha256':digest,'unix':time.time(),'one_shot':True},marker)
    a=parsed['attack'];n=a['row_count']
    refs=np.load(a['label_refs_path'],mmap_mode='r')[:n]
    strings=read_shared_strings(ROOT/'experiments/swat_kaggle/inputs/SWaT_Dataset_Attack_v0.xlsx')
    counts=Counter(strings[int(r)] if r>=0 else '<missing>' for r in refs)
    bad={token:count for token,count in counts.items() if token.strip().casefold() not in ('normal','attack')}
    report={'manifest_sha256':digest,'attack_label_token_counts':dict(counts),'unknown_label_tokens':bad,
            'model_calls':0,'training_calls':0,'new_network_bytes':0,'diagnostic_images':0,
            'official_parity':'UNVERIFIED','defects':list(m['prelabel_defects'])}
    if bad:
        report['defects'].append('Unknown label tokens; no post-hoc repair')
        report['coverage']='NOT_OBSERVABLE_INVALID_LABEL_TOKENS'
    else:
        labels=np.array([strings[int(r)].strip().casefold()=='attack' for r in refs],dtype=bool)
        ts=np.load(a['timestamps_path'],mmap_mode='r')[:n]
        spans=event_spans(labels,ts);allstarts=grid(ts)
        sampled=[s for block in m['blocks'] for s in block['sampled_starts']]
        report['events']=[{'id':i,'raw_start':int(s),'raw_end_exclusive':int(e),
            'start_epoch_seconds':int(ts[s]),'end_epoch_seconds_exclusive':int(ts[e-1])+1,
            'duration_seconds':int(ts[e-1]-ts[s])+1} for i,(s,e) in enumerate(spans)]
        report['attack_point_count']=int(labels.sum());report['normal_point_count']=int((~labels).sum())
        report['positive_event_count']=len(spans);report['negative_run_count']=len(event_spans(~labels,ts))
        report['full_grid_coverage']=coverage(spans,allstarts)
        report['sampled_coverage']=coverage(spans,sampled)
        report['halves']=[coverage(spans,[s for b in m['blocks'][lo:lo+2] for s in b['sampled_starts']]) for lo in [0,2]]
        mask=np.zeros(n,dtype=bool)
        for s in sampled:mask[s:s+224]=True
        report['scored_support_union_points']=int(mask.sum())
        report['normal_points_within_scored_support_union']=int((mask&~labels).sum())
        report['unscored_fraction']=float(1-mask.mean())
        x=np.load(a['numeric_path'],mmap_mode='r')[:n,m['pair_indices']]
        report['attack_distortion']=distortion(x,np.array(m['scaler']['center']),np.array(m['scaler']['half_width']))
        if max(report['attack_distortion']['saturation_abs_y_gt_0_99_fraction'])>.2:report['defects'].append('Attack saturation >20%')
        report['coverage_sufficient']=all(v['eligible_event_count']>=3 and v['zero_overlap_normal_windows']>0 for v in report['halves'])
        report['attack_list_comparison']='NOT_OBSERVABLE: scenario list not supplied; do not force 41 events'
    report['status']='P1C_DATA_PREFLIGHT_BLOCKED' if report['defects'] else ('P1C_DATA_PREFLIGHT_PASS' if report.get('coverage_sufficient') else 'P1C_DATA_PREFLIGHT_INCONCLUSIVE_COVERAGE')
    write(OUT/'audit.json',report);print(report['status'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','audit']);args=parser.parse_args()
    try:
        (prepare if args.phase=='prepare' else audit)()
    except Exception as exc:
        write(OUT/(args.phase+'_failure.json'),{'status':'P1C_DATA_PREFLIGHT_BLOCKED','error':str(exc),'type':type(exc).__name__,'model_calls':0})
        raise
