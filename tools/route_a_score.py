"""Sealed CPU scoring of cached HAI tokens, followed by label release."""
from pathlib import Path
import csv
import hashlib
import json
import time
import numpy as np
from tools.route_a_columns import pool_aligned_columns, score_paired_columns, score_marginal_unpositioned
from tools.route_a_native import prepare_native_memory, score_native_with_memory, finish_native_score_window
from tools.swat_p2_attempt2_vision import score_joint
from tools.route_a_alarm_metrics import evaluate, paired_event_bootstrap_recall_contrast
from tools.route_a_encode import file_sha


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def numeric_scores(train, windows, references):
    fit=train[:64*224]
    result={}
    for name,cross in [('AR1',False),('ARX',True)]:
        parts=[]
        for c in (0,1):
            columns=[0,1] if cross else [c]
            x=np.column_stack([np.ones(len(fit)-1),fit[:-1,columns]])
            beta=np.linalg.lstsq(x,fit[1:,c],rcond=None)[0]
            scale=float(np.std(fit[1:,c]-x@beta))
            if scale<=0: raise ValueError('degenerate numeric residual')
            parts.append([float(np.mean(np.abs(w[1:,c]-np.column_stack([np.ones(223),w[:-1,columns]])@beta))/scale) for w in windows])
        result[name]=np.mean(parts,axis=0)
    mean,sd=fit.mean(axis=0),fit.std(axis=0)
    descriptors=np.array([((w-mean)/sd).reshape(14,16,2).mean(axis=1) for w in windows])
    bank=descriptors[:references]
    result['raw_NN']=np.array([np.square(bank-q).mean(axis=(1,2)).min() for q in descriptors])
    return result


def main():
    root=Path(__file__).resolve().parents[1]
    out=root/'experiments/routes_review'
    private=out/'private'
    if (out/'scores.csv').exists(): raise FileExistsError('scores already sealed')
    manifest=json.loads((out/'manifest.json').read_text())
    runtime=json.loads((out/'runtime.json').read_text())
    if (runtime.get('status')!='ENCODE_COMPLETE'
        or runtime['manifest_sha256']!=file_sha(out/'manifest.json')
        or runtime['image_equivalents']!=manifest['planned_image_equivalents']
        or runtime['items']!=364+len(manifest['test_starts'])):
        raise ValueError('missing or inconsistent completed acquisition')
    if file_sha(private/'prepared.npz')!=manifest['prepared_sha256']:
        raise ValueError('prepared source changed')
    if file_sha(private/'test2.csv')!=manifest['data_sha256']['test2.csv']:
        raise ValueError('test source changed')
    for arm,digest in runtime['cache_sha256'].items():
        if file_sha(private/(arm+'_tokens.npy'))!=digest: raise ValueError('token cache changed')
    sources=np.load(private/'prepared.npz')
    train,test=sources['train'],sources['test']
    normal_ids=manifest['reference_indices']+manifest['diagnostic_indices']+manifest['calibration_indices']
    windows=[train[manifest['normal_starts'][i]:manifest['normal_starts'][i]+224] for i in normal_ids]
    windows.extend([test[s:s+224] for s in manifest['test_starts']])
    arrays={arm:np.load(private/(arm+'_tokens.npy'),mmap_mode='r') for arm in ('joint','independent_half','independent_full')}
    n=len(windows)
    if any(len(a)!=n or a.dtype!=np.float32 for a in arrays.values()): raise ValueError('cache contract mismatch')
    scores=numeric_scores(train,windows,32)
    refs=np.stack([pool_aligned_columns(t[0]) for t in arrays['joint'][:32]])
    global_refs=unit(np.asarray(arrays['joint'][:32,0]).reshape(32,14,14,768).reshape(32,2,7,14,768).mean(axis=(2,3)))
    donor=refs.copy(); donor[:,1]=np.roll(donor[:,1],1,axis=0)
    shifted=refs.copy(); shifted[:,1]=np.roll(shifted[:,1],7,axis=1)
    half_refs=np.stack([unit(np.stack([t[c].reshape(14,14,768)[c*7:(c+1)*7].mean(axis=0) for c in (0,1)])) for t in arrays['independent_half'][:32]])
    full_refs=np.stack([unit(t.reshape(2,14,14,768).mean(axis=1)) for t in arrays['independent_full'][:32]])
    native_mem=[prepare_native_memory(arrays['independent_full'][:32,c]) for c in (0,1)]
    patch_ref=unit(np.asarray(arrays['joint'][:32,0]).reshape(32,2,7,14,768))
    names=['A1','A_ind','A_shape','A_donor','A_shift7','A0','patch_column','I_half','I_full','native_core']
    for name in names: scores[name]=[]
    started=time.monotonic()
    for i in range(n):
        raw=np.asarray(arrays['joint'][i,0])
        q=pool_aligned_columns(raw)
        scores['A1'].append(score_paired_columns(q,refs))
        scores['A_ind'].append(score_paired_columns(q,refs,independent=True))
        scores['A_shape'].append(score_marginal_unpositioned(q,refs))
        scores['A_donor'].append(score_paired_columns(q,donor))
        scores['A_shift7'].append(score_paired_columns(q,shifted))
        scores['A0'].append(score_joint(unit(raw.reshape(2,7,14,768).mean(axis=(1,2))),global_refs))
        patch=unit(raw.reshape(2,7,14,768))
        distance=[]
        for p in (0,1):
            for c in range(14):
                sim=patch[p,:,c]@patch_ref[:,p,:,c].reshape(32*7,768).T
                distance.extend((1-np.clip(sim.max(axis=1),-1,1)).tolist())
        scores['patch_column'].append(float(np.mean(distance)))
        half=arrays['independent_half'][i]
        half_q=unit(np.stack([half[c].reshape(14,14,768)[c*7:(c+1)*7].mean(axis=0) for c in (0,1)]))
        scores['I_half'].append(score_paired_columns(half_q,half_refs))
        full=arrays['independent_full'][i]
        full_q=unit(full.reshape(2,14,14,768).mean(axis=1))
        scores['I_full'].append(score_paired_columns(full_q,full_refs))
        scores['native_core'].append(float(np.mean([finish_native_score_window(score_native_with_memory(full[c],native_mem[c])).mean() for c in (0,1)])))
        if i%100==0: print(json.dumps({'scored':i,'total':n,'elapsed':time.monotonic()-started}),flush=True)
    names=list(scores)
    values=np.column_stack([scores[name] for name in names])
    if not np.isfinite(values).all(): raise ValueError('nonfinite scores')
    with (out/'scores.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.writer(stream); writer.writerow(['role','index']+names)
        for i,row in enumerate(values):
            role='reference' if i<32 else 'diagnostic' if i<64 else 'calibration' if i<364 else 'test'
            writer.writerow([role,i]+row.tolist())
    # First read of test labels occurs only after every score has been persisted.
    with (private/'test2.csv').open(encoding='utf-8-sig',newline='') as stream:
        labels=np.array([int(row['Attack']) for row in csv.DictReader(stream)],dtype=int)
    if len(labels)!=len(test): raise ValueError('label/source length mismatch')
    metrics={name:evaluate(values[364:,j],values[64:364,j],np.array(manifest['test_starts']),labels) for j,name in enumerate(names)}
    contrasts={name:paired_event_bootstrap_recall_contrast([e['hit'] for e in metrics['A1']['events']],[e['hit'] for e in metrics[name]['events']]) for name in names if name!='A1'}
    a=metrics['A1']
    superiority=['A0','A_ind','A_donor','A_shift7','AR1','ARX','raw_NN']
    conditions={name:bool(a['event_hits']>=metrics[name]['event_hits']+2 and a['merged_normal_alarm_episodes_per_hour']<=metrics[name]['merged_normal_alarm_episodes_per_hour']) for name in superiority}
    for name in ['I_half','I_full','native_core']:
        conditions[name]=bool(a['event_hits']>=metrics[name]['event_hits'])
    conditions['alarm_rate_cap']=bool(a['merged_normal_alarm_episodes_per_hour']<=4)
    terminal='A_PILOT_LIMITED_SIGNAL_REPLICATION_REQUIRED' if all(conditions.values()) else 'A_PILOT_STOP_NO_UNIQUE_RELATION_GAIN'
    evidence={'terminal':terminal,'conditions':conditions,'metrics':metrics,'paired_event_contrasts':contrasts,
              'scores_sha256':hashlib.sha256((out/'scores.csv').read_bytes()).hexdigest(),
              'cpu_scoring_seconds':time.monotonic()-started,'test_labels_read_after_score_seal':True,
              'limitation':'one normal episode and one test episode; descriptive event bootstrap only; no relation GT'}
    (out/'metrics.json').write_text(json.dumps(evidence,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({'terminal':terminal,'conditions':conditions,'summary':{k:{f:v for f,v in m.items() if f in ['event_count','event_hits','normal_decision_fraction','merged_normal_alarm_episodes_per_hour']} for k,m in metrics.items()}},indent=2))


if __name__=='__main__': main()
