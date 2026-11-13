"""Offline pilot. Persist raw scores before test-label evaluation."""
import argparse,csv,hashlib,json,os,subprocess,time
from pathlib import Path
import numpy as np
from fixtures import synthetic,real
from encoder import Encoder
from scorer import score, _random_bank, IneligibleReferenceBank
from legacy import legacy
from sklearn.metrics import average_precision_score,roc_auc_score,f1_score
from TSB_AD.evaluation.metrics import generate_curve
from TSB_AD.utils.slidingWindows import find_length_rank

def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def write(p,obj):p.write_text(json.dumps(obj,indent=2,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else str(v))+'\n')
def evaluate(y,s,cal,x):
    h=float(np.quantile(cal,.99)); alarm=s>h
    bounds=np.diff(np.r_[False,alarm,False].astype(int))
    nfalse=sum(not y[i:j].any() for i,j in zip(np.flatnonzero(bounds==1),np.flatnonzero(bounds==-1)))
    window=int(find_length_rank(x.reshape(-1,1),rank=1))
    return dict(ap=float(average_precision_score(y,s)),auc=float(roc_auc_score(y,s)),threshold=h,
         f1=float(f1_score(y,alarm,zero_division=0)),fpr=float(alarm[~y].mean()),alarms_per_1000_normal=1000*nfalse/(~y).sum(),
         vus_pr=float(generate_curve(y.astype(int),s,window,'opt',250)[7]),vus_window=window)

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int);p.add_argument('--ref-blocks',type=int,default=18)
    p.add_argument('--series');p.add_argument('--dataset');p.add_argument('--raw-dir',type=Path);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args(); out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    raw,labels,splits,meta=(synthetic(args.seed,ref_blocks=args.ref_blocks) if args.seed is not None else real(args.dataset,args.series,args.raw_dir,ref_blocks=args.ref_blocks))
    if args.seed is None and meta.get('eligibility') != 'ELIGIBLE_EXPLORATORY':
        write(out/'ineligible.json',meta);return
    raw=np.asarray(raw,float); labels=np.asarray(labels,bool); idx=np.arange(len(raw)); left,right=splits['ref']
    trend=np.polyfit(idx[left:right],raw[left:right],1); resid=raw-np.polyval(trend,idx); ref=resid[left:right]
    scaled=(resid-ref.min())/(np.ptp(ref) or 1)
    x=np.clip(scaled,0,1); fill=float(np.median(x[left:right]))
    manifest={'split_bounds':splits,'fixture':meta,'trend':trend.tolist(),'ref_minmax':[ref.min(),ref.max()],'fill':fill,'splits':{}}
    windows={};inputs={}
    for k,(a,b) in splits.items():
        if k not in ('ref','cal','test'):continue
        if k in ('ref','cal') and labels[a:b].any():raise ValueError('annotated ref/cal')
        windows[k]=np.lib.stride_tricks.sliding_window_view(x[a:b],240)[::60].copy()
        n=len(windows[k]);coverage=240+(n-1)*60;inputs[k]=x[a:a+coverage]
        manifest['splits'][k]=dict(starts_sha=digest(np.arange(a,a+60*n,60)),n=n,clip_fraction=float(np.mean((scaled[a:b]<0)|(scaled[a:b]>1))),sample_sha=digest(x[a:b]))
    write(out/'contract.json',manifest); np.savez_compressed(out/'scaled.npz',**inputs)
    try:
        ids=_random_bank(len(windows['ref']))
    except IneligibleReferenceBank as exc:
        write(out/'score_failure.json',dict(reason=str(exc),phase='label-blind structural preflight'));return
    write(out/'random_bank.json',ids.tolist())
    write(out/'native_ineligibility.json',dict(reason='calibration has 9 windows; middle query has only 2 nonoverlap references, below k3; native comparator excluded from this pilot'))
    enc=Encoder();features={};cost={}
    for k,w in windows.items():
        before=time.monotonic(); chunks=[]; stats=[]
        for i in range(0,len(w),4):
            chunks.append(enc.encode(w[i:i+4],fill)); stats.append(enc.stats)
        features[k]={key:np.concatenate([batch[key] for batch in chunks]) for key in chunks[0]}
        del chunks
        cost[k]=dict(chunks=stats,seconds=time.monotonic()-before,n_windows=len(w),returned_bytes=sum(v.nbytes for v in features[k].values() if isinstance(v,np.ndarray)))
    write(out/'cost.json',cost)
    scores={}; tick=time.monotonic()
    for k in ('cal','test'):
        try:
            scores[k]=score(windows['ref'],windows[k],features['ref'],features[k])
        except ValueError as exc:
            write(out/'score_failure.json',dict(split=k,error=str(exc)));raise
        for kind,key in [('final','patch_final'),('b3','patch_b3')]:
            for policy in ('reference',):
                qry=features[k][key];bank=features['ref'][key] if policy=='reference' else qry
                arms=legacy(bank,qry,native=policy=='native',ink=features[k]['ink_weights'])
                scores[k].update({f'{policy}_{kind}_{a}':s for a,s in arms.items()})
        scores[k]['DIFF']=np.abs(np.diff(inputs[k],prepend=inputs[k][0]))
    for k in ('cal','test'):
        ecdfs=[]
        for layer in ('b3','final'):
            key=f'reference_{layer}_OEWK3'; reference=np.sort(scores['cal'][key]);ecdfs.append(np.searchsorted(reference,scores[k][key],side='right')/len(reference))
        scores[k]['reference_OEWK_fusion']=np.mean(ecdfs,axis=0)
    chrono=Path.home()/'vlm4ts_phase_r/venv_chronos/bin/python'
    subprocess.run([chrono,Path(__file__).with_name('chronos_control.py'),out/'scaled.npz',out/'chronos.npz'],check=True)
    for k in ('cal','test'):
        scores[k]['Chronos']=np.load(out/'chronos.npz')[k];np.savez_compressed(out/f'{k}_scores.npz',**scores[k])
    write(out/'score_seal.json',{k:hashlib.sha256((out/f'{k}_scores.npz').read_bytes()).hexdigest() for k in scores})
    a,b=splits['test']; y=labels[a:a+len(inputs['test'])];np.save(out/'test_labels.npy',y)
    if not y.any() or y.all():
        write(out/'evaluation.json',dict(reason='degenerate covered labels',positive=int(y.sum())));return
    rows=[dict(arm=arm,**evaluate(y,s,scores['cal'][arm],inputs['test'])) for arm,s in scores['test'].items()]
    with (out/'metrics.csv').open('w') as f:
        writer=csv.DictWriter(f,rows[0]);writer.writeheader();writer.writerows(rows)
    write(out/'runtime.json',dict(post_encoding_seconds=time.monotonic()-tick))
if __name__=='__main__':
    import traceback
    try: main()
    except Exception:
        traceback.print_exc();raise
