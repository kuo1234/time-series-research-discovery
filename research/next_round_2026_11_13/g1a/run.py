"""Immutable CPU assay runs; output path must not exist."""
import argparse,csv,hashlib,json,pathlib,platform,time
import numpy as np
from data import fixture,relation_diagnostic
from models import Detector
from evaluate import metrics,contrast

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',choices=['smoke','development','heldout'],required=True)
    parser.add_argument('--out',type=pathlib.Path,required=True)
    args=parser.parse_args(); out=args.out; out.mkdir(parents=True,exist_ok=False)
    seeds=[901] if args.phase=='smoke' else list(range(101,106)) if args.phase=='development' else list(range(201,221))
    scenarios=['linear_relation','nonlinear_relation','independent_null','marginal_shift']
    import torch,sklearn
    save(out/'config.json',dict(phase=args.phase,seeds=seeds,scenarios=scenarios,epochs=100,arms=Detector.ARMS,
        python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,sklearn=sklearn.__version__,
        code_hashes={p.name:sha(p) for p in pathlib.Path(__file__).parent.glob('*.py')},evidence='SYNTHETIC_FEATURE_ONLY'))
    rows=[]; started=time.monotonic()
    for scenario in scenarios:
        for seed in seeds:
            ref,cal,test,labels,original=fixture(scenario,seed)
            stem=f'{scenario}_{seed}'
            save(out/(stem+'_construction.json'),dict(
                original=relation_diagnostic(scenario,original),
                constructed=relation_diagnostic(scenario,test),
                changed_rows=relation_diagnostic(scenario,test[np.any(test!=original,axis=1)])))
            np.savez_compressed(out/(stem+'_fixture.npz'),reference=ref,calibration=cal,test=test,labels=labels,original=original)
            scores={}; costs={}
            for arm in Detector.ARMS:
                t=time.monotonic(); model=Detector(arm,seed=seed+100000).fit(ref)
                scores[arm]=model.score(test); scores[arm+'_cal']=model.score(cal)
                costs[arm]=dict(wall_seconds=time.monotonic()-t,parameters=model.parameter_count)
            # Persist all scores before consulting labels for metrics.
            path=out/(stem+'_scores.npz'); np.savez_compressed(path,**scores)
            save(out/(stem+'_seal.json'),dict(scores_sha256=sha(path),fixture_sha256=sha(out/(stem+'_fixture.npz')),costs=costs))
            for arm in Detector.ARMS:
                rows.append(dict(scenario=scenario,seed=seed,arm=arm,**metrics(scores[arm+'_cal'],scores[arm],labels),**costs[arm]))
            print(stem,'DONE',round(time.monotonic()-started,2),flush=True)
    with (out/'metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    means={s:{a:float(np.mean([r['auroc'] for r in rows if r['scenario']==s and r['arm']==a])) for a in Detector.ARMS} for s in scenarios}
    lookup={(r['scenario'],r['arm'],r['seed']):r['auroc'] for r in rows}
    contrasts={a:contrast([lookup[('nonlinear_relation','nce',s)]-lookup[('nonlinear_relation',a,s)] for s in seeds]) for a in ['joint_gaussian','joint_knn','mlp_predictor']}
    viable=means['nonlinear_relation']['nce']>=.8 and .45<=means['independent_null']['nce']<=.55
    save(out/'summary.json',dict(means_auroc=means,contrasts=contrasts,assay_viable=viable,
        decision=('FEATURE_ASSAY_INCREMENT_ONLY' if viable and all(c['increment'] for c in contrasts.values()) else 'NO_DEMONSTRATED_INCREMENT_OVER_STANDARD_JOINT_MODELS') if args.phase=='heldout' else 'TECHNICAL_OR_EXPLORATORY_ONLY',
        wall_seconds=time.monotonic()-started,phase=args.phase,evidence='SYNTHETIC_FEATURE_ONLY_NOT_TSAD_CONFIRMATION'))
    save(out/'manifest.json',{p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()})
if __name__=='__main__': main()
