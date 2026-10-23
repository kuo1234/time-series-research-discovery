"""Fixed exploratory case-control metrics and predeclared STOP calculations."""
import numpy as np


def frozen_stops(full,joint,arx,gains_losses,fulltime,jointtime,fullpeak,jointpeak,numeric_time):
    quality=any(full[k]-joint[k]>.05+1e-12 for k in ['AUROC','AP']) or len(gains_losses['I-full']['joint_loss_event_ids'])>=3
    incremental=all(len(gains_losses[a]['joint_gain_event_ids'])>=2 and len(gains_losses[a]['joint_loss_event_ids'])<len(gains_losses[a]['joint_gain_event_ids']) for a in ['I-full','ARX'])
    cost=jointtime<=.8*fulltime and jointpeak<=fullpeak
    dominated=all(arx[k]>=joint[k] for k in ['AUROC','AP']) and numeric_time<jointtime
    return quality,incremental,cost,dominated


def ranking(y,s):
    y=np.asarray(y,dtype=bool);s=np.asarray(s,dtype=float)
    if not np.isfinite(s).all() or y.sum()==0 or (~y).sum()==0:raise ValueError('Invalid ranking scores')
    auc=float(np.mean((s[y,None]>s[None,~y])+.5*(s[y,None]==s[None,~y])))
    ap=0.;last=0.
    for threshold in sorted(set(s),reverse=True):
        predicted=s>=threshold;tp=int((predicted&y).sum());recall=tp/y.sum()
        ap+=(recall-last)*tp/predicted.sum();last=recall
    return {'AUROC':auc,'AP':float(ap),'positive_cases':int(y.sum()),'normal_cases':int((~y).sum())}


def evaluate(manifest,vision,numeric):
    cases=manifest['case_index']['cases'];y=np.array([c['kind']=='positive' for c in cases])
    ids=[c['case_id'] for c in cases];idx={c:i for i,c in enumerate(ids)}
    scores={arm:[vision['scores']['case_scores'][arm][c] for c in ids] for arm in ['I-full','J-joint','I-half']}
    scores['J-independent']=[vision['scores']['joint_independent_scorer'][c] for c in ids]
    scores.update(numeric['case_scores'])
    results={}
    for arm,ss in scores.items():
        s=np.array(ss);cal=np.array(numeric['normal_calibration_scores'][arm] if arm in ['AR','ARX'] else vision['scores']['joint_independent_calibration_scores'] if arm=='J-independent' else vision['scores']['calibration_scores'][arm])
        threshold=float(np.quantile(cal,.99,method='linear'))
        paired=[]
        for c in cases:
            if c['kind']!='negative':continue
            p=idx[c['matched_positive_id']];n=idx[c['case_id']]
            paired.append({'event_id':cases[p]['event_id'],'positive_case':ids[p],'negative_case':ids[n],
                'positive_score':float(s[p]),'negative_score':float(s[n]),'delta':float(s[p]-s[n]),
                'positive_rank_above_normal':bool(s[p]>s[n]),'positive_above_cal99':bool(s[p]>threshold),
                'half':c['half'],'old_iou':cases[p]['old_iou'],'old_iou_eligible':cases[p]['old_iou']>=.1,
                'event_duration_seconds':cases[p]['duration_seconds'],'local_overlap':cases[p]['overlap_ratio_min']})
        results[arm]={'ranking':ranking(y,s),'halves':[ranking(y[np.array([c['half']==h for c in cases])],s[np.array([c['half']==h for c in cases])]) for h in [0,1]],
            'normal_case_scores':s[~y].tolist(),'calibration_scores':cal.tolist(),'calibration_threshold_99':threshold,
            'calibration_exceedances':int((cal>threshold).sum()),'normal_case_exceedances':int((s[~y]>threshold).sum()),'paired_cases':paired}
    byarm={a:{p['event_id']:p['positive_rank_above_normal'] for p in r['paired_cases']} for a,r in results.items()}
    delta={}
    for a in ['I-full','I-half','J-independent','AR','ARX']:
        gain=[e for e in byarm[a] if byarm['J-joint'][e] and not byarm[a][e]]
        loss=[e for e in byarm[a] if byarm[a][e] and not byarm['J-joint'][e]]
        delta[a]={'joint_gain_event_ids':gain,'joint_loss_event_ids':loss}
    j=results['J-joint']['ranking'];i=results['I-full']['ranking'];arx=results['ARX']['ranking']
    times={a:v['wall_seconds']+vision['timings_seconds_by_arm'][a]['memory_nn'] for a,v in vision['arm_resource_and_wall'].items()}
    fulltime=times['I-full'];jointtime=times['J-joint']
    quality,incremental,cost,dominated=frozen_stops(i,j,arx,delta,fulltime,jointtime,
       vision['arm_resource_and_wall']['I-full']['allocated_bytes'],vision['arm_resource_and_wall']['J-joint']['allocated_bytes'],numeric['timings_seconds']['total'])
    numeric_delta={'ARX_gain_event_ids':[e for e in byarm['AR'] if byarm['ARX'][e] and not byarm['AR'][e]],
                   'ARX_loss_event_ids':[e for e in byarm['AR'] if byarm['AR'][e] and not byarm['ARX'][e]]}
    stop=quality or not incremental or dominated or not cost
    return {'status':'P2_PILOT_STOP_UNPROMISING' if stop else 'P2_PILOT_EXECUTED_RESULT_REVIEW',
        'arms':results,'paired_gain_loss':delta,'numeric_ARX_vs_AR':numeric_delta,'arm_end_to_end_seconds':times,'joint_vs_full_time_ratio':jointtime/fulltime,'separate_verdicts':{'same_pair_quality_noninferiority':not quality,
        'measured_cost_reduction':cost,'numeric_ARX_dominates':dominated,'strict_incremental_STOP_pass':incremental},
        'frozen_stops':{'quality_collapse':quality,'zero_incremental_numeric_or_full_benefit':not incremental or dominated,'cost_fail':not cost},
        'scope':'50% balanced exploratory cases; not deployment F1/precision or relation-only causation'}
