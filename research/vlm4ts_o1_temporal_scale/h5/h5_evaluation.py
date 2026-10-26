"""Post-barrier H5 metrics only. No cache, encoder or selector access."""
from __future__ import annotations
import importlib.util
import pathlib
import sys
from typing import Any, Mapping, Sequence
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('h5_evaluation_pinned_h4', HERE.parent/'h4/h4_cpu_harness.py')
h4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(h4)
SERIES = h4.SERIES
REQUIRED_ARMS = frozenset(('COARSE','B','G3','G3m','G4','GATE_OPEN','BRANCH_ONLY','S10','P5','UNIFORM10','RANDOM10','GREEDY','OR','MAX_E16','REP_RAW','REP_E7','REP_E16','CON_E16','REP_SCAN','CON_SCAN','HYSTERESIS','HARD_NMS','SOFT_NMS'))
BASELINE_ARMS = REQUIRED_ARMS - {'B','G3','G3m','G4'}

def mask_metrics(mask: np.ndarray, truth: Any, labels: Any, orion: Any) -> dict[str, Any]:
    mask = np.asarray(mask, dtype=bool)
    detections = h4.intervals_from_mask(mask)
    _, fp, fn, tp = orion.contextual_confusion_matrix(list(truth) if isinstance(truth,(list,tuple)) else truth, detections, start=0,end=len(mask)-1,weighted=False)
    tp,fp,fn=int(tp),int(fp),int(fn)
    denominator=2*tp+fp+fn
    return {**h4._event_overlap_metrics(detections,truth,labels), 'tp':tp,'fp':fp,'fn':fn,
            'f1':2*tp/denominator if denominator else 0., 'precision':tp/(tp+fp) if tp+fp else 0.,
            'recall':tp/(tp+fn) if tp+fn else 0., 'predicted_interval_count':len(detections),
            'alert_point_count':int(mask.sum()),'positive_time_fraction':float(mask.mean())}

def _metric_arm(arm: Mapping[str,Any], labels: np.ndarray, truth: Sequence, orion: Any) -> dict[str,Any]:
    raw,post=np.asarray(arm['raw']),np.asarray(arm['post'])
    if raw.shape!=labels.shape or post.shape!=labels.shape or not np.isfinite(raw).all() or not np.isfinite(post).all():
        raise ValueError('evaluation shape/nonfinite error')
    mask=np.asarray(arm['observed_mask'],dtype=bool)
    fine=np.asarray(arm['fine'])
    if mask.shape!=labels.shape or fine.shape!=labels.shape or not np.isfinite(fine[mask]).all():
        raise ValueError('evaluation fine support mismatch')
    raw_mask=np.asarray(arm.get('raw_observed_mask',mask),dtype=bool)
    raw_fine=np.asarray(arm.get('raw_fine',fine))
    if raw_mask.shape!=labels.shape or raw_fine.shape!=labels.shape or not np.isfinite(raw_fine[raw_mask]).all():
        raise ValueError('pre-admission fine support mismatch')
    return {'T':len(labels), 'raw_full_ap':h4._average_precision(raw,labels),
            'post_full_ap':h4._average_precision(post,labels),
            'post_role':arm.get('post_role','FIXED_OPERATOR'),
            'admission_alpha':arm.get('admission_alpha'),
            'ap_conditional_on_admission':arm.get('ap_conditional_on_admission',False),
            'fine_u_raw_ap':h4._average_precision(raw_fine[raw_mask],labels[raw_mask]) if raw_mask.any() else None,
            'fine_u_count':int(raw_mask.sum()), 'fine_u_positive_count':int(labels[raw_mask].sum()),
            'fine_u_role':'PRE_ADMISSION_ACQUIRED_SUPPORT' if 'raw_fine' in arm else 'ARM_DECLARED_FINE_SUPPORT',
            'admitted_fine_u_raw_ap':h4._average_precision(fine[mask],labels[mask]) if mask.any() else None,
            'admitted_fine_u_count':int(mask.sum()),'admitted_fine_u_positive_count':int(labels[mask].sum()),
            'fixed_threshold_alerts':{key:mask_metrics(np.asarray(alert,dtype=bool),truth,labels,orion) for key,alert in arm['alerts'].items()}}

def summarize_arm(records: Sequence[Mapping[str,Any]]) -> dict[str,Any]:
    if not records: raise ValueError('empty metric denominator')
    keys=set(records[0]['fixed_threshold_alerts'])
    if any(set(r['fixed_threshold_alerts'])!=keys for r in records): raise ValueError('phase/alpha comparison mismatch')
    pooled={}
    for key in sorted(keys):
        rows=[r['fixed_threshold_alerts'][key] for r in records]
        fields=('tp','fp','fn','predicted_interval_count','alert_point_count','event_point_alert_count','event_point_count')
        counts={field:sum(r[field] for r in rows) for field in fields}
        tp,fp,fn=counts['tp'],counts['fp'],counts['fn']
        pooled[key]={**counts,'f1_pooled':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
                     'precision_pooled':tp/(tp+fp) if tp+fp else 0.,'recall_pooled':tp/(tp+fn) if tp+fn else 0.,
                     'event_interval_coverage_macro':h4._mean_or_none(r['event_interval_coverage'] for r in rows),
                     'event_detection_coverage_macro':h4._mean_or_none(r['event_detection_coverage'] for r in rows),
                     'total_time_points':sum(r['T'] for r in records),
                     'positive_time_fraction_pooled':counts['alert_point_count']/sum(r['T'] for r in records)}
    return {'raw_full_ap_macro':h4._mean_or_none(r['raw_full_ap'] for r in records),
            'post_full_ap_macro':h4._mean_or_none(r['post_full_ap'] for r in records),
            'fine_u_raw_ap_macro':h4._mean_or_none(r['fine_u_raw_ap'] for r in records),
            'fine_u_valid_series':sum(r['fine_u_raw_ap'] is not None for r in records),
            'fixed_threshold_alerts':pooled}

def _group(per_series: Mapping[str,Any], selected: Sequence[str]) -> dict[str,Any]:
    return {'series_count':len(selected),'series_ids':list(selected),
            'arms':{name:summarize_arm([per_series[s]['arms'][name] for s in selected]) for name in sorted(REQUIRED_ARMS)}}

def _f1(group: Mapping[str,Any], name: str) -> float:
    return group['arms'][name]['fixed_threshold_alerts']['ewma_0.01']['f1_pooled']

def aggregate(per_series: Mapping[str,Any]) -> dict[str,Any]:
    if set(per_series)!=set(SERIES):raise ValueError('all-five series required')
    if any(set(x['arms'])!=REQUIRED_ARMS for x in per_series.values()):raise ValueError('complete fixed controls required')
    result=_group(per_series,SERIES)
    remaining=[s for s in SERIES if s!='A3Benchmark-TS5']
    leave=_group(per_series,remaining)
    result['leave_TS5_out']=leave
    envelope=max(_f1(result,a) for a in BASELINE_ARMS)
    controls=('G3','G3m','G4')
    benefit=all(_f1(result,'B')-_f1(result,a)>=.02-1e-12 for a in controls) and _f1(result,'B')-envelope>=.02-1e-12
    leave_directions={name:_f1(leave,'B')-_f1(leave,name) for name in sorted(BASELINE_ARMS|set(controls))}
    direction_pass=all(v>=0 for v in leave_directions.values())
    total_events=sum(x['coverage']['event_count'] for x in per_series.values())
    observed=sum(x['coverage']['anchor_events_observed'] for x in per_series.values())
    s10=sum(x['coverage']['s10_events_observed'] for x in per_series.values())
    coverage=bool(total_events and (s10-observed)/total_events<=.05+1e-12)
    status='H5_EXPLORATORY_INCREMENT_SCREEN_PASS' if benefit and direction_pass and coverage else 'H5_LOW_NOVELTY_OR_NO_INCREMENT'
    if not coverage: status='H5_COVERAGE_STOP'
    result.update({'gate':{'benefit_pass':benefit,'leave_TS5_direction_pass':direction_pass,'coverage_pass':coverage,
                         'strong_simple_baseline_f1_envelope':envelope,'B_primary_f1':_f1(result,'B'),
                         'matched_count_null_difference':_f1(result,'B')-_f1(result,'G3m'),
                         'event_count_denominator':total_events,'anchor_events_observed':observed,'s10_events_observed':s10,
                         'event_observation_loss_fraction':(s10-observed)/total_events if total_events else None,
                         'leave_TS5_out_differences':leave_directions},
                   'decision':status,'statistical_confirmation':False,'novelty':'UNRESOLVED' if status.endswith('PASS') else 'H5_LOW_NOVELTY_OR_NO_INCREMENT',
                   'NAB_Art':'NOT_ASSESSED','NAB_AdEx':'NOT_ASSESSED','A4':'NOT_ASSESSED','confirmation':'NOT_ASSESSED',
                   'Orion_counting':'NON_ONE_TO_ONE_PUBLIC_ENTRY','comparison':'G3m_TRACE_CONDITIONED_NULL_NOT_CAUSAL_TRIAL'})
    return result

def verification_metrics(vd: Mapping[str,Any], truth: Any, values: Any, orion: Any) -> dict[str,Any]:
    proposed=np.asarray(vd['proposed'],dtype=bool)
    pair=np.asarray(vd['retained'],dtype=bool)
    stable=np.asarray(vd['stable_single'],dtype=bool)
    rejected=np.asarray(vd['rejected'],dtype=bool)
    if any(m.shape!=proposed.shape for m in (pair,stable,rejected)):
        raise ValueError('verification diagnostic shapes differ')
    retained=pair|stable
    if np.any(retained & ~proposed) or not np.array_equal(rejected,proposed & ~retained):
        raise ValueError('verification diagnostic partition inconsistent')
    masks={'proposed':proposed,'pair_only':pair,'stable_kept':stable,'final_retained':retained,'rejected':rejected}
    result={name:mask_metrics(mask,truth,values,orion) for name,mask in masks.items()}
    result['interpretation']='SELECTED_VERIFY_ANCHORS_FINAL_ADMISSION_WITH_PAIR_AND_STABLE_SEPARATE_NOT_CAUSAL'
    result['tp_change']=result['final_retained']['tp']-result['proposed']['tp']
    result['fp_change']=result['final_retained']['fp']-result['proposed']['fp']
    return result


def evaluate_all(scored: Mapping[str,Any], labels: Mapping[str,Any], evaluation: Any, output: pathlib.Path) -> dict[str,Any]:
    """Called exclusively after runner all-five barrier; never alters actions."""
    sys.path.insert(0,str(h4.SOURCE_ROOT/'orion_eval'))
    from orion.evaluation import contextual as orion
    per={}
    for series in SERIES:
        record=scored[series]; lab=labels[series]
        if lab['T']!=record['T']:raise ValueError('label geometry changed after preflight')
        truth=lab['intervals']; values=lab['labels']
        arms={name:_metric_arm(arm,values,truth,orion) for name,arm in record['arms'].items()}
        if set(arms)!=REQUIRED_ARMS:raise ValueError('missing controls after label barrier')
        primary='ewma_0.01'
        c=np.asarray(record['arms']['COARSE']['alerts'][primary],dtype=bool)
        b=np.asarray(record['arms']['B']['alerts'][primary],dtype=bool)
        extra=b & ~c
        cm=record['coverage_masks']
        anchor=np.asarray(cm['B_ANCHOR_ELIGIBLE'],dtype=bool); s10=np.asarray(cm['S10'],dtype=bool)
        acquired=np.asarray(cm['B'],dtype=bool)
        admitted=np.asarray(record['arms']['B']['observed_mask'],dtype=bool) if 'observed_mask' in record['arms']['B'] else np.asarray(cm['B_ADMITTED'],dtype=bool)
        coverage={'event_count':len(truth),
                  'coverage_gate_uses':'ANCHOR_ELIGIBLE_NOT_Q_ONLY_ACQUIRED',
                  'acquired_points':int(acquired.sum()),'anchor_eligible_points':int(anchor.sum()),'admitted_points':int(admitted.sum()),
                  'acquired_events_observed':sum(bool(acquired[a:z+1].any()) for a,z in truth),
                  'admitted_events_observed':sum(bool(admitted[a:z+1].any()) for a,z in truth),
                  'anchor_events_observed':sum(bool(anchor[a:z+1].any()) for a,z in truth),
                  's10_events_observed':sum(bool(s10[a:z+1].any()) for a,z in truth),
                  'S10_comparison':h4._coverage_label_counts(values,truth,anchor,s10)}
        channel={}
        for key in record['arms']['B']['alerts']:
            coarse_mask=np.asarray(record['arms']['COARSE']['alerts'][key],dtype=bool)
            union=np.asarray(record['arms']['B']['alerts'][key],dtype=bool)
            if np.any(coarse_mask & ~union):raise ValueError('coarse alert preservation violated')
            additions=union & ~coarse_mask
            ci=h4.intervals_from_mask(coarse_mask); ui=h4.intervals_from_mask(union)
            bridges=sum(sum(a<=end+1 and start<=z+1 for a,z in ci)>1 for start,end in ui)
            channel[key]={'coarse_only':mask_metrics(coarse_mask,truth,values,orion),
                          'fine_new_only':mask_metrics(additions,truth,values,orion),
                          'canonical_union':mask_metrics(union,truth,values,orion),
                          'interval_count_change':len(ui)-len(ci),'coarse_components_bridged':int(bridges),
                          'extra_point_count':int(additions.sum()),'counts_are_not_additive':True}
        diagnostic={}
        if 'verification_diagnostics' in record:
            vd=record['verification_diagnostics']
            if np.asarray(vd['proposed']).shape!=values.shape:
                raise ValueError('verification diagnostic mask length mismatch')
            diagnostic=verification_metrics(vd,truth,values,orion)
        per[series]={'verification_effect':diagnostic,'T':lab['T'],'arms':arms,'coverage':coverage,'channel_event_counts':channel,
                     'series_source_sha256':lab['series_source_sha256'],'selected_event_text_sha256':lab['selected_event_text_sha256'],
                     'policies':record['policies']}
    result=aggregate(per)
    result['series']=per
    result['labels_read']=len(labels);result['new_encodes']=0
    h4.write_json(output/'h5_aggregate.json',result)
    return result
