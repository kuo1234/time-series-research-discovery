import importlib.util
from pathlib import Path
import numpy as np
import pytest

ROOT=Path(__file__).parents[1]/'research/issue20_integration_design'
spec=importlib.util.spec_from_file_location('p07_statistics',ROOT/'p07_statistics.py')
p=importlib.util.module_from_spec(spec); spec.loader.exec_module(p)

def fixture_records(mode='pass', unsafe=None, hardfail=False):
    plan=[{'seed':100+i,'stratum':i%12} for i in range(24)]
    rows=[]
    for i in range(24):
      for f in p.FAMILIES:
       for m in p.OPERATORS:
        v={k:0.0 for k in p.METRICS}; v.update(raw_point_ap=.5,event_top1pct_localization=.6,event_recall=.7,normal_fpr=.01,alarm_fraction=.01,point_precision=.5,anomaly_point_recall=.5,event_precision=.5,nearest_alarm_distance=2.)
        if f=='point' and m=='candidate': v['raw_point_ap']=.55; v['event_top1pct_localization']=.65
        if f=='point' and m=='local_only': v['raw_point_ap']=.50; v['event_top1pct_localization']=.60
        if f in p.INTERVALS and m=='candidate': v['raw_point_ap']=.55
        if f in p.INTERVALS and m=='fusion_only': v['raw_point_ap']=.52
        if f in p.INTERVALS and m in ('max','mean','hardgate'): v['raw_point_ap']=.50
        if mode=='uncertain' and f=='point' and m=='candidate': v['raw_point_ap']=.45 if i<12 else .55; v['event_top1pct_localization']=.60
        if unsafe==f and m=='candidate': v['alarm_fraction']=.04
        if hardfail and f=='level' and m=='candidate': v['event_recall']=.2
        rows.append(dict(seed=100+i,family=f,method=m,**v))
    return plan,rows

def test_metrics_count_events_once_and_return_null_point_precision_without_alarms():
    y=np.zeros(880,dtype=int); y[20:24]=1; y[100]=1
    s=np.zeros(880); s[[20,21,100]]=2
    x=p.metrics_for(s,y,1)
    assert x['event_recall']==1 and x['event_top1pct_localization']==1
    assert x['event_precision']==pytest.approx(1)
    assert p.metrics_for(s,y,9)['point_precision'] is None
    assert p.metrics_for(s,np.zeros(880,dtype=int),1)['raw_point_ap'] is None

def test_event_precision_counts_alarm_segments_not_alarm_points():
    y=np.zeros(880,dtype=int); y[20:24]=1
    s=np.zeros(880); s[20:24]=2
    assert p.metrics_for(s,y,1)['event_precision']==1
    assert p.metrics_for(s,y,1)['event_nearest_alarm_distances']==[0]

def test_label_point_ranks_report_stable_and_midrank_tie_evidence():
    y=np.zeros(880,dtype=int); y[[0,2]]=1
    s=np.zeros(880); s[[0,2]]=5
    rows=p.metrics_for(s,y,4)['label_point_ranks']
    assert [r['index'] for r in rows]==[0,2]
    assert [r['stable_rank'] for r in rows]==[1,2]
    assert all(r['midrank']==pytest.approx(1.5) for r in rows)
    assert all(r['equal_count']==2 and r['tie_mass']==pytest.approx(2/880) for r in rows)
    assert all(r['fractional_midrank']==pytest.approx(1.5/880) for r in rows)

def test_label_point_ranks_use_ordinal_for_untied_scores():
    y=np.zeros(880,dtype=int); y[0]=1
    s=np.arange(880,dtype=float)
    row=p.metrics_for(s,y,-1)['label_point_ranks'][0]
    assert row['stable_rank']==880 and row['midrank']==880 and row['equal_count']==1

@pytest.mark.parametrize('scores,labels,threshold',[(np.zeros(879),np.zeros(880),0),(np.zeros(880),np.zeros(879),0),(np.r_[np.nan,np.zeros(879)],np.zeros(880),0),(np.zeros(880),np.full(880,2),0)])
def test_metrics_reject_bad_inputs(scores,labels,threshold):
    with pytest.raises(ValueError): p.metrics_for(scores,labels,threshold)

def test_paired_stratified_draws_are_shared_and_have_two_per_stratum():
    plan,rows=fixture_records(); out,draws=p.aggregate(rows,plan)
    assert draws.shape==(10000,24)
    assert all(np.bincount(np.array([i%12 for i in draw]),minlength=12).tolist()==[2]*12 for draw in draws)
    assert len(out['contrasts'])==10
    assert len({v['draw_hash'] for v in out['contrasts'].values()})==1
    assert out['status']=='POINT_MECHANISM_GO'

def test_uncertain_ci_stays_inconclusive_and_single_control_is_not_averaged():
    plan,rows=fixture_records('uncertain',unsafe='drift'); out,_=p.aggregate(rows,plan)
    assert out['contrasts']['point_ap_candidate_minus_local']['decision']=='INCONCLUSIVE'
    assert out['all_control_safety'] is False

def test_unsupported_control_failure_does_not_cancel_mechanism_go():
    plan,rows=fixture_records('pass',unsafe='drift'); out,_=p.aggregate(rows,plan)
    assert out['status']=='POINT_MECHANISM_GO'
    assert out['all_control_safety'] is False and out['method_accepted'] is False

def test_single_in_support_episode_does_not_replace_mean_gate():
    plan,rows=fixture_records()
    # One clean alarm fraction violation still leaves its 24-episode mean below .03.
    for row in rows:
      if row['seed']==100 and row['family']=='clean' and row['method']=='candidate': row['alarm_fraction']=.04
    out,_=p.aggregate(rows,plan)
    assert out['in_support_alarm_gate'] is True

def test_top_one_ni_uses_minus_point_zero_five_margin():
    plan,rows=fixture_records()
    for row in rows:
      if row['family']=='point' and row['method']=='candidate': row['event_top1pct_localization']=.55
      if row['family']=='point' and row['method']=='local_only': row['event_top1pct_localization']=.60
    out,_=p.aggregate(rows,plan)
    entry=out['contrasts']['point_top1_candidate_minus_local']
    assert entry['margin']==-.05 and entry['decision']=='PASS'

def test_interval_family_uncertainty_blocks_interval_gain():
    plan,rows=fixture_records()
    for row in rows:
      if row['family']=='level' and row['method']=='candidate': row['raw_point_ap']=.48 if row['seed']<112 else .56
      if row['family']=='level' and row['method']=='fusion_only': row['raw_point_ap']=.52
    out,_=p.aggregate(rows,plan)
    assert out['interval_family_noninferiority']['level']=='INCONCLUSIVE'
    assert out['interval_gain'] is False and out['status']=='P07_INCONCLUSIVE'

def test_zero_gain_with_zero_ci_is_definite_mean_rule_failure():
    plan,rows=fixture_records()
    for row in rows:
      if row['family'] in p.INTERVALS and row['method'] in ('max','mean','hardgate'):
        row['raw_point_ap']=.55
    out,_=p.aggregate(rows,plan)
    c=out['contrasts']['interval_macro_candidate_minus_hardgate']
    assert c['adjusted_ci99_5']==[0.0,0.0] and c['mean_requirement']==.02
    assert c['decision']=='FAIL' and out['status']=='POINT_MECHANISM_STOP'

def test_undefined_ci_is_inconclusive():
    assert p._decision(None,.2,-.02)=='INCONCLUSIVE'
    assert p._decision(.2,.1,-.02)=='INCONCLUSIVE'

def test_one_anomaly_family_normal_fpr_mean_failure_stops():
    plan,rows=fixture_records()
    for row in rows:
      if row['family']=='omission' and row['method']=='candidate': row['normal_fpr']=.04
    out,_=p.aggregate(rows,plan)
    assert out['anomaly_normal_fpr_means']['omission']==pytest.approx(.04)
    assert out['in_support_alarm_gate'] is False and out['status']=='POINT_MECHANISM_STOP'

def test_hardgate_comparator_gain_failure_is_not_ignored():
    plan,rows=fixture_records()
    for row in rows:
      if row['family'] in p.INTERVALS and row['method']=='hardgate': row['raw_point_ap']=.60
    out,_=p.aggregate(rows,plan)
    assert out['contrasts']['interval_macro_candidate_minus_hardgate']['decision']=='FAIL'
    assert out['status']=='POINT_MECHANISM_STOP'

def test_missing_required_anomaly_metric_is_rejected_not_coerced_to_nan():
    plan,rows=fixture_records(); rows[0]['raw_point_ap']=None
    with pytest.raises(ValueError,match='required anomaly metric'):
      p.aggregate(rows,plan)

def test_hard_utility_failure_takes_precedence_over_unresolved_intervals():
    plan,rows=fixture_records('uncertain',hardfail=True); out,_=p.aggregate(rows,plan)
    assert out['status']=='POINT_MECHANISM_STOP'

def test_incomplete_record_matrix_is_not_evaluable():
    plan,rows=fixture_records(); rows.pop()
    out,draws=p.aggregate(rows,plan)
    assert out['status']=='NOT_EVALUABLE' and draws.size==0
