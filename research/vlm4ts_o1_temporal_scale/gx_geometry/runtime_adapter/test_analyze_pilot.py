"""Algebraic postprocessing tests only; no model or external data."""
import copy
import numpy as np
import pytest
from .. import p2_readiness as plan
from . import analyze_pilot as a


def test_average_ties_and_undefined_constant_ranks():
    assert a.ranks([1,1,2]).tolist()==[1.5,1.5,3]
    assert a.rank_metrics([1,1,2],[1,2,2])['spearman']==pytest.approx(.5)
    assert a.rank_metrics([1,1,2],[1,2,2])['kendall_tau_b']==pytest.approx(.5)
    assert a.rank_metrics([1,1],[2,2])['spearman'] is None


def test_paired_differences_intersect_times_without_zero_filling():
    x={'source_indices':list(range(28)),'projected_scores':[1.]*28,'native_median':1.}
    y={'source_indices':list(range(28)),'projected_scores':[3.]*4+[None]*24,'native_median':3.}
    r=a.paired(x,y,0)
    assert r['common_time_count']==4 and r['mean_abs_paired_difference']==2
    assert r['normalized_mean_abs_difference'] is None
    x['projected_scores']=[None]*4+[1.]*24
    assert a.paired(x,y,1)['status']=='NOT_COMPARABLE'


def fixed_fixture():
    m=plan.build_matrix();jobs={j['id']:j for j in m['images']};rows=[]
    for p in m['scoring_pairs']:
        unit,q,g,s=p['query'].split('/');q=int(q.removeprefix('query'));ref=p['reference_bank'].split('/')[-1]
        off={'FULL':0,'PAD_CENTER':1,'PARTIAL_CENTER':2,'PAD_LEFT':1.5,'PAD_RIGHT':1.5,'TRUE_CONTEXT':3}
        score=float(1+q+off[g]+off[ref]+(.2 if s=='REVERSED' else 0))
        start=jobs[p['query']]['central28_start'];values=[score+.01*i for i in range(28)]
        if g=='PAD_RIGHT':values=values[:4]+[None]*24
        rows.append(dict(p,native_median=score,projected_scores=values,source_indices=list(range(start,start+28)),
            max_abs=0.,native_before_gx=True,observed_time_count=sum(v is not None for v in values),checks={'UNIT_TEST_ONLY':{'pass':True}}))
    return {'status':'BOUNDED_LABEL_FREE_SCORING_COMPLETE','execution_kind':'OWNER_ADMITTED_REAL_RUNTIME',
        'attempts':{'image':198,'pair':144,'native':288},'pair_records':rows,'git_sha':'UNIT_TEST_ONLY_NOT_REAL_DATA',
        'max_abs_native_and_projection':0.}


def test_fixed_complete_analysis_has_expected_algebra_and_denominators():
    r=a.analyze(fixed_fixture())
    assert len(r['contrasts'])==210 and len(r['interactions'])==54 and len(r['native_query_rank'])==27
    assert len(r['position_vs_geometry_identical_support'])==24
    assert all(x['canonical_iqr']==1.5 for x in r['unit_statistics'])
    assert all(abs(x['native_interaction'])<1e-12 for x in r['interactions'])
    assert all(x['n_series']==3 and x['draws']==999 for x in r['series_bootstrap'])
    assert r['coverage']['PAD_RIGHT']['min']==4 and r['model_calls_added_by_analysis']==0
    assert all(x['spearman']==pytest.approx(1) for x in r['native_query_rank'])
    assert not any(r['no_mechanism_rule_satisfied_by_series'].values())
    assert r==a.analyze(fixed_fixture())


def test_analysis_rejects_partial_mock_or_missing_pair():
    r=fixed_fixture();r['execution_kind']='NUMPY_SYNTHETIC_NOT_A_VIT_MODEL'
    with pytest.raises(ValueError):a.analyze(r)
    r=fixed_fixture();r['pair_records'].pop()
    with pytest.raises(ValueError):a.analyze(r)
