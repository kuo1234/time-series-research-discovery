"""Read-only deterministic summaries of a completed fixed GX pilot; no model imports."""
from __future__ import annotations
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
from .. import p2_readiness as plan


def ranks(values):
    x=np.asarray(values,dtype=float);order=np.argsort(x,kind='stable');out=np.empty(len(x),float)
    i=0
    while i<len(x):
        j=i+1
        while j<len(x) and x[order[j]]==x[order[i]]:j+=1
        out[order[i:j]]=(i+j-1)/2+1;i=j
    return out


def rank_metrics(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float)
    if a.shape!=b.shape or a.ndim!=1 or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('rank inputs')
    ra,rb=ranks(a),ranks(b);aa=ra-ra.mean();bb=rb-rb.mean()
    d=float(np.linalg.norm(aa)*np.linalg.norm(bb))
    concord=discord=tiea=tieb=0
    for i,j in itertools.combinations(range(len(a)),2):
        x=np.sign(a[i]-a[j]);y=np.sign(b[i]-b[j])
        if x==0 and y==0:continue
        if x==0:tiea+=1
        elif y==0:tieb+=1
        elif x==y:concord+=1
        else:discord+=1
    den=float(np.sqrt((concord+discord+tiea)*(concord+discord+tieb)))
    return {'n':len(a),'spearman':float(aa@bb/d) if d else None,
        'kendall_tau_b':(concord-discord)/den if den else None,
        'undefined_reason':None if d and den else 'CONSTANT_OR_INSUFFICIENT_RANK_SUPPORT'}


def common_vectors(rows):
    if not rows:raise ValueError('no paired rows')
    tables=[]
    for row in rows:
        ids=row['source_indices'];values=row['projected_scores']
        if len(ids)!=28 or len(values)!=28 or len(set(ids))!=28:raise ValueError('source projector contract')
        table={int(i):float(v) for i,v in zip(ids,values) if v is not None}
        if not all(np.isfinite(v) for v in table.values()):raise ValueError('nonfinite supported score')
        tables.append(table)
    common=sorted(set.intersection(*(set(t) for t in tables)))
    return common,[np.array([t[i] for i in common]) for t in tables]


def paired(a,b,iqr):
    common,v=common_vectors([a,b])
    result={'common_time_count':len(common),'planned_time_count':28,
        'support_fraction':len(common)/28,'status':'COMPARABLE' if common else 'NOT_COMPARABLE'}
    if not common:return result
    delta=v[1]-v[0];mad=float(np.mean(np.abs(delta)))
    result.update(mean_abs_paired_difference=mad,mean_signed_paired_difference=float(delta.mean()),
        native_median_difference=float(b['native_median']-a['native_median']),
        normalized_mean_abs_difference=mad/iqr if iqr>0 else None,
        normalization_status='DEFINED' if iqr>0 else 'UNDEFINED_CANONICAL_IQR_ZERO',
        time_rank=rank_metrics(*v),common_support_sha256=plan.digest_bytes(np.asarray(common,dtype='<i8').tobytes()))
    return result


def analyze(result):
    if result.get('status')!='BOUNDED_LABEL_FREE_SCORING_COMPLETE' or result.get('execution_kind')!='OWNER_ADMITTED_REAL_RUNTIME':raise ValueError('completed real pilot required')
    if result['attempts']!={'image':198,'pair':144,'native':288}:raise ValueError('incomplete paid matrix')
    rows=result['pair_records'];matrix=plan.build_matrix()
    if len(rows)!=144 or {r['id'] for r in rows}!={r['id'] for r in matrix['scoring_pairs']}:raise ValueError('matrix identity differs')
    if any(r['max_abs']>1e-6 or not r['native_before_gx'] or not all(c['pass'] for c in r['checks'].values()) for r in rows):raise ValueError('native parity incomplete')
    lookup={r['id']:r for r in rows};contrasts=[];interactions=[];rankrows=[];unitrows=[];position_comparisons=[]
    G=('FULL','PAD_CENTER','PARTIAL_CENTER')
    for unit in plan.SERIES:
        def get(q,g,m,s='FORWARD'):
            return lookup[f'{unit}/query{q}/{g}/{s}=>{unit}/M12/{m}']
        canonical=np.array([get(q,'FULL','FULL')['native_median'] for q in range(4)])
        q25,q75=np.percentile(canonical,[25,75]);iqr=float(q75-q25)
        unitrows.append({'unit':unit,'canonical_native_medians':canonical.tolist(),'canonical_iqr':iqr,
            'canonical_median':float(np.median(canonical)),'canonical_p95':float(np.percentile(canonical,95)),
            'n_queries':4,'normalization_status':'DEFINED' if iqr>0 else 'UNDEFINED_CANONICAL_IQR_ZERO'})
        def add(q,family,g0,m0,g1,m1,s='FORWARD'):
            a,b=get(q,g0,m0),get(q,g1,m1,s)
            item=paired(a,b,iqr);item.update(unit=unit,query_index=q,family=family,
                base_query_geometry=g0,base_reference_geometry=m0,query_geometry=g1,reference_geometry=m1,
                intervention=s,base_pair=a['id'],changed_pair=b['id'])
            contrasts.append(item)
        def interaction(q,family,g,m):
            cells=[get(q,'FULL','FULL'),get(q,g,'FULL'),get(q,'FULL',m),get(q,g,m)] if family=='G_M' else [get(q,'PAD_CENTER','PAD_CENTER'),get(q,'TRUE_CONTEXT','PAD_CENTER'),get(q,'PAD_CENTER','TRUE_CONTEXT'),get(q,'TRUE_CONTEXT','TRUE_CONTEXT')]
            common,v=common_vectors(cells)
            native=float(cells[3]['native_median']-cells[1]['native_median']-cells[2]['native_median']+cells[0]['native_median'])
            signed=float(np.mean(v[3]-v[1]-v[2]+v[0])) if common else None
            interactions.append({'unit':unit,'query_index':q,'family':family,'query_geometry':g,'reference_geometry':m,
                'common_time_count':len(common),'status':'COMPARABLE' if common else 'NOT_COMPARABLE',
                'native_interaction':native,'common_support_mean_signed_interaction':signed,
                'normalized_common_support_interaction':signed/iqr if signed is not None and iqr>0 else None})
        for q in range(4):
            for g in G[1:]:
                for m in G:add(q,'QUERY_GEOMETRY','FULL',m,g,m)
            for g in G:
                for m in G[1:]:add(q,'REFERENCE_GEOMETRY',g,'FULL',g,m)
            for g in G[1:]:add(q,'MATCHED_DIAGONAL','FULL','FULL',g,g)
            for g in G[1:]:
                for m in G[1:]:interaction(q,'G_M',g,m)
        for g in G:
            for m in G:
                scores=np.array([get(q,g,m)['native_median'] for q in range(4)])
                topa=set(sorted(range(4),key=lambda i:(-canonical[i],i))[:2]);topb=set(sorted(range(4),key=lambda i:(-scores[i],i))[:2])
                rankrows.append(dict(rank_metrics(canonical,scores),unit=unit,query_geometry=g,reference_geometry=m,
                    top2_jaccard=len(topa&topb)/len(topa|topb),tie_break='ascending fixed query ID',
                    median_exceedances=int((scores>np.median(canonical)).sum()),p95_exceedances=int((scores>np.percentile(canonical,95)).sum()),
                    threshold_denominator=4,thresholds_descriptive_not_false_positive_rates=True))
        for side in ('PAD_LEFT','PAD_RIGHT'):
            for m in ('FULL','PAD_CENTER'):
                add(0,'POSITION_NEGATIVE_CONTROL','PAD_CENTER',m,side,m)
                for g in ('FULL','PARTIAL_CENTER'):
                    common,v=common_vectors([get(0,'PAD_CENTER',m),get(0,side,m),get(0,g,m)])
                    pos=float(np.mean(np.abs(v[1]-v[0]))) if common else None
                    geom=float(np.mean(np.abs(v[2]-v[0]))) if common else None
                    position_comparisons.append({'unit':unit,'reference_geometry':m,'position':side,'comparison_geometry':g,
                        'common_time_count':len(common),'status':'COMPARABLE' if common else 'NOT_COMPARABLE',
                        'position_mean_abs':pos,'geometry_mean_abs':geom,
                        'position_to_geometry_ratio':pos/geom if geom is not None and geom>0 else None})
        for q in (0,3):
            add(q,'FULL_REVERSAL_CONTROL','FULL','FULL','FULL','FULL','REVERSED')
            for m in ('PAD_CENTER','TRUE_CONTEXT'):add(q,'CONTEXT_QUERY_SEAM_INTERVENTION','PAD_CENTER',m,'TRUE_CONTEXT',m)
            for g in ('PAD_CENTER','TRUE_CONTEXT'):add(q,'CONTEXT_REFERENCE_SEAM_INTERVENTION',g,'PAD_CENTER',g,'TRUE_CONTEXT')
            interaction(q,'CONTEXT','TRUE_CONTEXT','TRUE_CONTEXT')
    # Whole-series resampling only: queries/timepoints/tokens are not replicates.
    bootstrap=[];rng=np.random.default_rng(35)
    keys=sorted({(r['family'],r['query_geometry'],r['reference_geometry']) for r in contrasts})
    for key in keys:
        selected=[r for r in contrasts if (r['family'],r['query_geometry'],r['reference_geometry'])==key]
        units={u:[r['mean_abs_paired_difference'] for r in selected if r['unit']==u and r['status']=='COMPARABLE'] for u in plan.SERIES}
        means=[float(np.mean(v)) for v in units.values() if v]
        draws=np.mean(rng.choice(means,size=(999,len(means)),replace=True),axis=1) if len(means)==3 else None
        bootstrap.append({'family':key[0],'query_geometry':key[1],'reference_geometry':key[2],
            'n_series':len(means),'series_means':{u:float(np.mean(v)) if v else None for u,v in units.items()},
            'mean':float(np.mean(means)) if means else None,'percentile_95':np.percentile(draws,[2.5,97.5]).tolist() if draws is not None else None,
            'draws':999,'seed':35,'status':'DESCRIPTIVE_THREE_EXPLORATORY_SERIES' if draws is not None else 'NOT_ESTIMABLE'})
    coverage={}
    for row in rows:
        g=row['query'].split('/')[2];coverage.setdefault(g,[]).append(row['observed_time_count'])
    primary=[r for r in contrasts if r['family']=='QUERY_GEOMETRY']
    norm=[r['normalized_mean_abs_difference'] for r in primary]
    rank_unchanged=all(r['spearman'] is not None and abs(r['spearman']-1)<=1e-12 and r['top2_jaccard']==1 for r in rankrows)
    unit_floor={}
    for unit in plan.SERIES:
        values=[r['normalized_mean_abs_difference'] for r in primary if r['unit']==unit]
        rr=[r for r in rankrows if r['unit']==unit]
        unit_floor[unit]=all(v is not None for v in values) and float(np.median(values))<=.05 and all(
            r['spearman'] is not None and abs(r['spearman']-1)<=1e-12 and r['top2_jaccard']==1 for r in rr)
    floor=all(unit_floor.values())
    return {'schema':'o1-gx-real-pilot-paired-analysis-v1','source_git_sha':result['git_sha'],
        'status':'GX_NO_MECHANISM_FOR_FIXED_INTERVENTIONS' if floor else 'GEOMETRY_REFERENCE_SENSITIVITY_OBSERVED_OR_UNIDENTIFIABLE',
        'exploratory':True,'n_series':3,'n_gm_queries_per_series':4,'native_max_abs':result['max_abs_native_and_projection'],
        'unit_statistics':unitrows,'contrasts':contrasts,'interactions':interactions,'native_query_rank':rankrows,
        'position_vs_geometry_identical_support':position_comparisons,
        'series_bootstrap':bootstrap,'coverage':{g:{'min':min(v),'max':max(v),'planned':28,'pair_count':len(v)} for g,v in coverage.items()},
        'primary_normalized_median':float(np.median(norm)) if all(x is not None for x in norm) else None,
        'all_native_query_ranks_and_top2_unchanged':rank_unchanged,'feature_roi_drift':'NOT_COMPARABLE_ALIGNMENT_NOT_ADMITTED',
        'no_mechanism_rule_satisfied_by_series':unit_floor,
        'feature_full_canvas_cka':'NOT_ASSESSED_FEATURES_NOT_EXPORTED','anomaly_quality':'NOT_ASSESSED_NO_GT',
        'shape_geometry_interaction':'NOT_ASSESSED_FULL_ONLY_REVERSAL','unique_shape_geometry_percentages':'NOT_IDENTIFIABLE',
        'context_limitation':'COMPOSITE240 seam intervention; not natural context causality','model_calls_added_by_analysis':0}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('result',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    result=analyze(json.loads(a.result.read_text()))
    with a.out.open('x') as out:out.write(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ('status','n_series','native_max_abs','primary_normalized_median')}))


if __name__=='__main__':main()
