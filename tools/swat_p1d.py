"""One new auditable label contract; immutable P1c inputs and no model scoring."""
import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
import numpy as np
from tools.swat_p1c import ROOT,OUT as P1C,sha,verify_locked_inputs

OUT=ROOT/'experiments/swat_p1d'


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def write(path,value):
    with path.open('x',encoding='utf8') as f:json.dump(value,f,indent=2,sort_keys=True,allow_nan=False)


def old_snapshot():
    # All public P1c artifacts plus code/report are immutable for this slice.
    paths=[p for p in P1C.rglob('*') if p.is_file() and 'scratch' not in p.parts]
    paths += [ROOT/'tools/swat_p1c.py', ROOT/'tools/swat_stream.py',ROOT/'research/P1c_swat_data_preflight.md']
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(paths)}


def load_context():
    m=json.loads((P1C/'frozen_manifest.json').read_text())
    digest=m.pop('manifest_sha256')
    if hashlib.sha256(canonical(m)).hexdigest()!=digest:raise ValueError('P1c manifest tampered')
    parsed=verify_locked_inputs(m)
    for name,expected in m['code_sha256'].items():
        if sha(ROOT/'tools'/name)!=expected:raise ValueError('P1c code changed')
    for name,expected in m['scratch_sha256'].items():
        if sha(P1C/'scratch'/name)!=expected:raise ValueError('P1c memmap changed')
    seal=json.loads((P1C/'prelabel_seal.json').read_text())
    for name,expected in seal['files_sha256'].items():
        if sha(P1C/name)!=expected:raise ValueError('P1c seal changed')
    m['manifest_sha256']=digest
    return m,parsed


def verify_new_manifest(m):
    digest=m['manifest_sha256'];without={k:v for k,v in m.items() if k!='manifest_sha256'}
    if hashlib.sha256(canonical(without)).hexdigest()!=digest:raise ValueError('P1d manifest changed')
    if sha(OUT/'label_contract.json')!=m['contract_sha256']:raise ValueError('Label contract changed')
    for name,expected in m['code_sha256'].items():
        if sha(ROOT/'tools'/name)!=expected:raise ValueError('P1d code changed')
    if old_snapshot()!=m['p1c_artifact_sha256']:raise ValueError('Old P1c artifact/marker changed')


def freeze():
    if (OUT/'manifest.json').exists():raise FileExistsError('Frozen manifest exists')
    c,parsed=load_context()
    contract=json.loads((OUT/'label_contract.json').read_text())
    value={'contract_id':contract['id'],'contract_sha256':sha(OUT/'label_contract.json'),
      'p1c_manifest_sha256':c['manifest_sha256'],'p1c_artifact_sha256':old_snapshot(),
      'code_sha256':{name:sha(ROOT/'tools'/name) for name in ['swat_p1d.py','swat_labels_v2.py']},
      'source_sha256':c['source_sha256'],'pair':c['pair'],'scaler':c['scaler'],
      'fit_calibration_rows':c['fit_calibration_rows'],'reference_starts':c['reference_starts'],
      'calibration_starts':c['calibration_starts'],'blocks':c['blocks'],
      'timestamp_policy':c['rules']['gap_policy'],'coverage_threshold':3,'iou':.1,
      'created_unix':time.time(),'label_mapping_evaluation_performed':False}
    value['manifest_sha256']=hashlib.sha256(canonical(value)).hexdigest()
    write(OUT/'manifest.json',value);print('LOCKED',value['manifest_sha256'],flush=True)


def run():
    from tools.swat_labels_v2 import map_labels,summarize_policy,alias_ranges
    from tools.swat_stream import read_shared_strings
    m=json.loads((OUT/'manifest.json').read_text());verify_new_manifest(m)
    c,parsed=load_context()
    with (OUT/'run_started.json').open('x',encoding='utf8') as f:
        json.dump({'manifest_sha256':m['manifest_sha256'],'unix':time.time(),'one_shot':True},f)
    a=parsed['attack'];n=a['row_count']
    refs=np.load(a['label_refs_path'],mmap_mode='r')[:n]
    ts=np.load(a['timestamps_path'],mmap_mode='r')[:n]
    strings=read_shared_strings(ROOT/'experiments/swat_kaggle/inputs/SWaT_Dataset_Attack_v0.xlsx')
    if np.any(refs<0) or np.any(refs>=len(strings)):raise ValueError('Label refs out of range')
    raw=[strings[int(r)] for r in refs]
    count=sum(s.strip()=='A ttack' for s in raw)
    contract=json.loads((OUT/'label_contract.json').read_text())
    if count!=contract['expected_alias_count']:raise ValueError('Alias count differs from source-grounded contract')
    mapping={'contract_id':contract['id'],'alias_count':count,'raw_token_counts':dict(Counter(raw)),
       'raw_to_derived_mapping':{'Normal':{'main':0,'conservative':0},'Attack':{'main':1,'conservative':1},'A ttack':{'main':1,'conservative':-1}},
       'ranges':alias_ranges(raw,ts),'raw_cells_modified':False}
    write(OUT/'alias_audit.json',mapping)
    # Full grid is the original P1c grid. Block-local sampled starts are copied
    # verbatim from the frozen manifest; no new event-aligned selection.
    from tools.swat_p1c import grid
    full=grid(ts);blocks=c['blocks']
    reports={}
    for policy in ['main','conservative']:
        labels=map_labels(raw,policy)
        report=summarize_policy(labels,ts,full,blocks)
        report['half_horizon_denominators']=[]
        for lo in [0,2]:
            start,end=blocks[lo]['time_start'],blocks[lo+1]['time_end']
            mask=(ts>=start)&(ts<end)
            horizon_events=[e for e in report['events'] if e['timestamp_start']<end and e['timestamp_end_exclusive']>start]
            report['half_horizon_denominators'].append({'time_start':start,'time_end_exclusive':end,
                'raw_points':int(mask.sum()),'normal_points':int((mask&(labels==0)).sum()),
                'attack_points':int((mask&(labels==1)).sum()),'unknown_points':int((mask&(labels==-1)).sum()),
                'potential_event_ids':[e['id'] for e in horizon_events],
                'valid_event_ids':[e['id'] for e in horizon_events if not e['censored']],
                'censored_event_ids':[e['id'] for e in horizon_events if e['censored']]})
        reports[policy]=report
    for policy,report in reports.items():write(OUT/(policy+'_coverage.json'),report)
    comparisons={'coverage_sufficient':{policy:reports[policy]['coverage_sufficient'] for policy in reports},
       'full_eligible_event_ids':{policy:reports[policy]['full']['eligible_event_ids'] for policy in reports},
       'sampled_eligible_event_ids':{policy:reports[policy]['sampled']['eligible_event_ids'] for policy in reports},
       'half_eligible_event_ids':{policy:[h['eligible_event_ids'] for h in reports[policy]['halves']] for policy in reports},
       'sampled_window_accounting':{policy:{k:v for k,v in reports[policy]['sampled'].items() if 'window' in k or 'union' in k} for policy in reports}}
    comparisons['sampled_event_ids_invariant']=reports['main']['sampled']['eligible_event_ids']==reports['conservative']['sampled']['eligible_event_ids']
    comparisons['sampled_window_classes_invariant']=all(reports['main']['sampled'][k]==reports['conservative']['sampled'][k] for k in ['valid_normal_windows','valid_attack_windows','iou_ambiguous_windows','rejected_unknown_windows','rejected_context_windows'])
    snapshot_unchanged=old_snapshot()==m['p1c_artifact_sha256']
    if not snapshot_unchanged:raise ValueError('P1c changed during run')
    status='P1D_LABEL_AND_COVERAGE_PASS' if all(r['coverage_sufficient'] for r in reports.values()) else 'P1D_LABEL_VALID_COVERAGE_INCONCLUSIVE'
    write(OUT/'result.json',{'status':status,'alias_count':count,'manifest_sha256':m['manifest_sha256'],
          'comparison':comparisons,'p1c_artifacts_unchanged':True,'model_calls':0,'training_calls':0,'network_bytes':0,
          'official_parity':'UNVERIFIED','scenario_alignment':'UNVERIFIED','raw_labels_rewritten':False})
    print(status,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['freeze','run']);args=parser.parse_args()
    try:(freeze if args.phase=='freeze' else run)()
    except Exception as exc:
        failure=OUT/(args.phase+'_failure.json')
        if not failure.exists():write(failure,{'status':'P1D_LABEL_SOURCE_BLOCKED','type':type(exc).__name__,'error':str(exc),'model_calls':0})
        raise
