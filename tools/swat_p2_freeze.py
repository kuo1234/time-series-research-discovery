"""Freeze one finite case-control feasibility design, never load a model."""
import json
import hashlib
import time
from pathlib import Path
import numpy as np
from tools.swat_p1c import ROOT,OUT as P1C,sha,grid
from tools.swat_p1d import OUT as P1D,load_context,verify_new_manifest,canonical
from tools.swat_p2_cases import select_cases

OUT=ROOT/'experiments/swat_p2'


def verify_reviewed_inputs():
    import subprocess
    anchor=json.loads((OUT/'reviewed_p1d_inputs.json').read_text())
    if anchor['reviewed_commit']!='1809e4897437224725c208e56e9b5dd49d251013':raise ValueError('Wrong reviewed P1d revision')
    expected_paths={'experiments/swat_p1d/main_coverage.json','experiments/swat_p1d/conservative_coverage.json','experiments/swat_p1d/result.json'}
    if set(anchor['sha256'])!=expected_paths:raise ValueError('Reviewed input key set is incomplete')
    for name,expected in anchor['sha256'].items():
        committed=subprocess.check_output(['git','show',anchor['reviewed_commit']+':'+name],cwd=ROOT)
        if hashlib.sha256(committed).hexdigest()!=expected or sha(ROOT/name)!=expected:
            raise ValueError('P1d coverage/result differs from reviewed committed bytes')


def snapshot():
    dirs=[ROOT/'experiments'/n for n in ['swat_p1c','swat_p1d']]
    return {p.relative_to(ROOT).as_posix():sha(p) for d in dirs for p in sorted(d.rglob('*')) if p.is_file() and 'scratch' not in p.parts}


def freeze():
    with (OUT/'design_started.json').open('x',encoding='utf8') as marker:
        json.dump({'time':time.time(),'one_shot':True,'model_calls':0},marker)
    before=snapshot()
    verify_reviewed_inputs()
    p1d=json.loads((P1D/'manifest.json').read_text());verify_new_manifest(p1d)
    context,parsed=load_context()
    main=json.loads((P1D/'main_coverage.json').read_text())
    conservative=json.loads((P1D/'conservative_coverage.json').read_text())
    if json.loads((P1D/'result.json').read_text())['manifest_sha256']!=p1d['manifest_sha256']:raise ValueError('P1d identity mismatch')
    events=main['events']
    censored=set(conservative['censored_event_ids'])
    for e in events:e['censored']=e['id'] in censored
    if [(e['id'],e['start'],e['end']) for e in main['events']]!=[(e['id'],e['start'],e['end']) for e in conservative['events']]:raise ValueError('Potential event spans differ across policies')
    a=parsed['attack'];n=a['row_count'];ts=np.load(a['timestamps_path'],mmap_mode='r')[:n]
    time_bounds=[(context['blocks'][i]['time_start'],context['blocks'][i+1]['time_end']) for i in [0,2]]
    bounds=[(int(np.searchsorted(ts,a)),int(np.searchsorted(ts,b))) for a,b in time_bounds]
    result=select_cases(events,ts,grid(ts),bounds)
    cfg=json.loads((OUT/'design_config.json').read_text())
    sources={p.relative_to(ROOT).as_posix():sha(p) for p in [OUT/'design_config.json',OUT/'reviewed_p1d_inputs.json',ROOT/'research/P2_frozen_clip_pair_pilot_design.md',ROOT/'tools/run_swat_p2.ps1',P1C/'renderer_mapping.json',P1C/'frozen_manifest.json',P1D/'label_contract.json',P1D/'manifest.json',P1D/'main_coverage.json',P1D/'conservative_coverage.json']}
    status='P2_PILOT_DESIGN_READY_FOR_OWNER_APPROVAL' if result['status']=='DESIGN_FEASIBLE' else 'P2_DESIGN_NOT_FEASIBLE'
    value={'design_id':cfg['id'],'status':status,'config':cfg,'case_index':result,
       'input_sha256':sources,'old_artifact_sha256':before,
       'code_sha256':{p.name:sha(p) for p in [Path(__file__),ROOT/'tools/swat_p2_cases.py']},
       'source_sha256':context['source_sha256'],'pair':context['pair'],'scaler':context['scaler'],
       'normal_fit_calibration_rows':context['fit_calibration_rows'],
       'reference_starts':context['reference_starts'],'calibration_starts':context['calibration_starts'],
       'renderer_mapping':json.loads((P1C/'renderer_mapping.json').read_text()),
       'whole_series_label_counts':main['horizon_point_counts'],
       'attack_prevalence_main':main['horizon_point_counts']['attack']/n,
       'conservative_label_counts':conservative['horizon_point_counts'],
       'all_events':[{'id':e['id'],'raw_start':e['start'],'raw_end_exclusive':e['end'],
                     'duration_seconds':e['end']-e['start'],'censored':e['censored'],
                     'max_possible_old_iou':min(224,e['end']-e['start'])/max(224,e['end']-e['start'])} for e in events],
       'half_raw_bounds':bounds,'half_time_bounds':time_bounds,
       'cases_selected_using_GT':True,'model_scores_observed':False,'model_calls':0,
       'scenario_affected_channels':'UNVERIFIED','official_parity':'UNVERIFIED','created_unix':time.time()}
    if snapshot()!=before:raise ValueError('Old artifacts changed')
    value['manifest_sha256']=hashlib.sha256(canonical(value)).hexdigest()
    with (OUT/'manifest.json').open('x',encoding='utf8') as f:json.dump(value,f,indent=2,sort_keys=True,allow_nan=False)
    print(value['status'],value['manifest_sha256'],flush=True)


if __name__=='__main__':
    try:freeze()
    except Exception as exc:
        with (OUT/'failure.json').open('x',encoding='utf8') as f:json.dump({'status':'P2_DESIGN_NOT_FEASIBLE','error':str(exc),'model_calls':0},f,indent=2)
        raise
