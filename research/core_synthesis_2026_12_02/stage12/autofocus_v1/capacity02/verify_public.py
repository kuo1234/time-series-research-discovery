"""Validate only data, never execute code from the input archive. Python >=3.10."""
import sys, csv, hashlib, io, json, zipfile, stat
from pathlib import Path
if not __debug__:raise RuntimeError('assertions required')
ROOT=Path(__file__).resolve().parent
TABLES={'capacity':'endpoint','actual':'arm','edges':'graph','gaps':'family','hist':'','retention':'family solution','checks':'check','inventory':'input_kind','readout_loo':'contrast','certificates':'scenario solution','capacity_retention':'scenario solution baseline'}
ALLOW=set('README.md REPORT.md SHA256SUMS manifest.json tests.json config.json src/proof.py src/independent.py src/retention.py src/loo.py tests/check.py tests/enum_cases.py tests/corrupt.py verify_public.py'.split())|{t+'.csv' for t in TABLES}
# Canonical, sorted aggregates (including column names). These anchors authenticate
# the expected schema and evidence state even when a manifest is regenerated.
PINS={'README.md': '4b94c14ba7092d81416a474da9f1f7421071ce5eb57b4142a7f2c2e6df127e24', 'REPORT.md': '64a384b8e199c210b25dfa4272ad607ffb0e8564e810ccecaff972d0cbb8b1a9', 'actual.csv': '145ce82093921b5d390e0eab280360492737b63c97d575abc0d49682ac77849c', 'capacity.csv': '70ed159fa10f4753bdfa9f38a8329ba1a52f31adff35cf92456f13402f23a56a', 'capacity_retention.csv': '7ae0d430a6432dbe6673aae2e97bd00287ca5278eed5a1d285868dfcf1a2fe29', 'certificates.csv': '62450e3bc0a5d998ef7b3cef78b1c8f34c0e71d9f0cb47c05c20c44932d043bf', 'checks.csv': '90d2261acab1af120bd94d34784dbe57f402b9ca6c0f487a25c1be4c202aebea', 'config.json': '8be67c58d9b2291f93ad6c0ce8f15533b872dbebe6ff377f63eddce742884aa0', 'edges.csv': '4073a292ec60915518f1ea1237264951d7b3c577acc0a74e89b121f13bd80912', 'gaps.csv': '29254bae50bc1e38dbb7ee954c90ade570255e939d0680fc936412ef3868f8b8', 'hist.csv': '4988ab3fd256e179f7c60587fd460d62a59312addf3d64959a1a1f62350efb55', 'inventory.csv': 'cf070816b7e870c572e43f90fbd556071b35107b22cce59cfa51965efd308a38', 'manifest.json': '102dd71c718ae4ef721f0bb309a2903114406760cc6c72fc1b2508db7ec648ff', 'readout_loo.csv': 'a34797f406577e85144daf7d5c8fa59cb378878aa67c568614fa06c39a3587d3', 'retention.csv': '635173ee37fff7e93800efc47f2891352b4a96fd495b2820a41a598ea24ca625', 'tests.json': '727edfd926600951970ff3eff72e87d3492ca1c8cc7ae16ff7ac4078f77695e7'}
def digest(b):return hashlib.sha256(b).hexdigest()
def read_zip(buf):
    with zipfile.ZipFile(io.BytesIO(buf)) as z:
        assert set(z.namelist())==ALLOW and len(z.namelist())==len(ALLOW)
        assert all(i.file_size<500000 and not stat.S_ISLNK(i.external_attr>>16) for i in z.infolist())
        return {k:z.read(k) for k in ALLOW}
def sums(d):return ''.join(digest(d[k])+'  '+k+'\n' for k in sorted(d) if k!='SHA256SUMS').encode()
def check(d):
    assert set(d)==ALLOW and d['SHA256SUMS']==sums(d)
    for k in ALLOW:
        if k.endswith('.py'):assert d[k]==(ROOT/k).read_bytes()
    for k in ['manifest.json','config.json','tests.json','README.md','REPORT.md']:assert digest(d[k])==PINS[k]
    meta=json.loads(d['manifest.json']);assert (meta['mapping'],meta['status'])==('E6_JOINED','PASS')
    data={}
    for table,cols in TABLES.items():
        f=table+'.csv';rows=list(csv.reader(io.StringIO(d[f].decode())));head=rows.pop(0)
        assert len(head)==len(set(head));index={}
        for row in rows:
            assert len(row)==len(head);r=dict(zip(head,row));key=tuple(r[c] for c in ['panel']+cols.split())
            assert key not in index;index[key]=r
        assert digest(json.dumps([head,sorted(rows)]).encode())==PINS[f]
        data[table]=index
    for p,n,g,old,hist,limit in [('U350',350,23,(425,712,610,425,465),(453,254,190,1005),[(415,440),(607,735),(471,647),(425,428),(465,469),(425,426),(465,465)]),('U279',279,21,(380,657,567,396,435),(354,209,164,963),[(370,395),(557,680),(440,597),(396,399),(435,439),(396,397),(435,435)])]:
        def get(tab,*keys):return data[tab][(p,*keys)]
        def nums(tab,*keys):return {k:int(v) for k,v in get(tab,*keys).items() if v.lstrip('-').isdigit()}
        for col,display in zip(['both_keep','both_clip'],['+1.470','+2.103'] if n==350 else ['+1.434','+1.819']):
            r=get('readout_loo',col);a=float(r['local_min_pp']);b=float(r['summary_pp'])
            assert r['receipt_status']=='VERIFIED' and int(r['files'])==n and int(r['folds_checked'])==int(r['sources'])==int(r['folds_expected'])==g
            assert abs(a-b)==float(r['abs_error_pp'])<1e-11 and format(a,'+.3f')==display==r['display_pp']
        box=nums('edges','BOX');K=box['slots'];assert box['edges']==box['witnessed_edges']+box['unwitnessed_edges']
        assert tuple(nums('hist')['K'+str(i)] for i in range(1,5))==hist and sum(hist)==box['boxes'] and sum((i+1)*x for i,x in enumerate(hist))==K
        vals=[]
        for e in ['U1','UK','Ulock','Umove_A','Umove_B','Ukeep_A','Ukeep_B','Ukeep_plus_A','Ukeep_plus_B']:
            r=nums('capacity',e);assert r['expected_files']==r['exact_files']==n and r['short_solved']==r['short_total'] and r['lower']==r['upper']==r['exact_total']==r['exact_sum_solved'];vals.append(r['lower'])
        assert tuple(vals[:5])==old and vals[3:5]==vals[5:7]==vals[7:9] and all(l<=x<=h for x,(l,h) in zip(vals,limit))
        for arm in 'ABCD':
            r=nums('actual',arm);assert r['empty_boxes']==box['zero_degree_left'] and sum(r[a] for a in ['normal_peaks','duplicate_peaks','short_hits','long_hits'])==K==r['total_slots']
        for i,fn in enumerate(['DONLY','L4']):
            g0=nums('gaps',fn);a=nums('actual','CD'[i]);seq=[a['short_total'],a['coverage'],vals[1],vals[2],vals[3+i],vals[5+i],a['short_hits']]
            assert [u-v for u,v in zip(seq,seq[1:])]==[g0[c] for c in 'outside quota lock domains protection selection'.split()] and seq[0]-seq[-1]==g0['missed']
            for s in ['actual','keep','plus']:
                r=nums('retention',fn,s);assert r['old_long']==r['kept_long'] and not r['lost_long'] and r['short_hits']==r['kept_short']+r['new_short']==r['base_short']-r['lost_short']+r['new_short']
        for (panel,sc,sol),row in data['certificates'].items():
            if panel!=p:continue
            z=nums('certificates',sc,sol);assert z['exact']+z['infeasible']==n and z['exact']==z['replay_checked']==z['required_feasible'] and not any(z[i] for i in ['invalid','missing','bounded','hall_failed','flow_cut_mismatch','replay_failed','protection_failed'])
            for base in ['RAW','LOCK2','UNION']:
                r=nums('capacity_retention',sc,sol,base)
                if sc=='AC_ALL':
                    assert z['infeasible']==z['hall_checked']==z['deficiency']==1 and row['attainable']=='NO' and not r;continue
                assert row['optimal']==row['attainable']=='YES' and z['upper']==z['lower']==r['after_short'] and not r['missing_required_short']+r['missing_required_long']
                assert r['after_short']+r['after_long']+r['normal_peaks']+r['duplicate_peaks']==K==r['total_slots']
                for q in ['short','long']:
                    assert r['before_'+q]==r['kept_'+q]+r['lost_'+q] and r['after_'+q]==r['kept_'+q]+r['new_'+q]
                if base=='LOCK2':
                    assert r['new_short']==r['recovered_raw']+r['novel_vs_union'] and not r['lost_short']
                    if sc!='Ukeep_plus_A':assert not r['lost_long']
                    if sc.startswith(('D','BD')):assert (r['new_short'],r['recovered_raw'],r['novel_vs_union'])==(16,4,12)
                if sol=='minimum_moves':assert r['moved_slots']==16 and not r['lost_long']+r['lost_short']
        for t in ['checks','inventory']:
            for key,r in data[t].items():
                if key[0]==p:assert r.get('checked',r.get('expected'))==r.get('passed',r.get('verified')) and r.get('failed','0')==r.get('missing','0')=='0'
if __name__=='__main__':
    if len(sys.argv)==3:
        buf=Path(sys.argv[1]).read_bytes();assert digest(buf)==Path(sys.argv[2]).read_text().split()[0];files=read_zip(buf)
    else:
        assert len(sys.argv)==1
        assert not any(p.is_symlink() for p in ROOT.rglob('*'))
        files={p.relative_to(ROOT).as_posix():p.read_bytes() for p in ROOT.rglob('*') if p.is_file()}
    check(files);print('PASS: published aggregates and evidence states. No private optimum or label replay.')
