"""Offline v1.1 verifier. Reuse the pinned additive reducer, replace the v1 decision."""
from collections import Counter
from hashlib import sha256
from importlib.util import module_from_spec,spec_from_file_location
from math import comb
from pathlib import Path
import csv,io,json,sys,zipfile

if not __debug__:
    raise RuntimeError('Assertions required')
ROOT=Path(__file__).resolve().parent
EXPORT=sys.argv[1:]==['--export']
LOCK='bf000856ce10f3b7692fd3d3d83bc06f1686300d9fffde5517caf629de92f024'
PARENT='69959b5e8be3f3c2d282a78eac092354a0bfd47a2291b2691d0177d3db1e1218'
RAW='2c059b59d96fae227c4f074df98814922de469480dcb974696c5d42c38ca1317'


def sha(name):
    return sha256((ROOT/name).read_bytes()).hexdigest()


def module(name,source,pin):
    assert sha(source)==pin
    spec=spec_from_file_location(name,ROOT/source)
    obj=module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def materialize(name,data):
    path=ROOT/name
    if EXPORT:
        with path.open('xb') as f:
            f.write(data)
    else:
        assert path.read_bytes()==data,name


def write(name,rows):
    text=io.StringIO()
    fields=list(dict.fromkeys(k for r in rows for k in r))
    w=csv.DictWriter(text,fieldnames=fields,lineterminator='\n',restval='0')
    w.writeheader()
    w.writerows(rows)
    materialize(name+'.csv',text.getvalue().encode())


def rows(name):
    with (ROOT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def archive():
    entries=list(ROOT.rglob('*'))
    assert not any(p.is_symlink() or p.name.startswith('.') for p in entries)
    files={p.relative_to(ROOT).as_posix() for p in entries if p.is_file()}
    sums=(ROOT/'SHA256SUMS').read_text().splitlines()
    assert len(sums)==len(files)-1
    assert {n:h for h,n in (line.split('  ') for line in sums)}=={n:sha(n) for n in files-{'SHA256SUMS'}}
    if len(sys.argv)>1:
        with zipfile.ZipFile(sys.argv[1]) as z:
            prefix=ROOT.name+'/'
            assert not z.testzip() and len(z.namelist())==len(files)
            assert set(z.namelist())=={prefix+n for n in files}
            assert all(z.read(prefix+n)==(ROOT/n).read_bytes() for n in files)
    print('Internal checksums:',len(sums))


def check_manifest():
    meta=json.loads((ROOT/'manifest.json').read_bytes())
    assert meta['scope']=='POSTHOC / EXPOSED' and meta['D']=='NOT_RUN' and meta['v1_status']=='TECHNICAL'
    assert meta['parent']==PARENT and meta['historical_requests']==960
    assert meta['historical_tokens']==33057 and meta['deployment'] is False and meta['real_only'] is True
    assert meta['old_answers']=='47782115e3d3391866b9978cd2563311f468c43a368dc0d443f2c1769f302238'
    assert meta['old_freeze']=='2b34f28995f5aa418345304315c112f8c9ca365605c7d6a21b9c9b945c443e50'
    assert meta['old_decisions']=='82d830397b31ebba2e5d847ce36a751c1635e7a670118fd0063dadfdec2da29b'
    assert meta['requests']==meta['tokens']==meta['gpu_seconds']==meta['official_changes']==0
    assert meta['locked']==LOCK and meta['post']==8157084478
    doc=meta['seal']
    assert sha256(json.dumps(doc,sort_keys=True,separators=(',',':')).encode()).hexdigest()==LOCK
    assert doc['raw']==RAW and doc['rule']=='outer-json-lf-only-v1.1'
    assert max(doc['first'],doc['second'])<=doc['utc']<meta['published']<meta['opened_utc']<meta['eval_utc']
    opened=dict(locked=LOCK,published=meta['published'],post=meta['post'],utc=meta['opened_utc'])
    assert sha256(json.dumps(opened,sort_keys=True,separators=(',',':')).encode()).hexdigest()==meta['opened']
    assert meta['review_commit']==doc['plan'] and meta['permutation_seed']==4218436 and meta['draws']==10000
    assert {k:v['public'] for k,v in meta['anonymous_checks'].items()}=={
        'history.py':'385ea358eb6d7b9bd4cb9f8ea2d2923b1a1b11bb2df9a34b16e09734dd1d4464',
        'join.py':'67759b67d6ddd0d190c388a2ecaa00f0b7810db231ef7db377918a59e2ec6d60'}
    for k,n in [('score','code/score_replay.py'),('lock_code','code/lock_replay.py'),('protocol','protocol.md'),
                ('gate','code/rel4_h_review/gate.py'),('script','code/rel4_h_review/replay.py'),
                ('pilot','code/rel4_proposal_followup/pilot.py'),('nulls','code/rel4_proposal_followup/nulls.py'),
                ('controls','code/relation_v4_position_review/controls.py')]:
        assert sha(n)==doc[k]
    for name,pin in doc['dependencies'].items():
        public=meta['anonymous_checks'].get(name+'.py')
        if public:
            assert public['original']==pin
            pin=public['public']
        assert sha('code/v1/'+name+'.py')==pin
    assert meta['source']==sha('source.csv') and meta['null_input']==sha('null_input.csv')
    assert sha('format_v1.csv')=='3b68a72ea96d300820d1d0cdbd0cc9c528c25158ecb06d20609ee946f4152a4f'
    assert sha('responses_summary_v1.csv')=='da696de8bb504fc6d66c9cc0f9b169571d744a9443fdfaa4e92bf9be43b11bf7'
    assert sha('calibration_v1.csv')=='e75d374dadfc7e05c6d70cebbee0d579922aa66dbd633594bae57cfe5a49ecba'
    costs=rows('cost')
    for field,n in [('historical_requests',960),('historical_input_tokens',836160),('historical_output_tokens',33057),
                    ('requests',0),('input_tokens',0),('output_tokens',0),('retry',0),('gpu_seconds',0)]:
        assert all(int(r[field])>=0 for r in costs) and sum(int(r[field]) for r in costs)==n
    return meta


def check_chance(mk,methods):
    groups={}
    for r in rows('null_input'):
        if r['method']=='uniform':
            k,m=map(int,r['group'].split('_'))
            groups[m,k]=(int(r['n']),int(r['hits']))
    assert groups=={(r['m'],r['k']):(r['windows'],r['both_M']) for r in mk if r['panel']=='H33' and r['windows']}
    assert sum(m*n for (m,k),(n,_) in groups.items())==84
    assert [sum(min(m,d)*n for (m,k),(n,_) in groups.items()) for d in (1,2)]==[52,68]
    # A second calculation using integer multiplicities, independent of floating convolution.
    for method in methods:
        name=method['method']
        if name=='permute':
            continue
        polynomial=[1]
        for r in rows('null_input'):
            if r['method']!=name:
                continue
            weights=list(map(int,r['group'].split('_')))
            if name=='uniform':
                k,m=weights
                weights=[comb(m,i)*comb(61-m,k-i) for i in range(k+1)]
            for _ in range(int(r['n'])):
                new=[0]*(len(polynomial)+len(weights)-1)
                for i,w in enumerate(weights):
                    for j,n in enumerate(polynomial):
                        new[i+j]+=n*w
                polynomial=new
        assert abs(sum(polynomial[method['actual']:])/sum(polynomial)-method['tail'])<1e-12
        assert abs(sum(i*n for i,n in enumerate(polynomial))/sum(polynomial)-method['expected'])<1e-12


def compute():
    gate=module('pinned_gate','code/rel4_h_review/gate.py','e376ef7c6247e967cb6528fd10de94fd2af2f9beb9c1d4f01a33b012aad458ab')
    reducer=module('original_reducer','code/v1/verify_public.py','84f5a22d40eaf9e7c56c6c55bbbb67a98b6760c0411f1fe79f813c81e0875ccf')
    # The v1 export path checks all additive tables without locking results to 960 invalid.
    # Capture its output in memory, including in read-only verification. Discard its adoption verdict.
    out={}
    reducer.ROOT,reducer.EXPORT,reducer.H=ROOT,True,True
    reducer.PANELS={'H33':33,'B39':39}
    reducer.write=lambda name,data: out.update({name:data})
    reducer.compute()
    old_gate=out.pop('gate')
    def index(name):
        return {(r['panel'],r['arm']):r for r in out[name]}
    before={(r['panel'],r['arm']):r for r in rows('format_v1')}
    fmt=index('format')
    assert len(before)==len(fmt)==8 and before.keys()==fmt.keys()
    for key,r in fmt.items():
        n=r['sent']
        assert n==int(before[key]['sent'])==int(before[key]['invalid'])==r['v1_invalid']==r['json_fence']==r['stop']
        assert r['unwrapped']==r['valid']==n-r['outer_mismatch']-r['inner_invalid']
        assert r['invalid']+r['valid']==n and not r['truncated']
        for col in ('sent','valid','invalid','points','none','uncertain'):
            assert r[col]==index('responses_summary')[key][col]
    assert [sum(r[k] for r in out['responses_summary']) for k in ('sent','input_tokens','output_tokens')]==[960,836160,33057]
    for name,h in [('fixed','36b23ba0bdb5f8fa5aa285c09ec91829456e0b6dcd753ec26edc897b5e9b2f62'),
                   ('sample','8b927385e84dfe94d1fe0219380b4d33b101d9dec16587e586bb19b1290c842f'),
                   ('views','95d28c60837e879287f6eb2f40ee5932575c80cd082ebf6d7548306b8ce9248f')]:
        if not EXPORT:
            assert sha(name+'.csv')==h
    for r in out['mk']:
        r['m'],r['k']=map(int,r['arm'].split('_'))
        assert r['m']*r['windows']==r['targets'] and r['k']*r['windows']==r['points']
        assert r['both_M']==r['first_M']+r['second_M']<=min(r['targets'],r['points'])
        assert r['double_M']+r['rescue']==r['second_M']
        for side in ('forward','reverse'):
            assert r[side+'_M']==r[side+'_only_M']+r['both_M']
    check_chance(out['mk'],out['null'])
    out['ranks']=[]
    out['rates']=[]
    for p,n in reducer.PANELS.items():
        total=Counter()
        for row in out['mk']:
            if row['panel']==p:
                total.update({k:v for k,v in row.items() if k not in ('panel','arm','n','m','k')})
        assert total['windows']==n*5
        cons=index('consensus')[p,'main']
        assert total['valid']==cons['valid'] and total['targets']==cons['targets']
        assert [sum(r['windows'] for r in out['mk'] if r['panel']==p and r['k']==j)
                for j in range(3)]==[cons[key] for key in ('zero','one','two')]
        assert total['points']==cons['one']+2*cons['two'] and cons['active']==cons['one']+cons['two']
        assert (total['forward_only_M'],total['reverse_only_M'])==(cons['only_forward_M'],cons['only_reverse_M'])
        for a,key in [('forward','forward_M'),('reverse','reverse_M'),('model','both_M')]:
            assert total[key]==index('supply')[p,a]['M']
        for key in ('first_M','second_M','points'):
            assert total[key]==index('supply')[p,'model'][key]
        out['ranks'].append(dict(panel=p,**total))
        for side in ('forward','reverse','both'):
            overall=index('calibration')[p,side]
            assert 0<=overall['exact']<=overall['valid']<=overall['tasks']==60
            if side!='both':
                assert overall['valid']==fmt[p,'read_'+side]['valid']
                assert index('calibration')[p,'both']['exact']<=overall['exact']
                assert sum(overall[k] for k in ('exact','off1','off2','multiple','uncertain'))<=60
            for area in ('edge','center','inside'):
                r=index('calibration').get((p,side+'_'+area),Counter())
                out['rates'].append(dict(panel=p,arm=side,area=area,tasks=r['tasks'],exact=r['exact'],
                                         rate=reducer.number(r['exact']/r['tasks']) if r['tasks'] else 'NA'))
            for key in ('tasks','exact'):
                assert sum(z[key] for z in out['rates'] if z['panel']==p and z['arm']==side)==index('calibration')[p,side][key]
        for mode in ('all','weighted','distinct'):
            cells=[index('duplicate_sensitivity')[p,mode+'/'+k] for k in ('empty','covered','fresh')]
            assert sum(z['windows'] for z in cells)==5*n-int(mode!='all' and p=='B39')
            for z in cells:
                assert z['active']<=z['windows'] and z['points']<=2*z['active']
                z['rate']=reducer.number(z['active']/z['windows']) if z['windows'] else 'NA'
        for kind in ('empty','fresh','covered'):
            z=index('duplicate_sensitivity')[p,'all/'+kind]
            assert all(z[k]==index('empty')[p,'model/'+kind][k] for k in ('windows','active','normal','points'))
            for arm in reducer.ORDER:
                peer=index('empty')[p,'same_'+arm+'/'+kind]
                assert all(z[k]==peer[k] for k in ('windows','active','points'))
    for r in out['adoption']:
        p,a=r['panel'],r['arm']
        x=index('paid')[p,a]
        assert r['rejected_products']>=0 and r['legal']>=r['n']
        assert r['net']==x['gain_single']-x['loss_single']
        assert x['changed']+r['unchanged']==r['n'] and r['fallback']<=r['unchanged']
        assert r['zero']+r['no_donor']+r['selected']==5*r['n']
        assert all(x[k]-index('paid')[p,'O'][k]==x['gain_'+k]-x['loss_'+k] for k in ('single','short2','long'))
        assert all(index('dense')[p,a][k]==index('guard')[p,a][k] for k in ('dense_loss','union_loss','edge_loss'))
        guard=index('guard')[p,a]
        assert guard['lost_paid']==sum(guard['lost_'+k] for k in ('single','short2','long'))
        assert max(guard['guard_loss'],guard['repeat_up'],guard['normal_up'])<=guard['unsafe']<=r['n']
        assert guard['unsafe']<=guard['guard_loss']+guard['repeat_up']+guard['normal_up']
        assert all(r[label+'_feasible']+r[label+'_infeasible']==r['n'] for label in ('donor','reselect'))
    for name,data in out.items():
        write(name,data)
    result=gate.review(ROOT)
    assert not result['deployment']
    status='TECHNICAL' if not result['technical_pass'] else 'RESEARCH_ONLY' if result['all_research_checks'] else 'STOP'
    for r in old_gate:
        main=r['panel']=='H33'
        assert r['safe']==result['h33_safe' if main else 'b39_safe']
        assert r['technical']==result['technical_pass'] and r['proposal']==result['proposal']
        if main:
            assert r['gain']==result['h33_gain']
        r.update(gain=int(result['h33_gain']) if main else 'NA',adopt=int(result['protected_gain']),
                 joint=int(result['all_research_checks']),status=status)
    write('gate',old_gate)
    materialize('joint_gate.json',(json.dumps(result,sort_keys=True)+'\n').encode())
    print('Old invalid / unwrapped / new valid:',960,sum(r['unwrapped'] for r in fmt.values()),sum(r['valid'] for r in fmt.values()))
    print(status,json.dumps(result,sort_keys=True))
    return status


if __name__=='__main__':
    if not EXPORT:
        archive()
        meta=check_manifest()
    status=compute()
    if not EXPORT:
        assert meta['status']==status
