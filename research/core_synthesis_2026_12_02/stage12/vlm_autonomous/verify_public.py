"""Standalone offline source reducer for either archive. Requires NumPy only."""
from collections import defaultdict,Counter
from pathlib import Path
from hashlib import sha256
from math import comb,isclose
import csv,io,json,sys,zipfile
import numpy as np

if not __debug__:
    raise RuntimeError('Assertions required')
ROOT=Path(__file__).resolve().parent
EXPORT=sys.argv[1:]==['--export']
H=(ROOT/'null_input.csv').is_file()
PANELS={'H33':33,'B39':39} if H else dict(All870=870,Tuning48=48,Full822=822,U350=350,New472=472,New248=248,Distinct=805)
ORDER=('V','ink','local','L','radius','uniform','separated')


def archive():
    entries=list(ROOT.rglob('*'))
    assert all(not p.is_symlink() and not p.name.startswith('.') for p in entries)
    files={p.relative_to(ROOT).as_posix():p.read_bytes() for p in entries if p.is_file()}
    names=set()
    for line in files['SHA256SUMS'].decode().splitlines():
        h,n=line.split('  ')
        assert n not in names and sha256(files[n]).hexdigest()==h
        names.add(n)
    assert names==files.keys()-{'SHA256SUMS'}
    if len(sys.argv)>1:
        with zipfile.ZipFile(sys.argv[1]) as z:
            prefix=ROOT.name+'/'
            assert not z.testzip() and len(z.namelist())==len(set(z.namelist()))
            assert {n for n in z.namelist() if not n.endswith('/')}=={prefix+n for n in files}
            assert all(n in (prefix,prefix+'code/') for n in z.namelist() if n.endswith('/'))
            assert all(z.read(prefix+n)==b for n,b in files.items())
    meta=json.loads(files['manifest.json'])
    assert set(meta['anonymous_checks'])=={'history.py','join.py'}
    for n,v in meta['anonymous_checks'].items():
        assert sha256(files['code/'+n]).hexdigest()==v['public']
    assert meta['anonymous_checks']['history.py']['original']=='71f31d3c548b8cf31d16ebac57900e93dfb49a6b54de638ff4864120710405ec'
    assert meta['source']==sha256(files['source.csv']).hexdigest()
    assert meta['D']=='NOT_RUN' and meta['seen'] and meta['official_changes']==0
    assert meta['requests']==(960 if H else 0)
    costs=list(csv.DictReader(io.StringIO(files['cost.csv'].decode())))
    assert sum(int(r['requests']) for r in costs)==meta['requests']
    assert all(not int(r['retry']) for r in costs)
    if H:
        assert meta['null_input']==sha256(files['null_input.csv']).hexdigest()
        assert meta['source']=='4ec7efe0abb1550063270dda604220237e19b51c8a75a7c80ff67ec07ef09b4a'
        assert meta['format_sha256']==sha256(files['format.csv']).hexdigest()
        assert meta['answers']=='47782115e3d3391866b9978cd2563311f468c43a368dc0d443f2c1769f302238'
        assert meta['raw']=='2c059b59d96fae227c4f074df98814922de469480dcb974696c5d42c38ca1317'
        assert meta['decisions']=='82d830397b31ebba2e5d847ce36a751c1635e7a670118fd0063dadfdec2da29b'
        assert meta['freeze_utc']<meta['start']<=meta['end']<meta['sealed_utc']<meta['posted_utc']<meta['open_utc']<meta['eval_utc']
        assert meta['model']['revision']=='4d35041fcd017a5608bd83bb65388757919d029c'
        assert meta['model']['seed']==4218429 and meta['model']['max_tokens']==96
        assert meta['model']['temperature']==0 and meta['model']['top_p']==1 and not meta['model']['thinking']
        assert meta['requests']==meta['unique_ids']==960 and meta['payloads']==958
        assert meta['tokens']==sum(int(r['output_tokens']) for r in costs)<=92160
        assert meta['last_find']<=meta['first_cal']
        assert meta['freeze']=='2b34f28995f5aa418345304315c112f8c9ca365605c7d6a21b9c9b945c443e50'
        assert meta['post']==8154585476 and meta['status']=='TECHNICAL'
        for n,h in meta['blind_code'].items():
            if n=='history.py':
                assert h==meta['anonymous_checks'][n]['original']
            else:
                assert sha256(files[n if n.endswith('.md') else 'code/'+n]).hexdigest()==h
    else:
        assert meta['reg_utc']<meta['bridge_utc']
        assert meta['source']=='c527560c2fafe902834a7615d7dc22d19552b2febd16942c38667491fc42d549'
        assert meta['regression']==dict(O=671,A3=634,far_V2=667,U=727,U_V2=743,full=796,n=822,F=129,Fs=89,M=84,must=26)
    print('checked internal SHA-256:',len(names))


def number(x):
    v=round(float(x),12)
    return int(v) if v.is_integer() else v


def write(name,rows):
    stream=io.StringIO()
    fields=list(dict.fromkeys(k for r in rows for k in r))
    w=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n',restval='0')
    w.writeheader()
    w.writerows(rows)
    path=ROOT/(name+'.csv')
    if EXPORT:
        with path.open('x') as f:
            f.write(stream.getvalue())
    else:
        assert path.read_bytes()==stream.getvalue().encode(),name


def nulls(actual):
    seen=set()
    probs={k:np.ones(1) for k in ('uniform','shift')}
    counts=Counter()
    hits=Counter()
    hist={}
    for r in csv.DictReader((ROOT/'null_input.csv').open()):
        key=r['method'],r['group']
        assert key not in seen
        seen.add(key)
        mode,group=key
        n=int(r['n'])
        assert n>0
        counts[mode]+=n
        hits[mode]+=int(r['hits'])
        if mode=='count':
            hist[int(group)]=n
            continue
        if mode=='uniform':
            k,m=map(int,group.split('_'))
            assert 0<=k<=2 and 0<=m<=61
            out=[comb(m,i)*comb(61-m,k-i) for i in range(k+1)]
        else:
            out=list(map(int,group.split('_')))
            assert mode=='shift' and sum(out)==61 and min(out)>=0
        for _ in range(n):
            probs[mode]=np.convolve(probs[mode],np.array(out)/sum(out))
    assert counts==dict(uniform=165,shift=165,count=10000)
    result=[]
    for mode,pmf in probs.items():
        assert hits[mode]==actual and isclose(float(sum(pmf)),1)
        result.append(dict(method=mode,n=165,actual=actual,expected=number(np.dot(pmf,np.arange(len(pmf)))),
                           tail=number(sum(pmf[actual:])),seed='NA'))
    result.append(dict(method='permute',n=10000,actual=actual,expected=number(sum(k*v for k,v in hist.items())/10000),
                       tail=number((1+sum(v for k,v in hist.items() if k>=actual))/10001),seed=4218436))
    return result


def compute():
    src=defaultdict(lambda:defaultdict(dict))
    counts=defaultdict(dict)
    output=defaultdict(list)
    with (ROOT/'source.csv').open() as f:
        reader=csv.reader(f)
        assert next(reader)==['panel','source','n','table','arm','measure','total']
        for i,(p,s,n,g,a,k,v) in enumerate(reader,1):
            assert p in PANELS and s in {f'S{x:02}' for x in range(23)}
            assert counts[p].setdefault(s,int(n))==int(n)>0
            group=src[p][g,a,k]
            assert s not in group and np.isfinite(float(v))
            group[s]=float(v)
    print('anonymous source totals:',i)
    assert {p:sum(z.values()) for p,z in counts.items()}==PANELS
    summary={}
    for p,n in PANELS.items():
        total=defaultdict(Counter)
        assert src[p].keys()==src[next(iter(PANELS))].keys()
        for (g,a,k),v in sorted(src[p].items()):
            assert v.keys()==counts[p].keys()
            total[g,a][k]=number(sum(v.values()))
        for (g,a),r in sorted(total.items()):
            output[g].append(dict(panel=p,n=n,arm=a,**r))
        summary[p]=total
        def paired(g,a,b,k):
            first,second=src[p][g,a,k],src[p][g,b,k]
            d={s:first[s]-second[s] for s in first}
            delta=sum(d.values())
            positive=sorted((s for s,v in d.items() if v>1e-9),key=lambda s:(-d[s],s))
            base=dict(panel=p,table=g,arm=a,reference=b,metric=k)
            output['paired'].append(dict(**base,n=n,total=number(delta),per_file=number(delta/n),
                positive=len(positive),negative=sum(t< -1e-9 for t in d.values()),sources=len(d)))
            drops={s:[s] for s in d}
            drops.update(largest=positive[:1],top3=positive[:3],concentrated=[s for s in d if s in ('S17','S18','S19')])
            for label,removed in drops.items():
                left=n-sum(counts[p][s] for s in removed)
                remaining=delta-sum(d[s] for s in removed)
                output['stress'].append(dict(**base,remove=label,n=left,total=number(remaining),
                    per_file=number(remaining/left) if left else 'NA'))
            return d
        fixed=total['fixed','receipts']
        assert fixed['verified']==n and not fixed['changes']
        if not H:
            chk=total['witness_checks','main']
            assert chk['files']==n and not chk['gap'] and not chk['timeout']
            assert chk['enumerated']==2*n
            full=total['bridge','W/S']
            for (g,a),r in list(total.items()):
                if g=='bridge':
                    assert r['M']<=r['F']<=r['Z']<=r['S']
                    assert sum(r[k] for k in ('S','short2','long','normal','repeat'))==25*n
                    assert r['objective']==r['bound']
                if g=='constraints':
                    b,lo,hi,first=[total['bridge',a+'/'+k] for k in ('S','min','max','first')]
                    assert r['feasible']==n and r['possible']+r['impossible']==r['targets']
                    assert r['required']<=lo['M']<=b['M']<=hi['M']<=first['M']<=r['possible']
                    assert lo['S']==hi['S']==b['S']>=first['S']
                    assert lo['objective']==26*b['S']-lo['M'] and hi['objective']==26*b['S']+hi['M']
                    assert first['objective']==26*first['M']+first['S']
                    assert full['S']-b['S']==r['loss']
                    for k in ('S','M','normal','repeat'):
                        paired('bridge','W/S',a+'/S',k)
            if p=='Full822':
                assert (chk['F'],chk['Fs'],chk['M'])==(129,89,84)
                assert full['S']==796 and total['bridge','W/min']['M']>=23
                assert total['bridge','original_one']['F']==32 and total['bridge','original_one']['M']>=27
                assert total['bridge','original_Fmax']['F']==59 and total['bridge','original_Fmax']['M']>=54
                print('W / no M / OM with coverage:',full['S'],total['bridge','without/S']['S'],total['bridge','OM_61/S']['S'])
            continue
        sample=total['sample','files']
        assert sample['nfiles']==sample['unique_content']==n and sample['cal_files']==12
        assert sample['parent_unknown']==sample['seen']==n
        assert sample['repeated_images']==(0 if p=='H33' else 4)
        assert sample['prior350']==(23 if p=='H33' else 14)
        output['sampling'].append(dict(panel=p,eligible=33 if p=='H33' else 789,draw=n,
            rate=number(n/(33 if p=='H33' else 789)),sources=len(counts[p]),cal=12,cal_rate=number(12/n)))
        assert total['views','processor']['images']==10*n+120
        assert total['calibration','both']['tasks']==60
        cons=total['consensus','main']
        assert cons['valid']+cons['invalid']==cons['windows']==n*5
        assert cons['exact_M']==total['supply','model']['M']
        for side in ('forward','reverse'):
            assert total['responses_summary','find_'+side]['sent']==5*n
            assert total['responses_summary','read_'+side]['sent']==60
        for (g,a),r in list(total.items()):
            if g=='supply':
                assert r['windows']==5*n and r['points']<=10*n
                assert r['M']<=r['Fs']<=r['F']<=r['Z']<=r['single']
                assert r['M']==r['first_M']+r['second_M']
                for k in ('windows','points','active','normal','M','Z'):
                    assert r[k]==sum(total['empty',a+'/'+t][k] for t in ('empty','fresh','covered'))
                if a.startswith('same_'):
                    assert r['points']==total['supply','model']['points']
                if a in ORDER or a.startswith('same_'):
                    for k in ('M','Z','F','Fs','normal','single'):
                        paired(g,'model',a,k)
            if g=='responses_summary':
                assert r['sent']==r['valid']+r['technical']+r['invalid']==r['http_ok']+r['http_error']
                assert r['valid']==r['points']+r['none']+r['uncertain']
                assert not r['retries'] and r['output_tokens']<=96*r['sent']
            if g=='opportunity':
                assert r['feasible']==n and r['objective']==r['bound']==r['S']
                assert r['required']<=r['min_M']<=r['M']<=r['max_M']<=r['first_M']<=r['possible']
                assert r['possible']+r['impossible']==r['targets']
                assert sum(r[k] for k in ('S','short2','long','normal','repeat'))==25*n
                paired(g,a,'U_V','S')
            if g=='paid':
                assert r['k']==25*n and isclose(r['normal']+r['repeat']+r['new'],25*n)
                assert isclose(r['single']-total['paid','O']['single'],r['gain_single']-r['loss_single'],abs_tol=1e-8)
                if a.startswith('expect_'):
                    assert r['edits']==total[g,a[7:]]['edits']
                if a!='O':
                    for k in ('single','short2','long','normal','repeat'):
                        paired(g,a,'O',k)
            if g=='adoption':
                assert r['paid']==total['paid',a]['edits']<=r['selected']<=r['eligible']<=r['proposed']
                assert r['paid']==r['paid_first']+r['paid_second']==r['proposed']-r['rejected']
                assert r['paid_M']<=r['selected_M']<=r['eligible_M']<=r['proposed_M']
                assert r['proposed']==total['supply',a.split('_',1)[1]]['points']
                assert r['safe_files']+total['guard',a]['unsafe']==n
                assert sum(r[t+'_normal'] for t in ('empty','fresh','covered'))==total['paid',a]['normal']
        for policy in ('far_','any_'):
            for a in ORDER:
                for k in ('single','normal','repeat'):
                    paired('paid',policy+'model',policy+a,k)
        for a in ['far_model','any_model']:
            for k in ['single','short2','long','normal','repeat']:
                paired('paid',a,'expect_'+a,k)
        d=paired('guard','far_model','O','lost_paid')
        assert all(v>=0 for v in d.values())
        print(p,'valid',cons['valid'],'M',cons['exact_M'],'CAL',total['calibration','both']['exact'],
              'S model/V',total['opportunity','U_model']['S'],total['opportunity','U_V']['S'])
    if H:
        focus,back=summary['H33'],summary['B39']
        assert counts['H33']==dict(S17=18,S18=2,S19=13)
        assert {s:int(x) for s,x in src['H33']['consensus','main','targets'].items()}==dict(S17=70,S18=7,S19=7)
        assert not back['consensus','main']['targets']
        assert [focus['opportunity',k]['S'] for k in ('O','U_V','full')]==[410,467,515]
        assert [focus['consensus','main'][k] for k in ('F','Fs','targets','must')]==[129,89,84,26]
        out=output['null']=nulls(focus['supply','model']['M'])
        if not EXPORT:
            meta=json.loads((ROOT/'manifest.json').read_text())
            for field in ['sent','input_tokens','output_tokens','http_error']:
                assert sum(r[field] for r in output['responses_summary'])==meta['usage'][field]
            assert meta['tokens']==meta['usage']['output_tokens']
            with (ROOT/'format.csv').open() as f:
                fmt=list(csv.DictReader(f))
            assert len(fmt)==len({(r['panel'],r['arm']) for r in fmt})==8
            assert sum(int(r['json_fence']) for r in fmt)==meta['fenced']==960
            for r in fmt:
                row=summary[r['panel']]['responses_summary',r['arm']]
                assert int(r['json_fence'])==int(r['stop'])==row['sent']==row['invalid']==int(r['invalid'])
                assert not int(r['empty']) and not int(r['truncated'])
        cal=sum(z['calibration','both']['exact'] for z in summary.values())
        technical=all(z['consensus','main']['valid']>=.95*z['consensus','main']['windows'] for z in summary.values()) and cal>=114
        e,f=back['empty','model/empty'],focus['empty','model/fresh']
        bg=e['windows']>=30 and e['active']<=.1*e['windows'] and f['active']*e['windows']>e['active']*f['windows']
        sufficient=sum(v>0 for v in src['H33']['supply','model','M'].values())>=2 and all(z['tail']<=.05 for z in out)
        better=focus['opportunity','U_model']['S']>467 and focus['opportunity','U_model']['max_M']>0
        for p,z in summary.items():
            gains={s:v-src[p]['paid','O','single'][s] for s,v in src[p]['paid','far_model','single'].items()}
            rival=max(ORDER,key=lambda a:z['paid','far_'+a]['single'])
            best=z['paid','far_'+rival]['single']
            passes=(sum(gains.values())>=10 and sum(v>0 for v in gains.values())>=3 and sum(gains.values())>max(gains.values())
                    and z['paid','far_model']['single']>best)
            safe=not z['guard','far_model']['unsafe']
            output['gate'].append(dict(panel=p,cal_both=cal,technical=int(technical),background=int(bg),
                chance=int(sufficient),upper=int(better),proposal=int(technical and bg and sufficient and better),
                rival=rival,rival_S=best,positive=sum(v>0 for v in gains.values()),net=number(sum(gains.values())),
                drop_largest=number(sum(gains.values())-max(0,max(gains.values()))),
                safe=int(safe),gain=int(passes),adopt=int(technical and safe and passes),
                status='TECHNICAL' if not technical else 'RESEARCH_ONLY' if bg and sufficient and better else 'STOP',D='NOT_RUN'))
    for name,rows in output.items():
        write(name,rows)
    print('paired',len(output['paired']),'stress',len(output['stress']))


if __name__=='__main__':
    if not EXPORT:
        archive()
    compute()
