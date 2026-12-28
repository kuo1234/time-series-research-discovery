"""Build one of two allowlisted releases. Only reduced tables enter the archives."""
from pathlib import Path
from collections import Counter
import csv,json,os,re,shutil,sys,zipfile
import scipy
import history as h

P=h.P
CPU='b266153d0c1ea65210496d77a22cc61524b8db6286e8a7437fc12d60552e07b7'
FREEZE='2b34f28995f5aa418345304315c112f8c9ca365605c7d6a21b9c9b945c443e50'
BLIND='86d55323480a5416fbd130016591e3beb3044d04'
PARENT='1ae2e9718d4714ffd81a1049a1769cbd80aacf2f'


def size(paths):
    return sum(f.stat().st_size for path in paths for f in (path.rglob('*') if path.is_dir() else [path]) if f.is_file())


def timing(stage):
    line=(P/(stage+'.time')).read_text()
    u,s,m,t=re.match(r'([\d.]+)user ([\d.]+)system (\d+):([\d.]+)elapsed',line).groups()
    return dict(stage=stage,cpu_user_s=u,cpu_system_s=s,wall_s=round(60*int(m)+float(t),2))


def table(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w') as f:
        w=csv.DictWriter(f,fields,lineterminator='\n',restval=0)
        w.writeheader()
        w.writerows(rows)


def anonymous_checks(code):
    """Keep public copies of the two roster checks independent of source names."""
    base=Path(os.environ['PARENT'])/'night16_all870'
    entries=h.read(base/'registry.json',h.read(base/'jobs.json',h.PINS['registry'])['registry'])
    names=sorted({row['source'] for row in entries.values()})
    changes={}
    for name,ix in [('history.py',[17,18,19]),('join.py',[17,18,19,22])]:
        path=code/name
        lines=path.read_text().splitlines(keepends=True)
        j,=[j for j,line in enumerate(lines) if line.startswith('    assert names[17:20]')]
        assert all(repr(names[i]) in lines[j] for i in ix)
        before=h.sha(path)
        lines[j]=('    from history import digest as source_digest\n'
                  f'    assert source_digest([names[i] for i in {ix}])=={h.digest([names[i] for i in ix])!r}\n')
        path.write_text(''.join(lines))
        changes[name]=dict(original=before,public=h.sha(path))
    return changes


def model_info(root,meta,book,costs):
    from seal_h import verify,receipt,REG
    op=h.read(P/'opened.json',book['opened'])
    doc=h.read(P/'answers.json',op['answers'])
    assert doc['freeze']==FREEZE
    cfg,q=verify(FREEZE)
    reg=h.read(P/'registry.json',REG)
    proc=h.read(P/'processor.json',cfg['processor'])
    raw={i:receipt(i,q['tasks'][i],FREEZE,reg['model']) for i in q['order']}
    assert h.digest(raw)==doc['raw']
    assert all(h.sha(P/'decisions'/(k+'.json'))==pin for k,pin in doc['decisions'].items())
    assert len(book['files'])==len(doc['decisions'])==72
    assert h.read(P/'models.json')['data'][0]['id']==reg['model']['model']
    assert len(set(r['rid'] for r in raw.values()))==doc['success']==960
    # Post-opening syntax audit only. Do not edit, parse the contents of a fence,
    # or feed anything back into the answer ledger.
    format_rows=[]
    for panel in ['H33','B39']:
        for tag in ['find','read']:
            for rev in [False,True]:
                counts=Counter()
                for i,task,k,_,reverse,_ in reg['schedule']:
                    if (reg['files'][k]['panel'],task,reverse)!=(panel,tag,rev):
                        continue
                    r=raw[i]
                    text=r['text']
                    kind,_=h.pilot.ctl.decode(0,rev,r['finish'],text)
                    counts.update(sent=1,stop=int(r['finish']=='stop'),empty=int(not text),
                        json_fence=int(text.startswith('```json\n') and text.endswith('```') and text.count('```')==2),
                        invalid=int(kind=='invalid'),truncated=int(r['finish']=='length'))
                assert counts['json_fence']==counts['invalid']==counts['sent']
                format_rows.append(dict(panel=panel,arm=tag+('_reverse' if rev else '_forward'),**counts))
    table(root/'format.csv',format_rows)
    def stamp(ids,name,fn):
        return fn(raw[i]['record'][name] for i in ids)
    usage=Counter()
    for name in ['H33','B39','CAL']:
        ids=[i for i,task,k,*_ in reg['schedule'] if ('CAL' if task=='read' else reg['files'][k]['panel'])==name]
        z=Counter(sent=len(ids),http_error=0,input_tokens=0,output_tokens=0)
        for i in ids:
            r=raw[i]
            z.update(input_tokens=r['usage'].get('prompt_tokens',0),output_tokens=r['usage'].get('completion_tokens',0),
                     http_error=int(r['record']['status']!=200))
        usage.update(z)
        costs.append(dict(stage=name,requests=z['sent'],images=z['sent'],input_tokens=z['input_tokens'],
                          output_tokens=z['output_tokens'],http_error=z['http_error'],retry=0))
    assert doc['generated']==usage['output_tokens'] and usage['sent']==960
    model=cfg['model']
    meta.update(model=model,freeze=FREEZE,freeze_utc=cfg['utc'],blind_code=cfg['code'],blind_commit=BLIND,
        processor={k:v for k,v in proc.items() if k!='views'},processor_seal=cfg['processor'],
        actual_model=h.read(P/'models.json')['data'][0]['id'],weights_reference=h.PINS['weights'],
        server_config=h.PINS['server'],registry=REG,prompts=cfg['prompts'],queue=cfg['queue'],
        answers=op['answers'],raw=doc['raw'],decisions=h.digest(doc['decisions']),post=op['post'],
        start=stamp(raw,'start',min),end=stamp(raw,'end',max),last_find=stamp(q['order'][:720],'end',max),
        first_cal=stamp(q['order'][720:],'start',min),sealed_utc=doc['utc'],posted_utc=op['published'],
        open_utc=op['utc'],opened=book['opened'],eval_utc=book['utc'],unique_ids=doc['success'],
        payloads=len({r['payload'] for r in q['tasks'].values()}),tokens=doc['generated'],usage=usage,
        null_input=h.sha(root/'null_input.csv'),sampling_seed=4218435,permutation_seed=4218436,
        format_sha256=h.sha(root/'format.csv'),fenced=sum(r['json_fence'] for r in format_rows),
        status=next(csv.DictReader((root/'gate.csv').open()))['status'])


def package(history,commit):
    assert re.fullmatch('[0-9a-f]{40}',commit)
    root=Path(os.environ['HIST' if history else 'BRIDGE'])
    assert not root.with_suffix('.zip').exists()
    key='eval' if history else 'bridge'
    pin=os.environ['EVAL'] if history else CPU
    book=h.read(P/(key+'.json'),pin)
    assert all(h.sha(P/key/(k+'.json'))==v for k,v in book['files'].items())
    assert h.sha(Path('plan.zip'))==h.PINS['plan'] and h.sha(h.NEXT/'rel4_position_next_cpu_v1.zip')==h.PINS['release']
    report='history' if history else 'bridge'
    for name in ('verify_public.py','commands.md','protocol.md'):
        shutil.copyfile(name,root/name)
    for suffix,dest in [('report.md','README.md'),('decision.md','decision.md'),('tests.txt','tests.txt')]:
        shutil.copyfile(report+'_'+suffix,root/dest)
    code=root/'code'
    for f in ('bridge.py','history.py','aggregate.py','package_results.py','check_archive.py','release.sh'):
        shutil.copyfile(f,code/f)
    for f in ('pilot.py','test_pilot.py','nulls.py'):
        shutil.copyfile(h.PLAN/f,code/f)
    for f in ('controls.py','test_controls.py'):
        shutil.copyfile(h.PLAN.parent/'relation_v4_position_review'/f,code/f)
    with zipfile.ZipFile(h.NEXT/'rel4_position_next_cpu_v1.zip') as z:
        for f in ('open4','bounds','position','join','open_next','blind_next','score_next','score','flanks_next'):
            data=z.read('rel4_position_next_cpu_v1/code/'+f+'.py')
            assert data==next((path/(f+'.py')).read_bytes() for path in
                [h.NEXT,h.POS,Path(os.environ['REL4'])] if (path/(f+'.py')).exists())
            (code/(f+'.py')).write_bytes(data)
    meta=dict(version=1,study=root.name,commit=commit,review_commit=h.REVIEW,parent_commit=PARENT,
              parent_sha256=h.PINS['release'],plan_sha256=h.PINS['plan'],parent_analysis='681f39bc2e19dd9daa6c11f16ccc7463a3c64c8fe81f1165041eefa046a486ac',
              real_only=True,seen=True,official_changes=0,requests=960 if history else 0,retry=0,D='NOT_RUN',
              approval=8152773752,freeze_post=8154263470,python=sys.version.split()[0],numpy=h.np.__version__,
              scipy=scipy.__version__,source=h.sha(root/'source.csv'),analysis=pin)
    eligibility=[]
    costs=[]
    if history:
        for f in ('views_h.py','processor_h.py','ask_h.py','serve_h.sh','seal_h.py','check_h.py','evaluate_h.py'):
            shutil.copyfile(f,code/f)
        stages=['prepare','render','processor','inference','seal','eval','aggregate_h']
        data=['input','views','receipts','decisions','eval','processor.json','eval.json','answers.json','queue.json','registry.json']
        model_info(root,meta,book,costs)
        for row in csv.DictReader((root/'sampling.csv').open()):
            eligibility.append(dict(panel=row['panel'],eligible=row['eligible'],files=row['draw'],sources=row['sources'],
                                    distinct=row['draw'],seen=row['draw'],status='RUN',reason='authorized historical development'))
    else:
        reg=h.read(P/'regression.json',book['reg'])
        assert len(book['files'])==len(reg['checks'])==870
        meta.update(reg=book['reg'],regression=reg['stats'],reg_utc=reg['utc'],bridge_utc=book['utc'],
                    model='NOT_USED',H='SEPARATE',status='PASS')
        stages=['regress','bridge','aggregate_cpu']
        data=['regression.json','bridge','bridge.json']
        eligibility.append(dict(panel='Full822',eligible=822,files=822,sources=23,distinct=805,seen=822,
                                status='RUN',reason='historical CPU; all 870 replayed including 48 tuning'))
        eligibility.append(dict(panel='H',eligible=822,files=72,sources=13,distinct=72,seen=72,
                                status='SEPARATE',reason='independent historical development archive'))
    eligibility.append(dict(panel='D',status='NOT_RUN',reason='H selected; no independent cohort in this batch'))
    for stage in stages:
        r=timing(stage)
        if stage=='inference':
            r['gpu_reserved_s']=int((P/'gpu_end').read_text())-int((P/'gpu_start').read_text())
        costs.append(r)
    costs.append(dict(stage='private_outputs',disk_bytes=size([P/f for f in data])))
    costs.append(dict(stage='D',requests=0,retry=0,input_tokens=0,output_tokens=0,http_error=0,gpu_reserved_s=0))
    table(root/'cost.csv',costs)
    table(root/'eligibility.csv',eligibility)
    meta['anonymous_checks']=anonymous_checks(code)
    (root/'manifest.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n')
    print(root,commit,meta['source'])


if __name__=='__main__':
    assert sys.argv[1] in ('H','CPU')
    package(sys.argv[1]=='H',sys.argv[2])
