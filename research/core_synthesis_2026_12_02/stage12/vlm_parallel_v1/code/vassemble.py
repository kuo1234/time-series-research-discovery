"""After VE export + decide, assemble $VWORK/release from sealed evidence. Never edits public/ or code/."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import tempfile

os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
import pandas as pd
import ask_local as vm
import parse
import veval as ev
import vcheck_bundle as vc
from vcheck_bundle import check, load, read, sha, digest


def records(p):
    with p.open(newline='',encoding='utf8') as f:
        r=csv.DictReader(f)
        check(r.fieldnames and len(set(r.fieldnames))==len(r.fieldnames),'CSV header '+p.name)
        for x in r:
            check(None not in x and None not in x.values(),'CSV row '+p.name)
            yield x


def index(rows, *keys):
    result={}
    for row in rows:
        k=tuple(row[x] for x in keys)
        check(k not in result,'duplicate '+','.join(keys))
        result[k]=row
    return result


def write(rows, p, cols=None):
    ev.write_csv(pd.DataFrame(rows,columns=cols),p)


def jsonl(p):
    with p.open() as f:
        return [json.loads(line,object_pairs_hook=vc.unique) for line in f if line.strip()]


def text(p,s):
    p.write_text(s.rstrip()+'\n',encoding='utf8')


def build_code(W,pub,fz):
    src=W/'code'
    (pub/'code').mkdir()
    (pub/'prompts').mkdir()
    rows=[]
    frozen={Path(k).name:v for sec in ('code','tests','other_code_files','docs','prompts')
            for k,v in fz[sec].items() if not Path(k).name.startswith('.') and Path(k).name not in ('BRIEF.md','env.sh')}
    names=set(vc.CODE)|set(vc.PROMPTS)|set(frozen)
    for name in sorted(names):
        check(re.fullmatch(r'[\w.-]+\.(?:py|sh|diff|json|md|txt)',name),'unexpected frozen file')
        prompt=name in vc.PROMPTS
        rel=('prompts/' if prompt else 'code/')+name
        p=src/('prompts' if prompt else '')/name
        check(not p.is_symlink() and p.resolve().is_relative_to(src),'source link')
        raw=p.read_bytes()
        f=frozen.get(name)
        check(f or name.endswith('.md'),'missing source freeze: '+name)
        if f:
            prefix=raw[:f['bytes']] if name.endswith('.md') else raw
            check(digest(prefix)==f['sha256'],'frozen source differs: '+name)
        out=raw if prompt else vc.publish(raw)
        (pub/rel).write_bytes(out)
        rows.append(dict(file=rel,original_sha256=digest(raw),published_sha256=digest(out),
                         frozen_sha256=f['sha256'] if f else '',substituted=int(out!=raw)))
    write(rows,pub/'code/MANIFEST.txt')
    (pub/'freeze.json').write_bytes(vc.publish((W/'public/freeze.json').read_bytes()))
    shutil.copyfile(Path(os.environ['VPLAN'])/'protocol.json',pub/'protocol.json')
    check(sha(pub/'protocol.json')==fz['protocol_sha256']==vc.PROTO,'protocol pin')


def startup(W,pub,fz,stages,cost,logfiles):
    logs=W/'logs'
    srv=fz['serving']
    info=fz['model']
    for name in ('serve_args.txt','vllm_version.json'):
        f=logs/name
        check(sha(f)==srv[f.stem+'_sha256'],'startup record drift')
        logfiles.add(f)
    check(load(logs/'vllm_version.json')['version']==srv['vllm_version'] and
          (logs/'serve_args.txt').read_text().splitlines()==srv['serve_args'],'startup mismatch')
    lines=['Freeze UTC: '+fz['freeze_utc'],info['repo']+' '+info['revision'],
           'Weight index SHA256: '+info['files']['model.safetensors.index.json']['sha256'],
           'Chat template SHA256: '+info['chat_template']['sha256'],
           srv['image']+' '+srv['image_id']+' vLLM '+srv['vllm_version'],
           'Offline startup argv (including launcher metadata):',*srv['serve_args'],
           'Frozen dependency inventory: freeze.json software; model files: freeze.json model.files.']
    sc=logs/'structured_check.json'
    check(sha(sc)==srv['structured_check_sha256'],'schema probe drift')
    if sc.exists():
        logfiles.add(sc)
        for r in load(sc):
            check(r['form'] in ('response_format.json_schema.strict','structured_outputs.json','guided_json'),'schema mode')
            lines.append(f"Schema probe {r['form']} http={int(r['http'] or 0)} enforced={bool(r['enforced'])}")
    text(pub/'environment.txt','\n'.join(lines))
    # The launcher does not record GPU busy time. Accept explicit operator measurements only.
    for f in sorted(logs.glob('cost*.csv')):
        logfiles.add(f)
        for r in records(f):
            check(r['stage'] in stages and r['kind'] in ('startup','resources'),'unexpected cost record')
            row=dict(stage=r['stage'],kind=r['kind'],utc=r['utc'])
            for k in ('startup_s','gpu_s','gpu_peak_bytes','cache_hits','wall_s'):
                if r.get(k):
                    v=float(r[k]); check(np.isfinite(v) and v>=0,'resource measurement'); row[k]=v
            cost.append(row)
    for s in stages:
        if not any(r['stage']==s and r['kind']=='startup' for r in cost):
            cost.append(dict(stage=s,kind='startup',status='timing_not_recorded',model=info['repo'],
                             config_sha256=srv['serve_args_sha256']))
    cmds=sorted(logs.glob('commands*.txt'))
    check(cmds,'provide reviewed logs/commands*.txt (actual commands with environment variables)')
    logfiles.update(cmds)
    commands='\n'.join(f.read_text() for f in cmds)
    check(commands.strip(),'empty command history')
    text(pub/'commands.txt',commands+'\n# Packaging\n$PY -B vassemble.py\n# After manual review\nbash vpack.sh')


def build_tests(W,pub,errors,logfiles):
    tests=[]
    for f in sorted((W/'logs').glob('tests_*')):
        if f.suffix not in ('.jsonl','.csv'):
            continue
        logfiles.add(f)
        for i,r in enumerate(jsonl(f) if f.suffix=='.jsonl' else records(f),1):
            status=r['status'].upper()
            check(status in ('PASS','FAIL','ERROR','SKIP','OK','SKIPPED','XFAIL'),'test status')
            name=r.get('test') or r.get('name') or 'suite'
            check(isinstance(name,str) and len(name)<=180 and '\n' not in name,'test name')
            tests.append(dict(suite=f.stem[6:],file=Path(r.get('file') or f.name).name,test=name,line=i,status=status,
                              utc=r.get('utc',''),seconds=r.get('seconds',''),receipt=f.name))
    check(tests,'test records missing')
    smoke=W/'private/smoke/dev/smoke_report.csv'
    for i,r in enumerate(records(smoke),1):
        check(r['check'] in ('pass','valid','fail'),'smoke check')
        tests.append(dict(suite='smoke',file=smoke.name,test=r['question_id'],line=i,status=r['check'].upper(),
                          receipt=smoke.name,expect=r['expect']))
    for i,r in enumerate(tests):
        if r['status'] in ('FAIL','ERROR','XFAIL'):
            fix=next((t for t in tests[i+1:] if (t['suite'],t['file'],t['test'])==(r['suite'],r['file'],r['test'])
                      and t['status'] in ('OK','PASS')),None)
            errors.append(dict(source='test',step=r['test'],status=r['status'],receipt=r['receipt'],line=r['line'],
                               repair='later_pass_line_'+str(fix['line']) if fix else 'no_later_pass'))
    write(tests,pub/'tests.csv')


def verify_stage(W,s,tasks):
    priv=W/'private'
    pred=priv/'pred'/s
    q=priv/'queue'/s
    n=priv/'n0'/s
    o=priv/'eval'/s
    ps=load(pred/'SEAL.json'); qs=load(q/'QUEUE_SEAL.json'); ns=load(n/'SEAL.json')
    check(all(x['stage']==s for x in (ps,qs,ns)) and ps['tasks']==qs['tasks']==sorted(tasks),'stage/task seal')
    check(ps['n0_seal_sha256']==qs['n0_seal_sha256']==sha(n/'SEAL.json') and
          ps['queue_seal_sha256']==sha(q/'QUEUE_SEAL.json') and
          ps['answers_index_sha256']==sha(priv/'answers'/s/'answers_index.csv'),'seal chain')
    keys=set(ns['counts']['inputs'])
    check(keys and all(re.fullmatch(r'u\d{4}' if s=='U' else f'T-{s}-[a-f0-9]{{8}}',k) for k in keys),'sealed keys')
    want={k+'.npz' for k in keys}
    if s!='U': want.update('far/'+k+'.npz' for k in keys)
    if 'R' in tasks: want.update(('actions_R.csv','veto.csv','flips.csv'))
    if 'P' in tasks: want.add('actions_P.csv')
    queues={'pool.csv'}|{t+'.jsonl' for t in tasks}|({'R_far.jsonl'} if 'R' in tasks else set())
    nfiles={f'n0/{s}/{k}.npz' for k in keys}
    if s=='U': nfiles.add('n0/U/n0_history.csv')
    check(set(ps['files'])==want and set(qs['files'])==queues and set(ns['files'])==nfiles,'sealed files vs tasks')
    check(set(ps['methods'])==set(vc.R if 'R' in tasks else ['N0']) | (set(vc.P) if 'P' in tasks else set()),'sealed methods')
    for root,seal in ((priv,ns),(q,qs),(pred,ps)):
        for name,h in seal['files'].items():
            p=root/name
            check(p.resolve()==p and sha(p)==h,'sealed digest mismatch '+s)
    check({p.relative_to(pred).as_posix() for p in pred.rglob('*') if p.is_file()}==want|{'SEAL.json'},'unsealed predictions')
    check({p.name for p in q.iterdir()}==queues|{'QUEUE_SEAL.json'},'unsealed queue')
    rec=load(o/'seal_check.json')
    check(rec['stage']==s and rec['seal_sha256']==sha(pred/'SEAL.json'),'evaluation seal mismatch')
    side={str(p.relative_to(priv)):sha(p) for d in (q,priv/'answers'/s) for p in d.rglob('*') if p.is_file()}
    check(side=={k:v['sha256'] for k,v in rec['side_files'].items()},'answers/queue drift')
    if 'R' in tasks:
        check(sha(o/'ksel.json')==(o/'ksel.sha256').read_text().split()[0],'K digest mismatch')
    return ps,qs,ns,rec


def build_receipts(W,pub,stages,logfiles):
    rows=[]
    def add(s,kind,name,h,utc=''):
        check(vc.HEX.fullmatch(h),'invalid SHA-256')
        rows.append(dict(stage=s,kind=kind,item=name,sha256=h,utc=utc))
    priv=W/'private'
    add('','freeze','freeze.json',sha(W/'public/freeze.json'),load(W/'public/freeze.json')['freeze_utc'])
    add('','release','release.json',sha(priv/'eval/release.json'),load(priv/'eval/release.json')['utc'])
    for p in sorted(logfiles):
        add('','log',p.name,sha(p))
    for s,tasks in stages.items():
        ps,qs,ns,rec=verify_stage(W,s,tasks)
        o=priv/'eval'/s
        for d,name,r in [('pred','SEAL.json',ps),('queue','QUEUE_SEAL.json',qs),('n0','SEAL.json',ns)]:
            add(s,'seal',d,sha(priv/d/s/name),r['utc'])
        for k,h in ns['counts']['inputs'].items():
            add(s,'input',k,h)
            add(s,'n0',k,ns['files'][f'n0/{s}/{k}.npz'])
        for name,h in ps['files'].items():
            kind=('pred_far' if '/' in name else 'pred') if name.endswith('.npz') else 'applied'
            add(s,kind,Path(name).stem if name.endswith('.npz') else name,h)
        for name,v in rec['side_files'].items():
            add(s,Path(name).parts[0],Path(name).name,v['sha256'],rec['utc'])
        add(s,'render','render_index.csv',sha(priv/'render'/s/'render_index.csv'))
        for name in ('seal_check.json','agg.json','tech.csv','errors.csv','events_done.json' if s=='U' else 'synth_done.json'):
            p=o/name
            j=load(p) if name.endswith('.json') else {}
            add(s,'evaluation',name,sha(p),j.get('utc',j.get('done_utc','')))
        if (o/'ksel.json').is_file(): add(s,'evaluation','ksel.json',sha(o/'ksel.json'))
        if s=='U':
            b=o/'bundles/U350'
            add(s,'truth_index','manifest.csv',sha(b/'manifest.csv'),load(b/'prepare_checks.json')['first_truth_read_utc'])
            for name in ('prepare_checks.json','settings.csv','READY'):
                add(s,'evaluation',name,sha(b/name))
            add(s,'evaluation','DONE',sha(o/'scores/U350/DONE'))
            add(s,'n0_check','n0_history.csv',ns['files']['n0/U/n0_history.csv'])
            continue
        syn=priv/'synth'/s
        for name in ('manifest.csv','events_T.csv','answers_FR.csv','answers_FP.csv','generator.json'):
            add(s,'synthetic',name,sha(syn/name))
        for name in ('T','FR','FP'):
            p=W/'inputs/synth'/s/f'keys_{name}.txt'
            add(s,'keys',p.name,sha(p))
        for k in ns['counts']['inputs']:
            add(s,'truth',k,sha(syn/'truth_T'/(k+'.npy')))
        for name in ('consistency.csv','summary.json'):
            add(s,'audit',name,sha(priv/'audit'/s/name))
        for name in ('fixed_done.json','fixed_R_pairs.csv','fixed_P_pairs.csv'):
            add(s,'evaluation',name,sha(o/name))
        if s=='dev': add(s,'smoke','smoke_report.csv',sha(priv/'smoke/dev/smoke_report.csv'))
    index(rows,'stage','kind','item')
    rows.sort(key=lambda r:(r['stage'],r['kind'],r['item']))
    if pub is not None: write(rows,pub/'receipts.csv')
    return rows


def flows(W,s,expected,errors,cost):
    a=W/'private/answers'/s
    ir=index(records(a/'answers_index.csv'),'question_id','variant')
    renders=index(records(W/'private/render'/s/'render_index.csv'),'question_id','variant')
    check(set(ir)==set(expected) and set(renders)=={k for k in ir if k[1]!='audit_repeat'},'missing or extra flow/render '+s)
    tasks=set(x['task'] for x in ir.values())
    check({p.name for p in a.glob('*.jsonl')}<=({'runs.jsonl','quarantine.jsonl'}|{t+'.jsonl' for t in tasks}),'unexpected answer task')
    check(not (a/'quarantine.jsonl').exists() or not (a/'quarantine.jsonl').stat().st_size,'review quarantine before assembly')
    by=defaultdict(list)
    for t in tasks:
        check(t in parse.R_TASKS+parse.P_TASKS,'bad task')
        for r in jsonl(a/(t+'.jsonl')):
            check(r['stage']==s and r['task']==t,'attempt stage/task')
            by[r['question_id'],r['variant']].append(r)
    check(set(by)==set(ir),'missing or extra attempts')
    runs=defaultdict(list)
    for r in jsonl(a/'runs.jsonl'):
        check(r['stage']==s,'wrong run stage')
        runs[r['task'],r['variant']].append(r)
    batches=defaultdict(list)
    actions=[]
    for (q,v),recs in by.items():
        x=ir[q,v]; t=x['task']; meta=expected[q,v]
        pic=renders[q,'main' if v=='audit_repeat' else v]
        check(t==meta['task']==pic['task'] and pic['stage']==s and (pic['width'],pic['height'])==('1344','1008'),'image contract')
        p=W/pic['path']
        check(p.resolve().is_relative_to(W/'private/render'/s) and p.suffix=='.png','image path')
        png=p.read_bytes()
        check(digest(png)==pic['image_sha256'] and png[:8]==b'\x89PNG\r\n\x1a\n' and png[16:26]==bytes.fromhex('00000540000003f00802'),'image digest/size/RGB')
        mode=recs[0]['request']['settings']['structured']
        req,body=vm.build(t,pic,dict(vm.SETTINGS,structured=mode))
        ck=vm.cache_key(req,v); h=digest(vm.body_bytes(body,png))
        if 'mapping' in meta: check(meta['mapping']==req['id_map'],'display mapping drift')
        if v=='audit_repeat': check(by[q,'main'][0]['body_sha256']==h,'replay changed body')
        check([r['attempt'] for r in recs] in ([1],[1,2]) and parse.primary(recs) is recs[-1],'illegal retry/incomplete flow')
        for r in recs:
            check(r['request']==req and r['body_sha256']==h and r['cache_key']==ck and t==r['task'],'request drift')
            if r['status'] in ev.TECH_OK+('invalid',):
                obj,status,_=parse.parse_text(r['raw_text'],t,req['ids'])
                check(obj==r['parsed'] and status==r['status'],'parse drift')
            else:
                check(r['parsed'] is None and r['status'] in ('timeout','no_http','other'),'unexpected failure status')
            if r['status'] not in ev.TECH_OK or r.get('reasoning_chars'):
                errors.append(dict(stage=s,source='attempt',step=v,question_id=meta['question_id'],status=r['status'],
                                   line=r['attempt'],receipt=t+'.jsonl',repair='retried_once' if r is not recs[-1] else 'none'))
        result=parse.index_rows(recs)[0]
        check(all(x[c]==('' if result.get(c) is None else str(result[c])) for c in parse.INDEX_COLS),'primary index mismatch')
        out={k:x[k] for k in ('variant','attempts','status','http_status','b1','b2','extra','e','consistent','choice','recovery')}
        out.update({k:a for k,a in meta.items() if k!='mapping'})
        out.update(stage=s,added=int(x['add_t']!='') if parse.kind(t)=='P' else '',choices=len(req['ids']),
                   technical_failure=int(x['status'] not in ev.TECH_OK),abstain=int(x['status']=='abstain_valid'),
                   latency_s=sum(r['latency_s'] for r in recs))
        for c in ('image_tokens','completion_tokens','prompt_tokens'):
            vals=[r[c] for r in recs if r[c] is not None]
            out[c]=sum(vals) if vals else ''
        actions.append(out)
        batches[t,v].extend(recs)
    check(set(runs)<=set(batches) and all(r['attempts']>=0 for rs in runs.values() for r in rs),'unexpected run')
    for (t,v),rs in batches.items():
        timings=runs[t,v]
        n=sum(r['attempts'] for r in timings)
        check(n<=len(rs),'repeated accounting in runs')
        wall=sum(r['wall_s'] for r in timings) if n==len(rs) else None
        lat=[r['latency_s'] for r in rs]
        cost.append(dict(stage=s,kind='calls',task=t,variant=v,model=vm.REPO,width=1344,height=1008,
                         attempts=len(rs),questions=sum(r['attempt']==1 for r in rs),retries=sum(r['attempt']==2 for r in rs),
                         latency_sum_s=sum(lat),latency_p50_s=np.percentile(lat,50),latency_p95_s=np.percentile(lat,95),
                         runs=len(timings),wall_s=wall,attempts_per_s=len(rs)/wall if wall else None,
                         status='complete' if wall is not None else 'incomplete_run_timing',
                         **{k:sum(vals) if (vals:=[r[k] for r in rs if r[k] is not None]) else ''
                            for k in ('image_tokens','prompt_tokens','completion_tokens')}))
    return ir,actions,renders


def consistency(s,ir):
    for t,alt in [('R','audit_swap'),('P','audit_cycle')]:
        for v in (alt,'audit_repeat'):
            pairs=[(ir[q,'main'],b) for (q,k),b in ir.items() if k==v and b['task']==t]
            n=len(pairs)
            row=dict(stage=s,task=t,variant=v,n=n,status='compared' if n else 'no_sent_questions',
                     abstain_main=sum(a['status']=='abstain_valid' for a,b in pairs),
                     abstain_audit=sum(b['status']=='abstain_valid' for a,b in pairs),
                     errors=sum(a['status'] not in ev.TECH_OK or b['status'] not in ev.TECH_OK for a,b in pairs),
                     same_image=sum(a['image_sha256']==b['image_sha256'] for a,b in pairs))
            if n:
                if t=='R':
                    row.update(action_agreement=sum(a['e']==b['e'] for a,b in pairs)/n,
                               sign_flips=sum(int(a['e'])*int(b['e'])==-1 for a,b in pairs))
                else:
                    row.update(action_agreement=sum(bool(a['add_t'])==bool(b['add_t']) for a,b in pairs)/n,
                               coordinate_agreement=sum(a['add_t']==b['add_t'] for a,b in pairs)/n)
            yield row


def stage_rows(W,s,tasks,tables,logs):
    priv=W/'private'; queue=priv/'queue'/s; pred=priv/'pred'/s; o=priv/'eval'/s
    ns=load(priv/'n0'/s/'SEAL.json')
    roster={}; expected={}; ids={}; pre=[]
    if s=='U':
        for r in records(o/'pub_roster.csv'):
            check(r['key'] not in roster,'duplicate U key')
            roster[r['key']]={k:r[k] for k in ('key','T','w','frozen71','U350','U279','U281','two_class')}
            roster[r['key']]['source']=r['dataset']
    else:
        inp=W/'inputs/synth'/s
        man=list(records(priv/'synth'/s/'manifest.csv'))
        index(man,'key')
        for kind in ('T','FR','FP'):
            keys=(inp/f'keys_{kind}.txt').read_text().split()
            check(sorted(keys)==sorted(r['key'] for r in man if r['type']==kind),'synthetic input roster')
        for r in man:
            k=r['key']
            if r['type']=='T':
                roster[k]=dict(key=k,source=r['family'],base=r['base'],variant=r['variant'],T=r['length'])
            else:
                expected[k,'main']=dict(task=r['type'],question_id=k,control=r['control'])
        if s=='dev':
            for r in records(priv/'smoke/dev/smoke_report.csv'):
                k=r['question_id']; expected[k,'smoke']=dict(task=r['task'],question_id=k,control=1)
    check(set(roster)==set(ns['counts']['inputs']),'roster vs sealed inputs')
    for r in roster.values():
        r.update(stage=s,attempts=0,questions=0)
        for t in tasks:
            for name in ('in_pool','sendable','sent'): r[t+'_'+name]=0
    nlog=W/'logs'/f'n0_{s}.jsonl'; logs.add(nlog)
    for r in jsonl(nlog):
        if r['event']!='series' or r.get('status')!='ok': continue
        k=r['key']; row=roster[k]
        check('n0_seconds' not in row and ns['files'][f'n0/{s}/{k}.npz']==r['sha256'],'N0 cost mismatch')
        row.update(n0_seconds=r['seconds'],encode_s=r.get('encode_s',''),gpu_peak_bytes=r.get('gpu_peak',''),rss_peak_kb=r.get('rss_peak_kb',''))
    check(all('n0_seconds' in x for x in roster.values()),'incomplete N0 timing')
    pool=list(records(queue/'pool.csv'))
    index(pool,'task','key','unit')
    for r in pool:
        t,k,q=r['task'],r['key'],r['question_id']
        check(t in tasks and r['sent_planned']==r['sendable']==str(int(bool(q))),'proposal status')
        token=secrets.token_hex(16)
        if q:
            check(q==f"{t}/{k}/{r['unit']}" and q not in ids,'proposal identity')
            ids[q]=token
        pre.append(dict(stage=s,key=k,task=t,proposal_id=token,sent=int(bool(q)),
                        **{c:r[c] for c in ('complete','in_pool','selection','sendable','reason','n_primary','n_spare','far','n_cands')}))
        for name in ('in_pool','sendable','sent'): roster[k][t+'_'+name]+=int(pre[-1][name])
    for t in sorted(tasks):
        qq=index(jsonl(queue/(t+'.jsonl')),'question_id')
        applied=index(records(pred/f'actions_{t}.csv'),'question_id')
        check(set(applied)==set(qq)=={(q,) for q in ids if q.startswith(t+'/')},'queue/apply question set')
        qs=[q for q, in qq]
        audit=[] if s=='U' else sorted(qs,key=lambda q:digest(f'audit|{t}|{q}|62101'.encode()))[:16]
        if t=='R':
            far=index(jsonl(queue/'R_far.jsonl'),'question_id')
            eligible=[q for q in qs if len(qq[q,]['spares'])==2]
            want=[] if s=='U' else sorted(eligible,key=lambda q:digest(f'far|{q}|62101'.encode()))[:64]
            check(set(far)=={(q,) for q in want},'far subset')
        for q in qs:
            a=applied[q,]; b=qq[q,]; k=b['key']
            check(k==a['key'] and b['task']==t and b['stage']==s and b['input_sha256']==ns['counts']['inputs'][k] and
                  b['n0_sha256']==ns['files'][f'n0/{s}/{k}.npz'],'queue lineage')
            m=dict(task=t,key=k,question_id=ids[q],control=0)
            if t=='R':
                mapping={c:b[c] for c in ('B1','B2')}
                alt={'B1':b['B2'],'B2':b['B1']}
                m.update({c:a[c] for c in ('e_R_down','e_R_up','e_R_vit','e_R_perm','perm_single')})
                if (q,) in far:
                    expected[q,'far']=dict(task=t,key=k,question_id=ids[q],control=1,mapping={c:far[q,][c] for c in ('B1','B2')})
            else:
                mapping=b['id_map']; labels=sorted(mapping)
                alt=dict(zip(labels,[mapping[c] for c in labels[1:]+labels[:1]]))
                for name in vc.P[1:]: m['added_'+name]=int(int(a['add_'+name])>=0)
            expected[q,'main']=dict(m,mapping=mapping)
            if q in audit:
                for v,mp in [('audit_repeat',mapping),('audit_swap' if t=='R' else 'audit_cycle',alt)]:
                    expected[q,v]=dict(task=t,key=k,question_id=ids[q],control=1,mapping=mp)
    ir,actions,pics=flows(W,s,expected,tables['errors'],tables['cost'])
    for t in tasks:
        for r in records(pred/f'actions_{t}.csv'):
            q=r['question_id']; x=ir[q,'main']
            check(r['status']==x['status'],'applied status')
            if t=='R':
                check(r['e_R']==x['e'] and (r['far']=='1')==((q,'far') in ir),'R evidence')
                if r['far']=='1': check(r['e_R_far']==ir[q,'far']['e'],'far evidence')
            else:
                check(int(r['add_P'])==int(x['add_t'] or -1) and r['added']==str(int(bool(x['add_t']))),'P action')
    for x in actions:
        if x.get('key'):
            row=roster[x['key']]; row['attempts']+=int(x['attempts']); row['questions']+=1
    if s!='U':
        from PIL import Image
        for pair in records(o/'fixed_R_pairs.csv'):
            values=[]
            for name in ('qid_anomalous','qid_reproduce'):
                q=pair[name]
                with np.load(inp/'FR'/(q+'.npz'),allow_pickle=False) as f, Image.open(W/pics[q,'main']['path']) as im:
                    values.append((digest(f['q'].tobytes()),digest(im.crop((0,0,1344,330)).tobytes())))
            check(values[0]==values[1],'fixed Q array or pixels changed')
        tables['consistency'].extend(consistency(s,ir))
    for i,e in enumerate(records(o/'errors.csv'),1):
        tables['errors'].append(dict(stage=s,key=e['key'],source='evaluation',step=e['step'],status='error',receipt='errors.csv',line=i))
    tables['actions'].extend(sorted(actions,key=lambda x:(x['question_id'],x['variant'])))
    tables['proposals'].extend(sorted(pre,key=lambda x:x['proposal_id']))
    tables['roster'].extend(roster.values())


def evidence(W,s,dec,fz):
    from datetime import datetime
    d=W/'private/eval'/s
    rec=load(d/'seal_check.json')
    agg=load(d/'agg.json')
    done=load(d/('events_done.json' if s=='U' else 'synth_done.json'))
    check(done['errors']==len(read(d/'errors.csv')) and rec['n0_verified'],'evaluation mismatch')
    start=load(d/('bundles/U350/prepare_checks.json' if s=='U' else 'fixed_done.json'))
    # VE receipts carry whole seconds, VP/VM seals microseconds: compare at the common one-second resolution.
    stamp=lambda t:datetime.fromisoformat(t).replace(microsecond=0)
    seals=[load(W/'private'/kind/s/file)['utc'] for kind,file in [('n0','SEAL.json'),('queue','QUEUE_SEAL.json'),('pred','SEAL.json')]]
    times=[*map(stamp,seals),stamp(rec['utc']),stamp(start['first_truth_read_utc'])]
    check(times==sorted(times),'seal chronology '+s)
    result=dict(n0_utc=seals[0],queue_utc=seals[1],prediction_utc=seals[2],verified_utc=rec['utc'],
                first_truth_read_utc=start['first_truth_read_utc'],done_utc=done['done_utc'],errors=done['errors'],keys=done['keys'])
    if s=='U':
        check(agg['decision']==dec['U'] and start['pred_seal']==rec['seal_sha256'] and stamp(dec['release']['utc'])<=times[0],'U evidence')
    else:
        gen=load(W/'private/synth'/s/'generator.json')
        check(gen['cross_split_dedup']['ok'] and gen['generator_sha256']==sha(W/'code/gen_synth.py'),'generator drift')
        gate=dec['synthetic_dev' if s=='dev' else 'confirm']
        check(agg['seal_sha256']==rec['seal_sha256'] and all(gate[t]==agg[t] for t in 'RPV'),'gate evidence')
        check(times[-2]<=stamp(done['first_truth_read_utc']),'synthetic scoring before seal')
        if s=='dev':
            check(fz['dev']['seals']['pred']['sha256']==rec['seal_sha256'] and stamp(done['done_utc'])<=stamp(fz['freeze_utc']),'DEV freeze')
        else:
            check(stamp(fz['freeze_utc'])<=stamp(gen['first_read_utc']) and stamp(done['done_utc'])<=stamp(dec['release']['utc']),'confirm freeze')
        result.update(generator_utc=gen['first_read_utc'],root=gen['root'],far=agg['far'],
                      series_truth_read_utc=done['first_truth_read_utc'],fixed_q_equal_pairs=len(read(d/'fixed_R_pairs.csv')))
    return result


def assemble(W,pub,tasks):
    driver=vc.pinned(); src=W/'public'; priv=W/'private'
    check(all((W/n).resolve()==W/n for n in ('code','public','private','logs','inputs')),'linked root')
    dec=load(src/'decision.json'); fz=load(src/'freeze.json'); u=vc.release_tasks(dec,tasks)
    check(dec['release']==load(priv/'eval/release.json') and sha(src/'freeze.json')==(priv/'freeze.sha256').read_text().split()[0]==dec['release']['freeze_sha256'],'freeze/release drift')
    stages={s:set('RP') for s in vc.SYN}
    if u: stages['U']=u
    else:
        check(not (src/'u').exists() and not any((priv/n/'U').exists() for n in ('pred','answers','queue','render','n0','eval')),'unexpected U outputs')
    members=vc.VE|vc.official(u)
    present={p.relative_to(src).as_posix() for p in src.rglob('*') if p.is_file()}
    check(not any(p.is_symlink() for p in src.rglob('*')) and present-vc.VE_SKIP==members|{'freeze.json'},'unexpected or missing VE output')
    for k in members:
        (pub/k).parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(src/k,pub/k)
    build_code(W,pub,fz)
    tables=defaultdict(list); logs=set()
    startup(W,pub,fz,stages,tables['cost'],logs)
    for label,r in fz['test_logs'].items():
        p=W/'logs'/Path(label).name
        check(digest(p.read_bytes()[:r['bytes']])==r['sha256'],'frozen tests changed')
    build_tests(W,pub,tables['errors'],logs)
    logs.update(W/'logs'/f'n0_{s}.jsonl' for s in stages)
    build_receipts(W,pub,stages,logs)
    details={s:evidence(W,s,dec,fz) for s in stages}
    for s,ts in stages.items(): stage_rows(W,s,ts,tables,logs)
    for name in ('roster','actions','proposals','consistency','cost'):
        write(tables[name],pub/(name+('.csv.gz' if name in ('actions','proposals') else '.csv')))
    write(tables['errors'],pub/'errors.csv','stage source key question_id step status receipt line repair'.split())
    calls=sum(r['attempts'] for r in tables['cost'] if r['kind']=='calls')
    retry=sum(r['retries'] for r in tables['cost'] if r['kind']=='calls')
    lines=['# vlm_parallel_v1 — N0 + local Qwen VLM','',
           'Plan b88c0550, PR #123. DEV exploratory. Independent synthetic confirmation. U previously exposed.',
           'The model sees additional high-resolution line plots. R changes smoothed scores, V vetoes whole alarms using R, P preserves anchors and may add one point. No curve for V or P.',
           f"Freeze UTC {fz['freeze_utc']}. Model {vm.REPO} {vm.REVISION}. Attempts {calls} including {retry} retries.",'']
    for t in 'RP':
        gate=dec['confirm'][t]
        lines.append(f"- {t}: {dec['decision'][t]}; confirmation {gate['status']}; failed: {', '.join(gate['failed']) or 'none'}. U {'released' if t in u else 'not run: gate did not pass'}.")
    lines.extend([f"- V: {dec['decision']['V']}; follows R release.",'',
        'See decision.json for raw gates and release, tech.csv for denominators, checks.json for seal times, receipts.csv for SHA-256, tests.csv and errors.csv for failures and subsequent repairs. Deviations: code/DECISIONS.md and code/PACKAGING.md.',
        'Use (stage,key). Proposal IDs are random, shared with actions.question_id. Fixed questions retain anonymous IDs. Only cost.csv kind=calls is additive. Wall times cover logged runs; missing measurements are blank. Audit, far, smoke and controls are diagnostic. No action voting.',
        'U350 is reused for U279 and descriptive U281 when released. No raw data, positions, reply logs or images are included.',
        'Restoring the original source and freeze bytes: see code/PACKAGING.md and code/MANIFEST.txt. Keep the published copies unchanged for verification.'])
    text(pub/'README.md','\n'.join(lines))
    checks=dict(id='vlm-parallel-v1',assembled_utc=ev.utc(),stages=details,attempts=calls,retries=retry,
                errors=len(tables['errors']),deviations='code/DECISIONS.md',
                invariants=['stage/key and task coverage','N0, queue, index and prediction seal chain','render, request and mapping digests',
                            'fixed Q array and pixel equality','event transitions and localisation bounds','P anchors, budgets and V count','unique attempt accounting'],
                members={p.relative_to(pub).as_posix():sha(p) for p in pub.rglob('*') if p.is_file()})
    ev.dump_json(checks,pub/'checks.json')
    vc.validate(pub,tasks)
    env=dict(os.environ,NF_PRIVATE_WORDS=','.join(vc.private_words()))
    scan=subprocess.run([sys.executable,'-B',str(driver),'scan',str(pub)],env=env,capture_output=True)
    check(scan.returncode==0,'pinned privacy scan failed; review staging sources')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--tasks',choices=('R','P','R,P'))
    args=ap.parse_args(); os.umask(0o077)
    W=Path(os.environ['VWORK']).resolve(); dest=W/'release'
    check(W==Path(__file__).resolve().parents[1] and not dest.exists() and not dest.is_symlink(),'require VWORK/code and fresh release directory')
    with tempfile.TemporaryDirectory(prefix='.assembling-',dir=W) as d:
        assemble(W,Path(d),args.tasks)
        Path(d).rename(dest)
    print('ASSEMBLED release/ — review manually before vpack.sh')


if __name__=='__main__': main()
