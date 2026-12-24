"""Fail-closed validation of a RETURN §4 staging tree. No model or truth access."""
import argparse
import csv
import getpass
import gzip
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import socket
import stat
import sys
import zipfile

import pandas as pd

PROTO = '211c3111ea22b39403601d40750a9bd501de91a87cd270afb2e96634ae9b4e92'
PINS = {'nf.py': '349bf2529d10f1ca07104cb6c31e813683b0039e5187f09607b19de74a19d879',
        'nf_export.py': '409b0dbcc4dd124eedb7c765118aa9a323290571f4dd3b5001678f7e7912596e'}
ALPHAS = ('0.1','0.01','0.001')
DIRS = ('F','Bi')
BINS = ('one','two60','long','short','all')
UKEYS = [f'u{i:04d}' for i in range(1,351)]
R = ('N0','R','R_down','R_up','R_vit','R_perm')
P = ('P','P_all','P_same','P_count')
FAR = ('R_near','R_far')
SYN = ('dev','confirm')
VE = set('series.csv.gz metrics.csv risk.csv events.csv.gz rank_effects.csv matched_k.csv veto.csv peaks.csv ceiling.csv paired.csv drop_one.csv synth/manifest.csv tech.csv synth/counterfactual.csv synth/strata.csv decision.json'.split())
# VE working copy that duplicates synth/strata.csv (table=fixed_summary); may exist in public/, never packaged.
VE_SKIP = {'synth/fixed_summary.csv'}
ALLOW_COLS = {'any_position'}  # aggregate count of segments (FORMATS [VE] 2026-12-22), not a coordinate
SYN_BASES = {'dev': 4, 'confirm': 16}  # SYNTH section 1 bases per family
REQ = VE | set('README.md protocol.json freeze.json environment.txt commands.txt checks.json tests.csv errors.csv receipts.csv roster.csv proposals.csv.gz actions.csv.gz cost.csv consistency.csv code/MANIFEST.txt'.split())
PROMPTS = set('system.txt R.txt P.txt schema_R.json schema_P_template.json layout.json'.split())
CODE = set('gen_synth.py n0.py vp_common.py propose.py render.py ask_local.py serve.sh smoke.py parse.py apply.py audit.py vfreeze.py veval.py veval_u.py vaggregate.py tsb_score_vlm.py tsb_protocol_vlm.json tsb_worker_vlm.py merge_vlm.py claim_vlm.py start_scoring_vlm.sh vassemble.py vcheck_bundle.py vpack.sh test_vpack.py test_veval.py test_vfreeze.py test_gen.py test_ask.py test_render.py test_apply.py test_n0.py test_propose.py test_vp_vm.py vp_testlib.py DECISIONS.md FORMATS.md PACKAGING.md'.split())
HEX = re.compile('[0-9a-f]{64}')
PATH = re.compile(r'/(private|home|Users|root|tmp|mnt|Volumes|scratch|opt|var)/')
QUAD = re.compile(r'(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])')
MARK = '~' + 'V1~'


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(p):
    with open(p,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def restore(data):
    return data.replace((MARK+'s').encode(), b'/').replace((MARK+'d').encode(), b'.')


def publish(data):
    # Only relative path examples, scanner patterns, dummy test addresses and version strings.
    s = data.decode()
    check(MARK not in s, 'reserved substitution marker')
    s = PATH.sub(lambda m: MARK+'s'+m[1]+'/',s)
    s = QUAD.sub(lambda m: m[0].replace('.', MARK+'d'),s)
    out = s.encode()
    check(restore(out) == data, 'irreversible substitution')
    return out


def private_words():
    return sorted({getpass.getuser(),socket.gethostname(),socket.gethostname().split('.')[0],Path.home().name,
                   Path(os.environ.get('VWORK','')).name, *os.environ.get('NF_EXTRA_WORDS','').split(',')} - {''})


def unique(pairs):
    d = dict(pairs)
    check(len(d)==len(pairs),'duplicate JSON key')
    return d


def load(p):
    return json.loads(Path(p).read_bytes(),object_pairs_hook=unique)


def read(p):
    return pd.read_csv(p,dtype=str,keep_default_na=False,low_memory=False)


BAD = set('raw raw_text raw_reply text reply replies response content completion message parsed output answer_text request messages prompt_text raw_response full_reply model_reply model_response host hostname account username filepath path filename coordinates coordinate coords id_map unit_index start end j x y a h seg anchor cands candidates refs spares view middle mask labels truth waveform scores series_values image data_uri alarm_id add_t chosen_pos position positions pos main_add alt_add add_p add_p_same add_p_count add_p_all'.split())
REPLY = re.compile(r'''["'](?:b1|b2|extra|choice|recovery)["']\s*:\s*["']''')
RAW = re.compile(r'(?:iVBORw0KGgo|/9j/4AAQ|data:image/|R0lGOD|k05VTVBZ|\b[RP]/(?:u\d{4}|T-[\w-]+)/\d+|\b\w+@\w+\.[a-z]+|\bgh[o_p]+_[\w-]{10,}|\x00|\[::1\])')
VECTOR = re.compile(r'\[\s*[-+.\deE]+(?:\s*[,; ]\s*[-+.\deE]+){6,}\s*\]')


def privacy(pub, errs):
    words = private_words()
    for p in sorted(pub.rglob('*')):
        rel = p.relative_to(pub).as_posix()
        if p.is_symlink() or not re.fullmatch('[A-Za-z0-9_][A-Za-z0-9_./-]*',rel):
            errs.append('unsafe path'); continue
        if p.is_dir():
            continue
        if not p.is_file() or p.stat().st_nlink != 1:
            errs.append('unsafe file'); continue
        source = rel.startswith('code/')
        try:
            b = p.read_bytes()
            if rel.endswith('.csv.gz'):
                b = gzip.decompress(b)
            text = b.decode('utf-8')
            check(not PATH.search(text) and not QUAD.search(text) and '\x00' not in text and
                  not any(w in text or w in rel for w in words), 'private path, address or identity')
            check(p.name=='SHA256SUMS' or p.suffix in ('.py','.md','.txt','.json','.csv','.diff','.sh','.gz'), 'binary member')
            if source:
                # Frozen source includes parser fixtures and data URI templates. Bind it to its original hash below.
                check(not re.search(r'(?:iVBORw0KGgo|/9j/4AAQ)[A-Za-z0-9+/]{60}',text),'embedded image')
                continue
            check(not RAW.search(text), 'binary, private ID or address')
            if rel.endswith(('.csv','.csv.gz')):
                header = next(csv.reader([text.split('\n',1)[0]]))
                exact = [x.strip() for x in header]
                names = [x.lower() for x in exact]
                # Case-sensitive: VE strata legitimately carries both N (ceiling) and n (fixed summary).
                check(len(set(exact))==len(exact) and all(exact),'duplicate or empty column')
                check('t' not in header and not BAD.intersection(names) and not any(x.endswith(('_start','_end','_pos','_coord','_coords','_position','_reply','_text')) and x not in ALLOW_COLS for x in names),'raw or coordinate column')
                check(not REPLY.search(text.replace('""','"').replace('\\"','"')) and not VECTOR.search(text),'reply or vector')
                if len(names)<20:
                    check(not re.search(r'(?:-?\d+(?:\.\d+)?[,; ]){32,}',text),'numeric vector')
            elif p.suffix=='.json':
                obj=load(p)
                if not rel.startswith('prompts/') and rel!='protocol.json':
                    check(not REPLY.search(text.replace('\\"','"')) and not VECTOR.search(text),'reply or vector')
                    check(not re.search(r'"(?:raw_text|raw_reply|id_map|add_t|coordinates|anchor|waveform|raw_response)"\s*:',text),'private JSON field')
            else:
                check(not REPLY.search(text) and not VECTOR.search(text),'reply or vector')
        except (ValueError,OSError,EOFError,csv.Error) as e:
            errs.append('privacy: '+rel+' '+(str(e) if type(e) is ValueError else 'invalid content'))


def release_tasks(dec, tasks=None):
    check(not dec['missing'] and dec['synthetic_dev'] and dec['confirm'],'incomplete decision')
    rel, final, u = dec['release'],dec['decision'],dec['U']
    allowed=set()
    for t in 'RP':
        g=dec['confirm'][t]
        status=g['status']
        passed=status=='PASS'
        check(status in ('PASS','STOP_'+t,'INCOMPLETE','INSUFFICIENT','DEFERRED') and g['passed'] is passed and
              rel[t+'_released'] is passed and rel[t+'_status']==status,'gate/release mismatch '+t)
        check(g['conditions'] and sorted(g['failed'])==sorted(k for k,v in g['conditions'].items() if not v['ok']), 'gate evidence')
        if passed:
            allowed.add(t)
            check(not g['failed'] and u and u[t]['status']==final[t] and final[t] in ('KEEP_'+t,'HOLD_'+t,'INCOMPLETE','INSUFFICIENT'),'missing U decision')
        else:
            check(final[t]==status and (not u or u.get(t,{'status':'NOT_RUN'})=={'status':'NOT_RUN'}),'unreleased U decision')
            check(status!='STOP_'+t or g['failed'], 'empty STOP reason')
    check(rel['V_released'] is ('R' in allowed) and final['V']==(u['V']['status'] if 'R' in allowed else 'NOT_RUN'),'V gate')
    check(('R' in allowed or not u or u.get('V',{'status':'NOT_RUN'})=={'status':'NOT_RUN'}) and (bool(allowed) or u is None),'unexpected U')
    if tasks is not None:
        check(tasks in ('R','P','R,P') and allowed==set(tasks.split(',')),'tasks differ from release')
    return allowed


def pinned():
    driver=Path(os.environ['NF_DRIVER'])
    check(__debug__ and all(sha(driver/k)==v for k,v in PINS.items()),'pinned NF driver or optimization mismatch')
    return driver/'nf_export.py'


def official(tasks):
    if not tasks: return set()
    return {'u/overlap.csv','u/n0_replay.csv'} | {f'u/official/Uni_{m}_{d}.csv' for m in (R if 'R' in tasks else ['N0']) for d in DIRS}


def ints(x):
    """Strict integer view of CSV text columns: pandas writes counts of concatenated tables as 3.0; reject 3.5 or blanks."""
    v=x.apply(pd.to_numeric) if isinstance(x,pd.DataFrame) else pd.to_numeric(x)
    check(v.notna().all(axis=None) and (v==v.round()).all(axis=None),'non-integer count')
    return v.astype('int64')


def unique_rows(df,cols,name):
    check(not df.duplicated(cols).any(),'duplicate '+name)


def grid(df,keys,columns,groups,name):
    unique_rows(df,['key']+columns,name)
    cells=set(itertools.product(*groups))
    check(set(df['key'])==set(keys) and set(df[columns].drop_duplicates().itertuples(index=False,name=None))==cells
          and len(df)==len(keys)*len(cells),'incomplete/extra '+name)


def risk_checks(f,events):
    cols=['key','method','direction','alpha']
    unique_rows(events,cols+['event_id'],'events')
    cnt=events.assign(
        covered=ints(events.covered),exact=ints(events.exact)).groupby(cols).agg(events=('event_id','size'),covered=('covered','sum'),exact=('exact','sum'))
    ref=ints(f.set_index(cols)[['events','covered','exact']])
    check(cnt.index.isin(ref.index).all() and ref.eq(cnt.reindex(ref.index,fill_value=0)).all().all(),'events vs risk')
    check((ints(f.FN)==ints(f.events)-ints(f.covered)).all(),'FN identity')
    base=f[f.method=='N0'].set_index(['key','direction','alpha'])
    joined=f.join(base,on=['key','direction','alpha'],rsuffix='_ref',validate='many_to_one')
    for b in BINS:
        n,c,e=[ints(joined[b+'_'+x]) for x in ('N','C','E')]
        check(((0<=e)&(e<=c)&(c<=n)&(n==ints(joined[b+'_N_ref']))).all(),'localisation bounds')
        for x,v,suf in [('ex',e,'E'),('cov',c,'C')]:
            delta=ints(joined[f'{b}_{x}_new'])-ints(joined[f'{b}_{x}_lost'])
            check((delta==v-ints(joined[f'{b}_{suf}_ref'])).all(),'transition identity')


def tables(pub,ro,stages,dec):
    spec=load(pub/'code/tsb_protocol_vlm.json')
    files={n:read(pub/n) for n in VE if '/' not in n and n not in ('decision.json','tech.csv')}
    for name,df in files.items():
        wanted=set(stages)
        if name in ('rank_effects.csv','matched_k.csv','veto.csv') and 'R' not in stages.get('U',()): wanted.discard('U')
        if name in ('peaks.csv','ceiling.csv') and 'P' not in stages.get('U',()): wanted.discard('U')
        check(set(df.stage)==wanted,'stage coverage '+name)
    for s,tasks in stages.items():
        sub={n:df[df.stage==s] for n,df in files.items()}
        rr=ro[ro.stage==s]; keys=set(rr.key)
        arms=R if 'R' in tasks else ('N0',)
        ser=sub['series.csv.gz']
        cells={(mode,alpha,met) for mode in ('rank','oracle','fixed') for alpha in (ALPHAS if mode=='fixed' else ['']) for met in spec[mode]}
        check(len(cells)==33,'metric contract')
        cols=['method','direction','subset','mode','alpha','metric']
        unique_rows(ser,['key']+cols,'series')
        proposals=read(pub/'proposals.csv.gz')
        far_keys=set(proposals.loc[(proposals.stage==s)&(proposals.far=='1'),'key'])
        check(set(ser['subset'])<= {'all','far'},'unknown series subset')
        # Synthetic: the far grid covers every file; far_active=1 exactly on files with frozen far questions,
        # the others are N0 copies (FORMATS [VE] 2026-12-22). U has no far subset.
        for subset,ks,methods in [('all',keys,arms)]+([('far',keys,FAR)] if s!='U' else []):
            part=ser[ser['subset']==subset]
            expected={(m,d,subset,*cell) for m in methods for d in DIRS for cell in cells}
            check(set(part.key)==ks and len(part)==len(ks)*len(expected) and
                  set(part[cols].drop_duplicates().itertuples(index=False,name=None))==expected,'series grid '+s+' '+subset)
        if s!='U':
            fa=ser[ser['subset']=='far']
            act=ints(fa.far_active)
            check(act.isin([0,1]).all() and set(fa.loc[act==1,'key'])==far_keys and
                  not set(fa.loc[act==0,'key'])&far_keys,'far activity '+s)
        check(ser.status.isin(['OK','NO_POSITIVE','NO_NEGATIVE','UNDEFINED','ERROR','EXCEPTION']).all() and
              ((ser.status=='OK')==(ser.value!='')).all(),'series values/status')
        if s!='U':
            check(((ser.status=='NO_POSITIVE')==ser.key.isin(rr.loc[rr.variant=='T0','key'])).all(),'T0 eligibility')
        risk=sub['risk.csv']; f=risk[risk.level=='file']
        grid(f,keys,['method','direction','alpha'],[arms,DIRS,ALPHAS],'risk '+s)
        events=sub['events.csv.gz']
        check(set(events.method)<=set(arms),'unreleased event method')
        risk_checks(f,events)
        # P per-event fields live on the N0 Bi 0.1 rows only (continuous arms only in events.csv.gz).
        base=(events.method=='N0')&(events.direction=='Bi')&(events.alpha=='0.1')
        pcols=[m+x for m in P for x in ('_exact','_transition')]
        present=[c for c in pcols if c in events.columns]
        if 'P' in tasks:
            check(present==pcols and (events.loc[base,pcols]!='').all().all() and (events.loc[~base,pcols]=='').all().all() and
                  events.loc[base,[m+'_transition' for m in P]].isin(['both','new','neither']).all().all() and
                  events.loc[base,[m+'_exact' for m in P]].apply(pd.to_numeric).isin([0,1]).all().all(),'P event fields '+s)
        else:
            check((events[present]=='').all().all(),'unreleased P event fields '+s)
        if 'R' in tasks:
            grid(sub['rank_effects.csv'],keys,['method','direction','alpha'],[R[1:],DIRS,ALPHAS],'rank effects')
            grid(sub['matched_k.csv'],keys,['method','direction','side'],[R[1:],DIRS,['ref','method']],'matched K')
            v=sub['veto.csv']; grid(v,keys,['set'],[['protected','unprotected','ctrl']],'veto')
            counts=v.pivot(index='key',columns='set',values='deleted')
            check((counts.ctrl==counts.protected).all(),'veto count')
        if 'P' in tasks:
            p=sub['peaks.csv']; grid(p,keys,['method'],[('N0',)+P],'peaks')
            check((ints(p.anchor_exact_lost)==0).all(),'lost anchor')
            count=p.pivot(index='key',columns='method',values='added')
            check(((count.P==count.P_same)&(count.P==count.P_count)).all(),'P count')
            c=sub['ceiling.csv']; grid(c,keys,['bin'],[['one','two60','short']],'ceiling')
            check(ints(c[['original','P_new','after_budget','all_candidates','any_position','covered','N']]).diff(axis=1).iloc[:,1:].ge(0).all().all(),'ceiling chain')
        met=sub['metrics.csv']; pair=sub['paired.csv']; drop=sub['drop_one.csv']
        allowed=set(arms)| (set(FAR) if far_keys else set())
        check(set(met.method)==allowed,'metric arms')
        pairarms=allowed|(set(P) if 'P' in tasks else set())
        for frame in (pair,drop):
            check(set(frame.method)|set(frame.ref_method)==pairarms,'paired arms')
            unique_rows(frame,['scope','method','ref_method','direction','mode','alpha','metric']+(['removed'] if frame is drop else []),'paired/drop')
        scopes={'U350','U279','U281'} if s=='U' else ({'T','T_far'} if far_keys else {'T'})
        check(set(pair.scope)==set(drop.scope)==scopes,'paired scopes')
        for scope in scopes-{'T_far'}:
            if 'R' in tasks:
                for k,name in [('VUS_PR','VUS-PR'),('author_F1max','author_F1max')]:
                    line=pair[(pair.scope==scope)&(pair.direction=='Bi')&(pair.method=='R')&(pair.ref_method=='N0')&(pair.metric==name)]
                    check(len(line)==1,'missing primary pair')
                    if s=='U' and scope!='U281':
                        val=dec['U']['R']['scopes'][scope][k]
                        check(abs(float(line.iloc[0].delta_pp)-val['delta_pp'])<1e-9 and (line.iloc[0].positive=='True')==val['positive'],'decision vs pair')
            if 'P' in tasks:
                ps=pair[(pair.scope==scope)&(pair.method=='P')&(pair.metric=='short_exact_rate')]
                check(set(ps.ref_method)=={'N0',*P[1:]},'missing P controls')
        if s=='U':
            for m,d in itertools.product(arms,DIRS):
                t=read(pub/f'u/official/Uni_{m}_{d}.csv')
                check(list(t.file)==UKEYS and list(t.columns)==['file','Time']+spec['rank']+spec['oracle'],'official rows/columns')
                sel=ser[(ser.method==m)&(ser.direction==d)&(ser['mode']!='fixed')]
                wide=sel.pivot(index='key',columns='metric',values='value')
                for col in t.columns[2:]:
                    a=pd.to_numeric(t[col],errors='coerce'); b=pd.to_numeric(wide.loc[UKEYS,col],errors='coerce').reset_index(drop=True)
                    check(((a-b).abs().lt(1e-12)|(a.isna()&b.isna())).all(),'official values')
    return files['risk.csv']


def roster(pub,stages):
    ro=read(pub/'roster.csv'); unique_rows(ro,['stage','key'],'roster')
    check(set(ro.stage)==set(stages) and (ro.source!='').all() and (ints(ro['T'])>0).all(),'roster stages/source')
    man=read(pub/'synth/manifest.csv'); unique_rows(man,['split','key'],'manifest')
    cf=read(pub/'synth/counterfactual.csv'); unique_rows(cf,['stage','qid'],'counterfactual')
    strata=read(pub/'synth/strata.csv')
    # VE leaves stage empty on P_layer_by_pair rows; their anonymous key still names the split.
    blank=strata[strata.stage=='']
    check((blank.table=='P_layer_by_pair').all() and blank.key.str.fullmatch('T-(dev|confirm)-[0-9a-f]{8}').all(),'strata stage')
    layer=strata[strata.table=='P_layer_by_pair']
    check(all(s=='' or k.startswith('T-'+s+'-') for s,k in zip(layer.stage,layer.key)),'strata layer stage')
    check(set(man.split)==set(cf.stage)==set(strata.stage)-{''}==set(SYN),'synthetic stages')
    for s,n in SYN_BASES.items():
        m=man[man.split==s]; t=m[m.type=='T']; r=ro[ro.stage==s]; fixed=m[m.type!='T']
        check(all(re.fullmatch(f'{a}-{s}-[a-f0-9]{{8}}',k) for a,k in zip(m.type,m.key)),'manifest key')
        grid(t.assign(key=t.family+':'+t.base),{f'{a}:{b}' for a in range(4) for b in range(n)},['variant'],[[f'T{i}' for i in range(8)]],'synthetic bases')
        check(set(zip(t.key,t.length,t.family,t.base,t.variant))==set(zip(r.key,r['T'],r.source,r.base,r.variant)),'manifest vs roster')
        check(set(fixed.key)==set(cf.loc[cf.stage==s,'qid']),'fixed question coverage')
        expected={('FR','main'):16*n,('FP','main'):8*n}
        if s=='dev': expected.update({('FR','pollution'):8,**{('FP',k):4 for k in ('normal_peak','all_wrong','missing_edge')}})
        check(fixed.groupby(['type','kind']).size().to_dict()==expected,'fixed/control counts')
    if 'U' in stages:
        u=ro[ro.stage=='U']
        check(list(u.key)==UKEYS and u.source.nunique()==23 and set(u.U350)=={'1'},'U350')
        fro=set(u.loc[u.frozen71=='1','key']); subset=u[u.U279=='1']
        check(len(fro)==71 and set(subset.key)==set(UKEYS)-fro and subset.source.nunique()==21,'U279')
        check(set(u.loc[u.U281=='1','key'])==set(subset.key)|{'u0044','u0047'} and {'u0044','u0047'}<=fro,'U281')
        check(sorted(read(pub/'u/overlap.csv').key)==sorted(fro) and len(read(pub/'u/n0_replay.csv')),'U checks')
    return ro,man


def transactions(pub,ro,man,risk,stages):
    a=read(pub/'actions.csv.gz'); p=read(pub/'proposals.csv.gz'); cost=read(pub/'cost.csv'); co=read(pub/'consistency.csv')
    unique_rows(a,['stage','question_id','variant'],'action')
    unique_rows(p,['stage','proposal_id'],'proposal')
    check(set(a.stage)==set(cost.stage)==set(stages) and set(p.stage)<=set(stages),'action/cost stages')
    check(p.proposal_id.str.fullmatch('[0-9a-f]{32}').all() and p.sent.eq(p.sendable).all(),'anonymous proposal fields')
    check(a.status.isin(['ok','abstain_valid','invalid','other','timeout','no_http']).all() and a.attempts.isin(['1','2']).all(),'flow status')
    check((ints(a.technical_failure)==(~a.status.isin(['ok','abstain_valid'])).astype('int64')).all(),'technical status')
    for col,opts in [('b1',['match','mismatch']),('b2',['match','mismatch']),('extra',['yes','no']),('choice',['b1','b2','b3','none']),('recovery',['yes','no'])]:
        expected=a.task.str.endswith('P' if col in ('choice','recovery') else 'R') & (a.technical_failure=='0')
        check(a.loc[expected,col].isin(opts+['unsure']).all() and (a.loc[~expected,col]=='').all(),'invalid enum '+col)
    full=a[a.task.isin(['R','P'])]; main=full[full.variant=='main']
    sent=p[p.sent=='1']; cols=['stage','key','task']
    check(set(map(tuple,sent[cols+['proposal_id']].values))==set(map(tuple,main[cols+['question_id']].values)),'sent vs main')
    fixed=man[man.type!='T']
    check(set(zip(fixed.split,fixed.key,fixed.type))==set(zip(a.loc[a.task.isin(['FR','FP']),'stage'],a.loc[a.task.isin(['FR','FP']),'question_id'],a.loc[a.task.isin(['FR','FP']),'task'])),'fixed flows')
    for s,tasks in stages.items():
        rr=ro[ro.stage==s]; ps=p[p.stage==s]; st=a[a.stage==s]
        check(set(ps.task)<=tasks and set(ps.key)<=set(rr.key) and set(st.task)<=tasks|({'FR','FP'} if s!='U' else set())|({'smokeR','smokeP'} if s=='dev' else set()),'unreleased flow')
        if s=='U': check(set(st.variant)<={'main'} and set(ps.far)<={'0'},'U audits or far')
        if s=='dev':
            for t in ('R','P'):
                check(set(st.loc[st.task=='smoke'+t,'question_id'])=={f'S-{t}-{i:02d}' for i in range(1,10)},'smoke coverage')
        for t in tasks:
            pool=ps[ps.task==t]; g=pool.groupby('key')
            base=risk[(risk.stage==s)&(risk.level=='file')&(risk.method=='N0')&(risk.direction=='Bi')&(risk.alpha=='0.1')]
            required=((ints(rr.set_index('key')['T'])+59)//60 if t=='R' else ints(base.set_index('key').alerts))
            check((g.size().reindex(required.index,fill_value=0)==required).all(),'proposal coverage '+s+t)
            for col in ('in_pool','sent','sendable'):
                sums=ints(pool[col]).groupby(pool.key).sum().reindex(rr.key,fill_value=0)
                check((sums.to_numpy()==ints(rr[t+'_'+col]).to_numpy()).all(),'pool totals')
            check((sums<=(8 if t=='R' else 4)).all(),'task budget')
            if s!='U':
                selected=st[st.task==t]; q=set(selected.loc[selected.variant=='main','question_id'])
                alt='audit_swap' if t=='R' else 'audit_cycle'
                picks=set(selected.loc[selected.variant==alt,'question_id'])
                check(len(picks)==min(len(q),16) and picks<=q and picks==set(selected.loc[selected.variant=='audit_repeat','question_id']),'audit coverage')
                for v in (alt,'audit_repeat'):
                    c=co[(co.stage==s)&(co.task==t)&(co.variant==v)]
                    check(len(c)==1 and int(c.iloc[0].n)==len(picks),'consistency denominator')
                if t=='R': check(set(selected.loc[selected.variant=='far','question_id'])==set(pool.loc[pool.far=='1','proposal_id']),'far questions')
    check(len(co)==8,'extra consistency rows')
    calls=cost[cost.kind=='calls']; groups=['stage','task','variant']
    unique_rows(calls,groups,'cost')
    check(set(cost.kind)<={'calls','startup','resources'} and set(cost.loc[cost.kind=='startup','stage'])==set(stages),'startup records')
    check((cost.loc[cost.kind!='calls','attempts']=='').all(),'shared costs counted twice')
    g=ints(a.attempts).groupby([a[c] for c in groups]); actual=calls.set_index(groups)
    check(ints(actual.attempts).to_dict()==g.sum().to_dict() and ints(actual.questions).to_dict()==g.size().to_dict() and
          (ints(actual.attempts)-ints(actual.questions)==ints(actual.retries)).all(),'attempt accounting')
    byfile=ints(full.attempts).groupby([full.stage,full.key]); roster=ro.set_index(['stage','key'])
    check(ints(roster.attempts).eq(byfile.sum().reindex(roster.index,fill_value=0)).all() and
          ints(roster.questions).eq(byfile.size().reindex(roster.index,fill_value=0)).all(),'file accounting')


def check_sources(pub,fz):
    m=read(pub/'code/MANIFEST.txt'); unique_rows(m,['file'],'source manifest')
    files=set(m.file)
    frozen={Path(k).name:v for sec in ('code','tests','other_code_files','docs','prompts') for k,v in fz[sec].items()
            if not Path(k).name.startswith('.') and Path(k).name not in ('env.sh','BRIEF.md')}
    wanted={'code/'+k for k in (set(frozen)|CODE)-PROMPTS}|{'prompts/'+k for k in PROMPTS}
    check(files==wanted,'incomplete code/prompts')
    for r in m.itertuples():
        data=(pub/r.file).read_bytes(); raw=restore(data); name=Path(r.file).name
        check(digest(data)==r.published_sha256 and digest(raw)==r.original_sha256 and int(r.substituted)==int(raw!=data),'source receipt '+r.file)
        if name in frozen:
            f=frozen[name]; prefix=raw[:f['bytes']] if name.endswith('.md') else raw
            check(digest(prefix)==f['sha256']==r.frozen_sha256,'frozen source '+r.file)
        else: check(name.endswith('.md'),'unfrozen code')
    return files


def verify_sums(pub,files):
    path=pub/'SHA256SUMS'
    if path.exists():
        lines=path.read_text().splitlines()
        check(lines==[sha(pub/f)+'  '+f for f in sorted(files,key=Path)],'inner SHA256SUMS mismatch')


def verify_archive(pub,z):
    check(Path(str(z)+'.sha256').read_text()==sha(z)+'  '+z.name+'\n','outer checksum')
    files={p.relative_to(pub).as_posix() for p in pub.rglob('*') if p.is_file()}
    check('SHA256SUMS' in files,'missing inner sums')
    verify_sums(pub,files-{'SHA256SUMS'})
    with zipfile.ZipFile(z) as archive:
        names=archive.namelist()
        check(set(names)==files and len(names)==len(set(names))==len({n.casefold() for n in names}),'duplicate or unexpected ZIP member')
        for r in archive.infolist():
            n=r.filename
            check(re.fullmatch('[A-Za-z0-9_][A-Za-z0-9_./-]*',n) and not {'','.','..'}.intersection(n.split('/')) and not stat.S_ISLNK(r.external_attr>>16),'unsafe ZIP member')
            with archive.open(r) as f:
                check(hashlib.file_digest(f,'sha256').hexdigest()==sha(pub/n),'ZIP differs from stage')


def validate(pub,tasks=None,seals=None):
    check(__debug__ and pub.is_dir() and not pub.is_symlink(),'invalid staging directory or optimized mode')
    files=set()
    for p in pub.rglob('*'):
        check(not p.is_symlink() and (p.is_dir() or p.is_file()),'unsafe staging entry')
        if p.is_file(): files.add(p.relative_to(pub).as_posix())
    files.discard('SHA256SUMS')
    check(REQ<=files,'missing '+','.join(sorted(REQ-files)))
    check(sha(pub/'protocol.json')==PROTO,'protocol drift')
    dec=load(pub/'decision.json'); u=release_tasks(dec,tasks)
    stages={s:set('RP') for s in SYN}
    if u: stages['U']=u
    check(u or not (pub/'u').exists(),'U output after stop')
    fz=json.loads(restore((pub/'freeze.json').read_bytes()),object_pairs_hook=unique)
    check(fz['protocol_sha256']==PROTO and dec['release']['freeze_sha256']==digest(restore((pub/'freeze.json').read_bytes())),'freeze digest')
    check(files==REQ|check_sources(pub,fz)|official(u),'unexpected or missing member')
    checks=load(pub/'checks.json')
    check(checks['members']=={k:sha(pub/k) for k in files-{'checks.json'}},'member digest mismatch')
    verify_sums(pub,files)
    errs=[]; privacy(pub,errs); check(not errs,'; '.join(errs[:5]))
    ro,man=roster(pub,stages)
    rc=read(pub/'receipts.csv'); unique_rows(rc,['stage','kind','item'],'receipt')
    check(rc.sha256.str.fullmatch(HEX).all() and set(rc.stage)==set(stages)|{''},'receipt format')
    idx=rc.set_index(['stage','kind','item']).sha256
    check(idx['','freeze','freeze.json']==dec['release']['freeze_sha256'] and idx['confirm','seal','pred']==dec['release']['seal_confirm_sha256'] and
          idx['confirm','evaluation','agg.json']==dec['release']['confirm_agg_sha256'],'release receipts')
    for s in stages:
        keys=set(ro.loc[ro.stage==s,'key'])
        for kind in ['n0','pred','input']+(['pred_far','truth'] if s!='U' else []):
            check(set(rc.loc[(rc.stage==s)&(rc.kind==kind),'item'])==keys,'incomplete '+s+' '+kind+' receipts')
    if seals is not None:
        W=Path(os.environ['VWORK']).resolve()
        check({Path(d).resolve() for d in seals}=={W/'private/pred'/s for s in stages} and len(seals)==len(stages),'need exactly all prediction seals')
        import vassemble as va
        check(sha(W/'public/freeze.json')==dec['release']['freeze_sha256'] and load(W/'private/eval/release.json')==dec['release'],'release drift')
        logfiles={W/'logs'/f for f in rc.loc[rc.kind=='log','item']}
        check(all(p.parent==W/'logs' and p.resolve()==p for p in logfiles),'invalid log receipt')
        rebuilt=va.build_receipts(W,None,stages,logfiles)
        check(rc.to_dict('records')==rebuilt,'private receipt mismatch')
        for k in VE|official(u):
            if k!='synth/manifest.csv': check(sha(W/'public'/k)==sha(pub/k),'VE export drift '+k)
    check(len(read(pub/'tests.csv'))>0,'missing tests')
    risk=tables(pub,ro,stages,dec)
    transactions(pub,ro,man,risk,stages)


def main(argv=None):
    ap=argparse.ArgumentParser()
    ap.add_argument('public',type=Path); ap.add_argument('--seal',nargs='+'); ap.add_argument('--tasks',choices=('R','P','R,P'))
    ap.add_argument('--archive',type=Path); ap.add_argument('--pack-check',action='store_true')
    a=ap.parse_args(argv)
    try:
        if a.pack_check:
            pinned(); W=Path(os.environ['VWORK']).resolve()
            check(a.public==W/'release' and not (W/'out').is_symlink() and not (W/'private').is_symlink(),'VWORK paths only')
            dirs=[W/'private/pred'/s for s in SYN]
            if release_tasks(load(a.public/'decision.json'),a.tasks): dirs.append(W/'private/pred/U')
            a.seal=a.seal or dirs
        if a.archive: verify_archive(a.public,a.archive)
        else: validate(a.public,a.tasks,a.seal)
    except Exception as e:
        print('CHECK_BUNDLE FAILED',type(e).__name__,str(e) if type(e) is ValueError else '',file=sys.stderr)
        return 1
    print('CHECK_BUNDLE OK'); return 0


if __name__=='__main__': sys.exit(main())
