"""Host-side verification of the three restricted replica returns."""
import sys,json,io,zipfile
from collections import Counter,defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common22 import H,R,OLD,s,bg,np,digest,sha,encode,load,arrays,write,time,env
from report22 import head,save
import read21,read22,summary22,diagnose22,return22,controlcheck22,fixture_score22
from context22 import choices

def replica(j,z):
    fields,pins={},{}
    for field,arm in [('signed','S22'),('second','S22_2209'),('energy','R22_REDRAW')]:
        bank={w:(z[f't{w}'],z[f'{field}{w}']) for w in s.GLOBAL}
        views=read22.context(len(j),bank)
        for w,(v,c) in views.items():
            fields[f'{field}{w}']=digest(v)
            key=f'support{w}'
            h=digest(c.astype('<i8'))
            assert fields.setdefault(key,h)==h
        for rule in (('both','240','960','no_short') if field=='signed' else ('both',)):
            curve,penalty=bg.revise(j,views,rule=rule)
            fields[field+'_'+rule]=digest(penalty)
            pins[arm if rule=='both' else arm+'_'+rule.upper()]=digest(curve)
    return fields,pins

def compare(curves,fields,expected,reference):
    assert fields==reference and len(fields)==18
    assert len(curves)==6 and all(expected[a]==h for a,h in curves.items())

def validate_cell(v,policy):
    assert v['cases']==1 and v['points']>=2 and v['submitted']+v['rejected']==1
    assert 0<=v['far']<=v['normal']<=v['paid']<=2 and v['submitted']==int(v['paid']>0)
    assert policy=='offer' or v['paid']==2
    assert 0<=v['exact']<=v['within1']<=v['within2']<=v['singles']<=v['positive']
    assert v['exact']<=v['hits']<=v['positive']

def raw(z,name,pin):
    data=z.read(name)
    assert digest(data)==pin
    return data

def get(z,name,pin):
    return json.loads(raw(z,name,pin))

def maps(z,b,book,tables):
    done=json.loads(z.read('replica_maps/done.json'))
    assert done['parent']==book['book'] and done['code']==sha(H/'peer_maps22.py')
    seen={}
    for k in b.keys:
        r=book['files'][k]
        i=r['name']
        meta=get(z,f'replica_maps/{i}.json',done['files'][i])
        assert meta['source']==r['receipt'] and meta['code']==done['code'] and meta['n']==b.idx[k]['n']
        if i not in seen:
            data=arrays(H/'peer_bank'/(i+'.npz'),r['output'])
            j=arrays(OLD/'historical'/(k+'.npz'),b.idx[k]['tracks'])['J14']
            assert digest(j)==b.idx[k]['j']
            fields,curves=replica(j,data)
            seen[i]=(fields,curves,b.idx[k]['j'])
        fields,curves,h=seen[i]
        if h!=b.idx[k]['j']:
            data=arrays(H/'peer_bank'/(i+'.npz'),r['output'])
            j=arrays(OLD/'historical'/(k+'.npz'),b.idx[k]['tracks'])['J14']
            assert digest(j)==b.idx[k]['j']
            fields,curves=replica(j,data)
        compare(curves,fields,b.books['S22'][k]['fields'],meta['fields'])
    assert len(seen)==852 and seen.keys()==done['files'].keys()
    tables['cache'].append(dict(head('All870','S22','independent',870),inputs=len(seen),
                                 comparisons=870*18,curves=870*6,mismatches=0))

def add_context(out,label,cell):
    out[label,'support'].update(queries=1,available=int(cell['available']))
    assert len(cell['stats'])==(8 if cell['available'] else 0)
    for field,v in cell['stats'].items():
        out[label,field].update(v)

def context_rows(tables,ctx,panel):
    for (label,field),z in sorted(ctx.items()):
        n=z['queries'] if field=='support' else z['frames']
        tables['phase'].append(dict(head(panel,'CONTEXT',label+'/'+field,n),**z))

def controls(z,b,book,tables):
    plan=get(z,'controls_plan.json',controlcheck22.PLAN)
    accept=json.loads(z.read('controls_check/accepted.json'))
    done=get(z,'controls/done.json',accept['parent'])
    recipe=get(z,'controls/recipe.json',done['pin'])
    assert recipe['plan']==accept['plan']==controlcheck22.PLAN and recipe['bank']==book['book']
    assert len(done['files'])==852 and accept['counts']['frames']==7547 and accept['max_abs']<=.001
    tune=set(load(H/'context_keys.json',b.cfg['tuning']))
    signals={b.idx[k]['signal'] for k in tune}
    assert len(tune)==len(signals)==48 and digest(encode(sorted(signals)))==plan['panel']
    matched=Counter()
    ctx=defaultdict(Counter)
    phase=defaultdict(list)
    for k in sorted(tune|b.prev.repeat):
        rec=book['files'][k]
        name=rec['name']
        r=get(z,'controls/'+name+'.json',done['files'][name])
        assert r['parent']==rec['receipt'] and r['pin']==done['pin']
        data=arrays(H/'peer_bank'/(name+'.npz'),rec['output'])
        if k in tune:
            controlcheck22.context_check(data,r['controls'])
            old=arrays(OLD/'g21'/(k+'.npz'),b.idx[k]['energy'])
            for w in s.GLOBAL:
                for j,donors in choices(old[f't{w}'],w,old[f'w{w}_l4']):
                    c=r['controls'][f'{w}/{j}']
                    assert bool(donors)==bool(c['donors'])
                    matched.update(queries=1,available=int(bool(donors)))
                    if donors:
                        matched.update(ordered=int(donors==c['donors']),same_set=int(set(donors)==set(c['donors'])))
                    add_context(ctx,str(w),dict(available=bool(donors),
                        stats=fixture_score22.context(c) if donors else {}))
        if k in b.prev.repeat:
            blob=raw(z,'controls/'+name+'.npz',r['output'])
            with np.load(io.BytesIO(blob),allow_pickle=False) as f:
                x=dict(f)
            controlcheck22.phase_check(b.idx[k]['n'],x,data,r['phase'])
            y=b.labels(k)[0].astype(bool)
            for style in ('axis','plain'):
                d={key.removeprefix(style+'_'):v for key,v in x.items() if key.startswith((style+'_','t'))}
                phase[style].append(diagnose22.phase(y,read21.phased(d)))
    assert matched['queries']==accept['counts']['queries'] and matched['available']==accept['counts']['supported']
    tables['phase'].append(dict(head('Tuning48','CONTEXT','donors',48),**matched))
    context_rows(tables,ctx,'Tuning48')
    for style in ('axis','plain'):
        summary22.phase(tables,'Probe42',style,phase[style])

def fixture(z,b,book,tables):
    cfg=get(z,'synthetic_plan.json',fixture_score22.PLAN)
    lock=get(z,'fixture_lock.json',fixture_score22.LOCK)
    inputs=get(z,'fixture_data/index.json',lock['index'])
    done=json.loads(z.read('fixture_score/done.json'))
    rd=get(z,'fixture_read/done.json',done['source'])
    bank=get(z,'synthetic/done.json',rd['parent'])
    recipe=get(z,'synthetic/recipe.json',bank['pin'])
    assert done['code']==sha(H/'fixture_score22.py') and done['lock']==cfg['lock']==fixture_score22.LOCK
    assert rd['reverse'] is True and rd['code']==fixture_score22.READER and rd['plan']==recipe['plan']==fixture_score22.PLAN
    assert recipe['bank']==book['book'] and bank['utc']<=rd['start']<rd['utc']<done['start']
    assert len(inputs)==412 and done['files'].keys()==rd['files'].keys()==bank['files'].keys()==inputs.keys()
    cells,ctx=defaultdict(Counter),defaultdict(Counter)
    counts=Counter()
    seen=set()
    for k,h in done['files'].items():
        part=get(z,'fixture_score/'+k+'.json',h)
        meta=get(z,'synthetic/'+k+'.json',bank['files'][k])
        assert part['code']==done['code'] and part['source']==done['source']
        assert rd['files'][k]['source']==bank['files'][k] and meta['input']==inputs[k]['h']
        assert len(part['rows'])==inputs[k]['rows']==rd['files'][k]['rows']
        for i,row in enumerate(part['rows']):
            key=tuple(row['key'])
            lane,seed,background,kind=key
            assert key not in seen and 22000<=seed<22600 and background in ('wave','step','drift')
            seen.add(key)
            counts[lane]+=1
            label=lane+'/'+background+'/'+kind
            assert len(row['cells'])==(84 if lane=='main' else 66)
            for field,values in row['cells'].items():
                scope,arm,policy=field.split('/')
                validate_cell(values,policy)
                cells[lane,arm,label+'/'+scope+'/'+policy].update(values)
            for ref,pairs in row.get('pair',{}).items():
                for arm,v in pairs.items():
                    cells[lane,arm,label+'/delta/'+ref].update(v,cases=1)
            for arm,v in row.get('prefix',{}).items():
                cells[lane,arm,label+'/probe'].update(v,cases=1)
            assert ('context' in row)==(i in cfg['panel'].get(k,[]))
            if 'context' in row:
                counts['panel']+=1
                for name,c in row['context'].items():
                    zone='inside' if c['interior'] else 'other'
                    add_context(ctx,lane+'/'+name.split('/')[0]+'/'+zone,c)
    assert counts==done['counts']==dict(main=12600,length=240,position=300,panel=96)
    for (lane,arm,scope),v in sorted(cells.items()):
        assert v['cases']==(600 if lane=='main' else 20)
        tables['dense'].append(dict(head('Synthetic',arm,scope,v['cases']),**v))
    context_rows(tables,ctx,'Synthetic96')

def run(mode,pin,tag,receipt):
    from open22 import Open
    env()
    start=time.time()
    b=Open(pin)
    assert mode in return22.JOBS and tag=='return'+mode+'1'
    r=load(R/(tag+'.json'),receipt)
    assert r['code']==sha(H/'return22.py') and r['mode']==mode
    book=load(H/'validate_bank/accepted.json',b.opened['parents']['signed'])
    path=H/(tag+'.zip')
    return22.inspect(path,return22.members(mode),r['archive'])
    t=defaultdict(list)
    with zipfile.ZipFile(path) as z:
        for job in return22.JOBS[mode]:
            req=json.loads(z.read(job+'.request'))
            assert req['pin']==sha(H/req['script']) and json.loads(z.read(job+'.exit'))['code']==0
        {'maps':maps,'controls':controls,'fixture':fixture}[mode](z,b,book,t)
    dest=H/('evidence_'+mode)
    dest.mkdir()
    for name,rows in t.items():
        save(dest/(name+'.csv'),rows)
    print('EVIDENCE',mode,{k:len(v) for k,v in t.items()},write(dest/'done.json',
        dict(pin=pin,code=sha(__file__),receipt=receipt,tag=tag,files={k:sha(dest/(k+'.csv')) for k in t},
             start=start,utc=time.time(),cpu=time.process_time())))

if __name__=='__main__':run(*sys.argv[1:])
