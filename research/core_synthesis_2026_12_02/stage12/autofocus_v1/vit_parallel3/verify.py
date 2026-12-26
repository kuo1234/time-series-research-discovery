"""Python 3.11+ standard library. Run the copy at the review commit, not code from the ZIP."""
import sys, csv, io, json, hashlib, re, stat, gzip, zipfile, math, itertools, statistics
from collections import Counter, defaultdict
from pathlib import Path
if not __debug__: raise RuntimeError('Do not use -O')
sha=lambda b:hashlib.sha256(b).hexdigest()
FREEZE='bceeac44f0a452a270554e4637dd49b86c071eb5d4f101fe311f27eeb38fd1a2'
PIN='991e4af4152237d6e793ca1f35548d3131dc8b11aaccd3540594bee66e9352ea'
EXPECTED=dict(REAL=870,DEV3=320,CHECK3=1280,SHIFT3=640,STRESS3=480)
def byte_lanes(mat):
    b=bytearray(4*len(mat));b[::4]=mat;return b
def close(u,v):assert abs(float(u)-float(v))<1e-9,(u,v)
def contents(z):
    names=z.namelist();assert len(set(names))==len(names)<500 and len({n.casefold() for n in names})==len(names)
    for f in z.infolist():
        assert re.fullmatch(r'[a-zA-Z0-9_.\-/]+',f.filename) and not set(f.filename.split('/'))&{'','.','..'}
        assert not stat.S_ISLNK(f.external_attr>>16) and f.file_size<250_000_000
    manifest=z.read('manifest.sha256').decode('ascii').splitlines();files={}
    for row in manifest:
        h,k=row.split('  ');assert k not in files and re.fullmatch('[a-f0-9]{64}',h);files[k]=h
    assert set(files)==set(names)-{'manifest.sha256'}
    for k,h in files.items():
        with z.open(k) as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h,k
    assert files['transfer.json']==PIN
    for k,h in json.loads(z.read('transfer.json')).items():assert files[k]==h,k
    assert files['freeze.json']==FREEZE
    return files

def baseline(d):
    assert d['status']=='PASS' and d['files']==870 and d['K']==5551 and d['short']==[380,396,416,449]
    for a,v in zip(('M2','W2_L4','N0'),(.6775200208320329,.6821044428380216,.5191277370895929)):close(d['native'][a],v)

def verify(archive):
    files=contents(archive);obj=lambda p:json.loads(archive.read(p));counts=Counter()
    def rows(k):
        with archive.open(k) as f:
            stream=gzip.GzipFile(fileobj=f) if k.endswith('.gz') else f
            with io.TextIOWrapper(stream,encoding='utf8',newline='') as t:
                it=csv.reader(t);h=next(it);assert len(h)==len(set(h));n=0
                for a in it:
                    assert len(a)==len(h),(k,n);n+=1;yield a
                assert counts.setdefault(k,n)==n
    def table(n):return rows(n+'.csv.gz')
    def group(n):return itertools.groupby(table(n),lambda x:x[1])
    fr=obj('freeze.json');f=fr['required_before_freeze'];assert f['code_commit']=='8b5f9aa45039768f03076adfe159fe6ea8f07c99'
    for k,h in fr['files'].items():assert files[k]==h
    for k,h in [('arm_registry.csv','arm_registry_sha256'),('env.json','env_sha256'),('receipts/dev.json','dev_receipt_sha256')]:assert files[k]==f[h]
    b=obj('receipts/B0.json');baseline(b)
    bad=obj('receipts/B0.json');bad['short'][0]+=1
    try:baseline(bad)
    except AssertionError:pass
    else:raise AssertionError('changed B0 accepted')
    assert obj('receipts/batch_terminal.json')['splits']==dict.fromkeys(EXPECTED,'DONE')
    audits={};seals=obj('receipts/seals.json')
    for s,n in EXPECTED.items():
        t=seals[s];q=obj('receipts/'+s+'_audit.json');audits[s]=q['scores'];assert q['opened']==t['opening'] and t['files']==q['files']==n and q['status']=='DONE' and q['max_error']<=1e-9
        for k,v in q['receipts'].items():assert files[f'receipts/{s}_{k}.json']==v
        assert t['started']<=t['sealed']<=t['opened']<=q['start']<=q['end']
        if s!='DEV3':assert t['freeze']==FREEZE and f['utc']<=t['started']
        if s not in ['DEV3','REAL']:assert f['utc']<obj(f'receipts/{s}_input.json')['time']
    roster={k:(s,src,scope,int(block),var) for s,k,src,scope,o,block,var in rows('roster.csv')};assert len(roster)==counts['roster.csv']==3590 and Counter(v[0] for v in roster.values())==EXPECTED and all(re.fullmatch('[a-f0-9]{20}',k) for k in roster)
    ev=defaultdict(dict);old={k for k,v in roster.items() if v[2]=='old'};assert len(old)==350
    for s,k,eid,c in table('alarm/events'):
        assert eid not in ev[k] and c in '0123' and re.fullmatch('[a-f0-9]{14}',eid);ev[k][eid]=int(c)
    den={}
    for s,k,*d in table('stats/counts'):
        T,N,sh,one,lg,pr,norm,tiny,mid=map(int,d);assert s==roster[k][0] and k not in den and N==sh+lg==len(ev[k]) and sh==one+tiny+mid
        assert [list(ev[k].values()).count(i) for i in range(4)]==[one,tiny,mid,lg];den[k]=(T,N,sh,lg,pr,norm)
    assert den.keys()==roster.keys()
    reg=list(rows('arm_registry.csv'));arms={};locset={( *mode.split('/'),a) for typ,a,sc,mode,role in reg if typ=='local'};assert len(locset)==291
    rank=defaultdict(dict);status=defaultdict(Counter);seen=set()
    for k,gp in group('rank/rank'):
        s,src,scope,block,v=roster[k];assert k not in seen;seen.add(k);names={a for typ,a,sc,mode,role in reg if typ=='rank' and (s in sc.split('|') or (sc=='REAL_U350' and k in old))};arms[k]=names
        need={(a,m) for a in names for m in (['NONE'] if a.startswith('PERM') else ['NONE','Bi','CAP240'])};T,N,sh,lg,pr,norm=den[k]
        for x in gp:
            a,m,st=x[2],x[3],x[6];need.remove((a,m));assert x[0]==s and int(x[4])==T and int(x[5])>0 and st==('NO_CLASS' if norm in (0,T) else 'DIAGNOSTIC_ONLY' if a.startswith('PERM') else 'OK');status[s][st]+=1
            if st=='OK':
                assert all(math.isfinite(float(v)) for v in x[10:23]) and 0<=float(x[22])<=1e-9
                if m=='NONE':rank[k][a]=float(x[14])
            elif st=='DIAGNOSTIC_ONLY':assert math.isfinite(float(x[23])) and x[14]==''
        assert not need
    assert seen==roster.keys() and status==audits
    for a,v in b['native'].items():close(statistics.mean(rank[k][a] for k in old),v)
    authors=defaultdict(Counter);seen=set();alphas=['0.1','0.01','0.001']
    for k,gp in group('alarm/alarms'):
        assert k not in seen;seen.add(k);need={(a,m,l) for a in arms[k] if not a.startswith('PERM') for m in ['Bi','CAP240'] for l in alphas+['K_M2']+(['K_N0'] if k in old else [])};T,N,sh,lg,pr,norm=den[k];budget={}
        for s,_,a,m,l,*v in gp:
            need.remove((a,m,l));tp,fp,fn,tp11,fp11,fn11,pts,wrong,frag,cs,c1,cl,cp,ps,p1,pl,pp,miss=map(int,v)
            assert tp11+fn11==N==fn+cs+cl and ps<=cs<=sh and pl<=cl<=lg and wrong<=min(pts,norm) and miss==int(N>0 and N==fn)
            if l.startswith('K_') or (l=='0.1' and a in ['M2','N0']):assert budget.setdefault((m,a if l=='0.1' else l[2:]),pts)==pts
            if k in old and a in b['author'] and m=='Bi' and l in alphas:authors[a,roster[k][1],l].update(tp=tp,fp=fp,fn=fn)
        assert not need
    assert seen==roster.keys()
    def f1(c):return 2*c['tp']/(2*c['tp']+c['fp']+c['fn']) if c['tp'] else 0
    for a,v in b['author'].items():close(statistics.mean(max(f1(authors[a,u,x]) for x in alphas) for u in {roster[k][1] for k in old}),v)
    print('PASS seals, frozen arm registry, native score rows, overlap & 1:1, B0, changed-value rejection',flush=True)
    # Each file is a contiguous block. Join large streams with bounded memory.
    def grouped(n):
        g=group(n);return next(g,None),g
    (sg,si),(fg,fi),(pg,pi)=map(grouped,['local/slots','local/four','local/pairs']);seen=set();shorts=Counter();tot=Counter();l1=defaultdict(Counter)
    for k,gg in group('local/windows'):
        assert k not in seen;seen.add(k);expected={};budget={};hits={};s,src,scope,block,var=roster[k];T,N,sh,lg,pr,norm=den[k];old0=scope=='old';events=ev[k]
        for x in gg:
            sig=tuple(x[2:6]);assert sig not in expected;K,width,short,one,long,pair,normal,repeat,window,*near,tiny,mid=map(int,x[6:-1]);hit=set(x[-1].split(';'))-{''};hits[sig]=hit
            assert len(hit)==short+long==K-normal-repeat and one+tiny+mid==short and window<=min(K,N) and near==sorted(near) and near[-1]<=N
            assert sum(events[e]==3 for e in hit)==long and budget.setdefault(sig[:3],(K,width))==(K,width);expected[sig]=[K,normal,repeat,pair]
            if old0 and sig[:3]==('M2','Bi','K'):shorts[sig[-1]]+=short;tot[sig[-1]]+=K
            if sig[:3]==('M2','Bi','K') and sig[-1] in ['A','L1_SAFE']:l1[scope][sig[-1]]+=short
        assert set(expected)==locset and fg[0]==k;contrasts=set()
        for x in fg[1]:
            sig=tuple(x[2:6]);ref=x[6];assert (sig,ref) not in contrasts;contrasts.add((sig,ref));a,b0,c,d,e,f0,g,h=map(int,x[7:]);m=hits[sig];n=hits[sig[:3]+(ref,)];common=m&n
            assert min(a,b0,c,d,e,f0,g,h)>=0 and a+b0+c+d==sh and e+f0+g+h==lg and a+e==len(common) and b0+f0==len(n-m) and c+g==len(m-n) and e==sum(events[t]==3 for t in common)
            if sig==('M2','Bi','K','L1_SAFE') and ref=='A':l1[scope]['lost']+=f0
        assert len(contrasts)==517;fg=next(fi,None)
        if pr:
            assert pg[0]==k;remaining=set(expected)
            for x in pg[1]:
                sig=tuple(x[2:6]);remaining.remove(sig);z=list(map(int,x[6:]));assert sum(z[:6])==pr and sum(z[6:])==expected[sig][3] and all(a<=b for a,b in zip(z[6:],z[:6]))
            assert not remaining;pg=next(pi,None)
        if sg and sg[0]==k:
            boxes={};used=set();actual=defaultdict(set)
            for x in sg[1]:
                sig=(x[2],x[3],x[4],x[5]);bid=x[6];order=int(x[7]);num=int(x[8]);pre=x[9];post=x[10];dup=int(x[11]);delta=int(x[12]);u=expected[sig];z=actual[sig]
                assert (sig,bid,order) not in used and 0<=order<num<=4 and abs(delta)<=2 and (pre=='NORMAL' or pre in events);used.add((sig,bid,order));u[0]-=1
                if not order:assert not delta and pre==post and boxes.setdefault((sig[:3],bid),(num,post))==(num,post)
                assert dup==(post in z)
                if post=='NORMAL':u[1]-=1
                else:z.add(post);u[2]-=dup
            for sig in expected:assert actual[sig]==hits[sig]
            sg=next(si,None)
        assert all(v[:3]==[0,0,0] for v in expected.values())
    assert not (sg or pg or fg) and seen==roster.keys() and [shorts[t] for t in 'ABCD']==b['short'] and set(tot.values())=={5551}
    assert l1['old']['L1_SAFE']==396 and [l1[t]['lost'] for t in ['CHECK3','SHIFT3']]==[4,1]
    print('PASS anonymous events, every slot, K, four cells, dense pairs, L1 protection checks',flush=True)
    for x in table('handoff/availability'):
        assert int(x[3])<=64 and int(x[18])>=int(x[8]) and int(x[17])>=int(x[8])+int(x[10]) and int(x[20])==int(x[10])
    assert obj('handoff/invalid_tests.json')['status']=='PASS'
    for x in table('rank/exchange'):
        assert int(x[5])==sum(int(u.split(':')[1]) for u in x[17].split(';') if u)==sum(int(u.split(':')[1]) for u in x[18].split(';') if u)
    order=defaultdict(list);draws={};labels={}
    for p,i,g,n,digest in rows('stats/bootstrap_order.csv'):
        assert len(order[p])==int(i) and draws.setdefault(p,digest)==digest;order[p].append(g)
    buf=io.BytesIO(gzip.decompress(archive.read('stats/weights.bin.gz')));actual={}
    for p,groups in order.items():
        n=len(groups);mat=buf.read(n*10000);assert len(mat)==n*10000 and sha(byte_lanes(mat))==draws[p];labels[p]=len(set(groups))
        assert all(sum(mat[i:i+n])==n for i in range(0,len(mat),n))
        if p not in ['U350','CHECK3','SHIFT3']:continue
        ids=[k for k,v in roster.items() if v[2]==('old' if p=='U350' else p) and k in rank];x=[0.]*n;y=[0]*n
        for k in ids:
            h=groups.index(roster[k][1]) if p=='U350' else roster[k][3];x[h]+=rank[k]['R1']-rank[k]['M2'];y[h]+=1
        def effect(w):return sum(t*u for t,u in zip(x,w))/sum(t*u for t,u in zip(y,w))
        dist=sorted(effect(mat[i:i+n]) for i in range(0,len(mat),n));lo,hi=statistics.quantiles(dist,n=40,method='inclusive')[::38];drops=[effect([a!=b for a in groups]) for b in set(groups)];actual[p]=[sum(x)/sum(y),lo,hi,min(drops),max(drops)]
    assert buf.read()==b'' and len(draws)==16
    pairs={};tested=set()
    for x in table('stats/paired'):
        sig=tuple(x[:6]);assert sig not in pairs;u,v,d,lo,hi,m,M=map(float,x[6:13]);valid=int(x[13]);sign=int(x[15]);stable=x[16];pairs[sig]=[m,M]
        if stable!='INSUFFICIENT':
            close(u-v,d);assert valid==10000 and int(stable)==int(min(sign*t for t in [d,lo,hi,m,M])>0)
        if sig[0] in actual and sig[1:]==('rank','NONE','R1','M2','VUS'):
            for a,b0 in zip(actual[x[0]],[d,lo,hi,m,M]):close(a,b0)
            tested.add(x[0]);assert int(stable)==int(x[0]!='U350')
    assert tested==actual.keys();seen=set()
    for sig,group0 in itertools.groupby(table('stats/leave_one'),lambda x:tuple(x[:6])):
        assert sig not in seen;seen.add(sig);values={x[6]:float(x[7]) for x in group0};assert values.keys()==set(order[sig[0]])
        if math.isfinite(pairs[sig][0]):close(min(values.values()),pairs[sig][0]);close(max(values.values()),pairs[sig][1])
    assert seen==pairs.keys()
    dec=obj('decision.json');gates=defaultdict(list)
    for p,t,c,v in rows('stats/gates.csv'):gates[t].append(int(v))
    assert {t:[sum(v),len(v)] for t,v in gates.items()}==dec['passed_total']=={'H':[6,6],'L1':[34,36],'L2':[19,28],'alarm':[70,96],'primary':[0,1],'transfer':[11,13]}
    assert dec['R1']=='NO_GO' and dec['L1']=='PROPOSAL_ONLY' and dec['H']=='INTERFACE_OK' and dec['baseline']=='M2-P0' and dec['VLM']==dec['JOIN']=='NOT_RUN'
    for name,n in obj('checks.json')['tables'].items():
        if name not in counts:
            for _ in rows(name):pass
        assert n==counts[name],name
    print('PASS',len(files)+1,'entries',len(counts),'tables',sum(counts.values()),'rows',len(pairs),'contrasts, 16 draw matrices, primary/confirmation CIs and decisions')

if __name__=='__main__':
    path=Path(sys.argv[1]);side=Path(str(path)+'.sha256');digest,name=side.read_text().split();assert name==path.name
    with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest
    with zipfile.ZipFile(path) as z:verify(z)
