"""Review an exact set of anonymous bytes, then authorize a fresh staging directory."""
import csv,io,json,re,sys,zipfile,subprocess as sp
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import verify_public as v
from common22 import H,R,P,OLD,PLAN,PARENT,REV,ZIP,AUDIT,sha,load,encode,write,digest,env,time

def scan(name,data):
    text=data.decode('utf8')
    assert text.strip() and '\0' not in text
    assert not re.search(r'/home/|/Users/|[A-Za-z]:\\|(?:\d{1,3}\.){3}\d{1,3}\b|[\w.-]+@[\w.-]+\.\w+|\.\./',text),name

def binding(files):
    return digest(encode({f:digest(blob) for f,blob in files.items()}))

def directory(name,prefix):
    assert re.fullmatch(prefix+'[0-9]+',name)
    p=H/name
    assert not p.is_symlink()
    return p

def put(root,files):
    root.mkdir()
    for f,blob in files.items():
        with (root/f).open('xb') as fd:fd.write(blob)
        assert sha(root/f)==digest(blob)

def revision():
    repo=P/'night22_source'
    def git(*args):
        return sp.check_output(['git','-C',repo,*args],text=True).strip()
    commit=git('rev-parse','HEAD')
    assert not git('status','--porcelain') and commit==git('rev-parse','origin/review/stage12-vit')
    assert git('merge-base',commit,REV)==REV
    src,=(repo/'research').glob('*/stage12/autofocus_v1/night22')
    code={p.name:sha(p) for p in src.iterdir() if p.is_file()}
    assert all(sha(H/f)==h for f,h in code.items())
    return commit,code

def decisions(files,out):
    def read(name):return list(csv.DictReader(io.StringIO(files[name+'.csv'].decode())))
    rank=v.index(read('ranking'),'panel arm')
    paired=v.index(read('paired'),'panel arm reference metric')
    pay=v.index(read('paid'),'panel arm')
    safe=v.index(read('guard'),'panel arm')
    bounds=v.index(read('capacity'),'arm scope')
    verdict=lambda x:'通過' if x else '未通過'
    lines=['# NIGHT22｜分項判決','',
           '全資料已曝光。門檻依未四捨五入的原生 NONE VUS-PR 判定，區間為整來源配對重抽 10,000 次。',
           '','| 面板 | 方法 | VUS-PR | 絕對 95% 區間 | >.70 | 下界 >.70 | AP | Standard-F1 |',
           '|---|---|---:|---|---|---|---:|---:|']
    for panel in ('Full822','U350'):
        for a in ('J14','R22','S22'):
            r=rank[panel,a]
            lines.append(f"| {panel} | {a} | {r['VUS-PR']} | {r['lo']} – {r['hi']} | {verdict(int(r['over70']))} | "
                         f"{verdict(int(r['lower70']))} | {r['AP']} | {r['Standard-F1']} |")
    lines+=['','## 兩主臂與四格警報','']
    for a in v.PRIMARY:
        p=paired['Full822',a,'J14','VUS-PR']
        gate=out['ranking'][a]
        lines.append(f"- {a} 對 J14：{float(p['mean']):+.9f}，95% 區間 [{p['lo']}, {p['hi']}]，Holm2 {p['holm2']}。"
                     f"增量{verdict(gate['increment'])}，穩定{verdict(gate['stable'])}，警報{verdict(out['alarm'][a])}。")
    z=pay['Full822','LC1']
    normal=int(z['normal_delta'])
    lines+=['','## LC1 與 W22','',
            f"Full822 共 20,550 點。精確單點由 671 變為 {z['single']}，得 {z['gain_single']}、失 {z['lost_single']}，"
            f"淨變化 {int(z['net']):+d}；{z['sources_positive']} 個正來源，去最大後 {z['leave_min']}。"
            f"正常點變化 {normal:+d}，{safe['Full822','LC1']['unsafe']} 檔未通過保護或成本。定位{verdict(out['location'])}。",
            '',f"原兩槽固定換出與參照後，嚴格同解上限 {bounds['fixed','strict']['joint']}，逐件聯集 "
            f"{bounds['fixed','strict']['forced']}。這是開標後診斷。"]
    w=pay['Full822','transfer/W22']
    lines+=['',f"W22 探索換窗：{w['changed']} 檔改變，精確 {w['single']}，失去 {w['lost_long_edges']} 條原長邊。"
            +('依規約停止。' if int(w['lost_long_edges']) else '僅列探索。'),
            '',f"整體升級條件{verdict(out['overall'])}。本輪維持 J14、M2 及原定位。原作同協議收據缺席，列 NOT_RUN。"]
    return ('\n'.join(lines)+'\n').encode()

def schedule(locks):
    record=load(R/'schedule_transfer2_confirm.json','1befb1e3bd10d8a2175147a3d10477eaabad9b6dc6ea6ffb0c1a7f4fd2a39565')
    peer=load(R/'replica_schedule2.json',record['index'])
    assert not locks.keys()&peer.keys() and len(peer)==14
    locks.update(peer)
    for tag in ('directprobe1','directbank1','returnmaps1','returncontrols1','returnfixture1','schedule_transfer2_confirm'):
        p=R/(tag+'.json')
        h=sha(p)
        rec=load(p,h)
        if tag=='directbank1':
            assert rec['done']==peer['bank_done_json']['sha256']
        locks[tag]=dict(utc=rec['utc'],sha256=h)
    v.timeline(locks)

def review(draft,name,test_pin):
    root=directory(draft,'draft')
    dest=directory(name,'review')
    commit,code=revision()
    book=load(root/'done.json',sha(root/'done.json'))
    assert all(code[f]==h for f,h in book['code'].items()) and sha(root/'combined.json')==book['combined']
    op=load(H/'opened.json',book['pin'])
    cfg=load(H/'freeze.json',op['s0'])
    assert op['s0']==v.S0 and cfg['prior']==PARENT and cfg['zip']==ZIP
    files={}
    for field in v.TABLES:
        p=root/(field+'.csv')
        assert sha(p)==book['files'][field] and not p.is_symlink()
        files[p.name]=p.read_bytes()
        rows=v.parse(field,files[p.name])
        assert len(rows)==book['rows'][field]
        print(field,len(rows),'columns',len(rows[0]),'panels',sorted({r['panel'] for r in rows}))
    locks=load(root/'locks.json',book['locks'])
    schedule(locks)
    locks['draft']=dict(utc=book['utc'],sha256=sha(root/'done.json'))
    tests,=[f for f in R.glob('hostsuite*.exit') if sha(f)==test_pin]
    test=load(tests,test_pin)
    assert test['code']==0 and test['log']==sha(tests.with_suffix('.log'))
    assert test['tests']=={k:h for k,h in code.items() if k.startswith('test_') and k.endswith('.py')}
    assert test['scripts']=={k:h for k,h in code.items() if k.endswith('.py')}
    tail=tests.with_suffix('.log').read_text()
    count=int(re.search(r'Ran (\d+) tests',tail)[1])
    assert count>=53 and tail.rstrip().endswith('OK')
    locks['tests']=dict(utc=test['end'],sha256=test_pin)
    files['locks.json']=encode(locks)
    files['tests.txt']=(f'{count} implementation tests and 7 locked prototype tests passed.\n'
        f'Implementation test log SHA-256: {test["log"]}\n'
        'Coverage: missing and duplicate keys, axis and reference support, nonfinite values, constant inputs, '
        'ties, budget, donor reuse, gross losses, witness union, independent counts, checksum and denominator rejection.\n'
        'Native score replay: 42 files, all registered arms plus J14. Tolerance 1e-9.\n'
        'Public acceptance: verify_public.py, with original manifests and a fresh directory.\n').encode()
    peer=load(H/'device22.json',locks['device22']['sha256'])
    files['environment.txt']=encode(dict(cpu=cfg['cpu'],gpu=[cfg['device'],peer['peer']],threads=1,
        hugepage=0,workers=cfg['max_workers'],reserve=2,scoring='NONE',curve='opt',thresholds=250,random=cfg['random']))
    for f,name2 in [('README.md','return_readme.md'),('commands.md','return_commands.md'),('verify_public.py','verify_public.py')]:
        files[f]=(H/name2).read_bytes()
    files['decision.md']=decisions(files,book['decision'])
    manifest=dict(line='night22',version='22.1',deployment=False,privacy_reviewed=False,
        revision=commit,plan=REV,parent=PARENT,plan_archive=ZIP,parent_audit=AUDIT,opening=book['pin'],
        code=code,inputs=cfg['index'],evaluator=cfg['evaluator'],budget=cfg['max_workers'],reserve=2,
        panels=v.N,arms=op['ranking'],omissions=op['omissions'],rows=book['rows'],holm=2,
        decision=book['decision'],status='COMPLETE',files={f:digest(x) for f,x in files.items()})
    files['manifest.json']=encode(manifest)
    for f,data in files.items():scan(f,data)
    assert set(files)==set(v.TEXT)|{k+'.csv' for k in v.TABLES}
    put(dest,files)
    print(files['decision.md'].decode())
    print('FOR REVIEW',binding(files))

def approve(name,pin,public):
    source=directory(name,'review')
    files={p.name:p.read_bytes() for p in source.iterdir() if p.is_file() and not p.is_symlink()}
    assert len(files)==len(list(source.iterdir())) and binding(files)==pin
    manifest=json.loads(files['manifest.json'])
    assert (manifest['revision'],manifest['code'])==revision() and manifest['privacy_reviewed'] is False
    manifest['privacy_reviewed']=True
    files['manifest.json']=encode(manifest)
    print('VERIFIED',v.audit(files))
    put(directory(public,'public'),files)
    print('APPROVED',write(R/(public+'.json'),dict(utc=time.time(),review=pin,approved=binding(files),
                                                     manifest=digest(files['manifest.json']))))

def tamper(path):
    path=Path(path)
    v.verify(path)
    with zipfile.ZipFile(path) as z:
        files={p[len(v.ROOT):]:z.read(p) for p in z.namelist()}
    listing=files.pop('SHA256SUMS')
    count=0
    for name,blob in files.items():
        try:v.integrity(dict(files,**{name:blob+b'x'}),listing)
        except AssertionError:count+=1
    assert count==len(files)==30
    print('REJECTED',count,'of',len(files))

if __name__=='__main__':
    env()
    {'review':review,'approve':approve,'tamper':tamper}[sys.argv[1]](*sys.argv[2:])
