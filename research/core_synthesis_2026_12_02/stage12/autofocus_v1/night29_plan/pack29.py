"""Public ZIP contract and selected ledgers only. Never run code from a result ZIP."""
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile, ZIP_DEFLATED
from io import StringIO
import argparse
import csv
import json
import math

ROOT='night29_results_v1'
MAIN={'F29_DIRECT':'W_RX','R29_FIELD':'WIDE_RX','R29_EDGE':'W_RX','R29_MICRO':'S'}
JOBS=set('BASE29 P29 B29 S29 F29 R29 A29 G29 E29 Z29'.split())
TEXT=set('README.md decision.md dictionary.md commands.md environment.txt tests.txt manifest.json locks.json verify_public.py'.split())
KEY='job panel arm scope cell protocol'.split()
BASE=KEY+'version expected units missing status reason'.split()
TABLE={
    'jobs':'phase',
    'cache':'history shared fresh repeat max_error',
    'oracle':'domain metric v00 v10 v01 v11 trim fill interaction',
    'boundary':'band offered accepted rejected truth matched missed iou normal',
    'supply':'band available old possible paid gain lost',
    'field':'width phase frames valid flat active codes',
    'actions':'eligible altered advanced delayed same ties',
    'gpu':'scheduled completed reused fresh pad retries',
    'ranking':'base vus ap std_f1 lo hi',
    'paired':'base delta lo hi equal_lo equal_hi exceed p holm4',
    'groups':'group files vus_sum ap_sum f1_sum',
    'density':'thresholds vus first_jump top_true',
    'events':'base band total old kept gain lost hit decline',
    'budget':'k distinct duplicate normal runs dense_lost',
    'alarm':'base author one point normal empty boxes points harm',
    'guard':'checks mismatch',
    'frontier':'goal comparator status_detail evidence',
    'checks':'test result',
    'cost':'calls seconds peak_bytes'}
NAMES=TEXT|{t+'.csv' for t in TABLE}
BLOCK=set('id file file_id filename source_name series_id path coordinate coordinates scores labels truth_vector raw image secret'.split())
PROTOCOL=set('META BLIND NATIVE FAST_ONLY SYNTHETIC SHADOW LABEL_DIAGNOSTIC'.split())
STATES=set('OK NA STOP NOT_RUN INCOMPLETE INVALID WITHHELD'.split())


def need(test,msg):
    if not test:
        raise ValueError(msg)


def uints(r,names):
    values=[int(r[k]) for k in names.split()]
    need(min(values)>=0,names)
    return values


def check(data):
    need(set(data)==NAMES,'whitelist')
    jobs=set()
    family={}
    tests={}
    for name in sorted(data):
        text=data[name].decode('utf-8')
        need(text.strip() and '\0' not in text,name)
        if name.endswith('.json'):
            obj=json.loads(text)
            need(isinstance(obj,dict) and obj,name)
            if name=='manifest.json':
                need(obj.get('line')=='night29' and obj.get('exposed') is True
                     and obj.get('deployment') is False and obj.get('privacy_reviewed') is True
                     and obj.get('zero_shot') is True and obj.get('family')==MAIN,name)
        if not name.endswith('.csv'):
            continue
        t=name[:-4]
        rows=csv.DictReader(StringIO(text))
        h=rows.fieldnames or []
        need(len(set(h))==len(h) and set(BASE+TABLE[t].split())<=set(h),name)
        need(not {k.strip().lower() for k in h}&BLOCK,name)
        seen=set()
        for r in rows:
            need(None not in r and None not in r.values(),name)
            key=tuple(r[k] for k in KEY)
            need(key not in seen and all(v.strip() for v in key),key)
            seen.add(key)
            job,panel,arm,scope,cell,proto=key
            need(job in JOBS and proto in PROTOCOL and r['version']=='29.1',key)
            a,b,c=uints(r,'expected units missing')
            ok=r['status']=='OK'
            need(a==b+c and r['status'] in STATES and
                 ((ok and c==0) or (not ok and r['reason'].strip())),key)
            for val in r.values():
                try:
                    x=float(val)
                except ValueError:
                    continue
                need(math.isfinite(x),key)
            if t=='jobs':
                jobs.add(job)
            if t=='oracle':
                need(proto=='LABEL_DIAGNOSTIC',key)
            if t in ('ranking','paired'):
                need(proto in ('NATIVE','FAST_ONLY') and job in ('BASE29','E29','R29','G29')
                     and not arm.startswith(('DIAG','P29')),key)
                if scope=='primary' and panel=='All870':
                    book=family if t=='ranking' else tests
                    need(arm in MAIN and arm not in book and r['base']==MAIN[arm]
                         and a==870 and proto=='NATIVE',key)
                    book[arm]=r
            if not ok:
                continue
            if t=='oracle':
                x,y,z,w,m,n,i=[float(r[k]) for k in TABLE[t].split()[2:]]
                need(max(abs(m-(y-x+w-z)/2),abs(n-(z-x+w-y)/2),abs(i-(w-y-z+x)))<1e-9,key)
            if t=='boundary':
                n,i,j,g,v,u=uints(r,'offered accepted rejected truth matched missed')
                need(i+j==n and v+u==g and v<=i,key)
            if t=='events':
                n,o,h,g,l,y=uints(r,'total old kept gain lost hit')
                need(o==h+l and y==h+g and y+l<=n,key)
            if t=='gpu':
                n,k,i,j,_,_=uints(r,TABLE[t])
                need(k==i+j==n,key)
            if t=='budget':
                k,i,j,n=uints(r,'k distinct duplicate normal')
                need(k==i+j+n,key)
            if t=='ranking':
                need(all(0<=float(r[k])<=1 for k in ('vus','ap','std_f1'))
                     and (panel!='All870' or b==870),key)
            if t=='guard':
                need(int(r['mismatch'])==0,key)
        need(seen,name)
    need(jobs==JOBS and set(family)==set(tests)==set(MAIN),'jobs/family')
    p={}
    for arm,r in tests.items():
        need((r['status']=='OK')==(family[arm]['status']=='OK'),arm)
        if r['status']=='OK':
            n=int(r['exceed'])
            need(0<=n<=10000 and abs(float(r['p'])-(n+1)/10001)<1e-9,arm)
            p[arm]=float(r['p'])
        else:
            p[arm]=1.
    level=0.
    for j,arm in enumerate(sorted(p,key=p.get)):
        level=min(1.,max(level,(4-j)*p[arm]))
        need(abs(level-float(tests[arm]['holm4']))<1e-9,arm)


def sums(data):
    return ''.join(f'{sha256(data[k]).hexdigest()}  {k}\n' for k in sorted(data)).encode()


def verify(path):
    digest=sha256(path.read_bytes()).hexdigest()
    need(path.name==ROOT+'.zip' and path.with_suffix('.zip.sha256').read_text().split()
         ==[digest,path.name],'sidecar')
    with ZipFile(path) as z:
        names={ROOT+'/'+k for k in NAMES|{'SHA256SUMS'}}
        need(len(z.namelist())==len(names) and set(z.namelist())==names and z.testzip() is None,'members')
        data={k:z.read(ROOT+'/'+k) for k in NAMES}
        need(z.read(ROOT+'/SHA256SUMS')==sums(data),'hashes')
    check(data)


def build(src,out):
    need(src.is_dir() and not src.is_symlink(),'staging')
    files=list(src.iterdir())
    need({f.name for f in files}==NAMES and all(f.is_file() and not f.is_symlink() for f in files),'files')
    data={p.name:p.read_bytes() for p in files}
    check(data)
    data['SHA256SUMS']=sums(data)
    out.mkdir(exist_ok=True,parents=True)
    path=out/(ROOT+'.zip')
    side=path.with_suffix('.zip.sha256')
    need(not path.exists() and not side.exists(),'fresh output')
    with ZipFile(path,'x',ZIP_DEFLATED) as z:
        for k in sorted(data):
            z.writestr(ROOT+'/'+k,data[k])
    with side.open('x') as f:
        f.write(f'{sha256(path.read_bytes()).hexdigest()}  {path.name}\n')
    verify(path)
    return path


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.out:
        print(build(a.source,a.out))
    else:
        verify(a.source)
    print('Transport and selected ledgers only. Run the trusted scientific verifier separately.')
