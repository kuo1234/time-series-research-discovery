"""Rebuild descriptive comparisons from pinned public tables. Never loads detector code."""
from pathlib import Path
from hashlib import sha256
from collections import Counter, defaultdict
from math import fsum, isfinite
from statistics import fmean
import argparse
import csv
import io
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
NAMES = {
    'TopoVoid_02B_Acoustic':'TopoVoid-0.2B-Acoustic', 'DualRefKNN':'DualRefKNN',
    'DRkNN':'DR-kNN', 'MSGeomAD':'MSGeomAD', 'Syntropic_MP':'Syntropic-MP',
    'Syntropic':'Syntropic', 'TiFAD':'TiFAD', 'TiFAD_ZS':'TiFAD (ZS)',
    'KNN_MeanRef':'KNN-MeanRef', 'HYDRA':'HYDRA', 'HYDRA_Exact':'HYDRA (Exact)',
    'VETime':'VETime'
}


def check(ok, *args):
    if not ok:
        raise ValueError(args)


def csvrows(text):
    return list(csv.DictReader(io.StringIO(text)))


def files(cache, download):
    data = {}
    with (ROOT/'sources.csv').open() as stream:
        for r in csv.DictReader(stream):
            k = r['key']
            path = cache / k
            check(k not in data and re.fullmatch(r'(official|local)/[A-Za-z0-9_.-]+', k), k)
            if download and not path.exists():
                url = r['url']
                check(url.startswith('https://raw.githubusercontent.com/'), url)
                raw = subprocess.check_output(['curl','-fsS','--max-time','60','--retry','2',url])
                check(sha256(raw).hexdigest()==r['sha256'], k)
                path.parent.mkdir(parents=True,exist_ok=True)
                with path.open('xb') as f:
                    f.write(raw)
            raw = path.read_bytes()
            check(sha256(raw).hexdigest()==r['sha256'], 'digest', k)
            data[k] = raw.decode('utf-8-sig')
    check(len(data)==33, 'inventory')
    return data


def source(key):
    return key.split('_id_')[0].split('_',1)[1]


def register(d):
    sets = []
    for label, n in [('',870),('-Eva-Full',822),('-Tuning',48),('-Eva',350)]:
        txt=d['official/TSB-AD-U'+label+'.csv']
        keys=[r['file_name'] for r in csvrows(txt)]
        check(len(keys)==len(set(keys))==n, label)
        check(sha256(txt.encode()).hexdigest() in d['local/prepare.py'], label)
        sets.append(set(keys))
    all_u,full,tune,eva=sets
    check(full|tune==all_u and not full&tune and eva<full, 'set relations')
    check(Counter(map(source,full-eva))=={'UCR':152,'YAHOO':224,'WSD':86,'Stock':10}, 'new')
    counts=Counter(map(source,eva))
    check(len(counts)==23 and counts['UCR']==70 and counts['YAHOO']==30,'sources')
    return eva, counts


def metric(values, counts):
    check(Counter(values.keys())==Counter(counts.keys()),'sources')
    return fmean(values[k]/counts[k] for k in sorted(values))


def row(name, split, total, macro, u, y):
    vals=[total/350,macro,u/70,y/30,(total-u-y)/250,(total-u)/280,(total-y)/320]
    check(all(isfinite(x) and 0<=x<=1 for x in vals),name)
    return [name,split]+[format(x,'.9f') for x in vals]


def official(d,eva,counts,key):
    name=NAMES[key]
    html=d['official/TSB-AD-updated.html']
    tag,=re.findall(r'<tr><td data-sort="'+re.escape(name)+r'"(.*?)</tr>',html,re.S)
    cols=re.findall(r'<td[^>]*>(.*?)</td>',tag)
    check(len(cols)==8 and cols[-2] in ('✓','✗'),name)
    data=csvrows(d['official/Uni_'+key+'.csv'])
    check(len(data)==350 and {r['file'] for r in data}==eva, 'keys', name)
    group=defaultdict(list)
    for r in data:
        v=float(r['VUS-PR'])
        check(0<=v<=1,'VUS-PR',name)
        group[source(r['file'])].append(v)
    sums={s:fsum(v) for s,v in group.items()}
    total=fsum(sums.values())
    check(round(total/350,2)==float(cols[0]),'display',name)
    return row(name,'yes' if cols[-2]=='✓' else 'no',total,metric(sums,counts),sums['UCR'],sums['YAHOO'])


def local(d,counts,arm):
    def one(batch,scope):
        rows=csvrows(d['local/night'+batch+'-ranking.csv'])
        r,=[r for r in rows if r['arm']==arm and r['panel']==scope and r['mode']=='NONE']
        check(r['status']=='OK' and r.get('missing','0')=='0',arm,scope)
        if batch!='14':
            check(r['reference']=='absolute' and r['policy']=='native',r)
        return int(r['n']),float(r['vus' if batch=='14' else 'VUS-PR'])
    def total(scope,n):
        size,v=one('20',scope)
        check(n==size,scope)
        return n*v
    t=total('U350',350)
    for batch in ('14','16','21'):
        size,v=one(batch,'U350')
        check(size==350 and abs(v-t/350)<1e-12,batch,arm)
    f=total('Full822',822)
    check(abs(f-t-total('New472',472))<1e-9,'panels')
    u=f-total('NoUCR',600)-total('UCR152',152)
    y=f-total('NoYAHOO',568)-total('YAHOO224',224)
    cs=[r for r in csvrows(d['local/night21-cluster.csv']) if r['arm']==arm and
        r['panel']=='U350' and r['mode']=='NONE' and r['reference']=='absolute' and
        r['policy']=='native' and r['metric']=='VUS-PR']
    check(len(cs)==len({r['group'] for r in cs})==23 and
          sorted(int(r['units']) for r in cs)==sorted(counts.values()),arm)
    check(all(r['status']=='OK' and r['missing']=='0' for r in cs),arm)
    check(abs(fsum(float(r['total']) for r in cs)-t)<1e-9,arm)
    for n,s in [(70,u),(30,y)]:
        check(sum(int(r['units'])==n and abs(float(r['total'])-s)<1e-9 for r in cs)==1,arm,n)
    macro=fmean(float(r['total'])/int(r['units']) for r in cs)
    return row(arm,'local',t,macro,u,y)


def build(d):
    eva,counts=register(d)
    rows=[official(d,eva,counts,key) for key in NAMES]
    rows.extend(local(d,counts,k) for k in ('M2','J14'))
    return rows


PAIRS=[('DualRefKNN','DRkNN'), ('TiFAD','TiFAD_ZS'), ('Syntropic_MP','Syntropic'),
       ('TopoVoid_02B_Acoustic','DualRefKNN'), ('MSGeomAD','KNN_MeanRef')]


def public_pairs(d):
    # Only public rows have matching file IDs. Report the mass of improvements and losses separately.
    yield ['left','right','n','mean_delta','file_pos','file_zero','file_neg','source_pos','source_zero',
           'source_neg','min_drop_one','max_drop_one','positive_mass','negative_mass']
    for left,right in PAIRS:
        a,b=[{r['file']:float(r['VUS-PR']) for r in csvrows(d['official/Uni_'+m+'.csv'])}
             for m in (left,right)]
        check(len(a)==350 and a.keys()==b.keys(),left,right)
        groups=defaultdict(list)
        delta=[]
        for k in sorted(a):
            x=a[k]-b[k]
            delta.append(x)
            groups[source(k)].append(x)
        def signs(vs):
            return [str(sum(x>1e-12 for x in vs)),str(sum(abs(x)<=1e-12 for x in vs)),
                    str(sum(x< -1e-12 for x in vs))]
        omit=[(fsum(delta)-fsum(xs))/(350-len(xs)) for xs in groups.values()]
        yield [NAMES[left],NAMES[right],'350',format(fmean(delta),'.9f')]+signs(delta)+signs(
            [fmean(xs) for xs in groups.values()])+[format(x,'.9f') for x in (
            min(omit),max(omit),fsum(max(x,0) for x in delta)/350,fsum(min(x,0) for x in delta)/350)]


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('cache',type=Path)
    ap.add_argument('--fetch',action='store_true',help='Fetch missing pinned public files with curl')
    ap.add_argument('--print-table',action='store_true')
    ap.add_argument('--print-pairs',action='store_true')
    args=ap.parse_args()
    d=files(args.cache,args.fetch)
    result=build(d)
    pairs=list(public_pairs(d))
    if args.print_pairs:
        csv.writer(sys.stdout,lineterminator='\n').writerows(pairs)
        return
    header=['method','train_split','u350','source_equal','ucr70','yahoo30','other250','ex_ucr280','ex_yahoo320']
    if args.print_table:
        csv.writer(sys.stdout,lineterminator='\n').writerows([header]+result)
        return
    with (ROOT/'comparison.csv').open() as f:
        check(list(csv.reader(f))==[header]+result, 'comparison.csv drift')
    with (ROOT/'paired_external.csv').open() as f:
        check(list(csv.reader(f))==pairs, 'paired_external.csv drift')
    doc=(ROOT/'README.md').read_text()
    for name,flag,*scores in result:
        status={'yes':'有','no':'無','local':'本地自參照'}[flag]
        line='|'.join(['',name,status]+[f'{float(v):.6f}' for v in scores[:5]]+[''])
        check(doc.count(line)==1,name,'rounded table')
    for pair in pairs[1:5]:
        a,b,_,delta,*rest=pair
        a='TopoVoid' if a=='TopoVoid-0.2B-Acoustic' else a
        line=f'|{a} − {b}|{float(delta):+.6f}|'+ '／'.join(rest[:3])+'|'+'／'.join(rest[3:6])+'|'
        line+=f'{float(rest[6]):+.6f} 到 {float(rest[7]):+.6f}|'.replace('-','−')
        check(doc.count(line)==1,line,'paired table')
    print('PASS 33 pinned inputs, four rosters, 12 external methods, 2 local references')


if __name__=='__main__':
    main()
