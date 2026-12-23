"""Run from E, Python standard library only."""
import csv
from collections import defaultdict
from statistics import mean
from pathlib import Path

rows=list(csv.DictReader(open('events.csv')))
by=defaultdict(dict)
for r in rows:
    i=r['id']; key=(r['region'],r['system']); assert i not in by[key]
    by[key][i]=r
    st=list(map(int,r['selected'].split())); a,b,k=map(int,(r['a'],r['b'],r['K']))
    assert len(st)==k==(int(r['N'])+99)//100
    assert all((s-int(r['cut']))%60==0 and int(r['lo'])<=s<=int(r['hi'])-240 for s in st)
    assert all(t-s>=120 for s,t in zip(sorted(st),sorted(st)[1:]))
    n=sum(s<b and s+240>a for s in st)
    assert int(n>0)==int(r['hit']) and k-n==int(r['normal_windows'])
    assert r['N']==by[r['region'],'B0'][i]['N']

def table(head,body):
    def row(v): return '|'+'|'.join(map(str,v))+'|'
    return '\n'.join([row(head),row(['---']*len(head)),*map(row,body)])+'\n'

def names(items): return '、'.join(sorted(items)) or '—'
def hits(k): return {i for i,r in by[k].items() if i!='134' and int(r['hit'])}
def group(k):
    g=defaultdict(list)
    for i,r in by[k].items():
        if i!='134':g[{'496':'387','189':'081'}.get(i,i)].append(int(r['hit']))
    assert len(g)==9
    return mean(map(mean,g.values()))

out=[]
for region in ('main','C','C_unit','C_partial'):
    base=hits((region,'B0')); body=[]
    for key,d in by.items():
        if key[0]!=region:continue
        z=[r for i,r in d.items() if i!='134'];assert len(z)==11
        avg=lambda k:mean(float(r[k]) for r in z)
        total=lambda k:sum(int(r[k]) for r in z)
        p=[r for r in z if r['fp']]; fp=sum(int(r['fp']) for r in p);seg=sum(int(r['segments']) for r in p)
        rate=mean(int(r['fp'])/int(r['normal_points']) for r in p)
        h=hits(key); special={r['id'] for r in z if r['source']=='融合才中'}
        body.append([key[1],len(h),names(h-base),names(special),names(base-h),f"{avg('AP'):.4f}",f"{avg('VUS'):.4f}",f"{avg('VUS_Cv2'):.4f}" if region!='main' else '—',
            f"{total('normal_windows')}/{total('K')} ({total('normal_windows')/total('K'):.2%})",f'{rate:.3%}',fp,seg,f'{fp/seg:.1f}' if seg else '—',
            len(p),f"{avg('per1k'):.2f}",total('encodes')])
    out.append('## '+region+'（不含 #134）\n\n'+table('系統 中 補回 其中融合才中 流失 AP VUS-PR C原窗VUS 完全正常窗 p99正常率 超標點 段 平均段長 p99有效條 每千點編碼 編碼合計'.split(),body))

f=('main','F');body=[]
for key in by:
    if key[1].startswith('F-'):
        body.append([key[1],len(hits(key)),names(hits(key)-hits(f)),names(hits(f)-hits(key)),len(hits(key))-len(hits(f)),f'{group(key)-group(f):+.2%}'])
out.append('## 消融（移除後 − F）\n\n'+table('系統 中 新增 流失 Δ中 Δ組等權召回'.split(),body))
out.append(table(['左','右','交','聯','起點 J','原觸發','時間交','時間聯','時間 J','探索移除'],[list(r.values()) for r in csv.DictReader(open('jaccard.csv'))]))
for i in ('189','234'):
    body=[]
    for key,d in by.items():
        r=d[i];body.append([*key,r['K'],f"{float(r['best_mean']):.6f}",f"{float(r['kth']):.6f}",r['pre'],r['post'] or '—',r['status'],r['source']])
    out.append(f'## #{i}\n\n'+table('格 系統 K 最佳事件均值 末選均值 前 後 結果 來源'.split(),body))
out.append('## #134 診斷\n\n'+table(['系統','結果','AP','VUS'],[[k[1],d['134']['status'],d['134']['AP'],d['134']['VUS']] for k,d in by.items() if '134' in d]))
Path('tables.md').write_text('\n'.join(out))

# Replay the ledger without NumPy, including the first actual suppressor.
ledger=defaultdict(list)
for file in ('ledger189.csv','ledger189_partial.csv','ledger189_unit.csv'):
    with open(file) as f:
        for r in csv.DictReader(f): ledger[r['region'],r['system']].append(r)
assert ledger.keys()==by.keys()
for key,data in ledger.items():
    event=by[key]['189']; picked=[];blocked={};post=0
    assert len(data)==int(event['N'])
    assert sorted(data,key=lambda r:(-float(r['mean']),int(r['start'])))==data
    for pre,r in enumerate(data,1):
        t=int(r['start']); assert int(r['pre'])==pre
        if t in blocked:
            assert int(r['suppressed_by'])==blocked[t] and not r['post'] and r['selected']=='0'
        else:
            post+=1; assert int(r['post'])==post and not r['suppressed_by']
            assert int(r['selected'])==int(post<=int(event['K']))
            if r['selected']=='1':picked.append(str(t))
            for u in (t-60,t+60):blocked.setdefault(u,t)
    assert ' '.join(picked)==event['selected']
print(len(rows),'events;',sum(map(len,ledger.values())),'windows replayed')
