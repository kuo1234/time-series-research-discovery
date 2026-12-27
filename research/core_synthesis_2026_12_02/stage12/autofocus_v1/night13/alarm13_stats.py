"""Public panel summaries and paired whole-source inference; no file or event IDs."""
import csv
import gzip
import secrets
from collections import defaultdict
import numpy as np

ALPHA = ('a0.1','a0.01','a0.001')
GROUPS = ('single','short2','short','long')
F1 = dict(author_f1=('edges','empty','missed'),one_f1=('tp11','fp11','fn11'),
          point_micro=('tp_points','normal','fn_points'))
MEANS = ('point_f1','single','short2','short','long','peak_single','peak_short2',
         'peak_short','peak_long','normal','empty','boxes','points','peak_normal',
         'less_long','fragments_long','drop_points_long','triggered') + tuple(
             op+p+g for op in ('gain_','lost_') for p in ('','peak_') for g in GROUPS)
RATES = dict(false_per_10k=('normal','normal_total',10000),
             empty_per_10k=('empty','total',10000),empty_rate=('empty','boxes',1),
             box_precision=('hit_boxes','boxes',1),long_fraction=('sum_fraction_long','truth_long',1),
             long_weighted=('covered_long','long_points',1),long_iou=('sum_iou_long','truth_long',1))


def ratio(x,y):
    return np.divide(x,y,out=np.full(np.shape(x),np.nan),where=y!=0)


def limits(draws):
    out = np.quantile(draws,[.025,.975],axis=0)
    for j in np.flatnonzero(~np.isfinite(out[0])):
        valid = draws[np.isfinite(draws[:,j]),j]
        if len(valid):
            out[:,j] = np.quantile(valid,[.025,.975])
    return out


def fcounts(d):
    out = {}
    for name,(tp,fp,fn) in F1.items():
        den = 2*d[tp]+d[fp]+d[fn]
        out[name] = 2*d[tp]/np.maximum(den,1)
        out[name+'_zero_den'] = (den==0)*1
    return out


class Clusters:
    """The same multiplicities are used across all arms and readouts."""
    def __init__(self,sources):
        self.names,self.ids = np.unique(sources,return_inverse=True)
        s = len(self.names)
        if s==1:
            return
        draws = np.random.default_rng(13).integers(s,size=(10000,s))
        self.w = np.zeros((10000,s))
        np.add.at(self.w,(np.arange(10000)[:,None],draws),1.)

    def group(self,v):
        return np.bincount(self.ids,weights=v)

    def intervals(self,d,ref):
        if len(self.names)<2:
            raise ValueError('need at least two sources')
        # Per-file additive numerators/denominators. Only the source-equal
        # metrics divide *within* each cluster before resampling.
        names,parts,equal = [],[],[]
        def add(name,x,y,by_source=False):
            names.append(name)
            parts.append((x,y))
            equal.append(by_source)
        for data in (d,ref):
            for name in MEANS:
                if name in data:
                    add(name,data[name],data['n'])
            for name,(x,y,factor) in RATES.items():
                if x in data and y in data:
                    add(name,factor*data[x],data[y])
            for name,(tp,fp,fn) in F1.items():
                if tp in data:
                    add(name,2*data[tp],2*data[tp]+data[fp]+data[fn],name!='point_micro')
            if 'point_f1' in data:
                add('point_equal_source',data['point_f1'],data['n'],True)
        k = len(names)//2
        files = np.array(parts,dtype=float).transpose(2,0,1)
        source = np.zeros((len(self.names),2*k,2))
        np.add.at(source,self.ids,files)
        eq = np.asarray(equal)
        def transform(a):
            out = a.copy()
            y = a[:,eq,1]
            out[:,eq,0] = a[:,eq,0]/np.maximum(1,y)
            out[:,eq,1] = y>0
            return out
        def delta(z):
            v = ratio(z[...,0],z[...,1])
            return v[...,:k]-v[...,k:]
        grouped = transform(source)
        total = grouped.sum(axis=0)
        value = ratio(total[:,0],total[:,1])
        change = delta(total)
        boot = (self.w @ grouped.reshape(len(self.names),-1)).reshape(len(self.w),2*k,2)
        diffs = delta(boot)
        bounds = limits(diffs)
        absolute = limits(ratio(boot[:,:k,0],boot[:,:k,1]))
        loo = delta(total-grouped)
        minus_file = delta(total-grouped[self.ids]+transform(source[self.ids]-files))
        contribution = grouped[:,:,0]/np.where(total[:,1],total[:,1],1.)
        out = {}
        for j,name in enumerate(names[:k]):
            # Cost reduction is a benefit. Rank files by exact leave-one influence.
            sign = -1 if name.startswith('lost_') or name in ('normal','empty','boxes','points','peak_normal','less_long',
                                   'fragments_long','drop_points_long','false_per_10k',
                                   'empty_per_10k','empty_rate','triggered') else 1
            c = sign*(contribution[:,j]-contribution[:,k+j])
            top2 = np.argsort(-c,kind='stable')[:2]
            top2 = top2[c[top2]>0]
            order = np.argsort(sign*(change[j]-minus_file[:,j]),kind='stable')
            worst = order[:min(len(order)-1,10)]
            pair = [j,k+j]
            reduced = source[:,pair].copy()
            np.add.at(reduced,self.ids[worst],-files[worst][:,pair])
            if eq[j]:
                den = reduced[:,:,1].copy()
                reduced[:,:,0] /= np.maximum(den,1)
                reduced[:,:,1] = den>0
            rem = reduced.sum(axis=0)
            valid = np.isfinite(diffs[:,j]).sum()
            out[name] = dict(value=value[j],baseline=value[j+k],delta=change[j],
                             abs_lo=absolute[0,j],abs_hi=absolute[1,j],
                             lo=bounds[0,j],hi=bounds[1,j],valid_draws=valid,loo=loo[:,j],
                             dropped_sources=len(top2),drop_top2=delta(total-grouped[top2].sum(0))[j],
                             drop_best_file=minus_file[order[-1],j],
                             drop_worst10=np.subtract(*ratio(rem[:,0],rem[:,1])))
        return out


def pack(rows):
    """Keep each file's counts in a compact structured array until aggregation."""
    first = next(iter(rows.values()))
    dtype = [(k,np.asarray(v).dtype) for k,v in first.items()]
    matrix = np.array([tuple(r.values()) for r in rows.values()],dtype=dtype)
    return dict(zip(rows,matrix))


def columns(cases,key):
    block = np.array([case[key] for case in cases])
    return {name:block[name] for name in block.dtype.names}


def save(path,rows):
    op = gzip.open if path.suffix=='.gz' else open
    with op(path,'xt',encoding='utf-8',newline='') as f:
        w = csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        for r in rows:
            w.writerow({k:'NA' if isinstance(v,(float,np.floating)) and not np.isfinite(v) else v
                        for k,v in r.items()})


def paired_events(info,d,row,base):
    long_fields = ('long_iou','long_fraction','long_weighted','fragments_long','full_long',
                   'max_gap_long','mean_start_abs_long','mean_end_abs_long')
    details = {k:row[k] for k in long_fields+('less_long','drop_points_long','more_fragments_long')}
    details.update({'old_'+k:base[k] for k in long_fields})
    na = dict.fromkeys(details,'NA')
    for size in GROUPS:
        for kind,prefix in [('coverage',''),('peak','peak_'),('peak_vs_D0','vs_d0_')]:
            tag = prefix+size
            gain,lost = d['gain_'+tag],d['lost_'+tag]
            kept = d[tag]-gain
            old = kept+lost
            if np.any(kept<0) or np.any(old>d['truth_'+size]):
                raise ValueError('invalid event identity')
            yield dict(info,reference='D0' if prefix=='vs_d0_' else 'M2',size=size,kind=kind,
                       events=d['truth_'+size].sum(),old=old.sum(),hit=d[tag].sum(),kept=kept.sum(),
                       gain=gain.sum(),lost=lost.sum(),net=gain.sum()-lost.sum(),
                       changed_files=np.count_nonzero(gain+lost),gain_files=np.count_nonzero(gain),
                       lost_files=np.count_nonzero(lost),max_lost=lost.max(),max_gain=gain.max(),
                       net_per_file=(gain-lost).mean(),
                       **(details if size=='long' and kind=='coverage' else na))


def panel(name,cases,sources,aliases,tables):
    clean = name=='CLEAN'
    n = len(cases)
    if not clean:
        c = Clusters(sources)
        ns = len(c.names)
        order = sorted(range(ns),key=lambda i:aliases[c.names[i]])
    by_key = {}
    refs = {}
    source_f1 = defaultdict(dict)
    for key in cases[0]:
        mode,policy,arm = key
        info = dict(panel=name,mode=mode,policy=policy,arm=arm,reference='M2',n=n,
                    status='normal_only' if clean else 'ok')
        d = columns(cases,key)
        d['n'] = np.ones(n,dtype=int)
        if arm=='M2':
            refs[mode,policy] = d
        ref = refs[mode,policy]
        row = by_key[key] = dict(info,sources=0 if clean else ns)
        row.update({k:v.max() if k.startswith('max_') else v.sum()
                    for k,v in d.items() if k not in ('point_f1','author_file','one_file','weight','n')})
        row.update(point_f1=d['point_f1'].mean(),author_file=d['author_file'].mean(),
                   one_file=d['one_file'].mean(),mean_weight=d['weight'].mean(),
                   fallback_rate=d['fallback'].mean(),full_fallback_rate=d['full_fallback'].mean(),
                   trigger_rate=d['triggered'].mean(),abstain_rate=1-d['triggered'].mean(),
                   point_micro=fcounts(row)['point_micro'],point_zero_den=fcounts(row)['point_micro_zero_den'])
        for metric,(x,y,factor) in RATES.items():
            row[metric] = factor*row[x]/row[y] if row[y] else np.nan
        for metric in ('start_abs_long','end_abs_long','sum_gap_long'):
            den = row['truth_long' if metric=='sum_gap_long' else 'long']
            row['mean_'+metric] = row[metric]/den if den else np.nan
        row.update(author_f1=np.nan,one_f1=np.nan,point_equal_source=np.nan,author_oracle=np.nan)
        tables['alarm.csv.gz'].append(row)
        if clean:
            tables['clean.csv'].append(row)
            continue
        tables['events_paired.csv.gz'].extend(paired_events(info,d,row,by_key[mode,policy,'M2']))
        source = {k:c.group(d[k]).astype(int) for k in ('n','points','boxes','events','truth_points',
                  'edges','empty','missed','tp11','fp11','fn11','tp_points','normal','fn_points')}
        source.update(fcounts(source),point_f1=c.group(d['point_f1'])/source['n'])
        row.update(author_f1=source['author_f1'].mean(),one_f1=source['one_f1'].mean(),
                   point_equal_source=source['point_f1'].mean())
        source_f1[mode,arm][policy] = source
        if name!='U350':
            continue
        for metric,s in c.intervals(d,ref).items():
            loo = s.pop('loo')
            audit = {k:s.pop(k) for k in ('dropped_sources','drop_top2','drop_best_file','drop_worst10')}
            tag = dict(info,metric=metric,sources=ns)
            if s['valid_draws']!=10000:
                tag['status'] = 'zero_denominator_in_resamples'
            tables['source_ci.csv'].append(dict(tag,**s))
            tables['leave_out.csv'].append(dict(tag,delta=s['delta'],loo_min=loo.min(),
                  loo_max=loo.max(),loo_positive=(loo>0).sum(),loo_negative=(loo<0).sum(),**audit))
            for i in order:
                tables['leave_source.csv.gz'].append(dict(tag,source=aliases[c.names[i]],delta=loo[i]))
    for (mode,arm),policies in source_f1.items():
        scores = np.stack([policies[p]['author_f1'] for p in ALPHA])
        best = scores.argmax(axis=0)
        for policy,source in policies.items():
            row = by_key[mode,policy,arm]
            row['author_oracle'] = scores.max(axis=0).mean()
            if name=='U350':
                for i in order:
                    tables['f1_source.csv'].append(dict(panel=name,mode=mode,policy=policy,arm=arm,
                        reference='M2',source=aliases[c.names[i]],status='ok',oracle_policy=ALPHA[best[i]],
                        author_oracle=scores[best[i],i],**{k:v[i] for k,v in source.items()}))
    if not clean:
        for (mode,policy,arm),row in by_key.items():
            base = by_key[mode,policy,'M2']
            same = by_key.get((mode,'boxes_points',arm))
            for metric in ('author_f1','one_f1','point_f1','point_micro','normal','empty',
                           'fragments_long','long_weighted','long_fraction','long_iou'):
                row['delta_'+metric] = row[metric]-base[metric]
            if mode=='RAW' or policy not in ('a0.1','points'):
                continue
            checks = dict(coverage=row['lost_long']+row['lost_short']==0,
                          peak=row['lost_peak_long']+row['lost_peak_short']==0,
                          equal_peak=same['lost_peak_long']+same['lost_peak_short']==0,
                          gain_single=row['gain_single']>0,gain_peak_single=same['gain_peak_single']>0,
                          long_fraction=row['less_long']==0,fragments=row['delta_fragments_long']<=0,
                          cost=max(row['delta_normal'],row['delta_empty'])<=0 and
                               min(row['delta_normal'],row['delta_empty'])<0)
            tables['decision.csv'].append(dict(panel=name,mode=mode,policy=policy,arm=arm,
                reference='M2',n=n,status='alarm_only',**{k:int(v) for k,v in checks.items()},
                strict_alarm_pass=int(all(checks.values())),author_win=int(row['delta_author_f1']>0),
                one_win=int(row['delta_one_f1']>0),point_noninferior=int(row['delta_point_f1']>=0)))
    else:
        # Same schema as mixed-class panels; no source F1 on pure normals.
        for row in by_key.values():
            for k in tables['alarm.csv.gz'][0]:
                row.setdefault(k,np.nan)
    return by_key


def publish(root,meta,cases):
    tables = defaultdict(list)
    real = [i for i,r in enumerate(meta) if not r['clean']]
    clean = [i for i,r in enumerate(meta) if r['clean']]
    aliases = {meta[i]['source']:secrets.token_hex(8) for i in real}
    panels = dict(U350=real,U279=[i for i in real if meta[i]['outside']],
                  OMIT30=[i for i in real if not meta[i]['pilot']],
                  OTHER71=[i for i in real if not meta[i]['outside']],CLEAN=clean)
    results = {}
    for name,idx in panels.items():
        results[name] = panel(name,[cases[i] for i in idx],[meta[i].get('source') for i in idx],
                              aliases,tables)
    for name,rows in tables.items():
        save(root/name,rows)
    explain(root,results,tables)
    return results


def regression(root,u):
    base = u['Bi','a0.1','M2']
    checks = []
    def check(arm,key,value,expected):
        checks.append(dict(panel='U350',arm=arm,reference='history',policy='Bi.a0.1',
                           n=base['n'],status='ok' if value==expected else 'mismatch',
                           field=key,value=value,expected=expected,delta=value-expected))
    for k,v in dict(total=18160361,boxes=1902,points=1908840,normal=1488905,empty=960,
                    events=16308,truth_single=11536,truth_short=13640,truth_long=2668,
                    single=1312,short=1907,long=1101,d0_centers=5551,d0_single=72,
                    d0_short=449,d0_long=619).items():
        check('M2',k,base[k],v)
    for arm,f in dict(M2=.514672,W2=.514223,R7=.514438,U2=.513449).items():
        check(arm,'author_f1_6dp',round(float(u['Bi','a0.1',arm]['author_f1']),6),f)
    save(root/'preflight.csv',checks)
    return all(r['status']=='ok' for r in checks)


def explain(root,results,tables):
    u = results['U350']
    ci = {(r['mode'],r['metric']):r for r in tables['source_ci.csv']
          if r['arm']=='C_JOINT' and r['policy']=='a0.1'}
    lines = ['# NIGHT13 警報與事件安全','',
             '先查 `preflight.csv`。以下只判定重切警報，排名、Standard-F1 與 D0 原定位窗另驗。',
             '各臂對照相同讀出與政策的 M2；U350 已曝光。','','|讀出|政策|作者 F1 差|一對一 F1 差|點 F1 差|長件毛失／覆蓋減少|單點覆蓋得／失|單點精確得／失|正常點差|空框差|',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for mode in ('Bi','CAP240'):
        for policy in ('a0.1','points','boxes_points'):
            r = u[mode,policy,'C_JOINT']
            lines.append(f"|{mode}|{policy}|{r['delta_author_f1']:+.6f}|{r['delta_one_f1']:+.6f}|"
                         f"{r['delta_point_f1']:+.6f}|{r['lost_long']}／{r['less_long']}|"
                         f"{r['gain_single']}／{r['lost_single']}|{r['gain_peak_single']}／{r['lost_peak_single']}|"
                         f"{r['delta_normal']:+}|{r['delta_empty']:+}|")
    gates = [r for r in tables['decision.csv'] if r['panel']=='U350' and r['arm']=='C_JOINT']
    failed = [f"{r['mode']} {r['policy']}" for r in gates if not r['strict_alarm_pass']]
    lines.extend(['', 'C_JOINT 嚴格警報條件：'+('未過 '+ '、'.join(failed) if failed else '四組皆過')+'。'])
    for mode in ('Bi','CAP240'):
        a,b = ci[mode,'author_f1'],ci[mode,'one_f1']
        clean = results['CLEAN'][mode,'a0.1','C_JOINT']
        lines.append(f"- {mode} α=.1：作者與一對一 F1 差的來源配對 95% 區間分別為 "
                     f"[{a['lo']:+.6f}, {a['hi']:+.6f}]、[{b['lo']:+.6f}, {b['hi']:+.6f}]；"
                     f"CLEAN 觸發 {clean['triggered']}/{clean['n']} 檔。")
    lines.extend(['','## 表格口徑','',
        '- U279、OTHER71 切分 U350；OMIT30 去先導，CLEAN 獨列。未見面板未執行。`n` 是檔數。NA 為無適用分母或純正常無來源評分。F1 零分母沿用 0，另列次數。',
        '- `alarm.csv.gz`：作者計 edges/empty/missed，一對一計 tp11/fp11/fn11，兩者來源內累加後等權。point_f1 為檔均，point_micro 計 tp_points/normal/fn_points。author_oracle 僅為來源各取三個 α 最佳值的診斷，與同額政策無關。',
        '- `RAW` 直接對原分切門檻。internal 計 CAP240、FILE90 啟用、LOCAL、N2/U2 差分平滑的檔數；two_stage 指再接外部平滑。PERM 等僅借平滑排序。points 同點，boxes_points 同框同點，fallback 為係數 <1，full_fallback 為 0。',
        '- `events_paired.csv.gz`：short 包含 single 和 short2。coverage 計框觸及，peak 計一框最早最高峰，peak_vs_D0 只列不同預算對照。D0 保留原輸出。within1/2/30、patch60 各自計容差，不列入精確。密集群取相連單點、相鄰距離 ≤60，錯併指群中任兩件共框。',
        '- 長件的最佳 IoU、最大連續漏段和覆蓋均含全漏件；起訖絕對誤差按命中件首框起點、末框終點。fragments_long 累加每件多出的框。drop_points_long 累加每件覆蓋點數淨減的正值。',
        '- `decision.csv` 分列各條件。保守聯判另要求逐件長覆蓋不減、同框同點精確單點毛得及原政策峰無毛失。未達時維持正式母框。未檢定顯著性。',
        '- `source_ci.csv` 按來源配對重抽 10,000 次，seed 13；事件與成本數量欄為每檔均值，率重算分母，無分母的重抽另註並排除，valid_draws 為配對有效次數。leave_out 依對總差的正貢獻最多刪兩來源，單檔依刪除後差值變化排序，成本下降為益。leave_source 為逐刪來源差。'])
    with (root/'decision.md').open('x',encoding='utf-8') as f:
        f.write('\n'.join(lines)+'\n')
