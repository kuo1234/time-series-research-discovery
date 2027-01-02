from paired import *
from extra import tab
from replay import checked

def verify():
 checked();d=tab('direct_per_file');assert len(d)==5600 and (d.status=='OK').all() and d.vus.notna().all() and d.abs_diff.notna().sum()==700 and not d.duplicated(['key','smooth','method']).any()
 roster=tab('roster').set_index('key');assert roster.label_sha256.equals(frame(P/'labels_check.csv',index_col=0).label)
 assert roster.raw_group.nunique()==335
 t=roster[['source','overlap','T','raw_group']].copy()
 for m in methods:
  for s in dirs:t[m,s]=d[(d.method==m)&(d.smooth==s)].set_index('key').vus
 assert t.notna().all().all();verified=rank(t,True)
 checks=dict(official_replays=700,max_err=d.abs_diff.max(),key=d.loc[d.abs_diff.idxmax(),'key'],score_counts=d.groupby('cache').size().to_dict(),sealed_reproduction_pp=verified,none_first=read(O/'rank_check.json'),U_baselines=read(O/'baseline.json'),n_label_digests=roster.label_sha256.nunique(),raw_groups=335,input_curves=350,seal_items=16,T01_predictions=350,N0_Bi_curve_and_alarms=350,unit_tests='PASS',missing=0,rank_cells=len(d),alarm_cells=len(tab_gz('alarms')))
 assert checks['alarm_cells']==39200 and 'PASS tests' in Path('logs/tests.log').read_text()
 return checks

def tab_gz(n):return frame(O/(n+'.csv.gz'),dtype={'alpha':str})
def make_pairs():
 def concat(a,n):return pd.concat([pd.DataFrame(a)]+[frame(P/(u+'_'+n+'.csv'),dtype={'alpha':str}) for u in ['event','extra']],ignore_index=True)
 allp=concat(pairs,'pairs');alld=concat(drops,'drops');idcols='scope metric weight unit seed left_method right_method rule smooth merged type alpha width'.split()
 assert not allp.duplicated(idcols).any() and not alld.duplicated(idcols+['dropped_source']).any() and len(alld)==allp.n_sources.sum()
 allp['analysis']='diagnostic';primary=(allp.left_method=='M2')&(allp.right_method=='N0')
 allp.loc[primary&(((allp.metric=='VUS')&allp.smooth.isin(['NONE','Bi'])&(allp.seed==0))|((allp.smooth=='Bi')&(allp.merged==0)&allp.alpha.isin(['max','0.1','K'])&allp.rule.isin(['fixed','matched_points']))),'analysis']='planned'
 for d in [allp,alld]:
  d['delta_pp']=d.delta.where(d.unit=='pp')
  for col in ['left','right','left_lo','left_hi','right_lo','right_hi']:
   if col in d:d.loc[d.unit=='segments/10k',col]*=10000
 allp.to_csv(O/'direct_pairs.csv',index=False);alld.to_csv(O/'drop_one.csv',index=False)
 sens=pd.DataFrame(sensitivity);sens['analysis']='diagnostic';sens.to_csv(O/'sensitivity.csv',index=False)
 src=pd.DataFrame(sources);extra=allp[allp.metric.eq('VUS')&allp.seed.eq(0)][['scope','source','smooth','left_method','right_method','n_files','metric','left','right','delta_pp']]
 pd.concat([src,extra],ignore_index=True).to_csv(O/'source_metrics.csv',index=False)
 return allp[primary].copy()

def pick(t,**q):
 for k,v in q.items():t=t[t[k]==v]
 assert len(t)==1,(q,len(t));return t.iloc[0]

def decide(t):
 risk=tab('risk');es=tab('event_summary');den=tab('dense');swap=tab('peak_swap');records=[];notes=[];dec={}
 for scope in ['U350','U279']:
  a=t[t.scope==scope];dct={};g=dict(scope=scope,source='ALL',smooth='Bi',merged=0);b=dict(**g,alpha='0.1');x=pick(risk,**b,method='M2');y=pick(risk,**b,method='N0')
  notes.extend([f'### {scope}（{int(x.n)} 檔，{23 if scope=="U350" else 21} 來源）','', '|指標|M2|N0|差 [95% CI]，pp 或段/萬點|刪一最低／最高|狀態|','|---|---:|---:|---:|---:|---|'])
  def add(name,row,show=True):
   r=row.to_dict();r['claim']=name;r['reason']={'STABLE_GAIN':'positive: mean, lower, min drop','STABLE_REDUCTION':'negative: mean, upper, max drop','NOT_MET':'unfavorable or zero','INSUFFICIENT':'denominator or sources','INCONCLUSIVE':'CI or deletion crosses zero'}[row.status];records.append(r);dct[name]=row.status
   if show:notes.append(f'|{name}|{row.left:.6f}|{row.right:.6f}|{row.delta:+.3f} [{row.lo:+.3f}, {row.hi:+.3f}]|{row.drop_min:+.3f} / {row.drop_max:+.3f}|{row.status}|')
  for s in ['NONE','Bi']:add('VUS_'+s.upper(),pick(a,metric='VUS',smooth=s,seed=0))
  common=dict(smooth='Bi',merged=0,rule='fixed')
  for nm,kind,alpha in [('AUTHOR_F1MAX_BI','author','max'),('MATCH_F1MAX_BI','match','max'),('F1_FIXED','author','0.1')]:add(nm,pick(a,**common,alpha=alpha,metric='F1',type=kind))
  for nm,metric in [('FP_SEGMENTS','FP_rate'),('FP_POINTS','outside_rate'),('FN_RATE','FN_rate'),('MISSED_ALL_RATE','missed_rate')]:add(nm,pick(a,**common,metric=metric,alpha='0.1'))
  guard=x.FN<=y.FN and x.missed_all<=y.missed_all;dct['FN_GUARD']='PRESERVED' if guard else 'REGRESSED'
  for m in ['FN','missed_all']:records.append(dict(scope=scope,claim='FN_GUARD',metric=m,**common,alpha='0.1',left=x[m],right=y[m],delta=x[m]-y[m],unit='count',status='PRESERVED' if x[m]<=y[m] else 'REGRESSED',reason='observed counts only'))
  notes.extend(['',f'固定 α=.1，M2 / N0：完全誤報段 {x.FP}/{y.FP}，誤標正常點 {x.outside}/{y.outside}，FN {x.FN}/{y.FN}，全漏檔 {x.missed_all}/{y.missed_all}。','', '|警報預算|事件|N|覆蓋 M2/N0（得/失）|峰命中 M2/N0（得/失）|','|---|---|---:|---:|---:|'])
  bad=[];stable=[];cover=[]
  for alpha,rule in [('0.1','fixed'),('K','matched_points')]:
   for w in ['one','two60','short','dense','long']:
    z=pick(es,**g,alpha=alpha,width=w);notes.append(f'|{rule}|{w}|{z.N}|{z.M2_C}/{z.N0_C}（{z.C_gain}/{z.C_loss}）|{z.M2_P}/{z.N0_P}（{z.P_gain}/{z.P_loss}）|')
    for m in ['C','P']:
     row=pick(a,smooth='Bi',merged=0,rule=rule,width=w,metric=m+'N',alpha=alpha);nm=('SHORT_COVER' if m=='C' else 'SHORT_PEAK') if w=='short' else w.upper();add(nm,row,False)
     if w in ('one','two60'):
      ok=z['M2_'+m]>=z['N0_'+m];records[-1]['guard']='PRESERVED' if ok else 'REGRESSED'
      if not ok:bad.append(rule+'/'+w+'/'+m)
     if w=='short':(stable if m=='P' else cover).append(row.status=='STABLE_GAIN')
  dct={k:v for k,v in dct.items() if k not in ['ONE','TWO60','DENSE','LONG','SHORT_PEAK','SHORT_COVER']};dct.update(regressed=bad,short_preserved=not bad,short_peak=all(stable) and not bad,short_cover=all(cover))
  notes.append('\n短事件保護退步格：'+('、'.join(bad) or '無')+'。C=覆蓋，P=精確峰命中。')
  for m in ['N0','M2']:
   q=pick(den,**b,method=m);h=pick(den,**dict(b,merged=1),method=m);v=[pick(swap,**b,method=m,peak_source=src,width='short').P for src in ['N0','M2']]
   notes.append(f'- {m}：密集相鄰短事件對 {q.pairs}，共段 {q.shared}、雙覆蓋 {q.both_C}、雙峰命中 {q.both_P}；合併失去第二峰 {h.second_lost}。固定該法區間，用 N0 / M2 選峰的短事件命中為 {v[0]} / {v[1]}，一段一峰上限 {q.capacity}。')
  notes.append('');dec[scope]=dct
 both=lambda k,st:all(d[k]==st for d in dec.values());stable=[k for k in ['VUS_NONE','VUS_BI','AUTHOR_F1MAX_BI','MATCH_F1MAX_BI','F1_FIXED'] if both(k,'STABLE_GAIN')]
 risk_ok=all(both(k,'STABLE_REDUCTION') for k in ['FP_SEGMENTS','FP_POINTS']);ok=both('FN_GUARD','PRESERVED');pres=both('short_preserved',True);peak=both('short_peak',True);cover=both('short_cover',True)
 overall=bool('AUTHOR_F1MAX_BI' in stable and risk_ok and ok and pres);decision=dict(scopes=dec,stable_gain=stable,both_risks=risk_ok,no_observed_miss_cost=ok,short_preserved=pres,short_peak=peak,short_cover=cover,overall_alarm=overall)
 write(O/'decision.json',decision);d=pd.DataFrame(records);assert not d.duplicated('scope claim metric smooth rule alpha width'.split()).any();d.to_csv(O/'decision.csv',index=False)
 pre=['## M2 vs N0｜CPU v1 補查（已曝光、事後分析）','',f'兩範圍穩定領先：{", ".join(stable) or "無"}。兩種誤報均穩定降低：{risk_ok}；未見漏報代價：{ok}；短事件觀察值保留：{pres}；短事件覆蓋／精確定位穩定改善：{cover} / {peak}。整體警報品質改善門檻：{overall}。未通過不等於兩法相同。','','NONE 為無平滑。其餘主比較為雙向離線平滑、未合併。F1-max 每來源獨立用標籤選 α，不能當固定操作點。作者 TP 允許重複命中；MATCH 為一對一。FP_SEGMENTS 用每萬點，其他率左右為 0–1、差為 pp。區間依來源整群配對重抽 10,000 次，逐項未校正。U279 是去舊重疊旗標的敏感度範圍。','']
 return '\n'.join(pre+notes)
if __name__=='__main__':
 checks=verify();t=make_pairs();report=decide(t);checks.update(min_valid=int(t.n_valid.min()),undefined_drop_rows=int((t.undefined_drops>0).sum()),zero_draw_rows=int((t.zero_draws>0).sum()),final_time=stamp());write(O/'checks.json',checks);(P/'report.md').write_text(report);print('DONE',stamp())
