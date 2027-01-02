from paired import *
# These are necessary conditions. Passing never authorizes JOIN or promotion.
def evaluate(stage):
 d=P('post')/(stage+'_alarm');assert sha(d/'main.csv.gz')==load(d/'receipt.json')['files']['main.csv.gz'];t=pd.read_csv(d/'main.csv.gz',dtype={'alpha':str});x=t[t.alpha=='0.1'];res=[];src=sources(stage);evidence=[]
 for sm in ['Bi','CAP240']:
  g=x[x.smooth==sm].groupby('arm').sum(numeric_only=True);assert set(ARMS)<=set(g.index);base=g.loc['M2_P0'];current=g.loc['V2_SPREAD_SAFE'];mid=g.loc['V2_SPREAD_MID'];marked=g.loc['V2_SPREAD_MARK'];nosplit=g.loc['V6_NO_SPLIT'];final=g.loc['V6_FULL']
  def test(arm,rule,num,den,limit,safety=True):
   assert num>=0 and den>=0;val=float(num/den) if den>0 else None;flag='INSUFFICIENT' if val is None else 'PASS' if val<=limit else 'FAIL';res.append(dict(split=stage,smooth=sm,arm=arm,rule=rule,numerator=int(num),denominator=int(den),value=val,limit=float(limit),status=flag,safety=safety))
  def pos(a):return int(a.points-a.fp_points)
  for arm,c,ref in [('V2_SPREAD_SAFE',current,marked),('V6_FULL',final,nosplit)]:
   test(arm,'cut_positive',pos(ref)-pos(c),pos(ref),.05);test(arm,'long_fragmentation',c.wrong_long,c.long_N,.1);test(arm,'empty_children',c.fp,1,ref.fp);test(arm,'miss_after_cut',c.fn11,1,ref.fn11,False)
  test('V2_SPREAD_SAFE','valid_vs_mid',mid.valid,1,current.valid-1,False)
  for arm in ['V3_D','V3_T','V3_DT','V6_NO_SPLIT']:
   ref=base if arm.startswith('V3_') else g.loc['V6_RANK'];c=g.loc[arm];test(arm,'positive_loss',pos(ref)-pos(c),pos(ref),.05)
   for n in ['fn','all_missed']:test(arm,n,c[n],1,ref[n])
   for n in ['one_C','long_C']:test(arm,'lost_'+n,ref[n],1,c[n])
  for variant,h in x[x.smooth==sm].join(src,on='key').groupby('variant'):
   for arm,q in h.groupby('arm'):
    row=q.sum(numeric_only=True).to_dict();evidence.append(dict(variant=variant,arm=arm,smooth=sm,files=len(q),**row))
 deletions=defaultdict(lambda:[0,0]);cuts=defaultdict(lambda:[0,0]);groups=defaultdict(set)
 for k,q in tables(stage,'alarm'):
  for n,sm,a,mode,i,reason,w,new,lost,normal,hit in q.get('suppression',[]):
   if a!='0.1' or not ((n=='M2' and mode in ['V3_D','V3_DT']) or (n=='V4_BOTH' and mode=='COMPOSE_FULL')):continue
   v=deletions[sm,mode];v[0]+=int(reason=='drop')*hit;v[1]+=hit
  for n,sm,a,mode,i,depth,reason,w,lost,normal,diff,same in q.get('cuts',[]):
   if a!='0.1' or not ((n=='M2' and mode=='V2_SPREAD_SAFE') or (n=='V4_BOTH' and mode=='SPLIT_FULL')):continue
   if w:assert 2<=w<=8;groups[k,n,sm,mode,i].add(len(groups[k,n,sm,mode,i]));assert len(groups[k,n,sm,mode,i])<=2
 for (sm,mode),v in deletions.items():test(mode,'positive_parent_deletion',*v,.05)
 assert len(deletions)==6;pd.DataFrame(evidence).to_csv(d/'variant_counts.csv',index=False);payload=dict(stage=stage,code=sha(__file__),tests=res,necessary='STOP_UNSAFE' if any(t['status']=='FAIL' and t['safety'] for t in res) else 'INSUFFICIENT' if any(t['status']=='INSUFFICIENT' for t in res) else 'REQUIRES_REVIEW',join='NOT_RUN');(d/'safety.json').write_text(json.dumps(payload,allow_nan=False));print(stage,payload['necessary'])
if __name__=='__main__':evaluate(sys.argv[1])
