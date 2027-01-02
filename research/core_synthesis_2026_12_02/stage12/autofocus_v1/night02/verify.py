"""Offline aggregate verifier. Does not access any private inputs or models."""
import hashlib,json,sys,math
from pathlib import Path as P
if not __debug__: raise RuntimeError('requires checks')
root=P(sys.argv[1]) if len(sys.argv)>1 else P(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def load(name,pin):
    p=root/name;assert sha(p)==pin,name;return json.loads(p.read_bytes())
fr=load('freeze.json','ddfe923774a9738cad30632a972ed9b347eb7d2893fc848a09584cc3170048e8')
for name,h in fr['code'].items():assert sha(root/name)==h,name
r=load('report.json','8a70d48ce751737b66fb0a4b32035094e90ce6a06b58087c451ec792380a00ef')
p=load('post.json','6c4c5133d574d6d5279ec46254b715917ad337c289099acfbc918a8575463d1e')
cost=r['cost'];assert cost['max_qk_abs']<.005 and cost['max_qk_cos']<1e-6 and cost['real']==dict(views=105,masked=506) and cost['synthetic']==dict(views=120,masked=600)
methods=set('PIX EDGE OFF QK VV V QQKK L4 L8 L11 L12'.split())|{a+str(i) for a in ['CTX','ALT','NULL'] for i in (4,8,12)}
assert len(methods)==20 and methods==r['synth']['methods'].keys()==p['within'].keys()
for m in methods:
    for w in ('1','3','5','15'):
        g=r['synth']['methods'][m]['widths'][w];q=p['within'][m][w]
        assert 0<=g['exact']*20<=q<=20 and (w!='1' or q==round(g['exact']*20)) and (w!='15' or q==20)
        for key in ('max_vs_none','max_vs_stroke','exact_vs_blind','exact_vs_none'):
            assert sum(g[key][a] for a in ('wins','ties','losses'))==20
assert set(r['real'])=={'SINGLE10','MIX10-B'}
for panel,d in r['real'].items():
    base=d['D'];s=p['subsets'][panel];expected={'D'}|{prefix+m for prefix in ('GAIN_','ADD_AGREE_') for m in methods|{'MULTI','CENTER'}}|{'KEEP_'+k for k in ['PIX','CONSENSUS','INK','RISK1','RISK5']};assert set(d)==expected
    assert tuple(base[k] for k in ['K','hit_s','hit_i','hit_l','normal'])==((149,51,27,1,97) if panel=='SINGLE10' else (222,40,2,13,137))
    for name,v in d.items():
        assert all(type(n)==int and n>=0 for n in v.values())
        assert v['K']==base['K']+40*name.startswith('ADD_')==v['hit_s']+v['hit_l']+v['normal']+v['dup']
        assert v['D1']>=v['D5']>=v['D15']>=v['D31']>=v['D61']==v['lost_l']==0
        assert v['D1']>=v['lost_s']>=v['lost_i'] and v['gain_i']<=v['gain_s'] and v['active']<=v['moves']<=4*v['active']
        assert v['moves']==(40 if name.startswith('ADD_') else 8 if name.startswith('GAIN_') else v['moves'])
        for t in 'sil':assert v['hit_'+t]-base['hit_'+t]==v['gain_'+t]-v['lost_'+t]
    for tag,v in r['paired'][panel].items():
        left,right=tag.split('-vs-');right=left.rsplit('_',1)[0]+'_'+right
        for t in 'sil':assert d[left]['hit_'+t]-d[right]['hit_'+t]==v['plus_'+t]-v['minus_'+t]
    for arm in ['KEEP_CONSENSUS','KEEP_PIX','KEEP_INK']:
        z=s[arm];assert z['panel']['n']==math.comb(8,d[arm]['moves']) and 1<=z['per_file']['n']<=z['panel']['n']
        for m in ['panel','per_file']:assert 0<=z[m]['as_good']<=z[m]['kept']<=z[m]['n']
    assert all(not d['KEEP_CONSENSUS'][k] for k in ('normal_up','lost_s','lost_l'))
    for tag,k in [('chosen','moves'),('events',None)]:
        left,right,both=s[tag]
        for a,x in [('KEEP_CONSENSUS',left),('KEEP_PIX',right)]:assert both+x==(d[a][k] if k else d[a]['hit_s']+d[a]['hit_l'])
print('PASS: two panel baselines, 100 real rows, 20 synthetic readouts, paired differences, geometry, subset counts and pins')
