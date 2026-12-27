"""Standard-library aggregate verification, no private dependencies."""
import hashlib,json,math
from pathlib import Path

def load(name,h):
    b=Path(__file__).with_name(name+'.json').read_bytes();assert hashlib.sha256(b).hexdigest()==h
    return json.loads(b)

def check(z,m,sim):
    panels=z['panels'];assert z['baseline_error']<=1e-9 and len(panels)==5
    for name,p in panels.items():
        e=p['events'];n=p['chars']['files'];assert n==dict(REAL30=30,CLEAN=16).get(name,10) and not p['chars']['base_disagree']
        assert len(e)==32 and len(p['rank'])==4
        for arm,t in e.items():
            assert t['files']==n and t['active']<=n and t['empty']<=t['normal']<=t['normal5']<=5*t['sent']
            assert t['sent']==t['short']+t['long']+t['normal']+t['repeat']+t['extension']
            assert t['all_short']+t['all_long']==t['short']+t['long']+t['extension']
            ref='A1' if arm=='A1' or arm.startswith(('add_','cap_')) else 'full_A2' if arm.startswith('mask_') else 'A0'
            for k in ('short','long','single'):
                for pre in ('','all_'):
                    assert t[pre+k]-e[ref][pre+k]==t[pre+'gain_'+k]-t[pre+'lost_'+k]
            if arm.startswith('merged_'):assert t['sent']==e['A0']['sent']+e['add_'+arm[7:]]['sent'] and t['all_lost_short']==t['all_lost_long']==0
            if arm.startswith('cap_'):assert t['sent']<=e['A1']['sent']
        assert len({e['full_'+k]['long_slots'] for k in ('A2','A3','A4')})==1
        for q in p['rank'].values():
            assert 0<=q['empty']<=q['alarms'] and q['active']<=n and q['normal']<=p['chars']['length']-p['chars']['positives']
            for k in ('short','long','single'):assert q['covered_'+k]-p['rank']['M2']['covered_'+k]==q['gain_'+k]-q['lost_'+k]
            if name=='CLEAN':assert not q['valid'] and 'vus' not in q
            else:assert all(0<=q[k]<=1 and q[k+'_win']+q[k+'_loss']<=n for k in ('vus','ap'))
    real=panels['REAL30'];e=real['events'];sub=[panels[g] for g in ('LONG10','SINGLE10-B','MIX10-C')]
    for arm,t in e.items():
        for f,v in t.items():assert v==(max if f=='max_sent' else sum)(p['events'][arm][f] for p in sub)
    for arm,t in real['rank'].items():
        for f,v in t.items():assert math.isclose(v,sum(p['rank'][arm][f] for p in sub)/(3 if f in ('vus','ap') else 1),abs_tol=1e-12)
    for g,q in m.items():
        assert q['PTS']['points']==q['M2']['points'] and q['FP']['normal']==q['M2']['normal'] and q['A2']['sent']==q['A4']['sent']
        for k in ['M2','C3']:
            for f,v in q[k].items():
                if f!='points':assert panels[g]['rank'][k][f]==v
        for k in ['PTS','FP']:
            for f in ('long','short','single'):assert q[k]['covered_'+f]-q['M2']['covered_'+f]==q[k]['gain_'+f]-q[k]['lost_'+f]
    for f in ('vus','ap'):
        assert math.isclose(m['REAL30'][f]['mean'],real['rank']['C3'][f]-real['rank']['M2'][f],abs_tol=1e-12)
    assert e['A1']['normal5']==290 and e['A1']['sent']==72 and e['A1']['short']==27 and e['A1']['long']==3
    assert e['mask_A4']['normal']>e['full_A2']['normal'] and e['add_B2']['sent']>72 and real['rank']['C3']['normal']>real['rank']['M2']['normal']
    assert z['decisions']=={'A4':False,'B2':False,'C3':False}
    assert len(sim)==6
    for k,t in sim.items():assert t['A2_long']==t['A3_long']==t['A4_long']==(100 if float(k)<=.25 else 0)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    z=load('summary','be11415aafff0045488ca535d33a08ff66ccc516da040440eeeab63cc8441cb9');m=load('matched','becbb5dad31e4ddec45a14b51548cf2252632dd696577c2f84f4f9daf6b14874');sim=load('simulation','dcdae337d82229c245be0c43264aba281f004bc387b4725060d3c9cb684514e8');check(z,m,sim)
    for obj,k in [(z['panels']['REAL30']['events']['add_B2'],'lost_long'),(m['REAL30']['PTS'],'points'),(sim['0.45'],'A2_long'),(z['panels']['REAL30']['rank']['C3'],'vus')]:
        a=obj[k];obj[k]+=1
        try:check(z,m,sim)
        except AssertionError:obj[k]=a
        else:raise RuntimeError('bad edit accepted')
    print('PASS: 160 event rows, 20 ranking/alert rows, matched controls, simulation and 4 corruptions')
