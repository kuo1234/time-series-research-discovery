from collections import Counter
from scipy.signal import welch
from profile_cpu import DATA,cohort,events,hits,key,load,np,hashlib
from freeze import write

OWNER='UCR2021::134_UCR_Anomaly_InternalBleeding15_1700_5684_5854'
STORE=DATA/'S7/out/S7_A3_G1_PILOT025_20261210/scores'


def select():
    eligible=[]
    for r in cohort():
        sid=r['id']
        if not int(r['reliable']):
            if sid==OWNER:
                print('134 unreliable')
            continue
        x,y=load(sid)
        cut=int(r['train_end'])
        ev=events(y,cut)
        f,p=welch(x[:cut],nperseg=min(4096,cut),detrend='linear')
        pw=1/f[1+np.argmax(p[1:])]
        if sid==OWNER:
            print('134',len(ev),r['P0'],pw)
        if len(ev)!=1 or not p[1:].max() or not .9<=pw/int(r['P0'])<=1.1:
            continue
        hit=hits(np.load(STORE/key(sid)/'B0.npy'),y,cut,ev)[0]
        eligible.append(dict(r,PW=pw,hit=hit,sha=hashlib.sha256(sid.encode()).hexdigest()))
    chosen=[]
    for hit,n in [(0,8),(1,3)]:
        pool=sorted([r for r in eligible if r['hit']==hit],
                    key=lambda r:(not hit and r['id']!=OWNER,r['sha']))
        print(hit,Counter(r['family'] for r in pool))
        picks=[]
        for supplement in (False,True):
            def family(r):
                return r['group_id'] if supplement and r['family']=='UCR' else r['family']
            for r in pool:
                if len(picks)==n:
                    break
                if r not in picks and sum(family(s)==family(r) for s in picks)<2:
                    r['supplement']=int(supplement)
                    picks.append(r)
                    print(r['id'],r['P0'],r['T'],supplement)
        chosen.extend(picks)
    write('selected.csv',chosen)


if __name__=='__main__':
    select()
