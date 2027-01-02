"""Verify all 19 panels of the formal NIGHT23 release and match its preview."""
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from replay import close,require,archive,stats


def run(folder):
    d=archive(folder,'night23_results_v1',
              'dd6705ed0b8c5e8da52d4bc76cf83f39f06d2ea3e3568a478858dadf2894e649')
    a=archive(folder,'night23_preview_v1',
              'c2aaa7c90d7172cb5d78670bffe75f4366de0e86e35391ee9650134f6847596c')
    ix=defaultdict(list)
    for r in d['clusters']:
        if r['reference']=='absolute':
            ix[r['panel'],r['arm'],r['metric']].append(r)
    rank={(r['panel'],r['arm']):r for r in d['ranking'] if r['status']=='OK'}
    require(len(rank)==19*28,'panels')
    for (panel,arm),r in rank.items():
        for m in ['VUS-PR','AP','Standard-F1']:
            s=ix[panel,arm,m]
            require(len(s)==int(r['sources'])==len(set(x['group'] for x in s)),'sources')
            n=sum(int(x['units']) for x in s)
            require(n==int(r['units']),'counts')
            close(sum(float(x['total']) for x in s)/n,r[m])
    for r in a['ranking']:
        x=rank[r['panel'],r['arm']]
        for m in ['VUS-PR','AP','Standard-F1']:
            close(x[m],r[m])
    print('19 x 28 x 3 group totals verified. Matched 264 x 3 metrics from preview.')
    def values(panel,arm):
        s=sorted(ix[panel,arm,'VUS-PR'],key=lambda t:int(t['group']))
        return np.array([int(x['units']) for x in s]),np.array([float(x['total']) for x in s])
    def diff(panel,arm,ref):
        n,u=values(panel,arm)
        m,v=values(panel,ref)
        require(np.array_equal(n,m),'alignment')
        return n,u-v
    for a,b in [('clean_frame','X23'),('clean_local','X23'),('clean_frame','rotate_frame'),
                ('clean_local','rotate_local'),('X_960','clean_frame'),('X_960','X_SHUFFLE')]:
        q=stats(*diff('All870',a,b))
        print('All870',a,'-',b,*(round(q[j],9) for j in ('mean','lo','hi','p')))
    for total,parts in [('Full822',['pure_long','pure_short','mixed']),
                        ('New472',['Stock10','UCR152','WSD86','YAHOO224'])]:
        n,diff0=diff(total,'X_960','J14')
        nn=0
        s=0.
        for p in parts:
            m,v=diff(p,'X_960','J14')
            s+=v.sum()
            nn+=m.sum()
            print(total,p,'n, delta, sum, share of net',m.sum(),
                  *(round(b,9) for b in (v.sum()/m.sum(),v.sum(),v.sum()/diff0.sum())))
        close(s,diff0.sum())
        close(nn,n.sum())


if __name__=='__main__':
    run(Path(sys.argv[1]))
