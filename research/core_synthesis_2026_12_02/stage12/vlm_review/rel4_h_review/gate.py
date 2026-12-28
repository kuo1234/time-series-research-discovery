"""Additional cross-panel decision for a verified H export. Does not replace archive verification."""
import csv
import json
from pathlib import Path
import sys

PEERS = ('V','ink','local','L','radius','uniform','separated')


def decision(*, valid_h, valid_b, exact, active_empty, active_fresh, hits, tails, upper,
             at_optimum, gains, safe_h, safe_b, beats):
    """Counts are for H33 (S17,18,19) and B39 with the original locked denominators."""
    if not (len(hits)==len(gains)==len(tails)==3 and all(0<=p<=1 for p in tails)
            and 0<=valid_h<=165 and 0<=valid_b<=195 and 0<=exact<=120
            and 0<=active_empty<=182 and 0<=active_fresh<=160
            and all(0<=h<=m for h,m in zip(hits,(70,7,7))) and 0<=at_optimum<=sum(hits)<=68):
        raise ValueError('inconsistent H input')
    tech = valid_h>=157 and valid_b>=186 and exact>=114
    background = 10*active_empty<=182 and 182*active_fresh>160*active_empty
    chance = sum(h>0 for h in hits)>=2 and max(tails)<=.05
    better = upper>467 and at_optimum>0
    proposal = tech and background and chance and better
    gain = sum(gains)>=10 and min(gains)>0 and sum(gains)>max(gains) and beats
    protected_gain = tech and gain and safe_h and safe_b
    return dict(technical_pass=tech,background=background,chance=chance,upper=better,
                proposal=proposal,h33_gain=gain,h33_safe=safe_h,b39_safe=safe_b,
                protected_gain=protected_gain,all_research_checks=proposal and protected_gain,
                deployment=False)


def review(root):
    def rows(t):
        with (root/(t+'.csv')).open(encoding='utf-8') as f:
            yield from csv.DictReader(f)

    def index(t):
        d = {}
        for row in rows(t):
            key = row['panel'],row['arm']
            if key in d:
                raise ValueError('duplicate key in '+t)
            d[key] = row
        return d

    cons,cal,empty,opp,guard,paid = map(index,('consensus','calibration','empty','opportunity','guard','paid'))
    h,b = 'H33','B39'
    def num(table,p,a,k):
        return int(table[p,a][k])
    def by_source(t,a,m):
        vals = [r for r in rows('source') if (r['panel'],r['table'],r['arm'],r['measure'])==(h,t,a,m)]
        split = {r['source']:int(r['total']) for r in vals}
        if len(vals)!=3 or set(split)!={'S17','S18','S19'}:
            raise ValueError('H33 sources')
        return [split[s] for s in sorted(split)]
    def safe(p):
        fields = ('unsafe','lost_paid','edge_loss','dense_loss','union_loss','normal_up','repeat_up')
        return all(num(guard,p,'far_model',k)==0 for k in fields)
    if ([num(cons,p,'main','windows') for p in (h,b)] != [165,195]
            or [num(cal,p,'both','tasks') for p in (h,b)] != [60,60]
            or num(empty,b,'model/empty','windows')!=182 or num(empty,h,'model/fresh','windows')!=160
            or num(opp,h,'U_V','S')!=467 or num(opp,h,'full','S')!=515
            or by_source('consensus','main','targets')!=[70,7,7]):
        raise ValueError('cohort drift')
    hits = by_source('supply','model','M')
    prev = by_source('paid','O','single')
    after = by_source('paid','far_model','single')
    null = list(rows('null'))
    if (len(null)!=3 or {r['method'] for r in null}!={'uniform','shift','permute'}
            or any(int(r['actual'])!=sum(hits) for r in null) or sum(hits)!=num(cons,h,'main','exact_M')
            or prev!=[257,38,115] or sum(after)!=num(paid,h,'far_model','single')):
        raise ValueError('paired total drift')
    return decision(valid_h=num(cons,h,'main','valid'),valid_b=num(cons,b,'main','valid'),
        exact=sum(num(cal,p,'both','exact') for p in (h,b)),active_empty=num(empty,b,'model/empty','active'),
        active_fresh=num(empty,h,'model/fresh','active'),hits=hits,tails=[float(x['tail']) for x in null],
        upper=num(opp,h,'U_model','S'),at_optimum=num(opp,h,'U_model','max_M'),
        gains=[x-y for x,y in zip(after,prev)],safe_h=safe(h),safe_b=safe(b),
        beats=all(sum(after)>num(paid,h,'far_'+a,'single') for a in PEERS))


if __name__=='__main__':
    print(json.dumps(review(Path(sys.argv[1])),sort_keys=True))
