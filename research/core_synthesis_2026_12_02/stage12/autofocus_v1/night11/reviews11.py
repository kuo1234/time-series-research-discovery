"""Score pre-sealed reserve lists while leaving the six-arm prediction module frozen."""
import pool11


def score(y, boxes, D, old, result):
    arms = result['arms']
    original = {a:v for a,v in arms.items() if a not in ('neighbor','fill')}
    rows = pool11.score(y,boxes,D,old,dict(result,arms=original))
    f = rows['funnel']
    f.update(gate_reject=int(len(arms['gate']) < len(arms['area'])),
             first_sent=int(bool(f['gate_total'])),
             first_rejected=int(bool(f['first_total']) and not f['gate_total']))
    for g in ('short','long','single','total'):
        f['rejected_'+g] = f['first_'+g]-f['gate_'+g]
        assert f['rejected_'+g] >= 0
    for a in ('fill','neighbor'):
        if a not in arms:
            continue
        pts = arms[a]
        if a == 'fill' and pts != arms['L6' if old['L6'] else 'area']:
            raise ValueError('invalid fill')
        if pts == arms['L6']:
            row = rows['L6'].copy()
        elif not old['L6'] and pts == arms['area']:
            row = rows['area'].copy()
        else:
            # Score a lower-ranked eligible neighbor with the same event and cost accounting.
            selected = [p for p in result['pool'] if [p['center']]+old['S6'] == pts]
            if old['L6'] or len(selected) != 1:
                raise ValueError('not a locked-prefix completion')
            sub = dict(result,pool=selected,arms=pool11._arms(old,selected))
            row = pool11.score(y,boxes,D,old,sub)['area']
            row.update({k:v for k,v in f.items() if k.startswith(('pool_','first_')) and k in row})
        assert row['lost_total'] == 0
        rows[a] = row
    for a,row in rows.items():
        if a != 'funnel':
            row.update(hit5=row['sent']-row['empty'],center_hit=row['sent']-row['normal'])
    return rows
