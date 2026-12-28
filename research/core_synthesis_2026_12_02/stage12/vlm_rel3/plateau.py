"""Audit of the secondary arm only. No changes to the pre-opening slate."""
from blind import B,W,H,s,read,rank13,np,digest,sys

PIN='e9c55df72b03f54f7c5ffa1c0c887d93535b3860e8bbaaf9ee16544f30a646b5'


def audit():
    c=read(W/'candidates.json',PIN)
    reports={}
    for k,d in sorted(s.roster(B).items()):
        v=read(W/'slates'/(k+'.json'),c['files'][k])
        with np.load(s.check(B/d['lane']/(k+'.npz'),d['pred'])) as z:
            m,j,t=(z[a] for a in ('M2','J14','R_TAPER'))
        with np.load(s.check(B/'visual'/(k+'.npz'),d['visual'])) as z:
            local=z['local']
        maps=dict(raw=m,smooth=rank13.bi(m,max(1,len(m)//100)),j14=j,taper=t,local=local)
        case=v['alt']['case']
        allowed=np.ones(len(m),bool)
        for x in case['keep']:
            allowed[max(x-2,0):x+3]=False
        rows=[]
        changes=0
        for r in v['alt']['rows']:
            l,b=r['lo'],r['hi']
            votes={}
            for key,curve in maps.items():
                z=curve[l:b]
                starts=np.r_[0,np.flatnonzero(np.diff(z))+1]
                vals=z[starts]
                peaks=(vals>np.r_[-np.inf,vals[:-1]])&(vals>np.r_[vals[1:],-np.inf])
                ix=starts[peaks & allowed[starts+l]]+l
                if len(ix):
                    p=int(ix[curve[ix].argmax()])
                    votes.setdefault(p,[]).append(key)
            order=sorted(votes,key=lambda x:(-len(votes[x]),-m[x],x))
            pool=[[i,votes[i]] for i in order]
            changes+=int(pool!=r['pool'])
            if len(order)>1:
                rows.append(dict(lo=l,anchor=r['anchor'],stay=order[0],other=order[1],pool=pool))
        rows.sort(key=lambda r:(-len(r['pool'][1][1]),-len(r['pool']),r['lo']))
        def header(rows):
            return [rows[0][k] for k in ('lo','anchor','stay','other')] if rows else []
        reports[k]=dict(changes=changes,changed_pair=int(header(rows)!=header(case['options'])),top=header(rows))
    print('plateau audit',s.save(W/'plateau.json',reports),sum(t['changed_pair'] for t in reports.values()))


if __name__=='__main__':
    audit()
