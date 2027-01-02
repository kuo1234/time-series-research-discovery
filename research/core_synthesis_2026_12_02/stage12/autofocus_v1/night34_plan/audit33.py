"""Independent read-only reaggregation of the public NIGHT33 result tables."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

PIN='9ef4a1a441878db58f05edfba43504a770a1667094f414c9e897a263d6539fac'


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def audit(path):
    check(hashlib.sha256(path.read_bytes()).hexdigest()==PIN,'unexpected archive')
    with zipfile.ZipFile(path) as z:
        check(z.testzip() is None,'CRC')
        manifest=z.read('SHA256SUMS').decode().splitlines()
        for line in manifest:
            pin,name=line.split()
            check(hashlib.sha256(z.read(name)).hexdigest()==pin,name)
        tables = {name[:-4]: list(csv.DictReader(io.StringIO(z.read(name).decode('utf-8-sig'))))
                  for name in z.namelist() if name.endswith('.csv')}
        protocol=json.loads(z.read('protocol.json'))
    check(protocol['plan']=='e44c7b8e06e92833853690c3a096eea04d8576b2','plan')
    zrows=sum(map(len,tables.values()))
    check(zrows==621,'row count')
    def one(table,**where):
        r, = [row for row in tables[table] if all(row[k]==v for k,v in where.items())]
        return r
    def out(group,key,val):
        if isinstance(val,float):
            val=round(val,10)
        writer.writerow([group,key,val])
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(['comparison','quantity','value'])
    out('archive','rows',zrows)
    out('archive','digests',len(manifest))
    rank={r['arm']:float(r['vus']) for r in tables['rank']}
    native=[r for r in tables['paired'] if not r['cell'].endswith('hint')]
    err=max(abs(rank[r['arm']]-rank[r['base']]-float(r['delta'])) for r in native)
    check(err<1e-12,'native paired arithmetic')
    out('archive','native_rows',len(native))
    for a in ('RES_RX','STATE','FREE','INTRA_ONLY','MIX','NEST','SHIFT_CHILD','NO_ORDER'):
        out(a,'vus',rank[a])
    for a,b in [('MIX','RES_RX'),('MIX','STATE'),('MIX','NO_ORDER'),('MIX','INTRA_ONLY'),
                ('MIX','FREE'),('INTRA_ONLY','FREE'),('NEST','MIX'),('NEST','SHIFT_CHILD')]:
        r=one('paired',arm=a,base=b,**({'cell':'nested'} if a=='NEST' else {}))
        for field in ['delta','lo','hi','wins9','losses9','holm']:
            out(a+'-'+b,field,r[field])
    for cell in ('pure_long','pure_short','mixed'):
        r=one('strata',arm='MIX',cell=cell)
        out(cell,'fraction_of_net_gap',int(r['files'])*float(r['dv'])/(350*(rank['MIX']-rank['RES_RX'])))
    components={}
    for name in ('normal','long','short','core','seam'):
        r=one('nest',scope='U350',arm='MIX',cell=name)
        v,p,s=[float(r[k])*8/int(r['points']) for k in ('score','pulse','state_mass')]
        components[name]=dict(total=v,pulse=p,state=s,order=v-p-s)
        for k,x in components[name].items():
            out(name,'point_mean_'+k,x)
    for k in components['long']:
        out('long-normal',k,components['long'][k]-components['normal'][k])
    q=one('requests',arm='MIX')
    normal=0
    for w in ('W60','W90','W120','W180'):
        n,hit=int(q[w]),int(q[w+'_true'])
        normal+=n-hit
        out(w,'eligible',n)
        out(w,'positive_cells',hit)
        out(w,'normal_cells',n-hit)
        out(w,'fraction_positive',hit/n)
    check(normal==int(q['all_normal']),'normal cell tally')
    out('routing','all_normal',normal)
    out('routing','order_fraction_of_normal',(int(q['W120'])-int(q['W120_true']))/normal)
    for a in ('MIX','W90','W120','W180','CONTEXT'):
        r=one('location',arm=a,cell='CONTEXT')
        for k in ('seats','single','short','long','normal','single_gain','single_lost'):
            out('same_seats_'+a,k,int(r[k]))
        if a!='MIX':
            cost=int(one('budget',arm=a)['added'])
            out('same_seats_'+a,'estimated_inputs',cost)
            out('same_seats_'+a,'net_single_per_1000_estimated',
                1000*(int(r['single_gain'])-int(r['single_lost']))/cost)
            out('same_seats_'+a,'vus_vs_mix',rank[a]-rank['MIX'])
    for scope in ('U350','mixed','pure_short','pure_long','dense'):
        for a in ('MIX','NEST','INTRA_ONLY','SHIFT_CHILD'):
            r=one('nest_cells',scope=scope,arm=a)
            for f in ('short','single','medium_gain','medium_lost'):
                out(scope+'_'+a,f,int(r[f]))
    ev={a:one('events',arm=a,cell='floor') for a in ('RES_RX','J14','PULSE','MIX','NEST','INTRA_ONLY')}
    for a,r in ev.items():
        for f in 'k kept_1 gain_1 lost_1 hit_1 rescued_joint hit_2-60 hit_61+ long_points core full normal runs'.split():
            out('floor_'+a,f,int(r[f]))
        check(int(r['k'])==181482 and int(r['hit_1'])==int(r['kept_1'])+int(r['gain_1']),'same K')
    out('PULSE','minimum_joint_rescues_missed_by_MIX',
        max(0,int(ev['PULSE']['rescued_joint'])-int(ev['MIX']['rescued_joint'])))
    for a in ('M2','RES_RX','MIX','NEST'):
        r=one('alarm',arm=a,cell='CAP240_points')
        for k in ('points','empty','normal','author'):
            out('same_points_'+a,k,r[k])


if __name__=='__main__':
    audit(Path(sys.argv[1]))
