"""Recompute published paired comparisons. No inference or private input here."""
import csv
import hashlib
import io
from pathlib import Path
import sys
import zipfile

PINS = ('ec8bd7566c2ca24e5b22b7da93e2737c9c22e643e2a44f16c2fb1d0db2765f51',
        '56b13dda18c6303e2000843b980066d30d4356fda5e1ea28b30701d29b2c4d15',
        '5d7a8e6ca5ad29e2e9205c96f0a342743288b5dc104632d9a9c6a193b518b55e')


def lookup(archive, name, **where):
    with zipfile.ZipFile(archive) as z:
        key, = [k for k in z.namelist() if k.split('/')[-1] == name+'.csv']
        rows = csv.DictReader(io.StringIO(z.read(key).decode('utf-8-sig')))
        row, = [r for r in rows if all(r[k] == str(v) for k, v in where.items())]
    if row.get('state', row.get('status')) != 'OK':
        raise ValueError('missing result')
    return row


def main(a, b, c):
    for path, pin in zip((a, b, c), PINS):
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != pin:
            raise ValueError('wrong release or order')
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(('study','scope','arm','reference','metric','n','gain','lost',
                  'value','reference_value','nominal_images_per_arm','net_per_1k_slots'))
    for arm in ('L4','L8','L12','ENERGY'):
        row = lookup(a,'supply',job='D30',scope='stage',cell='pool',arm=arm)
        out.writerow((30,'All870',arm,'other3','exclusive_single',870,'','',
                      row['unique_single'],'','',''))
    for w in (60,30,15):
        row = lookup(a,'zoom',scope='old',cell='W60_image',arm=f'W{w}_image')
        out.writerow((30,'All870',w,60,'exact_old_centers',row['centers'],row['gained'],
                      row['lost'],row['exact'],row['exact_old'],'',''))
    for w in (60,90,120):
        inv = lookup(b,'inventory',width=w)
        out.writerow((31,'All870',w,'','regular_images',870,'','',inv['regular'],'','',''))
        for arm, ref, cell in [('Z_FOUR','Z_REPEAT','common'),('Z_FULL','Z_FOUR','prefix')]:
            r = lookup(b,'zoom',width=w,cell=cell,arm=arm,base=ref)
            slots = 4*int(r['k'])
            gain, lost = int(r['gain_1']), int(r['lost_1'])
            if gain-lost != int(r['hit_1'])-int(r['old_1']):
                raise ValueError('paired counts')
            out.writerow((31,'All870',f'{arm}_{w}',ref,'exact_'+cell,r['k'],gain,lost,
                          r['hit_1'],r['old_1'],slots,round((gain-lost)*1000/slots,6)))
        path = lookup(b,'paired',arm='PATH',width=w,base='RES_RX',scope='U350')
        base = float(path['base_vus'])
        out.writerow((31,'U350',w,'RES_RX','VUS_PR',350,'','',
                      round(base+float(path['delta']),9),round(base,9),'',''))
        panels = {}
        for scope in ('U350','New472','Tuning48','All870'):
            r = lookup(c,'paired',width=w,arm='R32/BOTH',base='RES_RX',scope=scope,
                       cell='primary' if scope=='All870' else 'panel')
            base, delta = float(r['base_vus']), float(r['delta'])
            panels[scope] = int(r['files']), delta
            out.writerow((32,scope,w,'RES_RX','VUS_PR',r['files'],'','',
                          round(base+delta,9),round(base,9),'',''))
        if abs(sum(n*d for k,(n,d) in panels.items() if k != 'All870') -
               870*panels['All870'][1]) > 1e-8:
            raise ValueError('panel mismatch')


if __name__ == '__main__':
    main(*sys.argv[1:])
