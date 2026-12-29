"""Deterministic SVG of contributions to the file-weighted difference, in percentage points."""
import csv
from pathlib import Path
from html import escape
import sys

ROOT=Path(__file__).resolve().parent
with (ROOT/'comparison.csv').open() as f:
    methods={r['method']:r for r in csv.DictReader(f)}

def chart():
    out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 450" width="940" height="450" role="img" aria-labelledby="title desc">',
         '<title id="title">TSB-AD-U · sources of the gap to J14</title>',
         '<desc id="desc">Each group contributes its mean VUS-PR difference multiplied by its fraction of 350 files. A positive value favors the external method. These results use different reference information.</desc>',
         '<rect width="940" height="450" fill="#ffffff"/>',
         '<g font-family="DejaVu Sans, sans-serif" fill="#192937">']
    def text(x,y,s,size=14,align="start",weight=400):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{align}" font-weight="{weight}">{escape(s)}</text>')
    text(24,34,'TSB-AD-U   /   Where the VUS-PR difference comes from',22,weight=700)
    text(24,61,'External method minus local J14  ·  weighted contributions in percentage points  ·  350 files')
    fields=[('ucr70',70,'UCR','#007e86'),('yahoo30',30,'YAHOO','#bc5805'),('other250',250,'Other','#575aae')]
    for i,(_,n,label,col) in enumerate(fields):
        x=27+i*164
        out.append(f'<rect x="{x}" y="83" width="16" height="14" fill="{col}"/>')
        text(x+24,96,f'{label} ({n})')
    text(901,98,'Net',15,'end',700)
    zero,step=405,101
    for mark in range(-1,5):
        x=zero+mark*step
        color='#516377' if mark==0 else '#dbe3ea'
        out.append(f'<path d="M{x} 122 V374" stroke="{color}" stroke-width="1.2"/>')
        text(x,394,str(mark),13,'middle')
    for i,m in enumerate(['TopoVoid-0.2B-Acoustic','DualRefKNN','DR-kNN','MSGeomAD','Syntropic-MP','TiFAD']):
        y=145+i*41
        text(24,y+5,m,14)
        left=right=zero
        net=0.0
        for k,n,label,col in fields:
            v=(float(methods[m][k])-float(methods['J14'][k]))*n/350*100
            width=abs(v)*step
            if v<0:
                left-=width
                x=left
            else:
                x=right
                right+=width
            out.append(f'<rect x="{x:.2f}" y="{y-11}" width="{width:.2f}" height="22" fill="{col}"><title>{label} {v:+.3f}</title></rect>')
            net+=v
        if abs(net-(float(methods[m]['u350'])-float(methods['J14']['u350']))*100)>2e-7:
            raise ValueError(m)
        text(900,y+5,f'{net:+.3f}',15,'end',700)
    text(24,430,'All six external entries use a training prefix. Local results are from exposed development data.',13)
    return '\n'.join(out+['</g></svg>',''])


if __name__=='__main__':
    if '--print-svg' in sys.argv:
        print(chart(),end='')
    elif (ROOT/'contributions.svg').read_text()!=chart():
        raise SystemExit('chart differs')
    else:
        print('PASS contribution sums and chart')
