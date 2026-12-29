"""Descriptive identities for the sealed E2e 2 x 2 allocation by frame and readout."""
import csv
from hashlib import sha256
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT/'tables/peak_controls.csv'
FIELDS = ['scope','covered_change','capacity_change','peak_gap_reduction','net',
          'readout_on_N0','readout_on_M2','frames_at_N0','frames_at_M2','difference_of_differences']


def need(value):
    if not value:
        raise ValueError("Check E2e inputs and two-path decomposition")


def decompose():
    need(sha256(SOURCE.read_bytes()).hexdigest() ==
         '293ffb0f55b80900ffbbd57abf8581f8cea649a1135c27e070cabb65348e9ca1')
    with SOURCE.open() as stream:
        rows=list(csv.DictReader(stream))
    need(len(rows)==4)
    for scope in ('U350','U279'):
        a,b=[next(r for r in rows if r['scope']==scope and r['method']==m) for m in ('N0','M2')]
        need(a['N']==b['N'])
        for r in (a,b):
            need(r['P']==r[r['method']])
            need(int(r['peak_gap'])==int(r['capacity'])-int(r['P']))
            need(max(int(r['N0']),int(r['M2']))<=int(r['capacity'])<=int(r['C'])<=int(r['N']))
        dc,du,gap,net=[int(b[k])-int(a[k]) for k in ('C','capacity','peak_gap','P')]
        h,i,j,k=[int(r[s]) for r in (a,b) for s in ('N0','M2')]
        need(net==du-gap==(i-h)+(k-i)==(j-h)+(k-j))
        yield [scope,dc,du,-gap,net,i-h,k-j,j-h,k-i,(k-j)-(i-h)]


if __name__=='__main__':
    expected=[FIELDS]+[[str(v) for v in row] for row in decompose()]
    if sys.argv[1:]==['--print-table']:
        csv.writer(sys.stdout,lineterminator='\n').writerows(expected)
    else:
        with (ROOT/'tables/peak_decomposition.csv').open() as f:
            need(list(csv.reader(f))==expected)
        body=(ROOT/'MANUSCRIPT.md').read_text()
        for scope,_,du,gain,net,a,b,c,d,interaction in expected[1:]:
            for phrase in (f'{scope} 的淨差為 {net} 件',f'上限增加 {du} 件，距上限的差距縮小 {gain} 件',
                           f'{a}＋{d}＝{net}',f'{c}＋{b}＝{net}',f'兩種換分差相差 {interaction} 件'):
                need(phrase in body)
        print('E2f: both orders, ceiling identity, two panels and prose verified')
