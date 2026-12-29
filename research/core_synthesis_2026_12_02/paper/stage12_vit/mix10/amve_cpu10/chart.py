"""Render the complete calibration grid on common axes using only published counts."""
import csv
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE/"results"


def rows(path):
    with (OUT/path).open() as f:
        return list(csv.DictReader(f))


def draw():
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="480" viewBox="0 0 1060 480" role="img">',
           '<title>Long-event recovery versus extra normal centers on two synthetic panels</title>',
           '<rect width="1060" height="480" fill="#f8fafc"/>',
           '<g font-family="Arial, sans-serif" fill="#162a3e">']
    def label(x,y,t,size=14,anchor="start",weight=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}">{t}</text>')
    def dot(x,y,c,r=3,alpha=1):
        svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" opacity="{alpha}" fill="{c}"/>')
    def grid(x,y,x2,y2):
        svg.append(f'<path d="M{x:.2f} {y} L{x2:.2f} {y2}" stroke="#ccd7df"/>')
    label(30,33,"Recovery of missed long events (%)",21,weight=700)
    tags = [("FILE.ALL.10","#2453ae"),("BANK.NOISE.5","#cb4b14"),("TEXTURE.ALL.0","#057660")]
    for i,(t,c) in enumerate(tags+[("Other settings","#8999b0")]):
        dot(455+146*i,27,c,5)
        label(467+146*i,32,t,13)
    for x0,panel,title in ((75,"new","Primary holdout"),(590,"shift","Gain, drift and normal plateau")):
        base = rows(panel+"_locked.csv")[0]
        X = lambda rate: x0+420*math.log1p(rate)/math.log(1001)
        label(x0,76,title,18,weight=700)
        label(x0,97,f'{int(base["file"]):,} versions   /   {int(base["miss"]):,} missed long events')
        for k in range(0,101,20):
            y = 388-2.65*k
            grid(x0,y,x0+420,y)
            label(x0-10,y+4,str(k),13,"end")
        for k in (0,1,5,20,100,500,1000):
            grid(X(k),123,X(k),388)
            label(round(X(k),1),409,str(k),12,"middle")
        positions = {}
        for row in rows(panel+"_scan.csv"):
            x = X(1000*int(row["normal"])/int(base["file"]))
            y = 388-265*int(row["long"])/int(base["miss"])
            positions[row["tag"]] = (x,y)
            dot(x,y,"#8194a8",3,.45)
        assert len(positions)==264
        for t,c in tags:
            x,y = positions[t]
            dot(x,y,"white",8)
            dot(x,y,c,6)
    label(530,449,"Extra normal centers per 1,000 versions   ·   log(1 + rate) scale",16,"middle",600)
    label(530,470,"Same axes in both panels. Each mark represents one setting. All old centers are retained.",13,"middle")
    svg.append("</g></svg>")
    data = ("\n".join(svg)+"\n").encode()
    path = OUT/"grid.svg"
    if path.exists():
        assert path.read_bytes()==data
    else:
        path.write_bytes(data)


if __name__=="__main__":
    draw()
