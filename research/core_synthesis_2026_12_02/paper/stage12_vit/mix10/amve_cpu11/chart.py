"""Standalone SVG drawn from the verified table. Each segment counts one added window."""
import csv
from pathlib import Path
R=Path(__file__).resolve().parent/"results"


def render():
    with (R/"fresh_results.csv").open() as f:
        rows={x["method"]:x for x in csv.DictReader(f)}
    with (R/"fresh_exchange.csv").open() as f:
        rows.update({x["method"]:x for x in csv.DictReader(f)})
    cap=int(rows["BANK"]["sent"])
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="525" viewBox="0 0 1080 525" role="img">',
         '<title>Allocation of the original optional budget on fresh synthetic data</title>',
         '<rect width="1080" height="525" rx="10" fill="#f7f9fc"/>',
         '<g font-family="Arial, sans-serif" fill="#12263d">']
    def text(x,y,label,size=15,align="start",bold=400):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" font-weight="{bold}">{label}</text>')
    colors=["#09756d","#8c65bd","#d4582b","#dfe5ee"]
    text(35,46,"What happens to the 11,841 optional slots?",26,bold=700)
    text(35,76,"Fresh synthetic panel   /   32,768 versions   /   all original D and G_HARD positions preserved",16)
    for j,label in enumerate(("New hits","Repeated","Normal","Unused")):
        text(630+120*j,124,label,15,"middle",700)
        svg.append(f'<rect x="{583+120*j}" y="133" width="94" height="5" rx="2" fill="{colors[j]}"/>')
    for i,(name,k) in enumerate([("CPU10 BANK","BANK"),("Exchange only","localfirst.link.0.5.5"),
                    ("Drop overlap","drop_region"),("CPU11 capped","chosen"),("Force full budget","paid")]):
        x=216
        y=171+i*56
        a=rows[k]
        counts=[int(a["long"])+int(a["short"]),int(a["repeat"]),int(a["normal"]),cap-int(a["sent"])]
        assert sum(counts)==cap
        text(35,y+5,name,17,bold=700 if k=="chosen" else 400)
        for j,q in enumerate(counts):
            w=339*q/cap
            svg.append(f'<rect x="{x:.3f}" y="{y-12}" width="{w:.3f}" height="24" fill="{colors[j]}"/>')
            text(630+120*j,y+5,f"{q:,}",17,"middle",700 if k=="chosen" else 400)
            x+=w
    svg.append('<path d="M35 438H1045" stroke="#bacad9"/>')
    text(35,470,"New hits are precise centers on previously missed events. Repeated centers land on events already hit.",16)
    text(35,497,"Exchange only keeps the total fixed. The capped policy can leave low-confidence slots unused.",16)
    svg.append("</g></svg>")
    data=("\n".join(svg)+"\n").encode()
    path=R/"allocation.svg"
    if path.exists():
        assert data==path.read_bytes()
    else:
        path.write_bytes(data)


if __name__=="__main__":
    render()
