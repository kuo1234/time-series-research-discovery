"""Static, table-derived comparison. No model inputs."""
import csv
from pathlib import Path
from html import escape
R = Path(__file__).resolve().parent/"results"


def rows(name):
    with (R/name).open() as f:
        return list(csv.DictReader(f))


def render():
    methods = ("coarse.old","split.dynamic")
    colors = ("#526786","#00796e")
    fp = {(x["scene"],x["policy"]):int(x["normal"]) for x in rows("totals.csv") if x["rate"]=="0"}
    gaps = {x["policy"]:x for x in rows("gaps.csv") if x["scene"]=="twins" and
            x["gap"]=="4" and x["rate"]=="128"}
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 508" role="img">',
           '<title>CPU12. Near neighbours recovered, then rejected. False positives depend on background.</title>',
           '<rect width="1100" height="508" rx="12" fill="#f4f7fa"/>',
           '<g font-family="DejaVu Sans,Arial,sans-serif" fill="#172e45">']
    def text(x,y,s,size=15,bold=400,color="#172e45",anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}" text-anchor="{anchor}" fill="{color}">{escape(str(s))}</text>')
    text(34,41,"What survived selection?",26,700)
    for i,label in enumerate(("CPU11 area gate","CPU12 split + dynamic gate")):
        text(615,30+22*i,label,16,700,colors[i])
        svg.append(f'<rect x="583" y="{18+22*i}" width="22" height="12" rx="2" fill="{colors[i]}"/>')
    for j,(label,note,items) in enumerate([
        ("Second event, 4-point gap","288 eligible pairs  /  128 injected per batch",
         [("Eligible","eligible"),("In pool","pool"),("After veto","dedup"),("First pick","first"),("Paid","actual")]),
        ("Extra false positives","4,096 normal files per setting  /  32 batches",
         [("Standard","base"),("Random","random"),("Rare shift","rare_shift"),("Mixed","mixture"),("Double","double")])]):
        x = 34+540*j
        text(x,98,label,20,700)
        text(x,123,note,14)
        for i,(name,k) in enumerate(items):
            y = 153+56*i
            text(x,y+17,name,15,700)
            for t,m in enumerate(methods):
                n = int(gaps[m][k]) if not j else fp[k,m]
                w = n*310/(288 if not j else 160)
                svg.append(f'<rect x="{x+110}" y="{y+19*t}" width="310" height="12" rx="2" fill="#dfe6ee"/>')
                svg.append(f'<rect x="{x+110}" y="{y+19*t}" width="{w:.2f}" height="12" rx="2" fill="{colors[t]}"/>')
                text(x+464,y+12+19*t,n,15,700,colors[t],"end")
    svg.append('<path d="M34 438 H1065" stroke="#b8c5d4"/>')
    text(34,468,"The fine split recovers 273 correct first choices, but all fail the gate.",16,700)
    text(34,491,"Both methods leave all original locations untouched. The double-platform shift exhausts every available seat.",15)
    return ("\n".join(svg+["</g></svg>"])+"\n").encode()


if __name__=="__main__":
    path = R/"selection.svg"
    raw = render()
    if path.exists():
        assert raw==path.read_bytes()
    else:
        path.write_bytes(raw)
