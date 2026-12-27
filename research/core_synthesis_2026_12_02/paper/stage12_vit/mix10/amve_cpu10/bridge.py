"""Post-hoc stress only. Use the same FILE position for all new background gates."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import evaluate as ev
import shift_trial as st
from evaluate import pr, sel, np


def compare(panel, rows, positions, f, passes, gates):
    data = (rows, None, None)
    y = ev.labels(data)
    base, seen, missing = ev.baseline(data, y, 0)
    m = ev.metrics(y,seen,missing,positions)
    assert (positions >= 0).all()
    for branch, arm in passes.items():
        for gate, mask in gates.items():
            take = arm | (f & mask)
            result = ev.pair(m,take,m,f)
            if gate == "keep":
                assert (f <= take).all() and result["normal"] >= result["ref_normal"]
                assert result["lost_long"]+result["lost_short"] == 0
            yield dict(panel=panel, method=branch, keep_if=gate,
                       silent=int((take & y[2] & (base["sent"] == 0)).sum()),
                       **result)


def run(work):
    cuts = sel.thresholds(pr.load_panel(work,"cal"))
    output = []
    def record(panel,rows,p,f,bank,arms):
        gates = {"none":np.zeros(len(p),bool), "keep":np.ones(len(p),bool)}
        for level in (0,1,5,10,20,50,100):
            for group in ("ALL","NOISE"):
                tag = f"BANK.{group}.{level}"
                gates[tag] = bank > sel.getcut(cuts,rows,1,tag)
        output.extend(compare(panel,rows,p,f,arms,gates))
    for panel in ("dev","new","old","shift"):
        data = pr.load_panel(work,panel)
        rows, p, strength = data
        f = sel.responses(cuts,data,1,ev.REF) >= 0
        arms = {tag:sel.responses(cuts,data,1,tag)>=0 for tag in
                [ev.WIN, "BANK.NOISE.1", "TEXTURE.ALL.0", "BANK.ALL.0"]}
        record(panel,rows,p[:,1,0],f,strength[:,1,1],arms)
    samples, choices = st.decision(work)
    for t, name in enumerate(st.TYPES):
        sample = samples[t::3]
        rows = [(r,v,n,c[1],[lock]) for r,v,_,n,c,lock,_,_ in sample]
        p = np.array([z[-2][0] for z in sample])
        bank = np.array([z[-1][1] for z in sample])
        f = choices["FILE"][t::3]
        arms = {tag:choices[tag][t::3] for tag in ["BANK",st.WATCH,"all.0.5.5","length.1.0.1"]}
        record(name,rows,p,f,bank,arms)
    ev.save("bridge",output)
    for panel in ("new","shift","base","gain","wide"):
        rs = [r for r in output if r["panel"]==panel and not r["lost_long"] and not r["lost_short"]]
        print(panel,"preserved FILE identities",len(rs),"and lower normal",sum(r["normal"]<r["ref_normal"] for r in rs))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
