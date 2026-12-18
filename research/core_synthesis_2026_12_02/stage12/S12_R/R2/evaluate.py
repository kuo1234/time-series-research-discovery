"""G60-only entry point for the lab collector. engine.py is the frozen G120 evaluator."""
import csv
import json
import multiprocessing as mp
from pathlib import Path
import engine as e
from engine import rows, cost, L, short, require
from provenance import record


def main():
    out = Path("g60")
    out.mkdir(exist_ok=True)
    short.FAMILIES = (("G60",60,15),)
    info = record(__file__,["B0","G60/mean","G60/max"])
    info["parameters"].update(render_width=60,render_stride=15,tail="append T-W if off-grid",
                              metrics=["event_recall","AUC-PR","VUS-PR"],cohort="E0+E1")
    info["lab2_runtime"] = json.loads(Path("lab2_runtime.json").read_text())
    info["code"] = e.code
    info["code_sha"] = e.code_sha
    info["provenance_sha"] = L.sha_file("provenance.py")
    metadata = out/"evaluation.json"
    metadata.write_text(json.dumps(info,sort_keys=True,indent=2)+"\n")
    output = dict(entrypoint_sha=info["entrypoint_sha"],evaluation_sha=L.sha_file(metadata))
    require(len(rows)==559 and len(cost)==450,"incomplete roster")
    writers = {}
    with mp.get_context("fork").Pool(5) as pool, (out/"series.csv").open("w") as f, (out/"short.csv").open("w") as df:
        for i,(batch,diags) in enumerate(pool.imap(e.one,sorted(rows))):
            require([r["system"] for r in batch]==info["parameters"]["arms"],"wrong arms")
            for data,stream in [(batch,f),(diags,df)]:
                if not data:
                    continue
                for row in data:
                    row.update(output)
                if stream not in writers:
                    writers[stream] = csv.DictWriter(stream,fieldnames=data[0])
                    writers[stream].writeheader()
                writers[stream].writerows(data)
            print(i+1,batch[0]["id"])


if __name__ == "__main__":
    main()
