"""Interim G120 reporting; do not modify the running full evaluation."""
import csv
import json
import multiprocessing as mp
from pathlib import Path
import evaluate as e

if __name__ == "__main__":
    e.short.FAMILIES = (("G120",120,30),)
    out = Path("g120")
    out.mkdir(exist_ok=True)
    (out/"code.json").write_text(json.dumps(e.code,sort_keys=True)+"\n")
    writers = {}
    with mp.get_context("fork").Pool(10) as pool, (out/"series.csv").open("w") as f, (out/"short.csv").open("w") as df:
        for i,(batch,diags) in enumerate(pool.imap_unordered(e.one,sorted(e.rows,key=lambda s:-e.rows[s]["T"]))):
            for data, stream in [(batch,f),(diags,df)]:
                if data and stream not in writers:
                    writers[stream] = csv.DictWriter(stream,fieldnames=data[0])
                    writers[stream].writeheader()
                if data:
                    writers[stream].writerows(data)
            print(i+1,batch[0]["id"])
