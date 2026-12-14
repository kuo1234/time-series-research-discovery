"""Optional refresh: public labels and DEV OOF label intervals only."""
import csv
import io
import json
import re
import subprocess
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SMD = "https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/ServerMachineDataset/test_label/"
EX = "https://raw.githubusercontent.com/exathlonbenchmark/exathlon/master/data/raw/ground_truth.zip"
OP = "https://archive.ics.uci.edu/static/public/226/opportunity+activity+recognition.zip"


def get(url):
    return subprocess.check_output(["curl", "-fsSL", "--retry", "2", url])


def runs(y):
    return [len(y), [m.span() for m in re.finditer(b"1+", y)]]


def machine(name):
    y = b"".join(get(SMD + name + ".txt").split())
    assert len(y) > 20000 and set(y) == {48, 49}
    return name, runs(y)


def opportunity():
    with zipfile.ZipFile(io.BytesIO(get(OP))) as z:
        # UCI column 244 (first of final seven labels), code 5 = Lie.
        return {Path(f).stem: runs(bytes(49 if x.rsplit(None, 7)[1] == b"5" else 48
                                         for x in z.open(f)))
                for f in z.namelist() if f.endswith(".dat")}


def exathlon():
    traces = defaultdict(list)
    with zipfile.ZipFile(io.BytesIO(get(EX))) as z:
        for r in csv.DictReader(io.StringIO(z.read("data/raw/ground_truth.csv").decode())):
            end = r["extended_effect_end"] or r["root_cause_end"]
            if end:
                traces[r["trace_name"]].append([float(r["root_cause_start"]), float(end)])
    return {k: sorted(v) for k, v in traces.items()}


def remote():
    metrics = HERE.parent / "S7_RUN/phase4_formal/s7_p4_oof_evaluation.json"
    ids = json.loads(metrics.read_text())["per_id_metrics"]["P4-ROUTE"]
    names = [i.split("::")[1] + ".csv" for i in ids
             if re.match(r"TSBADU::\d+_(OPPORTUNITY|Exathlon|SMD)_", i)]
    code = r"""
import zipfile,pathlib,re,json
z=zipfile.ZipFile(pathlib.Path.home()/'vlm4ts_phase_r/e_expand/dl/TSB-AD-U.zip')
out={}
for name in NAMES:
    with z.open('TSB-AD-U/'+name) as h:
        assert h.readline().strip()==b'Data,Label'
        y=bytes(int(float(x.rsplit(b',',1)[1])) for x in h)
        assert set(y)=={0,1}
        out[name]=[len(y),[m.span() for m in re.finditer(b'\x01+',y)]]
print(json.dumps(out))
"""
    return json.loads(subprocess.check_output(["ssh", "-o", "BatchMode=yes", "kuo", "python3 -B -"],
                                              input=code.replace("NAMES", repr(names)).encode()))


if __name__ == "__main__":
    with ThreadPoolExecutor(8) as pool:
        op, ex, dev = [pool.submit(fn) for fn in (opportunity, exathlon, remote)]
        smd = dict(pool.map(machine, [f"machine-{i}-{j}" for i, n in enumerate([8, 9, 11], 1)
                                      for j in range(1, n + 1)]))
    data = dict(SMD=smd, Exathlon=ex.result(), OPPORTUNITY=op.result(), DEV=dev.result(),
                urls=[SMD, EX, OP])
    (HERE / "label_metadata.json").write_text(json.dumps(data, sort_keys=True, indent=1) + "\n")
