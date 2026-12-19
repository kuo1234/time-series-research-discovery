"""Main-model custody reveal for one MGH A1 batch (PREREG_S12_R1_MGH §4.2 step 3). Run only after the batch LOCK commit is pushed."""
import concurrent.futures as cf, csv, hashlib, json, socket, sys, time, urllib.request
from pathlib import Path
import numpy as np, h5py
B, check, labdir = sys.argv[1], Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
sys.path.insert(0, str(check))
from transfer import event_record
inc = [r for r in csv.DictReader(open(check/f"A1/{B}/inclusion.csv")) if r["included"] == "1"]
exp = {r["record"]: r["arousal"] for r in csv.DictReader(open(check/"A1/expected.csv"))}
URL = "https://physionet.org/files/challenge-2018/1.0.0/training/{r}/{r}-arousal.mat"
socket.setdefaulttimeout(60)
labdir.mkdir(parents=True, exist_ok=True)
sha = lambda b: hashlib.sha256(b).hexdigest()
def get(r):
    p = labdir/f"{r}-arousal.mat"
    if p.exists() and sha(p.read_bytes()) == exp[r]:
        return r, "cached"
    last = None
    for k in range(6):
        try:
            req = urllib.request.Request(URL.format(r=r), headers={"User-Agent": "research-client/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if sha(data) != exp[r]:
                raise ValueError("sha mismatch")
            p.write_bytes(data)
            return r, f"ok try{k+1}"
        except Exception as e:
            last = e; time.sleep(5*(k+1))
    raise last
t0 = time.time(); print("label fetch start", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)), "n", len(inc), flush=True)
with cf.ThreadPoolExecutor(4) as ex:
    res = list(ex.map(get, [r["record"] for r in inc]))
print("label fetch done", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), dict((s.split()[0], sum(1 for _, x in res if x.split()[0] == s.split()[0])) for _, s in res), flush=True)
events = {}
for r in inc:
    p = labdir/f"{r['record']}-arousal.mat"
    assert sha(p.read_bytes()) == exp[r["record"]]
    with h5py.File(p, "r") as f:
        y = np.array(f["data"]["arousals"])
    events[r["id"]] = event_record(y, int(r["T"]))
raw = (json.dumps(events, sort_keys=True) + "\n").encode()
(labdir/"events.json").write_bytes(raw)
(labdir/"label_sha256.json").write_text(json.dumps({r["record"]: exp[r["record"]] for r in inc}, sort_keys=True, indent=1) + "\n")
n_ev = sum(1 for v in events.values() if v["events"])
print("events.json", sha(raw), "persons", len(events), "with_test_events", n_ev, flush=True)
