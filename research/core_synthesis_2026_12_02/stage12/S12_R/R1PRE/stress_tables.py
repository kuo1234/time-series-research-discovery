"""Recompute full synthetic timing, quota and cross-host comparison; no network."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import re

import numpy as np

HERE = Path(__file__).resolve().parent
HOSTS = {"kuo": 332, "lab": 331, "lab2": 331}
GIB = 2**30
INPUT = "36e7fee1aeac949d0dd0656a7a73c28355148324fad4940820237dd015972393"
# c28782c0, before the formal-only --a1 switch was introduced.
SCORER = "1aab545bb0274b3dc6c8560e7c69f68293e3d214e0020127e43b882cea0e9e37"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def times(folder):
    text = (folder/"time").read_text()
    if not re.search(r"Exit status: 0\b", text):
        raise ValueError("timing command failed")
    rss = int(re.search(r"Maximum resident set size \(kbytes\): (\d+)", text)[1])
    stamp = next(line.rsplit(" ", 1)[1] for line in text.splitlines() if "Elapsed" in line)
    wall = 0.
    for part in stamp.split(":"):
        wall = 60*wall + float(part)
    return wall, rss/2**20


def collect(root):
    all_results = {}
    fingerprints = None
    for name in HOSTS:
        folder = root/name
        manifest = folder/"output/manifest.json"
        result = json.loads(manifest.read_text())
        identity = (result["code"], result["weights"])
        if fingerprints is not None and fingerprints != identity:
            raise ValueError(f"mixed source or weights: {name}")
        fingerprints = identity
        data = result["rows"]["2"]
        log = (folder/"log").read_text().splitlines()
        if (data["input_sha"] != INPUT or data["T"] != 900000 or data["train_end"] != 90000
                or data["K"] != 135 or sha(manifest) != log[-1] or data["output_sha"] !=
                sha(folder/"output/2.npz") or result["code"]["score_new.py"] != SCORER
                or result["code"]["windows.py"] != sha(HERE/"windows.py")):
            raise ValueError(f"fingerprint mismatch: {name}")
        if (folder/"status").read_text().strip() != "0":
            raise ValueError(f"unsuccessful run: {name}")
        with np.load(folder/"output/2.npz", allow_pickle=False) as f:
            arrays = {k: f[k] for k in f.files}
        if arrays["valid"].shape != (2, 13497) or not arrays["valid"].all():
            raise ValueError(f"candidate masks: {name}")
        if any(arrays[k].shape != (900000,) or not np.isfinite(arrays[k]).all() for k in "BO"):
            raise ValueError(f"point scores: {name}")
        selection = float(next(s.split()[1] for s in log if s.startswith("selection_seconds ")))
        wall, rss = times(folder)
        resources = np.loadtxt(folder/"resources", dtype=float, ndmin=2)[:, 1:]/2**20
        hardware = (folder/"hardware").read_text().splitlines()
        if hardware[1].split(",")[0] != result["gpu"]:
            raise ValueError(f"GPU mismatch: {name}")
        all_results[name] = dict(arrays=arrays, data=data, wall=wall, rss=rss,
                                 selection=selection, hardware=hardware, resources=resources,
                                 manifest=sha(manifest))
    return all_results


def compare(runs):
    rows = []
    for a, b in itertools.combinations(HOSTS, 2):
        left, right = (runs[h]["arrays"] for h in (a, b))
        for key in ("B", "O"):
            d = abs(left[key].astype(float)-right[key])
            rows.append(dict(pair=f"{a}/{b}", stream=key, maximum=float(d.max()),
                             mean=float(d.mean()), argmax=int(d.argmax()),
                             different=int(np.count_nonzero(d))))
        diff = {}
        for k in ("B0", "R1", "Q1", "R1UR", "Q1UR"):
            x, y = left[k], right[k]
            common = min(len(x), len(y))
            diff[k] = [int(abs(len(x)-len(y))+(x[:common] != y[:common]).any(1).sum()),
                       len(set(x[:, 0]) ^ set(y[:, 0]))]
        rows.append(dict(pair=f"{a}/{b}", seats=diff))
    return rows


def render(runs):
    lines = ["# 900,000 點合成壓測｜單程序，含 S7", "",
             f"三機輸入 SHA-256 `{INPUT}`。14,997 視圖、1,500 參考、13,497 候選、K=135。",
             "", "秒數，wall 含啟動、模型載入、磁碟、指紋與輸出。",
             "", "|主機|encode|PCW|B0|S7|OM|選窗|wall|wall−S7|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in runs.items():
        t = r["data"]["seconds"]
        vals = [t[k] for k in ("encode", "pcw", "B0", "S7", "OM")]
        vals += [r["selection"], r["wall"], r["wall"]-t["S7"]]
        lines.append(f"|{name}|"+"|".join(f"{v:.3f}" for v in vals)+"|")
    lines += ["", "GiB，系統取樣每 5 秒；RAM、swap、磁碟為可用量，RSS 為 GNU time 峰值，CUDA 為 PyTorch allocated 峰值。", "",
              "|主機|GPU|RSS|CUDA|RAM 起/低|swap 起/低|磁碟 起/低|工作目錄峰值|",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, r in runs.items():
        res = r["resources"]
        fields = [f"{res[0,j]:.2f}/{res[:,j].min():.2f}" for j in range(3)]
        lines.append(f"|{name}|{r['hardware'][1]}|{r['rss']:.3f}|{r['data']['peak_cuda_bytes']/GIB:.3f}|"
                     +"|".join(fields)+f"|{res[:,3].max():.3f}|")
    lines += ["", "|輪派|人數|不含 S7 小時|首二人 S7 小時|全 S7 小時|",
              "|---|---:|---:|---:|---:|"]
    totals = []
    for name, n in HOSTS.items():
        wall = runs[name]["wall"]
        s7 = runs[name]["data"]["seconds"]["S7"]
        hours = np.array([(wall-s7)*n, (wall-s7)*n+2*s7, wall*n])/3600
        totals.append(hours)
        lines.append(f"|{name}|{n}|"+"|".join(f"{h:.2f}" for h in hours)+"|")
    longest = np.max(totals, axis=0)
    lines += ["|牆鐘|994|"+"|".join(f"{h:.2f}" for h in longest)+"|",
              "", f"§2.4 首二人版：{'超過五天，先回報' if longest[1] > 120 else '估計未超過五天'}。",
              "", "## 輸出 SHA-256", ""]
    for name, r in runs.items():
        lines.append(f"* {name}：NPZ `{r['data']['output_sha']}`，manifest `{r['manifest']}`。")
    lines += ["", "## 跨機差異", "",
              "B 為 B0，O 為 OM。逐點絕對差；席次欄依次為順序或支別不同的席數、起點集合對稱差大小。", ""]
    for item in compare(runs):
        if "seats" in item:
            lines.append(f"* {item['pair']}："+ "；".join(f"{k} {a}/{b}" for k,(a,b) in item["seats"].items())+"。")
        else:
            lines.append("* {pair} {stream}：最大 {maximum:.10g}（索引 {argmax}），"
                         "平均 {mean:.10g}，不同點 {different}。".format(**item))
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = render(collect(args.root))
    path = HERE/"STRESS.md"
    if args.check:
        if output != path.read_text():
            raise SystemExit("stress table mismatch")
        print("STRESS_MATCH")
    else:
        path.write_text(output)
