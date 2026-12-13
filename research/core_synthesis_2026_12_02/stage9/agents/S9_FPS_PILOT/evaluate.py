"""Official Stage 4 whole-series evaluation, after GPU scoring."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import os
import time

import numpy as np
from pilot import arms, data, read, s4_metrics, sample, save, seed, store, stream


def evaluate(r):
    d = Path(stream.score_store_key(r["id"]))
    result = d / "metrics.json"
    if result.exists():
        return read(result)
    times = {a: read(d / f"{a}.json") for a in ["encode", *arms]}
    points = {a: np.load(d / f"{a}.npy") for a in arms}
    reference = np.load(store / d / "B0.npy")
    if not np.array_equal(points["B0"], reference):
        points["stored"] = reference
    rec = s4_metrics.load_record(data, r["id"])
    t = time.perf_counter()
    outputs = s4_metrics.evaluate_one(SimpleNamespace(**r), rec["label"].astype(np.uint8),
                                      rec["x"].astype(np.float64), points)
    elapsed = time.perf_counter() - t
    vus = {}
    for item in outputs:
        if item["scope"] != "whole_series":
            continue
        if item["metric"] == "official_error":
            raise ValueError((r["id"], item))
        if item["metric"] == "VUS-PR":
            vus[item["method"]] = float(item["value"])
    if set(vus) != set(points) or not all(np.isfinite(list(vus.values()))):
        raise ValueError((r["id"], vus))
    delta = abs(vus.pop("stored", vus["B0"]) - vus["B0"])
    if delta > 1e-6:
        raise ValueError((r["id"], "official B0 mismatch", delta))
    info = dict(r, vus=vus, times=times, metric_seconds=elapsed, vus_parity_abs=delta,
                gpu_seconds=sum(v["gpu"] for v in times.values()),
                wall_seconds=sum(v["wall"] for v in times.values()) + elapsed)
    save(result, info)
    print("evaluated", r["id"], elapsed, vus, flush=True)
    return info


def report(rows):
    probe = read("probe.json")
    summary = {}
    lines = [
        "# S9-FPS 小試｜#113｜kuo 2026-12-13", "",
        "官方 whole-series VUS-PR，組等權。每組一條；三層等額，總平均不按 589 條的母體比例加權。", "",
        "|分層|組|B0|ZCA-only|FP|FPRAND|FPPC|FP − ZCA-only（主要）|FP − FPRAND|FP − B0|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for layer in ["全部", "UCR", "TSB-SINGLE", "TSB-MULTI"]:
        part = [r for r in rows if layer in ("全部", r["stratum"])]
        vals = {a: float(np.mean([r["vus"][a] for r in part])) for a in arms}
        diff = {"FP - " + a: vals["FP"] - vals[a] for a in ("ZCA-only", "FPRAND", "B0")}
        summary[layer] = dict(n=len(part), **vals, **diff)
        lines.append(f"|{layer}|{len(part)}|" + "".join(f"{x:.5f}|" for x in vals.values())
                     + "".join(f"{x:+.5f}|" for x in diff.values()))
    gpu = sum(r["gpu_seconds"] for r in rows) + probe["gpu"]
    enc = sum(r["times"]["encode"]["gpu"] for r in rows)
    wall = [r["wall_seconds"] for r in rows]
    worst = max(r["times"]["B0"]["max_abs"] for r in rows)
    lines += ["", "## 判讀", "",
              "FP − ZCA-only 衡量投影增量，FP − FPRAND 檢查是否優於同秩降維。FPPC 只報告。"
              "小試僅判斷方向與成本，不作顯著性、等價性或可移植性推論。",
              "", "## 設計與檢查", "",
              f"- S7_P1.build_cohort_metadata：600 條依來源組排除 11 條，剩 589。Python Random({seed})，"
              "依 UCR、TSB-SINGLE、TSB-MULTI 順序，從排序後未用組均勻抽 8 組，再從組內排序 ID 抽一條。"
              "只沿用名冊分層，未用點標籤或分數選樣。",
              "- `possub.py`、原 6 測試來自 `claude-duet/s9-fixed-positional-subspace` bfb8b85 "
              "`stage9/agents/S9_FPS/`。補共享方向與零模板停止測試，8/8 通過。",
              "- 讀取 S7_P1_READINESS_20261210.t5r60v 的 S7_P1 與 stage4/harness。"
              "S7 renderer、32 張一批 float32 P；逐條對照 Stage 7 store 原始資料、影像與 token 摘要。"
              "先三層各一條 B0 點分數通過才擴批；"
              f"24 條最大點分數絕對差 {worst:.3g}，最大 VUS-PR 差 "
              f"{max(r['vus_parity_abs'] for r in rows):.3g}（容差 1e−6，相同向量共用評估）。",
              f"- 空框及 19 個線高 .05–.95；共享位置模板 SVD 90% 規則得 s={probe['s']}，"
              f"移除模板能量 {probe['template_energy_removed']:.3%}、線高殘差能量 "
              f"{probe['height_residual_energy_removed']:.3%}，不是位置訊號占比。",
              "- B0 逐位置置中；ZCA-only 不置中；FP 固定投影；FPRAND 同秩 QR（202712130902）；"
              "FPPC 投影再置中。各自重估 λ=.1 ZCA，同一 S7 reference_ids、B0 排除帶及 x30，"
              "以 s4_metrics.evaluate_one 評估。", "", "## 成本", "",
              f"GPU 階段合計 {gpu:.1f} 秒（{gpu/3600:.3f} 小時），含 probe {probe['gpu']:.2f} 秒、"
              f"序列 forward {enc:.1f} 秒。採 CUDA 同步前後經過時間，計分含 PCW/ZCA、傳輸、"
              "暫存與讀出，非 GPU 核心忙碌時間。每條合計含渲染、投影、五臂與 CPU 評估，"
              f"平均 {np.mean(wall):.1f} 秒，中位 {np.median(wall):.1f} 秒；不含模型載入與排隊。", "",
              "|組|序列|T|forward 秒|GPU 階段秒|CPU 評估秒|合計秒|",
              "|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"|{r['group_id']}|`{r['id']}`|{r['T']}|{r['times']['encode']['gpu']:.2f}|"
                     f"{r['gpu_seconds']:.2f}|{r['metric_seconds']:.2f}|{r['wall_seconds']:.2f}|")
    lines += ["", "kuo `~/core2612/S9_FPS_PILOT/`：`pilot.log`、`metrics.log`、"
              "各 ID 對應的 24 字元目錄內 `P.npy` 與各臂點分數。"]
    save("S9_FPS_PILOT_REPORT.json", dict(seed=seed, probe=probe, summary=summary, series=rows,
         gpu_stage_seconds=gpu, encode_gpu_seconds=enc, mean_series_seconds=float(np.mean(wall))))
    Path("S9_FPS_PILOT_REPORT.md").write_text("\n".join(lines) + "\n")
    print(summary)


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    rows = read("sample.json")
    assert rows == sample() and len({r["group_id"] for r in rows}) == 24
    with ProcessPoolExecutor(2) as pool:
        report(list(pool.map(evaluate, rows)))
