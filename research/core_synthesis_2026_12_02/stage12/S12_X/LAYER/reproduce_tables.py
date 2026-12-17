#!/usr/bin/env python3
"""Rebuild result tables from CSV/JSON using only the Python standard library."""
import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SINGLE = ("B0", "L4", "L6", "L8", "L10", "L12", "M5", "W6")
FUSIONS = tuple(
    f"B0+L{k}/{mode}" for k in (4, 6, 8, 10) for mode in ("mean", "max")
) + tuple(f"B0+{name}/{mode}" for name in ("M5", "W6") for mode in ("mean", "max"))
STATUSES = ("retained", "recovered", "lost", "still_missed")
HANDOFF_HEADING = "## P0 逐層歸因交接（PR #123）"
CACHE_SIZE = re.compile(r"(磁碟分數快取 \*\*)[0-9]+(?:\.[0-9]+)?( GiB / 80 GiB\*\*)")


def number(value):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def avg(values):
    values = [x for v in values if (x := number(v)) is not None]
    return sum(values) / len(values) if values else None


def fmt(value, digits=3):
    x = number(value)
    return "—" if x is None else f"{x:.{digits}f}"


def pct(value, digits=2):
    x = number(value)
    return "—" if x is None else f"{100*x:.{digits}f}%"


def group_equal(rows, field):
    groups = defaultdict(list)
    for row in rows:
        value = number(row.get(field))
        if value is not None:
            groups[row["group_id"]].append(value)
    return avg([sum(v) / len(v) for v in groups.values()])


def paired_delta(rows, by_id, field):
    groups = defaultdict(list)
    for row in rows:
        if int(row.get("usable_ref", 0)) != 1:
            continue
        base = by_id.get(row["id"])
        if not base or not int(base.get("n_events", 0)):
            continue
        a, b = number(row.get(field)), number(base.get(field))
        if a is not None and b is not None:
            groups[row["group_id"]].append(a - b)
    return avg([sum(v) / len(v) for v in groups.values()])


def summarize(metrics, events, pool):
    baseline = {r["id"]: r for r in metrics if r["system"] == "B0"}
    arms = defaultdict(list)
    for row in metrics:
        arms[row["system"]].append(row)
    ev_by_system = defaultdict(list)
    for row in events:
        ev_by_system[row["system"]].append(row)
    rows = {}
    for system, values in arms.items():
        valid = [r for r in values if int(r.get("usable_ref", 0)) == 1]
        eventful = [r for r in valid if int(r.get("n_events", 0)) > 0]
        ev = [r for r in ev_by_system[system]
              if int(r.get("branch_usable", 1)) == 1]
        status = {k: sum(r["status"] == k for r in ev) for k in STATUSES}
        selected = sum(int(r.get("selected_windows", 0)) for r in valid)
        normal = sum(int(r.get("fully_normal_windows", 0)) for r in valid)
        normals = sum(int(r.get("normal_points", 0)) for r in valid)
        fp = sum(int(r.get("p99_false_points", 0)) for r in valid)
        segments = sum(int(r.get("p99_false_segments", 0)) for r in valid)
        groups = len({r["group_id"] for r in eventful})
        row = {
            "system": system,
            "valid_series": len(valid),
            "branch_usable_series": sum(
                int(r.get("branch_usable", 0)) for r in values
            ),
            "event_series": len(eventful),
            "groups": groups,
            "recall": group_equal(eventful, "event_recall"),
            "ap": group_equal(eventful, "ap"),
            "vus_pr": group_equal(eventful, "vus_pr"),
            "normal_windows": normal,
            "selected_windows": selected,
            "normal_window_fraction": normal / selected if selected else None,
            "p99_normal_points": fp,
            "p99_normal_fraction": fp / normals if normals else None,
            "p99_segments": segments,
            "retained": status["retained"],
            "recovered": status["recovered"],
            "lost": status["lost"],
            "still_missed": status["still_missed"],
            "second_single_hits": sum(int(r.get("second_single_hit", 0)) for r in ev),
            "fusion_only": sum(int(r.get("fusion_only", 0)) for r in ev),
            "readout_seconds": sum(float(r.get("readout_seconds", 0) or 0) for r in values),
            "incremental_encode_views": sum(int(r.get("incremental_encode_views", 0)) for r in values),
            "shared_encode_views": sum(int(r.get("encoded_views_shared", 0)) for r in values),
            "shared_encode_seconds": sum(
                float(v or 0) for v in {
                    r["id"]: r.get("encode_seconds_shared", 0) for r in values
                }.values()
            ),
            "peak_gpu_allocated_bytes": max(
                (int(r.get("peak_gpu_allocated_bytes", 0)) for r in values), default=0
            ),
            "peak_gpu_reserved_bytes": max(
                (int(r.get("peak_gpu_reserved_bytes", 0)) for r in values), default=0
            ),
            "views_per_1000_points": (
                1000 * sum(int(r.get("encoded_views_shared", 0)) for r in values)
                / sum(int(pool[r["id"]]) for r in values)
            ) if values else None,
            "calibration_fallback_series": sum(
                bool(r.get("calibration_fallback")) for r in values
            ),
        }
        row["delta_recall"] = paired_delta(values, baseline, "event_recall")
        row["delta_ap"] = paired_delta(values, baseline, "ap")
        row["delta_vus_pr"] = paired_delta(values, baseline, "vus_pr")
        rows[system] = row

    candidates = [
        rows[f"B0+L{k}/mean"] for k in (4, 6, 8, 10)
        if f"B0+L{k}/mean" in rows
        and number(rows[f"B0+L{k}/mean"]["delta_recall"]) is not None
    ]
    candidates.sort(key=lambda r: (
        -(number(r["delta_recall"]) if number(r["delta_recall"]) is not None else -math.inf),
        -(number(r["delta_ap"]) if number(r["delta_ap"]) is not None else -math.inf),
        -(number(r["delta_vus_pr"]) if number(r["delta_vus_pr"]) is not None else -math.inf),
        int(r["system"].split("L", 1)[1].split("/", 1)[0]),
    ))
    best = candidates[0]["system"] if candidates else None
    return {"systems": rows, "best_b0_plus_layer_mean": best}


def metric_line(summary, systems):
    out = []
    for system in systems:
        if system not in summary["systems"]:
            continue
        r = summary["systems"][system]
        delta = fmt(100 * r["delta_recall"], 2) if r["delta_recall"] is not None else "—"
        out.append(
            f"| {system} | {r['valid_series']} | {pct(r['recall'])} | {delta} pp | "
            f"{fmt(r['ap'], 4)} ({fmt(r['delta_ap'], 4)}) | "
            f"{fmt(r['vus_pr'], 4)} ({fmt(r['delta_vus_pr'], 4)}) | "
            f"{r['normal_windows']}/{r['selected_windows']} ({pct(r['normal_window_fraction'])}) | "
            f"{r['p99_normal_points']:,} / {r['p99_segments']:,} | "
            f"{r['readout_seconds']:.1f} |"
        )
    return "\n".join(out)


def comparable_report(text, cache_available):
    """Exclude the separately maintained handoff and unavailable cache size."""
    if HANDOFF_HEADING in text:
        text = text.split(HANDOFF_HEADING, 1)[0].rstrip() + "\n"
    if not cache_available:
        text = CACHE_SIZE.sub(r"\1<unavailable>\2", text, count=1)
    return text


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true",
        help="compare generated outputs without writing (ignores manual handoff and unavailable cache size)",
    )
    args = parser.parse_args(argv)

    with (HERE / "system_metrics.csv").open(newline="") as f:
        metrics = list(csv.DictReader(f))
    with (HERE / "events.csv").open(newline="") as f:
        events = list(csv.DictReader(f))
    with (HERE / "pool.csv").open(newline="") as f:
        pool = {r["id"]: r["T"] for r in csv.DictReader(f)}
    with (HERE / "run.json").open() as f:
        run = json.load(f)
    summary = summarize(metrics, events, pool)
    summary["n_pool"] = run["n_pool"]
    summary["n_scored"] = run["n_scored"]
    summary["n_groups"] = run["n_groups"]
    summary["method_version"] = run["version"]
    preflight_path = HERE / "hardware_preflight.json"
    preflight = json.loads(preflight_path.read_text()) if preflight_path.exists() else {}
    summary["hardware_preflight"] = preflight
    summary_text = json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"

    singles = metric_line(summary, SINGLE)
    fusions = metric_line(summary, FUSIONS)
    best = summary["best_b0_plus_layer_mean"] or "無可用臂"
    best_row = summary["systems"].get(best, {})
    best_recall_delta = number(best_row.get("delta_recall"))
    best_ap_delta = best_row.get("delta_ap")
    best_vus_delta = best_row.get("delta_vus_pr")
    code_hashes = (
        ("run_layers.py", run.get("runner_sha256", "")),
        ("s7_p1.py", run.get("s7_readout_sha256", "")),
        ("S4 s4_vit4ts.py", run.get("s4_harness_sha256", "")),
        ("encode_s7_tokens.py", run.get("encoder_loader_sha256", "")),
        ("xlib.py", run.get("xlib_sha256", "")),
        ("a_run.py contract", run.get("a_run_contract_sha256", "")),
        ("B/b_run.py", run.get("w6_readout_sha256", "")),
    )
    hashes = "\n".join(f"| `{name}` | `{digest}` |" for name, digest in code_hashes)
    fallback_table = "\n".join(
        f"| {s} | {summary['systems'][s]['branch_usable_series']} | "
        f"{summary['systems'][s]['calibration_fallback_series']} |"
        for s in FUSIONS if s in summary["systems"]
    )
    cache_bytes = 0
    cache_root = Path(run.get("cache_root", ""))
    cache_available = cache_root.is_dir()
    if cache_available:
        cache_bytes = sum(p.stat().st_size for p in cache_root.rglob("*") if p.is_file())
    best_recall_text = fmt(100 * best_recall_delta, 2) if best_recall_delta is not None else "—"
    best_ap_text = fmt(best_ap_delta, 4)
    best_vus_text = fmt(best_vus_delta, 4)
    report = f"""# LAYER｜中間層讀出探索報告

## 摘要

唯一分析池為 `S12_FUSE/L/series.csv` 的 E==1 子集；本次納入 **{run['n_scored']}/{run['n_pool']} 條、{run['n_groups']} 個來源組**。未讀取或計算 E==0 序列的標籤、命中或帶標籤統計。此結果屬已曝光探索，不是獨立驗證或母體效果估計。

事前選擇規則下最佳「B0＋單層」平均融合：**{best}**；來源組等權事件召回差 **{best_recall_text} pp**、AP 差 **{best_ap_text}**、VUS-PR 差 **{best_vus_text}**。依序以召回差、AP 差、VUS-PR 差較高者決勝，完全同分取較淺層；max 融合不參與選擇。結果方向與大小僅描述本 E==1 探索池。

## 凍結協定與實作

- 每條序列同次 ViT 前向讀取 L4/L6/L8/L10/L12，所有 token FP32；窗 W=240、S=60。中間層及五層 token 平均各自獨立擬合官方 S4 PCW，再接 B0 patch NN x30、點分數拼接與官方對齊；L6 另依 S12-X B v2 重算 FP32 W6 OM-PERM。
- B0 取自既有 S7 分數庫。L12 以同次前向及相同讀出逐點重算；不一致序列記入 `run.json`，不充當有效 L12 臂。本池 L12/B0 不一致序列：**{len(run.get('l12_parity_failures', []))}**；最大差值見 `system_metrics.csv`。
- 校準依 `PREREG_S12_FUSE.md` §1 Part L：每支以測試段分數獨立 median/IQR 標準化；常數分數或 IQR=0 時該融合分支回退 B0。p99 負擔門檻也只取該支測試段分數；兩者均不使用標籤。
- 告警窗從 `train_end` 起每 60 點取完整 240 點窗，至 `floor(T/60)×60`；窗內點分數算術平均、同分取早窗、NMS 抑制距離 <120、K=ceil(1% 候選窗數)。每個融合系統獨立排序、NMS、取 K；事件與任一入選窗相交即命中，每件只計一次。
- AP/VUS-PR 使用測試段 TSB-AD 評估；事件召回先對序列內事件取平均。來源組等權統計先在組內平均序列，再跨組平均；Δ 為同序列相對 B0 的配對差，再作來源組等權。無事件序列不納入 AP/VUS/事件召回平均。
- 完全正常窗是未與測試事件相交的入選窗；p99 超標點是在正常測試點中分數高於該支測試段 p99 的點；誤報段是超標布林序列的連續段。`events.csv` 留有逐事件、逐臂的保留／補回／流失／仍漏、第二支單用命中及融合才中分類。

## 單支

表中 AP、VUS-PR 括號內為相對 B0 的配對差；指標只用 E==1 測試段。

|系統|可用序列|事件召回|Δ召回 pp|AP (Δ)|VUS-PR (Δ)|完全正常窗|p99 正常超標點 / 段|讀出 wall-s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{singles}

## B0 配對融合（mean 主分析、max 對照）

|系統|可用序列|事件召回|Δ召回 pp|AP (Δ)|VUS-PR (Δ)|完全正常窗|p99 正常超標點 / 段|讀出 wall-s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{fusions}

## 事件得失彙總

`events.csv` 可還原逐事件明細；下表列出第二支可用事件的分類總數：

|系統|保留|補回|流失|仍漏|第二支單用命中|融合才中|
|---|---:|---:|---:|---:|---:|---:|
"""
    for system in (*SINGLE[1:], *FUSIONS):
        r = summary["systems"].get(system)
        if r:
            report += (
                f"| {system} | {r['retained']} | {r['recovered']} | {r['lost']} | "
                f"{r['still_missed']} | {r['second_single_hits']} | {r['fusion_only']} |\n"
            )
    b0 = summary["systems"].get("B0", {})
    report += f"""
## 可用性、負擔與成本

各臂共用同次前向；增量編碼窗為 0。共用編碼 **{b0.get('shared_encode_seconds', 0):.1f} wall-s 秒**、{b0.get('shared_encode_views', 0):,} 視窗（{fmt(b0.get('views_per_1000_points'), 3)} 窗/千原始點）。各臂讀出 wall-s 是 PCW + 對應近鄰讀出的實測總和；W6 計 L6 PCW 與 OM-PERM，非 GPU kernel-only 時間。每序列 GPU allocated/reserved 峰值最大 {b0.get('peak_gpu_allocated_bytes', 0)/1024**2:.0f}/{b0.get('peak_gpu_reserved_bytes', 0)/1024**2:.0f} MiB；磁碟分數快取 **{cache_bytes / 1024**3:.3f} GiB / 80 GiB**。

|融合第二支|第二支參考可用序列|校準回退 B0 序列|
|---|---:|---:|
{fallback_table}

## 執行環境與可重現性

- 方法版本：`{run.get('version')}`；W/S={run.get('W')}/{run.get('S')}；dtype={run.get('dtype')}；GPU per-process fraction={run.get('cuda_fraction')}；GPU={run.get('cuda_device')}。
- 模型：`{run.get('source_encoder')}`；權重 SHA-256 `{run.get('weights_sha256')}`。`pool.csv` SHA-256 `{run.get('pool_csv_sha256')}`；Python `{run.get('python','').splitlines()[0]}`；NumPy `{run.get('numpy')}`；PyTorch `{run.get('torch')}`；指標套件 `{json.dumps(run.get('s4_metric_packages', {}), ensure_ascii=False, sort_keys=True)}`。
- 每序列只在輸入 SHA、window-starts SHA、B0 源分數 SHA、模型權重、編碼器、讀出程式、層、dtype、W 與繪圖設定指紋相符，且輸出 SHA／shape／有限值驗證通過時才略過；完整逐序列記錄在 `run.json` 的 `cache_records`。完整 token 不落盤，PCW 暫存逐支刪除。
- 來源程式 SHA-256：

|來源|SHA-256|
|---|---|
{hashes}

- `system_metrics.csv` 是逐序列逐臂結果；`events.csv` 是逐事件逐臂分類；`run.json` 留有方法、套件、來源碼與快取指紋；`summary.json` 與本報告可用標準庫 `reproduce_tables.py` 重建。若存在，`hardware_preflight.json` 記錄啟動前主記憶體／GPU 狀態。

## 解讀限制

E==1 是已曝光且經選取的 109 條／9 組，不能外推為母體效果；也不能取代另立凍結條款後的未曝光來源組驗證。最佳臂依事前規則從 mean 融合選取；max 僅作對照，不授權後續驗證或門檻。
"""
    outputs = {"summary.json": summary_text, "REPORT.md": report}
    if args.check:
        changed = []
        for name, expected in outputs.items():
            path = HERE / name
            try:
                current = path.read_text()
            except FileNotFoundError:
                current = None
            matches = (
                comparable_report(current, cache_available)
                == comparable_report(expected, cache_available)
                if name == "REPORT.md" and current is not None
                else current == expected
            )
            if not matches:
                changed.append(name)
        if changed:
            print(f"out of date: {', '.join(changed)}", file=sys.stderr)
            return 1
        print("check passed: summary.json and generated REPORT.md body")
        return 0

    for name, content in outputs.items():
        (HERE / name).write_text(content)
    print(f"rebuilt {HERE / 'REPORT.md'}; best={best}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
