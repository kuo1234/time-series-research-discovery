"""Rebuild SHORT result tables from CSV/JSON using only the Python standard library."""
import csv
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SYSTEM_ORDER = [
    "B0", "C10/mean", "C10/max", "C20/mean", "C20/max",
    "G120/mean", "G120/max", "G60/mean", "G60/max",
]


def number(row, key):
    value = row.get(key, "")
    if value in ("", None, "nan", "NaN"):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if value == value else None


def group_mean(rows, value):
    by_group = {}
    for row in rows:
        v = value(row)
        if v is not None:
            by_group.setdefault(row["group"], []).append(v)
    return statistics.mean(statistics.mean(vs) for vs in by_group.values()) if by_group else None


def fmt(value, digits=3, scale=1):
    return "—" if value is None else f"{value * scale:.{digits}f}"


def md_table(headers, rows):
    out = ["|" + "|".join(headers) + "|",
           "|" + "|".join("---" if i == 0 else "---:" for i in range(len(headers))) + "|"]
    out.extend("|" + "|".join(map(str, row)) + "|" for row in rows)
    return "\n".join(out)


def load(directory):
    with (directory / "meta.json").open() as f:
        meta = json.load(f)
    with (directory / "series_results.csv").open(newline="") as f:
        series = list(csv.DictReader(f))
    with (directory / "event_results.csv").open(newline="") as f:
        events = list(csv.DictReader(f))
    taxonomy_path = directory / "taxonomy_E1.csv"
    if taxonomy_path.is_file():
        with taxonomy_path.open(newline="") as f:
            taxonomy = list(csv.DictReader(f))
    else:
        taxonomy = []
    if any(row["E"] != "1" for row in series + events):
        raise ValueError("result files contain rows outside the E=1 exploration pool")
    if series and "n_encode" not in series[0]:  # Original host CSV predates review 7.
        with (HERE / "pool_E1.csv").open(newline="") as f:
            base = {r["id"]: int(r["enc"]) for r in csv.DictReader(f) if r["E"] == "1"}
        for r in series:
            r["n_encode"] = base[r["id"]] + int(r["added_views"])
    if any(row.get("E") != "1" for row in taxonomy):
        raise ValueError("taxonomy file contains rows outside the E=1 exploration pool")
    ids = {row["id"] for row in series}
    if {row["system"] for row in series} != set(SYSTEM_ORDER):
        raise ValueError("result files do not contain all nine registered systems")
    if len(ids) != meta["n_series"] or any(
        sum(row["system"] == system for row in series) != len(ids)
        for system in SYSTEM_ORDER
    ):
        raise ValueError("series results are incomplete or inconsistent across systems")
    if len({row["group"] for row in series}) != meta["n_groups"]:
        raise ValueError("result group count does not match metadata")
    event_keys = {
        system: {(row["id"], row["event_index"]) for row in events if row["system"] == system}
        for system in SYSTEM_ORDER[1:]
    }
    if any(keys != event_keys[SYSTEM_ORDER[1]] for keys in event_keys.values()):
        raise ValueError("event result keys are incomplete or inconsistent across systems")
    return meta, series, events, taxonomy


def costs(rows):
    def rate(key):
        return fmt(group_mean(rows, lambda r: 1000 * int(r[key]) / int(r["T"])), 2)
    return [rate("n_encode"), rate("added_views"), str(sum(int(r["added_views"]) for r in rows))]


def summarize(meta, series, event_rows, taxonomy=()):
    systems = [s for s in SYSTEM_ORDER if any(r["system"] == s for r in series)]
    by_system = {
        s: [r for r in series if r["system"] == s] for s in systems
    }
    # One copy of each event carries the common B0 outcome.
    events = {}
    for row in event_rows:
        events.setdefault((row["id"], row["event_index"]), row)
    base_hits = {
        (sid, ix): int(row["B0_hit"]) for (sid, ix), row in events.items()
    }
    base_by_id = {}
    for (sid, _), hit in base_hits.items():
        base_by_id.setdefault(sid, []).append(hit)
    groups_by_id = {r["id"]: r["group"] for r in series if r["system"] == "B0"}
    recall_by_system = {"B0": {}}
    for sid, hits in base_by_id.items():
        recall_by_system["B0"][sid] = sum(hits) / len(hits)
    for system in systems:
        if system == "B0":
            continue
        per_id = {}
        for row in event_rows:
            if row["system"] == system:
                per_id.setdefault(row["id"], []).append(int(row["system_hit"]))
        recall_by_system[system] = {
            sid: sum(hits) / len(hits) for sid, hits in per_id.items()
        }

    group_recall = {}
    for system in systems:
        by_group = {}
        for sid, value in recall_by_system.get(system, {}).items():
            by_group.setdefault(groups_by_id[sid], []).append(value)
        group_recall[system] = (
            statistics.mean(statistics.mean(v) for v in by_group.values())
            if by_group else None
        )

    event_counts = {}
    group_counts = {}
    for system in systems:
        if system == "B0":
            continue
        rows = [r for r in event_rows if r["system"] == system]
        counts = {name: sum(r["category"] == name for r in rows)
                  for name in ("retained", "rescued", "lost", "still_missed")}
        event_counts[system] = counts
        group_counts[system] = {
            name: len({r["group"] for r in rows if r["category"] == name})
            for name in ("rescued", "lost")
        }

    table = []
    base_recall = group_recall.get("B0")
    for system in systems:
        rows = by_system[system]
        n_windows = sum(int(r["k"]) for r in rows)
        normal_windows = sum(int(r["fully_normal_windows"]) for r in rows)
        normal_points = sum(int(r["normal_points"]) for r in rows)
        p99_points = sum(int(r["p99_over_points"]) for r in rows)
        p99_runs = sum(int(r["p99_over_runs"]) for r in rows)
        normal_group = group_mean(rows, lambda r: number(r, "fully_normal_pct"))
        p99_group = group_mean(
            rows,
            lambda r: (
                number(r, "p99_over_points") / number(r, "normal_points")
                if number(r, "normal_points") else None
            ),
        )
        count = event_counts.get(system, {})
        table.append([
            system,
            fmt(group_recall.get(system), 3, 100),
            fmt(group_recall.get(system) - base_recall if group_recall.get(system) is not None and base_recall is not None else None, 3, 100),
            count.get("retained", "—"),
            f"{count.get('rescued', '—')}/{group_counts.get(system, {}).get('rescued', '—')}",
            f"{count.get('lost', '—')}/{group_counts.get(system, {}).get('lost', '—')}",
            count.get("still_missed", "—"),
            fmt(group_mean(rows, lambda r: number(r, "AP")), 4),
            fmt(group_mean(rows, lambda r: number(r, "VUS_PR")), 4),
            f"{normal_windows}/{n_windows} ({fmt(normal_windows / n_windows if n_windows else None, 1, 100)}%; 組 {fmt(normal_group, 1, 100)}%)",
            f"{p99_points}/{normal_points} ({fmt(p99_points / normal_points if normal_points else None, 4, 100)}%; 組 {fmt(p99_group, 4, 100)}%)",
            p99_runs,
            *costs(rows),
            f"{sum(number(r, 'gpu_encode_seconds') or 0 for r in rows):.1f}",
            f"{sum(number(r, 'gpu_score_seconds') or 0 for r in rows):.1f}",
            f"{max((number(r, 'token_cache_bytes') or 0 for r in rows), default=0) / 2**20:.1f} MiB",
            sum(r["calibration"] == "fallback_B0" for r in rows),
        ])
    report = [
        f"109 E=1 序列、{meta['n_groups']} 個來源組；結果序列數 {len(by_system.get('B0', []))}。",
        "召回與 AP/VUS 先序列內、再組內平均、最後來源組等權；負擔的點數、窗數、段數為全體合計。",
        md_table(
            ["系統", "事件召回 %", "Δ B0 pp", "保留件", "補回件/涉組", "流失件/涉組",
             "仍漏件", "AP", "VUS-PR", "全正常窗", "正常點 > 前綴 p99",
             "超標段", "編碼/千點", "新增/千點", "新增視窗", "GPU編碼秒",
             "GPU讀出秒", "最大token快取", "回退序列"],
            table,
        ),
    ]
    short_keys = {
        (r["id"], int(r["start"]), int(r["end"]))
        for r in taxonomy if r.get("class") == "SHORT"
    }
    if short_keys:
        short_events = [
            r for r in event_rows
            if (r["id"], int(r["start"]), int(r["end"])) in short_keys
        ]
        short_base = {}
        short_groups = {}
        for row in short_events:
            key = (row["id"], row["event_index"])
            short_base[key] = int(row["B0_hit"])
            short_groups[row["id"]] = row["group"]
        base_by_id = {}
        for (sid, _), hit in short_base.items():
            base_by_id.setdefault(sid, []).append(hit)

        def group_event_recall(per_id):
            grouped = {}
            for sid, hits in per_id.items():
                grouped.setdefault(short_groups[sid], []).append(sum(hits) / len(hits))
            return statistics.mean(statistics.mean(x) for x in grouped.values()) if grouped else None

        base_short_recall = group_event_recall(base_by_id)
        body = []
        for system in systems:
            if system == "B0":
                continue
            rows = [r for r in short_events if r["system"] == system]
            per_id = {}
            for row in rows:
                per_id.setdefault(row["id"], []).append(int(row["system_hit"]))
            recall = group_event_recall(per_id)
            counts = {name: sum(r["category"] == name for r in rows)
                      for name in ("retained", "rescued", "lost", "still_missed")}
            rescue_groups = len({r["group"] for r in rows if r["category"] == "rescued"})
            loss_groups = len({r["group"] for r in rows if r["category"] == "lost"})
            body.append([
                system, fmt(base_short_recall, 3, 100), fmt(recall, 3, 100),
                fmt(recall - base_short_recall if recall is not None and base_short_recall is not None else None, 3, 100),
                counts["retained"], f"{counts['rescued']}/{rescue_groups}",
                f"{counts['lost']}/{loss_groups}", counts["still_missed"],
            ])
        report.extend([
            f"分類補充：taxonomy `class == SHORT` 共 {len(short_keys)} 件（E=1 範圍）；僅分層描述，不參與選臂。",
            md_table(
                ["系統", "B0 SHORT 召回 %", "系統召回 %", "Δ pp", "保留",
                 "補回/涉組", "流失/涉組", "仍漏"],
                body,
            ),
        ])
    return "\n\n".join(report) + "\n"


ERRATA = """## 第七次審查更正

**編碼成本（下表已更正）。** 原「編碼/千點」把總次數加上新增率，B0（含 CPU 對照）、加 G120、加 G60 的舊值 ~~646.78、679.45、712.70~~ 作廢。從 `handoff_B_series_arm.csv` 逐條算 `1000 × n_encode / T` 再組等權，依序為 **15.68、48.35、81.61**；全池總次數 102,959、309,294、515,942。新增每千點 32.67、65.93 不變。`python3 -B tables.py --check` 唯讀核對九列成本，無須 GPU。

**事件與逐點排序。** 完整 K，G60/mean 九組召回差 +22.07 pp 高於 B0max +20.38 pp；按 ID 卻是 80 對 92（同 SHA 所有切點皆中 56 對 64／78）。單條組 #780、#797、#806 中，B0 只中 #780，G60/mean 多中後兩件，貢獻 +22.22 pp。去掉三組僅檢查權重敏感度，主估計仍用九組。

|相對 B0（組等權）|九組召回差 pp|六組召回差 pp|九組 AP 差|六組 AP 差|九組 VUS-PR 差|六組 VUS-PR 差|
|---|---:|---:|---:|---:|---:|---:|
|B0max|+20.38|+13.90|0|0|0|0|
|G120/mean|+14.30|+4.78|−.0105|−.0264|−.0075|−.0251|
|G60/mean|+22.07|−.24|+.1585|−.0493|+.0347|−.0513|
|G60/max|+22.67|+.67|+.1469|−.0579|+.0317|−.0526|

**校準範圍。** 下文前綴規則限原九臂。交接表跨層 B0+W6/max 採測試段校準，#235、#393、#806（三份輸入）均漏，P0 前綴版均中；平均融合命中逐件相同。正式引用以 P0 前綴版為準。"""


def report_text(meta, tables, gpu_summary):
    resource_note = "GPU 資源摘要尚未產生。"
    if gpu_summary:
        fraction = gpu_summary.get("GPU_memory_fraction")
        work_bytes = gpu_summary.get("work_dir_bytes")
        resource_note = (
            f"GPU 每程序記憶體配置上限為 {fraction:.2f}（≤0.25）；"
            "執行器於每支編碼前檢查可用記憶體至少 6 GiB、"
            "私有工作目錄預估不超過 80 GiB，並在每支完成後刪除 token 快取。"
        )
        if work_bytes is not None:
            resource_note += f" 完成後私有工作目錄為 {work_bytes / 2**30:.2f} GiB。"
        resource_note += (
            " 此為配置與檢查紀錄；GPU 驅動未提供可用的實際顯存占用讀值，"
            "不把配置上限當作實測峰值。"
        )
    return f"""# S12-X SHORT：保留 B0 的短尺度補強探索

{ERRATA}

> **讀取限制揭露：** 前置讀取曾預覽 `S12_FUSE/L/series.csv` 前幾列的部分 `E=0` 命中欄。那些結果未計算、未用於選臂或本報告統計；但曾經預覽，故本探索不能宣稱完全盲態。以下帶標籤結果只使用預先限定的 `E==1` 109 條序列及合成自測，不含任何 `E=0` 命中計算。

## 摘要

本次按預先登記的 **C10/mean** 為主要 CPU 讀數，並列 C20 權重敏感度、取大對照與 G120/G60 GPU 尺度。所有逐件交換、指標、正常負擔與成本見下表。這是已曝光探索池上的描述性比較；不以結果事後挑選設定，也不構成泛化或驗證主張。

樣本：{meta["n_series"]} 條 E=1 序列、{meta["n_groups"]} 個來源組。

## 固定評估規則

- 共同候選格：測試段自 `train_end` 起，每 60 點一窗、窗長 240，窗分數為 240 點平均；NMS 起點距離 120，取 `K=ceil(1% × 候選數)`。每個系統獨立排序及選窗；入選窗與事件相交即算命中。
- 支路各自只以此前綴分數做 median/IQR 校準；不可校準時整支回退 B0。主要融合為校準後逐點平均，逐點取大只作對照。
- B0 固定為原 FIX240 點分數。CPU 支路為 B0 點分數的 trailing rolling-max（最多向後 60 點）；GPU 支路為 W120/S30 與 W60/S15 的 ViT4TS/CLIP 編碼，沿用 B0 讀出。
- 事件召回與 AP/VUS-PR 先序列內、再來源組內平均，最後來源組等權。負擔欄同列全池合計與組等權比率；逐件交換以事件數計。
- B0 逐件重播須與固定帳本一致；執行器若有任何序列不一致會中止。輸出和標籤欄均限 E=1。

## 結果

{tables}

## GPU 成本與限制

{resource_note}

表內 GPU 編碼秒及讀出秒為各來源序列加總；mean/max 是同一支路的融合方式對照，支路編碼成本相同。新增視窗數與每千點新增編碼數亦列於表中。

## 重現

```sh
cd research/core_synthesis_2026_12_02/stage12/S12_X
. ./env.sh
"$py" SHORT/run_gpu.py --fuse-series SHORT/pool_E1.csv --period-series SHORT/period_E1.csv \\
  --work "$HOME/short_gpu_20261217" --stats SHORT/gpu_stats.csv --summary SHORT/gpu_summary.json
"$py" SHORT/run_cpu.py --fuse-series SHORT/pool_E1.csv --period-series SHORT/period_E1.csv \\
  --gpu-points "$HOME/short_gpu_20261217/points" --out SHORT
"$py" SHORT/tables.py SHORT
```

設計與事先判讀見 [ARMS.md](ARMS.md)。在本目錄執行 `python3 -B tables.py --check`，可從 [交接表](handoff_B_series_arm.csv) 唯讀核對成本、九組與六組比較及 ID 命中數。
"""


def self_test():
    rows = [
        {"group": "a", "v": "1"}, {"group": "a", "v": "0"},
        {"group": "b", "v": "1"},
    ]
    assert group_mean(rows, lambda r: number({"v": r["v"]}, "v")) == .75
    assert fmt(.123456, 2, 100) == "12.35"
    fields = {
        "E": "1", "group": "g", "k": "1", "fully_normal_windows": "0",
        "fully_normal_pct": "0", "normal_points": "10", "p99_over_points": "1",
        "p99_over_runs": "1", "AP": ".5", "VUS_PR": ".4",
        "n_encode": "197", "T": "12000",
        "added_views": "0", "gpu_encode_seconds": "0",
        "gpu_score_seconds": "0", "token_cache_bytes": "0", "calibration": "prefix_median_IQR",
    }
    series = [
        {"id": "a", "system": "B0", **fields},
        {"id": "b", "system": "B0", **fields},
        {"id": "a", "system": "C10/mean", **fields},
        {"id": "b", "system": "C10/mean", **fields},
    ]
    events = [
        {"id": "a", "event_index": "1", "group": "g", "B0_hit": "1",
         "system_hit": "1", "system": "C10/mean", "category": "retained"},
        {"id": "b", "event_index": "1", "group": "g", "B0_hit": "0",
         "system_hit": "1", "system": "C10/mean", "category": "rescued"},
    ]
    for row in series[2:]:
        row.update(n_encode="597", added_views="400")
    out = summarize({"n_groups": 1}, series, events)
    assert "|16.42|0.00|0|" in out and "|49.75|33.33|800|" in out
    assert int(series[2]["n_encode"]) == int(series[0]["n_encode"]) + int(series[2]["added_views"])
    assert "C10/mean" in out and "rescued" not in out  # counts are emitted, not prose
    assert "1/1" in out and "50.000" in out
    report = report_text(
        {"n_series": 109, "n_groups": 9}, out,
        {"GPU_memory_fraction": .15, "work_dir_bytes": 2**30},
    )
    assert report.startswith("# S12-X SHORT")
    assert "**讀取限制揭露：**" in report and "1.00 GiB" in report
    print("stdlib table checks passed")


def check_comparisons(report, data, base):
    sizes = {}
    for row in base.values():
        group = row["group_id"]
        sizes[group] = sizes.get(group, 0) + 1
    if len(sizes) != 9 or list(sizes.values()).count(1) != 3:
        raise SystemExit("unexpected SHORT group sizes")
    hits = {}
    for arm in ("B0/window_max", "G120/mean", "G60/mean", "G60/max"):
        rows = [r for r in data if r["arm"] == arm]
        if len(rows) != 109 or {r["series_sha256"] for r in rows} != base.keys():
            raise SystemExit(f"incomplete {arm} cohort")
        for r in rows:
            r["group"] = base[r["series_sha256"]]["group_id"]
            if r["group_id"] != r["group"] or r["event_count"] != "1":
                raise SystemExit(f"invalid {arm} pairing")
        hits[arm] = sum(int(r["event_hits"]) for r in rows)
        six = [r for r in rows if sizes[r["group"]] > 1]
        cells = ["B0max" if arm == "B0/window_max" else arm]
        for key in ("event_hits", "AP", "VUS_PR"):
            for subset in (rows, six):
                diff = group_mean(subset, lambda r: float(r[key]) - float(base[r["series_sha256"]][key]))
                text = f"{100 * diff:+.2f}" if key == "event_hits" else f"{diff:+.4f}"
                cells.append(text.replace("+0.", "+.").replace("-0.", "-.").replace("-", "−")
                             if diff else "0")
        if "|" + "|".join(cells) + "|" not in report.splitlines():
            raise SystemExit(f"SHORT comparison differs: {cells}")
    if f"按 ID 卻是 {hits['G60/mean']} 對 {hits['B0/window_max']}（" not in report:
        raise SystemExit("SHORT ID hits differ")


def rebuild_costs(report):
    """Use the committed handoff; raw timing/cache files are host-only."""
    with (HERE / "handoff_B_series_arm.csv").open(newline="") as f:
        data = list(csv.DictReader(f))
    base = {r["series_sha256"]: r for r in data if r["arm"] == "B0/mean"}
    check_comparisons(report.split("> **讀取限制揭露", 1)[0], data, base)
    lines = report.splitlines(keepends=True)
    for system in SYSTEM_ORDER:
        arm = "B0/mean" if system == "B0" else system
        rows = [r for r in data if r["arm"] == arm]
        assert len(rows) == len(base) == len({r["series_sha256"] for r in rows}) == 109
        for r in rows:
            b = base[r["series_sha256"]]
            extra = int(r["n_encode_extra"])
            assert (r["T"], r["group_id"]) == (b["T"], b["group_id"])
            assert int(r["n_encode"]) == int(b["n_encode"]) + extra
            assert math.isclose(1000 * extra / int(r["T"]), float(r["new_image_forwards_per_1000_points"]))
            r.update(group=r["group_id"], added_views=extra)
        i, = [i for i, line in enumerate(lines)
              if line.startswith(f"|{system}|") and len(line.split("|")) == 21]
        cells = lines[i].split("|")
        cells[13:16] = costs(rows)
        lines[i] = "|".join(cells)
    return "".join(lines)


def main():
    if sys.argv[1:] == ["--check"]:
        self_test()
        report = (HERE / "REPORT.md").read_text()
        if ERRATA not in report or rebuild_costs(report) != report:
            raise SystemExit("SHORT report errata or cost columns differ")
        print("SHORT handoff costs, nine/six-group comparisons and ID hits OK")
        return
    if len(sys.argv) == 2 and sys.argv[1] == "--self-test":
        self_test()
        return
    directory = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    meta, series, events, taxonomy = load(directory)
    output = summarize(meta, series, events, taxonomy)
    (directory / "tables.md").write_text(output)
    summary_path = directory / "gpu_summary.json"
    gpu_summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    (directory / "REPORT.md").write_text(
        report_text(meta, output, gpu_summary)
    )
    print(output, end="")


if __name__ == "__main__":
    main()
