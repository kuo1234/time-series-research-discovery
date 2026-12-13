"""Paired packet metrics, called only after the response journal closes."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from g0_ledger import event_spans


def ap(target, scores):
    # Precision at the end of each tied block, weighted by its recall increment.
    if not any(target) or all(target):
        return None
    positives = sum(target)
    count = tp = 0
    value = 0.0
    for threshold in sorted(set(scores), reverse=True):
        block = [y for y, score in zip(target, scores) if score == threshold]
        count += len(block)
        tp += sum(block)
        value += (sum(block) / positives) * (tp / count)
    return value


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["group"]].append(row["values"])
    if not grouped:
        return {"groups": 0, "packets": 0, "estimates": {}}
    values = np.array([np.mean(v, axis=0) for v in grouped.values()])
    values = np.column_stack((values, values[:, 2]-values[:, 1]))
    sample = np.random.default_rng(104).integers(len(values), size=(10000, len(values)))
    intervals = np.quantile(values[sample].mean(axis=1), [.025, .975], axis=0)
    return dict(groups=len(grouped), packets=len(rows), estimates={
        name: dict(mean=float(values[:, i].mean()), ci95=intervals[:, i].tolist())
        for i, name in enumerate(["PCW", "OLD", "NEW", "NEW − OLD"])})


def selected(scores, k):
    return set(sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k])


def analyze():
    records = [json.loads(line) for line in Path("calls.jsonl").read_text().splitlines()]
    assert len(records) == 144
    plan = json.loads(Path("inputs/plan.json").read_text())
    assert [{k: row[k] for k in ("pid", "arm", "repeat")} for row in records] == plan
    lookup = {(r["pid"], r["arm"], r["repeat"]): r["scores"] for r in records}
    assert len(lookup) == 144
    packets = json.loads(Path("PACKET_MANIFEST_S8_VLM_v2.json").read_text())["packetization"]["packets"]
    labels = Path.home() / "core2612/S5_P4/store/labels"
    metrics = {"候選 AP": [], "T2 補漏 AP": [], "唯一事件召回差（對 B0）": []}
    stable = {"OLD": [], "NEW": []}
    for p in packets:
        pid = p["packet_id"]
        k = p["k_fixed_output_count"]
        ids = [c["candidate_id"] for c in p["candidates"]]
        assert [c["tier"] for c in p["candidates"]] == ["T1"]*k + ["T2"]*(len(ids)-k)
        arms = [list(range(len(ids), 0, -1))]
        for name in stable:
            raw = lookup[pid, name, False]
            scores = [raw[cid] for cid in ids] if raw else None
            arms.append(scores)
            repeat = lookup.get((pid, name, True))
            if repeat and scores:
                other = [repeat[cid] for cid in ids]
                a, b = selected(scores, k), selected(other, k)
                stable[name].append(dict(pid=pid, scores_equal=scores == other,
                                         ids_equal=a == b, jaccard=len(a & b)/len(a | b)))
        if any(arm is None for arm in arms):
            continue
        y = np.load(labels / (p["series_id"]+".npy"), allow_pickle=False)
        if p["crop"]:
            y = y[:40000]
        assert y.shape == (p["source_sequence_length"],) and np.isin(y, [0, 1]).all()
        events = event_spans(y.astype(bool))
        hits = [{i for i, (a, b) in enumerate(events) if a < c["end"] and b > c["start"]}
                for c in p["candidates"]]
        baseline = set().union(*hits[:k])
        for metric, start, excluded in [("候選 AP", 0, set()), ("T2 補漏 AP", k, baseline)]:
            target = [bool(h - excluded) for h in hits[start:]]
            values = [ap(target, arm[start:]) for arm in arms]
            if values[0] is not None:
                metrics[metric].append(dict(pid=pid, group=p["group_id"], values=values))
        if events:
            gains = [(len(set().union(*(hits[i] for i in selected(arm, k))))-len(baseline))/len(events)
                     for arm in arms]
            metrics["唯一事件召回差（對 B0）"].append(dict(pid=pid, group=p["group_id"], values=gains))
    summaries = {key: summarize(rows) for key, rows in metrics.items()}
    fallback = sum(r["scores"] is None for r in records)
    peak = max(json.loads(Path("counts.json").read_text()).values())
    details = dict(metrics=summaries, paired_rows=metrics, repeated=stable, calls=len(records),
                   fallbacks=fallback, bootstrap_seed=104, replicates=10000, max_context=peak,
                   shutdown=json.loads(Path("service_status.json").read_text())["shutdown"],
                   prompt=json.loads(next(Path("inputs").glob("*_OLD.json")).read_text())["messages"][0]["content"])
    Path("G1R_REPORT.json").write_text(json.dumps(details, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    lines = ["## 2026-12-13 G1R：同一提示下的時間序列畫法比較（已曝光 DEV 探索）", "",
             f"Qwen4-35B-A3B-FP8；64 包 × 2 與 8 包 × 2 重複，共 144 次，fallback {fallback} 次，"
             f"processor 最大需求 {peak} tokens（含 768 輸出額度）。無重試，回應結束後才讀標籤。",
             "OLD 重建後逐張驗證與 v2 PNG 相同；NEW 局部前後各 960 點、縱軸採全序列範圍，"
             "全局與局部均加原序列 index 刻度。兩者共用提示、數值、候選與 ID，未列排名或層級。"
             "原 ID 與 PCW 排序相關；本比較無法拆開各項畫法改動的影響。",
             "AP 按相同分數整批計算、只納入正負兼具的包；T2 正例須碰到 T1 全漏事件。"
             "召回取前 k，同分用 PCW 排名。主分析排除任一畫法 fallback 的配對；重複只算一致性。"
             "先組內平均再組等權，配對組 bootstrap 10,000 次，seed 104，95% 百分位區間。",
             "", "| 指標 | 包／組 | PCW | OLD | NEW | NEW − OLD |", "|---|---:|---:|---:|---:|---:|"]
    for key, info in summaries.items():
        cells = [f"{v['mean']:.4f} [{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}]" for v in info["estimates"].values()]
        lines.append(f"| {key} | {info['packets']}/{info['groups']} | " + " | ".join(cells or ["NA"]*4) + " |")
    for name, rows in stable.items():
        if rows:
            lines.append(f"\n{name} 重複：完整分數相同 {sum(r['scores_equal'] for r in rows)}/{len(rows)}，"
                         f"前 k 集合相同 {sum(r['ids_equal'] for r in rows)}/{len(rows)}，"
                         f"平均 Jaccard {np.mean([r['jaccard'] for r in rows]):.4f}。")
        else:
            lines.append(f"\n{name} 無有效重複配對。")
    Path("G1R_REPORT.md").write_text("\n".join(lines)+"\n")
