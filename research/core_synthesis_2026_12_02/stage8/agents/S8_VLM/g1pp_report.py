"""Validate collected G1″ calls and write the exploratory report (no network)."""
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
from statistics import mean
import sys


HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text())


def verify_phase(packets, calls, metrics, lookup):
    support = Counter()
    for arm, row in metrics.items():
        added = lost = events = base_count = 0
        by_group = defaultdict(list)
        risk = defaultdict(Counter)
        for p in packets:
            pid = p["packet_id"]
            s = lookup[p["series_id"]]
            group = s["group_id"]
            mapping = {}
            for c in s["candidates"]:
                bounds = c["event_index_range"]
                mapping[c["candidate_id"]] = set(range(bounds[0], bounds[1]+1)) if bounds else set()
            ids = list(mapping)
            assert ids == [c["candidate_id"] for c in p["candidates"]]
            k = s["k_fixed"]
            chosen = {"B0": ids[:k], "B1_prime": s["b1_prime_selected_candidate_ids"]}
            if arm not in chosen:
                record = calls[pid, arm, False]
                chosen[arm] = record["selected_candidate_ids"]
            baseline = set().union(*(mapping[c] for c in ids[:k]))
            selected = set().union(*(mapping[c] for c in chosen[arm]))
            assert len(baseline) == s["h0_hit_events"] and len(set(chosen[arm])) == k
            added += len(selected - baseline)
            lost += len(baseline - selected)
            events += s["event_count"]
            base_count += len(baseline)
            risk[group].update(lost=len(baseline - selected), base=len(baseline))
            if s["event_count"]:
                by_group[group].append((len(selected) - len(baseline)) / s["event_count"])
            if arm == "B0":
                support[s["stratum"]] += 1
        assert (added, lost, events) == tuple(row["pooled"][key] for key in ("added_hits", "lost_hits", "events"))
        assert abs(mean(map(mean, by_group.values())) - row["vs_b0"]["group_equal_difference"]) < 1e-12
        rates = [v["lost"]/v["base"] for v in risk.values() if v["base"]]
        assert abs(mean(rates) - row["r_del"]["group_equal_rate"]) < 1e-12
        assert base_count == row["r_del"]["raw_baseline_hit_events"]
        for key, ref in (("vs_b0", "B0"), ("vs_b1", "B1_prime")):
            row[key]["contrast"] = f"{arm} - {ref}"
            row[key]["pooled_difference"] = (added - lost - metrics[ref]["pooled"]["net_hits"]) / events
    return dict(packets=len(packets), groups=len({p["group_id"] for p in packets}),
                strata=support, events=events, b0_hits=base_count)


def interval(row):
    ci = row["ci_95"]
    return f"{row['group_equal_difference']:+.4f} [{ci['lower_95']:+.4f}, {ci['upper_95']:+.4f}]"


def collect(path):
    result = load(path / "results.json")
    selection = load(path / "winner.json")
    assert all(result[k] == value for k, value in selection.items())
    manifest = load(HERE / "PACKET_MANIFEST_S8_VLM_v2.json")["packetization"]
    explore = manifest["packets"]
    fresh = load(path / "validation_packets.json")
    for key in ("group_id", "series_id", "packet_id"):
        assert not {p[key] for p in explore} & {p[key] for p in fresh}
    assert len(fresh) == len({p["series_id"] for p in fresh}) == len(explore) == 64
    names = sorted(result["prompts"])
    best = result["winner"]
    assert names == ["P0", "P1", "P2", "P3", "P4"]
    assert best == min(names, key=lambda n: (-result["exploration"][n]["vs_b0"]["group_equal_difference"],
                                             result["exploration"][n]["r_del"]["group_equal_rate"], n))
    rows = [json.loads(line) for line in (path / "calls.jsonl").read_text().splitlines()]
    expected = [("exploration", p["packet_id"], name, False) for p in explore for name in names]
    expected += [("exploration", pid, name, True) for pid in manifest["repeat_packet_ids"] for name in names]
    expected += [("validation", p["packet_id"], best, False) for p in fresh]
    assert expected == [(r["phase"], r["packet_id"], r["prompt"], r["repeat"]) for r in rows]
    calls = {(r["packet_id"], r["prompt"], r["repeat"]): r for r in rows}
    packets = {p["packet_id"]: p for p in explore + fresh}
    for (pid, name, _), record in calls.items():
        p = packets[pid]
        k = p["k_fixed_output_count"]
        ids = [c["candidate_id"] for c in p["candidates"]]
        chosen = record["selected_candidate_ids"]
        assert k == len(chosen) == len(set(chosen)) and set(chosen) <= set(ids)
        if record["status"] != "OK":
            assert chosen == ids[:k]
        elif name == "P4":
            scores = record["scores"]
            assert len(scores) == len(ids) and all(type(x) is int and 0 <= x <= 10 for x in scores)
            assert chosen == [ids[i] for i in sorted(range(len(ids)), key=lambda j: (-scores[j], j))[:k]]
    lookup = {row["series_id"]: row for row in load(HERE / "G0P_REPORT.json")["per_sequence"]}
    support = {}
    for phase, sample in (("exploration", explore), ("validation", fresh)):
        support[phase] = verify_phase(sample, calls, result[phase], lookup)
    for a, b in combinations(names, 2):
        comparison = result["pairwise"][a+"-"+b]
        for p in explore:
            pid = p["packet_id"]
            left, right = (set(calls[pid, arm, False]["selected_candidate_ids"]) for arm in (a, b))
            assert comparison["per_packet"][pid] == len(left & right)/len(left | right)
    agreement = result["pairwise"]
    repeats = result["repeats"]
    samples = [json.loads(s) for s in (path / "resource_samples.jsonl").read_text().splitlines()]
    receipt = load(path / "service_receipt.json")
    assert receipt["shutdown"]["port_closed"] and receipt["shutdown"]["service_gpu_processes_gone"]
    services = dict(model=receipt["model"]["model_id"], revision=receipt["model"]["revision"],
                    min_ram_gib=min(s["mem_available_gib"] for s in samples),
                    max_gpu_fraction=max(s["shared_gpu_ratio"] for s in samples),
                    shutdown=receipt["shutdown"])
    result.update(support=support, calls=rows, service=services, validation_packets=fresh,
                  winner_matches_b0={
                      phase: sum(
                          set(calls[p["packet_id"], best, False]["selected_candidate_ids"]) ==
                          {c["candidate_id"] for c in p["candidates"] if c["tier"] == "T1"}
                          for p in sample
                      ) for phase, sample in (("exploration", explore), ("validation", fresh))
                  },
                  selection_rule="Maximum exploration group-equal recall gain, then lower group-equal R_del, then prompt ID",
                  fallbacks=sum(r["status"] != "OK" for r in rows),
                  mean_pairwise_jaccard=mean(v["mean_jaccard"] for v in agreement.values()),
                  identical_pairs=sum(v["exact"] for v in agreement.values()),
                  repeat_exact=sum(v["exact"] for v in repeats.values()))
    return result


def markdown(result):
    best = result["winner"]
    service = result["service"]
    lines = [
        "# G1″：固定警報數下的 prompt 探索與一次驗證", "",
        f"探索勝出：**{best}**。驗證集組等權唯一事件召回差（相對 B0，95% CI）："
        f" **{interval(result['validation'][best]['vs_b0'])}**。", "",
        "探索用 manifest v2 的全部 64 包（D+C），與 G1′ 僅看 D 的主要分析不同。"
        "先用探索集組等權召回增量挑最高者，同分依較低組等權 R_del′、再依 prompt 編號。"
        "選定後才抽驗證資料，只跑勝出者一次。探索數字有選擇偏差。", "",
        f"驗證用 P5，排除 v1/v2 的全部來源組，沿用 label-free 抽樣程式，seed {result['validation_seed']}。"
        "以 PCW_x30 的 1% 與 5% 選擇器建構兩層，候選按 NMS 後的視窗平均分數排名。"
        "兩集序列與來源組均無重疊。驗證序列從未用於前次 VLM 呼叫，但曾納入 G0′ 全池描述；"
        "這是 DEV 內部留出驗證。每階段預測完成後才接回 G0′ 的事件範圍與 B1′ robust-z 排名。", "",
        f"使用 {service['model']}、temperature 0、關閉思考模式，所有 prompt 都有全局圖、局部圖與數值。"
        "P0 原版；P1 明示異常任務與圖示；P2 增加數值解釋；P3 增加層級與排名；"
        "P4 使用相同資訊，輸出依候選順序排列的 0–10 整數，程式按分數取前 k，同分取 PCW 排名較前者。"
        "P4 無證據不足退回 B0 的提示；所有組的技術解析錯誤才整包退回 B0。", "",
        "召回差以比例表示，組等權先算每包再平均到組，pooled 直接合併事件。"
        "R_del′ 是 B0 原有命中被丟失的比例，組等權只含有原命中的組。"
        "區間為配對組級 bootstrap 10,000 次、seed 20261213 的描述性 95% CI，未校正多重比較。"
    ]
    for phase, label in (("exploration", "探索"), ("validation", "驗證")):
        s = result["support"][phase]
        lines.extend(["", f"## {label}：{s['packets']} 包，{s['groups']} 組，{s['events']} 個事件", "",
                      "| 臂 | 組等權召回 | 對 B0 差 [95% CI] | pooled 差 | 新增 / 丟失 | R_del′ 組等權 | 丟失 / B0 命中 | 受影響組 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for arm, row in result[phase].items():
            p, d = row["pooled"], row["r_del"]
            lines.append(f"| {arm} | {row['recall']:.4f} | {interval(row['vs_b0'])} | "
                         f"{p['net_recall_change']:+.4f} | {p['added_hits']} / {p['lost_hits']} | "
                         f"{d['group_equal_rate']:.2%} | {p['lost_hits']} / {s['b0_hits']} | {d['affected_groups']} |")
    contrast = result["validation"][best]["vs_b1"]
    lines.extend(["", f"驗證 {best} − B1′：組等權 {interval(contrast)}；pooled {contrast['pooled_difference']:+.4f}。",
                  "", f"{best} 的 ID 集合與 B0 完全相同：探索 {result['winner_matches_b0']['exploration']}/64 包、"
                  f"驗證 {result['winner_matches_b0']['validation']}/64 包。探索集觀察到零錯刪不代表母體風險為零。"
                  "驗證的兩個組等權差值區間都包含 0，沒有明確證據優於兩個對照。",
                  "", "## 同圖換提示與重複一致性", "",
                  f"固定 8 包各重複一次，選取集合完全相同 {result['repeat_exact']}/40。"
                  f"不同 prompt 的 10 對 × 64 包中，完全相同 {result['identical_pairs']}/640，"
                  f"平均 Jaccard {result['mean_pairwise_jaccard']:.4f}。按包等權計算 ID 集合交集 / 聯集；"
                  "重複呼叫不計入召回。", "",
                  "| 比較 | 集合完全相同 | 平均 Jaccard |", "|---|---:|---:|"])
    for name, v in {**result["repeats"], **result["pairwise"]}.items():
        lines.append(f"| {name} | {v['exact']}/{v['n']} | {v['mean_jaccard']:.4f} |")
    lines.extend(["", "## 執行紀錄", "",
                  f"探索 320 + 重複 40 + 驗證 64 = {len(result['calls'])} 次，fallback {result['fallbacks']} 次。"
                  f"kuo 服務監控最低可用 RAM {service['min_ram_gib']:.2f} GiB，最高 GPU 合計比例 "
                  f"{service['max_gpu_fraction']:.3f}。服務已停止，8000 埠已關閉。"
                  "服務 GPU 程序已退出；共享主機可用 RAM 從啟動前 118.43 GiB 到關閉後 102.66 GiB，"
                  "未回到基準值的 2 GiB 以內，無法從主機總量確認記憶體全數歸還。"
                  "沿用內網 TLS 與 API key，未設主機防火牆。逐包選擇、P4 評分與分層候選見 `G1PP_REPORT.json`。",
                  "", "## 實際 system prompts"])
    for name, text in result["prompts"].items():
        lines.extend(["", f"### {name}", "", text])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    data = collect(Path(sys.argv[1]))
    (HERE / "G1PP_REPORT.json").write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    (HERE / "G1PP_REPORT.md").write_text(markdown(data))
