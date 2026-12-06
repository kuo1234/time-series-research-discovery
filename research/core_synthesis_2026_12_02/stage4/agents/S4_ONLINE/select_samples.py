#!/usr/bin/env python3
"""Freeze S4_ONLINE DEV-A sample before any score computation."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(
    "/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/"
    "stage4/agents/S4_ONLINE"
)
MAIN = Path(
    "/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/"
    "stage4/agents/S4_MAIN"
)
sys.path.insert(0, str(MAIN))
import lab  # noqa: E402

SEED = 202712070101
TOY_SEED = 202712070201
TARGET_MULTI = 60
TARGET_UCR = 20
MAX_PER_FAMILY = 8
MAX_UCR_PER_GROUP = 2


def train_end_from_name(name: str) -> int:
    match = re.search(r"_tr_(\d+)_", name)
    if not match:
        raise ValueError(f"train prefix is absent from series name: {name}")
    return int(match.group(1))


def event_count(y: np.ndarray) -> int:
    return int(np.sum(np.diff(np.r_[0, np.asarray(y, dtype=np.int8), 0]) == 1))


def apportion(group_counts: dict[str, int], target: int) -> dict[str, int]:
    """Proportional largest-deficit allocation, capped at eight per family."""
    target = min(target, sum(min(MAX_PER_FAMILY, n) for n in group_counts.values()))
    total = sum(group_counts.values())
    quota = {family: 0 for family in sorted(group_counts)}
    ideal = {family: target * n / total for family, n in group_counts.items()}
    for _ in range(target):
        eligible = [
            f for f in sorted(group_counts)
            if quota[f] < min(MAX_PER_FAMILY, group_counts[f])
        ]
        family = max(eligible, key=lambda f: (ideal[f] - quota[f], -ord(f[0])))
        quota[family] += 1
    return quota


def choose_one_per_group(frame: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    chosen = []
    for _, group_rows in frame.sort_values(["group", "name"]).groupby("group", sort=True):
        rows = group_rows.reset_index(drop=True)
        chosen.append(rows.iloc[int(rng.integers(len(rows)))])
    return pd.DataFrame(chosen).reset_index(drop=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    # The supplied e15 list is already DEV-A, label-selected at >=3 events and
    # T<=40,000 (ECG is first-40,000-point cropped). Enforce one row per group.
    multi_all = pd.read_csv(MAIN / "e15_list.csv")
    one_per_group = choose_one_per_group(multi_all, rng)
    counts = one_per_group.groupby("family").group.nunique().to_dict()
    quotas = apportion({str(k): int(v) for k, v in counts.items()}, TARGET_MULTI)
    selected_multi = []
    for family in sorted(quotas):
        family_rows = one_per_group[one_per_group.family == family]
        perm = rng.permutation(len(family_rows))
        selected_multi.extend(
            family_rows.iloc[perm[:quotas[family]]].to_dict("records")
        )

    # e12_list is DEV-A and T<=40,000. Keep only actual single-event series,
    # then take 20 seeded records while allowing at most two records per group.
    ucr_all = pd.read_csv(MAIN / "e12_list.csv")
    ucr_one_event = []
    for row in ucr_all.to_dict("records"):
        x, y, _ = lab.load_tsbad(str(row["name"]))
        if len(x) <= 40000 and event_count(y) == 1:
            row["events"] = 1
            ucr_one_event.append(row)
    if len(ucr_one_event) < TARGET_UCR:
        raise RuntimeError(
            f"only {len(ucr_one_event)} eligible single-event UCR records"
        )
    ucr_perm = rng.permutation(len(ucr_one_event))
    group_use: dict[str, int] = {}
    selected_ucr = []
    for idx in ucr_perm:
        row = ucr_one_event[int(idx)]
        gid = str(row["group_id"])
        if group_use.get(gid, 0) >= MAX_UCR_PER_GROUP:
            continue
        group_use[gid] = group_use.get(gid, 0) + 1
        selected_ucr.append(row)
        if len(selected_ucr) == TARGET_UCR:
            break

    records = []
    for row in selected_multi:
        name = str(row["name"])
        records.append({
            "cohort": "multi_event",
            "series": name,
            "group": str(row["group"]),
            "family": str(row["family"]),
            "T": int(row["T"]),
            "events": int(row["events"]),
            "train_end": train_end_from_name(name),
            "crop40k": bool(row["crop40k"]),
            "split": "DEV-A",
            "sampling_seed": SEED,
            "sampling_rule": "e15 candidates; one random row/group; proportional family strata; max 8/family; target 60",
        })
    for row in selected_ucr:
        name = str(row["name"])
        records.append({
            "cohort": "single_event_ucr",
            "series": name,
            "group": str(row["group_id"]),
            "family": str(row["group_family"]),
            "T": int(row["T"]),
            "events": 1,
            "train_end": train_end_from_name(name),
            "crop40k": False,
            "split": "DEV-A",
            "sampling_seed": SEED,
            "sampling_rule": "e12 candidates; exactly one label event; seeded sample 20 records; max 2/group",
        })
    samples = pd.DataFrame(records).sort_values(["cohort", "family", "series"])
    samples.to_csv(OUT / "sample_manifest.csv", index=False)

    # Select three independent, verified-normal DEV-A train prefixes for the
    # mechanism-only toys. This does not inspect detector scores.
    candidates = samples.drop_duplicates("group").to_dict("records")
    toy_rng = np.random.default_rng(TOY_SEED)
    toy_rng.shuffle(candidates)
    toy_sources = []
    for row in candidates:
        x, y, _ = lab.load_tsbad(row["series"])
        cut = min(int(row["train_end"]), len(x))
        if cut >= 10000 and not np.any(y[:cut]):
            toy_sources.append({
                "series": row["series"],
                "group": row["group"],
                "cohort": row["cohort"],
                "train_end": cut,
                "base_length": 10000,
                "source_train_events": 0,
                "seed_namespace": "S4:TOY:ONLINE",
                "seed": TOY_SEED + len(toy_sources),
            })
        if len(toy_sources) == 3:
            break
    if len(toy_sources) < 3:
        raise RuntimeError(
            "fewer than three selected DEV-A groups have a >=10,000-point "
            "label-normal train prefix"
        )
    pd.DataFrame(toy_sources).to_csv(OUT / "toy_sources.csv", index=False)

    n_forwards = int(sum(len(lab.starts_of(int(r["T"]), 240, 60)) for r in records))
    toy_views = len(lab.starts_of(10000, 240, 60))
    metadata = {
        "seed": SEED,
        "toy_seed_start": TOY_SEED,
        "n_multi_event": len(selected_multi),
        "n_multi_groups": len({str(r["group"]) for r in selected_multi}),
        "multi_family_quota": quotas,
        "n_ucr_records": len(selected_ucr),
        "n_ucr_groups": len({str(r["group_id"]) for r in selected_ucr}),
        "ucr_group_counts": group_use,
        "n_toy_sources": len(toy_sources),
        "estimated_primary_forwards": n_forwards,
        "estimated_toy_forwards": 3 * 2 * toy_views,
        "forward_cap": 150000,
        "drift_rule": (
            "label-free; after encoding, L2-normalize every layer-12 token, "
            "average all tokens separately over first and second halves of "
            "ordered windows, then mark drift iff cosine distance between "
            "the two centroids is >0.05"
        ),
        "bootstrap": {
            "unit": "group",
            "replicates": 10000,
            "seed": 202712070102,
            "interval": "percentile 95%",
        },
    }
    (OUT / "selection_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n"
    )
    prereg = f"""# S4_ONLINE 預先固定抽樣與分析計畫

本檔在本研究分數計算前建立；DEV-A 可用標註只用於既定資料資格與 single-event UCR 篩選，不參與漂移分層或超參數選擇。

## 抽樣
- 多事件真實序列：來源 `{MAIN / "e15_list.csv"}`（DEV-A、至少 3 個事件、T≤40,000；ECG 按清單裁前 40,000 點）。seed={SEED}；先按 group 去重且每組一條，再依 family 的候選 group 數比例分配到最多 60 條；每 family 上限 8。
- 單事件 UCR：來源 `{MAIN / "e12_list.csv"}`，只保留 label 恰有一個事件且 T≤40,000；seed={SEED} 抽 20 條、每組最多 2 條。
- 凍結名單：`sample_manifest.csv`；正常段來源：`toy_sources.csv`。多事件分配、group 計數及估計 forward 數見 `selection_metadata.json`。

## 漂移子集（label-free、固定門檻）
- 對同一次 encode 的 layer-12 P tokens 逐 token 做 L2 normalize。
- 按視窗時間順序分前半與後半，分別取所有 normalized tokens 的 centroid；兩 centroid cosine distance `1 - cosine` 嚴格大於 0.05 判為 drift，否則 non-drift。
- 不看標註、不按方法分數調整門檻；最終分層只在以上 sample manifest 內報告。

## 固定線上與對照參數
- window=240、stride=60、marker=0.1、layer-12 P token；輸入照 Own 全序列 detrend + min-max（此為已知非因果成分，須在報告揭露）。
- 度量 cosine；PCW：記憶窗權重估每位置均值，再對中心化 token 的 pooled covariance 做 ZCA，λ=0.1；每 16 個新視窗更新一次。
- 稀有度 X=0.30：每 query patch 對每個可用參考窗取最小跨 patch cosine distance，按 distance 遞增，取累積參考權重達 30% 的距離加權平均（邊界窗允許部分權重）。
- M1：半衰期 H=200 windows、最多 400 個 memory windows；無 M1 時最近 200 個等權。
- M2：視窗 r 為 patch rarity 的 95th percentile；門檻為過去已評分 r 的滾動 99th percentile，歷史少於 20 個值時關閉閘門；超門檻隔離。
- M3：最近 8 個處理視窗至少 6 個被擋時，接納隔離區尚未過期視窗；超過 8 視窗未接納即丟棄。
- 暖機用 train_end 前完整涵蓋前綴的視窗。若不足 4 個，前 4 個視窗只寫入不評分；NaN 以該序列可用分數中位數填補。
- offline 上限使用整段 reference（排除重疊）；online 不用未來 reference。讀出使用 S4_MAIN lab `grid_to_window_vectors`（bilinear row resize、coarse-centre column interpolation、top 25% rows mean），按覆蓋窗平均 stitch。

## 主要分析
- 同一次 encode 比較 OFF_X_k3、OFF_PCW_k3、OFF_PCW_x30、ON_K0、ON_K1、ON_M1、ON_M23、ON_FULL、ON_K1_raw、ON_FULL_raw。
- 主要指標為 S4_MAIN lab VUS-PR（sw=100）、AUC-PR、top-1 ±100；另嘗試 TSB-AD 官方 VUS-PR。
- 主要 paired comparisons：FULL−K1、M1−K1、M23−K1、FULL−K0、以及 OFF_X_k3/OFF_PCW_k3/OFF_PCW_x30−FULL。
- 先算每個 group 內序列平均，再以 group 為單位 paired bootstrap 10,000 次；seed=202712070102，報 95% percentile CI。正負比較方向為左方法減右方法。
- toy 機制測試：從三個不同 DEV-A group 的 train prefix 取 10,000 點正常片段（來源詳 toy_sources.csv，seed namespace S4:TOY:ONLINE，自 202712070201 起）；每片段造「相同 60 點形態異常重複 5 次」及「中點永久 +1.5 SD 水準變化」兩種序列，toy 不列主要證據。
- Encode hard cap 150,000 forward；抽樣名單、參數、漂移門檻、bootstrap seed 均在分數前凍結，不根據結果改動。敏感度分析不在本輪執行。
"""
    (OUT / "preregistration.md").write_text(prereg)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
