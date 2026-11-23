# F0_RESULT — Issue #79 跨層分歧 router 零 encode 否證診斷（一次執行）

- 日期：2026-11-20。協議：`F0_PROTOCOL.md` v2，封存 commit `a07cba9`（Issue #79 留言 7031202206）。Phase A hash commit `d2a11d3`（開標籤前提交）。
- 執行：kuo CPU，Phase A job `0046a5db`（label-free，2.9 s wall），Phase B job `6eba299b`（一次性 claim，21.7 s wall，16 processes），然後 `f0_stats.py`（B = 10,000）。**零 encode、零 GPU、無新資料、未重跑。**
- 兩次 `sha256sum -c SEAL.sha256` 全部 OK；Phase B 前重驗 Phase A 檔與程式 SHA、逐序列 Phase A hash 492/492 一致；kuo 上 `addB_{DEV,HOLD}.csv` 與 PR #77 已提交版本 SHA 相同。
- **Addendum B parity 閘：通過**。488 條有標註序列，S_c／S_f 對 `Z2_DEPTH_MEAN`／`Z3_MEAN` 的最大 |ΔVUS| 都是 1.1×10⁻¹⁶（門檻 1e−6）。

## 判定

**`F0_H1_FAIL / NO_CROSSLAYER_ROUTING_ADVANTAGE`**，標籤：`YAHOO_ONLY_SCOPE`、`RETROSPECTIVE_ORACLE_SCORING_DIAGNOSTIC`、`NOT_STREAMING_DEPLOYABLE`。

依協議 §7，**#79 selective-zoom 方法線 STOP，F1 不提出**。這不是邊緣失敗：主 router R_D6 的序列內 AUROC 低於隨機 router，五個 Holm 主族對比與 C2 的點估計全部為負。

## Gate 0 與 coverage（§5）

- rescuable 事件（exact）198 個，其中落在 G0 miss-pool 的（mapped）135 個 ≥ 30；主分析可定義序列 115 條 ≥ 10 → **可識別**。
- 非 Yahoo 的 mapped 事件只有 **10** 個（< 30）→ **`YAHOO_ONLY_SCOPE`**。主分析的 115 條可定義序列中，107 條是 Yahoo。
- 主分析聚合為 **ALL-eligible（8/11）**，不是 ALL11。N/A benchmark：NAB_AdEx, NAB_Art, NAB_Traffic（沒有可定義序列）。
- 198 個 rescuable 事件中，62 個（31%）的 argmax tile 因事件外的點已被 coarse 告警而不在 miss-pool（`tile_not_in_miss`），1 個落在尾端。v1 說這種情況「理論上不會發生」，實際上並不少見。它們不算正 tile，但在 M2 分母中算未召回。

| benchmark | 序列 | 事件 | rescuable（exact） | mapped（G0） | tile_not_in_miss | tail_lost | 可定義序列 | 狀態 |
|---|---|---|---|---|---|---|---|---|
| A1 | 67 | 178 | 25 | 17 | 7 | 1 | 15 | OK |
| A2 | 100 | 200 | 35 | 22 | 13 | 0 | 22 | OK |
| A3 | 100 | 939 | 69 | 47 | 22 | 0 | 35 | OK |
| A4 | 100 | 835 | 58 | 39 | 19 | 0 | 35 | OK |
| MSL | 27 | 36 | 1 | 1 | 0 | 0 | 1 | OK |
| NAB_AWS | 17 | 30 | 3 | 3 | 0 | 0 | 2 | OK |
| NAB_AdEx | 5 | 11 | 0 | 0 | 0 | 0 | 0 | N/A |
| NAB_Art | 6 | 6 | 0 | 0 | 0 | 0 | 0 | N/A |
| NAB_Traffic | 7 | 14 | 1 | 0 | 1 | 0 | 0 | N/A |
| NAB_Tweets | 10 | 33 | 5 | 5 | 0 | 0 | 4 | OK |
| SMAP | 53 | 67 | 1 | 1 | 0 | 0 | 1 | OK |
| **合計** | 492 | 2349 | 198 | 135 | 62 | 1 | 115 | |

## H1 條件

**C1（Holm 主族，m = 5；R_D6 − X 的 M1 差，主分析 G0／exact，115 序列／8 benchmark）**

| X | 點估計 | 95% CI（**未校正**） | Bonferroni 同時下界 | 單側原始 p | Holm-adjusted p | 通過 |
|---|---|---|---|---|---|---|
| R_INC | -0.504 | [-0.600, -0.411] | -0.625 | 1.0000 | 1.0000 | ✗ |
| R_SC | -0.519 | [-0.611, -0.429] | -0.634 | 1.0000 | 1.0000 | ✗ |
| R_FINP | -0.513 | [-0.609, -0.419] | -0.633 | 1.0000 | 1.0000 | ✗ |
| R_DIFF | -0.383 | [-0.483, -0.284] | -0.509 | 1.0000 | 1.0000 | ✗ |
| R_SCALE | -0.041 | [-0.137, +0.059] | -0.159 | 0.7822 | 1.0000 | ✗ |
| R_B6（C2，族外） | -0.509 | [-0.600, -0.421] | — | 1.0000 | — | ✗ |

C2 要求 ≥ +0.03 且 p < 0.025，實際為 −0.509 → ✗。

**C3（DEV／HOLD／格網 +30／±8）與 C4（5–16 點事件）的點估計**

| X | DEV | HOLD | G30 | ±8 | C4：5–16 點 |
|---|---|---|---|---|---|
| R_INC | -0.450 | -0.498 | -0.505 | -0.499 | -0.515 |
| R_SC | -0.471 | -0.508 | -0.519 | -0.514 | -0.499 |
| R_FINP | -0.454 | -0.513 | -0.513 | -0.506 | -0.515 |
| R_DIFF | -0.407 | -0.356 | -0.455 | -0.380 | -0.465 |
| R_SCALE | +0.101 | -0.084 | -0.005 | -0.021 | +0.272 |
| R_B6 | -0.463 | -0.494 | -0.503 | -0.503 | -0.499 |

C3 要求全部 > 0，C4 要求全部 ≥ 0，兩者都不成立。只有 R_SCALE 在 DEV 與 5–16 點分層為正。C4 只有 3 條序列、1 個 benchmark，資訊量極低；就算把它當 N/A，依 §7 也同樣判為不成立。

## 各 router 的 M1 與 M2（描述性）

M1：miss-pool 內「rescuable tile vs 其他 tile」的序列內 AUROC（等權 benchmark 平均）。M2：rescuable 事件召回（分母含 tile_not_in_miss 事件，因此任何 router 的上限都低於 1）。Yahoo 107 條、非 Yahoo 8 條可定義序列。

| router | M1 主分析 | M1 Yahoo | M1 非 Yahoo | M2 ρ=5% | M2 ρ=10% | M2 ρ=20% |
|---|---|---|---|---|---|---|
| R_SC | 0.974 | 0.971 | 0.976 | 0.676 | 0.686 | 0.738 |
| R_FINP | 0.968 | 0.967 | 0.969 | 0.657 | 0.695 | 0.733 |
| R_B6 | 0.965 | 0.958 | 0.971 | 0.537 | 0.696 | 0.727 |
| R_INC | 0.959 | 0.954 | 0.965 | 0.639 | 0.680 | 0.724 |
| R_DIFF | 0.838 | 0.917 | 0.759 | 0.349 | 0.407 | 0.578 |
| R_D9 | 0.698 | 0.851 | 0.545 | 0.255 | 0.273 | 0.376 |
| R_D6plus | 0.665 | 0.703 | 0.627 | 0.101 | 0.164 | 0.334 |
| R_RAND | 0.509 | 0.500 | 0.518 | 0.056 | 0.085 | 0.183 |
| R_SCALE | 0.496 | 0.436 | 0.556 | 0.087 | 0.121 | 0.276 |
| R_D6（主） | 0.455 | 0.504 | 0.407 | 0.109 | 0.149 | 0.232 |
| R_D3 | 0.411 | 0.380 | 0.443 | 0.158 | 0.164 | 0.198 |
| R_D6rank | 0.242 | 0.270 | 0.213 | 0.004 | 0.004 | 0.020 |
| R_PER | N/A（非排序） | — | — | 0.013 | 0.038 | 0.140 |

R_D6 − R_RAND = −0.054，95% CI（未校正）[−0.149, +0.039]：與隨機無法區分，點估計還略低。

## 解讀（受 §0 範圍限制）

1. **跨層分歧沒有定位 fine-view 救回事件的能力。** R_D6 的 AUROC（0.455）與隨機相當。變異數匹配版 R_D6rank（0.242）明顯**低於**隨機。深度劑量呈 D3 ≈ D6 < D9 的順序，不支持「越淺越能看出局部異常」。唯一高於隨機的分歧變體是 R_D6plus（0.665）與 R_D9（0.698），兩者都含大量淺層分數本身的成分，仍遠低於 R_B6（0.965）。
2. **淺層分數本身（R_B6）、coarse 置信（R_INC、R_SC）與 final P 尺度（R_FINP）的 AUROC 都接近上限（0.96–0.97）。** 這**不能**解讀為「coarse 置信是好的 selective-zoom router」。owner 審查已預先指出原因：rescuable tile 本質上就是 S_c 接近門檻的 miss-pool tile，而 S_f 與 S_c 共用 INC 與 B6 兩個成分，所以門檻鄰近性與共用成分幾乎決定了 outcome。這正是保留 R_SC／R_B6 對照的目的。結論只能是：在這個 outcome 定義下，任何新 router 都要勝過「coarse 分數本身」，而 R_D6 遠遠做不到。
3. 事件幾乎都是短事件：rescuable 198 個中 178 個長度 1–4 點，5–16 點只有 5 個。結果反映的是 Yahoo 短尖峰。
4. 事前預測三項全部應驗：C1 在 R_SCALE 與 R_SC 失敗（實際五項全敗）；`YAHOO_ONLY_SCOPE`；判定為 `F0_H1_FAIL`。

## 限制（不改變判定）

- retrospective oracle-scoring 診斷：整條序列的 robust-z 與 Q_0.99，T60 使用 transductive 全 tile bank。**不具 streaming deployability**，也不代表部署品質或成本。
- 488 條序列的標籤早已讀過；DEV／HOLD 不是 unseen holdout。
- H2 端到端代理依 §8 不在本次執行內。H1 已失敗，依規則也不需要。
- 只測了 final 層 fine view（PXD-1 沒有 T60 的 B6 token）與 `B6|OEWK|P` 分歧定義。F0 否證的是「這個 router 在這個 outcome 定義下」，不是所有可能的跨層訊號。

## 成本（§10；除 F0 自身 wall time 外皆為算術推估）

final-only 24,057 張影像／1 matching pass；coarse+B6 同一 forward、2 matching pass；fine-only 25,533（1.061×）；full dual 49,590（2.061×，約 3.061 matching pass）；routed ρ=10% 為 1.115×（未含 bank），每序列補 16 個參考 tile 為 1.337×。F0 replay 本身：Phase A 2.9 s＋Phase B 21.7 s（kuo CPU）。

## 檔案（`run/`）

`phaseA/`（hash、series、Sc/Sf manifest、seal 檢查）；`phaseB/`：`parity_gate.json`、`phaseB_info.json`、`series_status.csv`、`per_event.csv`（只有長度、分層、旗標、狀態與 tile index，**不含事件起訖**）、`per_series_metrics.csv`、`f0_phaseB.claim`、log；`stats/`：`f0_decision.json`、`contrasts.csv`、`m1_aggregates.csv`、`m2_recall.csv`、`coverage.csv`。`tiles.csv.gz`、`roi.csv.gz`、`scsf/` 留在 kuo `~/i79_f0_20261120/run/phaseA/`，SHA 已由 `phaseA_hashes.json` 固定。
