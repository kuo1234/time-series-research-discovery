# S4_MUSC 最終結果（僅 DEV-A）

## 結論

完成 MuSc LNAMD、RsCIN 時序移植的全量 DEV-A 評估：289/289 條序列、222 個來源 group。24 個預列移植臂中，依全 cohort group-mean VUS-PR 選出的最佳臂為 `PCW_LNAMD_r1_x30`（0.753176）。它與 `PCW_OEWK_x30` 幾乎相同；主要 paired group-bootstrap 差為 −6.8×10⁻⁷，95% CI [−2.11×10⁻⁶, 9.09×10⁻⁸]。因此沒有證據顯示最佳移植臂改善 PCW anchor。

相較 `RAW_OEWK_x30`，最佳臂的全體 VUS-PR 點差為 +0.00735，但 95% CI [−0.01274, 0.02773] 跨 0。分層方向不一致：UCR 對 RAW anchor 為正，MULTI 為負，NONUCR 區間較寬。最佳臂是同一 DEV-A 資料上從 24 臂選出，以下 CI 未校正多臂選擇，屬探索性結果，不作確認性顯著效果解讀。

## Cohort 與驗證

- 僅使用 DEV-A，未讀 DEV-B 標籤；凍結清單、E20 anchor 與精確 image-hash layer-12 cache 均為 289/289。
- 分層：UCR 75 條／18 組、MULTI 194 條／185 組、NONUCR 20 條／20 組。1 個 group 同時出現在 UCR 與 MULTI，因此分層 group 數相加為 223，全體聯集仍為 222。
- 完成 24 個移植臂及 4 個 OEWK anchor；共 16,184 個 VUS-PR/AUC-PR 值，全部有限。遠端逐一驗證 289×28 score arrays 的 key、時間長度與有限值。
- 全量八項 OEWK/E20 parity 均低於 `1e-3`；最大絕對差為 PCW-OEWK-k3 VUS-PR 的 `9.5333e-5`。
- Pilot 固定 20 條／18 組，CPU 耗時 6,381.15 秒，所有 gate 通過；pilot 的 20 筆 ledger 均為 `n_forward=0`。
- 全量 289 筆 ledger 均為 CUDA、`n_forward=0`，input/output SHA-256 與逐序列結果相符；三個最終 shard 的程式與凍結 list hashes 一致。

## 最佳臂摘要

組內先平均序列指標，再對 group 等權平均：

| 指標 | 最佳臂 `PCW_LNAMD_r1_x30` | PCW anchor `PCW_OEWK_x30` | RAW anchor `RAW_OEWK_x30` |
|---|---:|---:|---:|
| VUS-PR group mean | 0.753176 | 0.753177 | 0.745823 |
| AUC-PR group mean | 0.379147 | 0.379144 | 0.401169 |

預先指定的最佳臂 VUS-PR paired group-bootstrap 差（最佳臂減 anchor）：

| 分層 | 組數 | 對 PCW-OEWK-x30：差 [95% CI] | 對 RAW-OEWK-x30：差 [95% CI] |
|---|---:|---:|---:|
| ALL | 222 | −0.00000068 [−0.00000211, 0.00000009] | +0.00735 [−0.01274, 0.02773] |
| UCR | 18 | −0.00000006 [−0.00000017, 0.00000000] | +0.25818 [+0.17283, +0.35023] |
| MULTI | 185 | −0.00000085 [−0.00000256, +0.00000006] | −0.02427 [−0.04038, −0.00805] |
| NONUCR | 20 | +0.00000039 [0.00000000, +0.00000103] | +0.07508 [−0.01010, +0.16137] |

AUC-PR 全體差：最佳臂對 PCW anchor +0.00000319（95% CI [−0.00000035, +0.00000975]）；對 RAW anchor −0.02202（95% CI [−0.04485, +0.00112]）。

Bootstrap 為 10,000 次 paired group resampling，依預登記 seed protocol（base seed `202712071604`；程式對 contrast/primary comparisons 使用固定 offset）。完整逐臂、逐指標、逐分層摘要及 CI 見 `musc_summary.csv`、`musc_contrasts.csv`、`musc_best_arm.json`。

## 執行紀錄與可重現性

初次 GPU 嘗試因 LNAMD r=5 對整條長序列一次 `unfold` 而 OOM，該次 partial 結果未納入。改以每批 16 個視窗執行等價的逐窗運算，並通過 D=896、r=1/3/5 CPU/CUDA parity test。之後 `full0b` 在 runner 6,900 秒上限完成前 86 條後停止；`full0c` 補足 index `[86,145)` 的 59 條，`full1b` 完成其餘 144 條。最終只合併這三個精確不重疊 shard，並通過 289/289 覆蓋檢查。沒有增加 encoder forward，也沒有 commit/push。

主要產物：

- `musc_ts_full.csv`：289 條逐序列結果。
- `musc_ts_full0b.csv`、`musc_ts_full0c.csv`、`musc_ts_full1b.csv`：最終三個 shard。
- `musc_summary.csv`、`musc_contrasts.csv`、`musc_best_arm.json`、`musc_e20_parity.csv`。
- `musc_ledger_full.jsonl`、`musc_metadata_full0b.json`、`musc_metadata_full0c.json`、`musc_metadata_full1b.json`。
- `musc_pilot_gate_pilot20261208c.json`、`musc_ts_pilot20261208c.csv`。

