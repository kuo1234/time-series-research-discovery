# S5-P1 報告：OOF 與預登記評估完成

【事實】分析範圍為預登記指定的 DEV-A 289 條、222 組，以及 E21-A1 零訓練 grid/rows。沒有讀取 DEV-B 標籤、INCART、MCM 或 Stage 1 CONFIRM；未新增 encode。模型、抽樣、訓練及評估設定依預登記與修正案 A1，未依 OOF 結果調整。

【事實】修正案 A1 取代原 `1e−6` parity gate：3a float32 管線一致性是進入 smoke/訓練前的 gate；3b float16-grid 差異僅描述、不設門檻。修正案與理由見 `../../PREREG_S5_P1.md`。

## 先決檢查

1. **視窗、欄映射與 soft target：通過。**【事實】289 條共 62,637 個視窗；所有視窗均為 240 點、stride 60，尾端視窗從 `T−240` 開始。欄 `j` 對應原始點 `s+16j … s+16j+15`，soft target 為該 16 點標籤平均；邊界 fixture 與逐序列檢查全數通過。證據：`checks/geometry_soft_target_checks.csv`。
2. **3a float32 管線一致性：通過。**【事實】依 `e20_list.csv` 名稱排序後取 0-based 索引 `0,29,…,261` 的 10 條序列，從快取 token 以 float32 重跑 E21-A1 同一路徑，對四臂的 VUS-PR 與 AUC-PR 共 80 項比較。容差 `1e−4`；超差 0 項，最大絕對差 `4.4508061609604965e−6`。使用 cached layer-12 token，新增 encode forwards 為 0。證據：`checks/check3a_float32_pipeline_comparison.csv`、`checks/check3a_float32_pipeline_summary.json`。
3. **3b float16 儲存精度差異：全量描述，未設門檻。**【事實】289 條 × 4 臂共 1,156 項 VUS-PR 比較；整體絕對差中位數 `1.008161779114669e−6`、最大值 `0.023444762024988186`。各臂絕對差中位數／最大值：
   - `RAW_k3`：`0` / `0.001694217269484266`
   - `RAW_x30`：`0` / `0.002648683816790842`
   - `PCW_k3`：`1.3556634596012529e−5` / `0.023444762024988186`
   - `PCW_x30`：`2.6428113704568545e−5` / `0.007427505114594085`

   以上僅為 3b 描述結果，不作停止門檻。完整資料：`checks/check3b_float16_grid_row_differences.csv`、`checks/check3b_float16_delta_distribution.csv`、`checks/check3b_float16_delta_summary.json`。主分析的四個零訓練對照與 M4 novelty 輸入均使用同一批 float16 grid。
4. **Cache-only 特徵準備：通過。**【事實】289 條、62,637 個視窗皆已準備；`S4LAB_WEIGHTS=/nonexistent/no_encode_allowed.pt`，摘要記錄新 encode forwards 為 0。證據：`checks/cache_prepare_summary.json`。
5. **一折一 epoch smoke：通過。**【事實】fold 1 / M4，178 steps，loss 全有限；固定訓練 batch loss 從 `1.5381312370` 降至 `0.6120441556`，GPU 時間約 15.73 秒。證據：`checks/one_epoch_smoke.json`。

## OOF 訓練與評估狀態

【事實】依 fold-major、每次一個 GPU job 完成 5 折 × M1–M4 共 20 個正式訓練任務，20/20 成功。每個任務均使用共用 `gpu_slot4/5` wrapper 與 ledger；每個模型皆訓練 10 epochs、各 epoch loss 有限。每任務 steps 為 1,760／1,770／1,780／1,790（依折訓練組數而異），訓練加預測 GPU 時間合計約 3,047.95 秒。各模型均輸出 289 條逐點分數；20 份訓練摘要、逐任務 log 與隊列狀態位於遠端 `/home/p76141495/core2612/S5_P1/` 的 `results/`、`points/`、`logs/`。

【事實】全部訓練完成後，以 CPU、三個 spawn workers 執行預登記評估與 bootstrap。產生 2,312 筆 per-series method rows（289 序列 × 8 方法），VUS-PR/AUC-PR 全有限、每個序列－方法組合唯一；組級 paired bootstrap 共 80 筆，10,000 replicates、seed `202712080101`。

【事實】評估使用預先固定的 OOF 分數與同批 float16 baseline grids；沒有依結果調整模型、設定或門檻。

## 預登記分析與判定

### 全體組級 paired bootstrap

以下為 A−B 組平均差及 95% percentile CI；每項 222 組。

| 對比 | VUS-PR 差（95% CI） | AUC-PR 差（95% CI） |
|---|---:|---:|
| M4 − PCW_x30（主要） | +0.04859 [+0.02405, +0.07272] | +0.04378 [+0.01860, +0.06885] |
| M1 − PCW_x30 | +0.00158 [−0.03424, +0.03545] | −0.00724 [−0.04143, +0.02566] |
| M3 − M1 | +0.02430 [+0.01063, +0.03891] | +0.02544 [+0.01177, +0.04083] |
| M2 − M1 | −0.05717 [−0.08318, −0.03225] | −0.03873 [−0.05884, −0.01980] |
| M4 − M3 | +0.02271 [+0.00597, +0.03985] | +0.02558 [+0.01101, +0.04114] |

### 分層守衛與事件長度

- 主要對比 M4 − PCW_x30 的 VUS-PR：UCR −0.17322 [−0.27641, −0.08076]（18 組）；MULTI +0.08253 [+0.05876, +0.10605]（185 組）；NONUCR −0.07702 [−0.15475, −0.00465]（20 組）。
- 事件長度子層：UCR_SHORT −0.23121 [−0.36800, −0.11403]（11 組）；UCR_LONG −0.16884 [−0.30849, −0.04609]（11 組）；MULTI_SHORT +0.13552 [+0.11190, +0.15903]（114 組）；MULTI_LONG −0.00255 [−0.04524, +0.03898]（71 組）。
- 雖然主要對比全體點估計達 `+.03` 且 CI 下界大於 0，UCR 與 NONUCR 的 CI 上界皆低於 0，未通過預登記的分層傷害守衛。依預登記判定：**只保留機制分析，不升級至 S5-P2**。

### 操作點（描述性）

正常前綴 q99.5 校準下，M4 的 per-series point FAR 平均／中位數為 `0.0438 / 0.0156`，event recall 為 `0.6801 / 1.0000`；PCW_x30 分別為 `0.0608 / 0.0301` 與 `0.7010 / 1.0000`。完整各序列與各方法數值見 per-series CSV。

## 產物與重現

- 預登記與修正案：`../../PREREG_S5_P1.md`。
- 執行程式：`s5_p1.py`；GPU wrapper：`run_one.sh`。
- 先決檢查、smoke、20 項訓練狀態與 ledger 摘錄：本目錄的 `checks/`。
- 最終評估產物：`results/S5_P1_PER_SERIES_OOF_METRICS.csv`、`results/S5_P1_GROUP_BOOTSTRAP.csv`、`results/decision.json`、`results/event_length_split.json`；20 份折／模型訓練摘要亦在 `results/`。逐任務 logs 在 `logs/`。
- 遠端工作目錄：`/home/p76141495/core2612/S5_P1/`；GPU ledger：`/home/p76141495/core2612/S4_LEDGER/stage4_ledger.jsonl`。
- 逐點 OOF score arrays 保存在遠端 `points/M1..M4/`，未複製至本機；本機已保存其 per-series 指標與全部 bootstrap 結果。
- 執行時 `S4LAB_WEIGHTS=/nonexistent/no_encode_allowed.pt`，避免 cache miss 時編碼器回退；訓練只讀既有 token cache。
