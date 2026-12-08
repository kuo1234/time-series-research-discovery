# S5-P2 執行報告：DEV-A 篩選未通過

## 結論

【推論】**依預登記停止於 DEV-A；不執行 DEV-B。** M5b 相對 PCW_x30 的全體 VUS-PR 點估計與信賴區間符合主要門檻，但 UCR 分層傷害守衛未過。DEV-B 標籤未讀取；未進行 DEV-B 訓練或評分。數值依據見 `results/decision.json` 與 `results/S5_P2_GROUP_BOOTSTRAP.csv`。

【事實】P2 是看過 P1 DEV-A OOF 後提出的適應性設計；依預登記，DEV-A 結果只用於篩選，**不構成開發證據**。此次未做超參數搜尋或依 OOF 調參，未 commit／push。來源：`../../PREREG_S5_P2.md` §動機與聲明。

## 預登記、資料與實作

- 【事實】規格：`../../PREREG_S5_P2.md`，含澄清 C1 的提交為 `9545e81e7d4e9868f595230faa2c3b422b725a28`。
- 【事實】C1 型態平衡抽樣單位為 `(全域來源組, event type)`；型態依每條 DEV-A 序列的 manifest `event_count` 判定。DEV-A 有 289 條序列、222 個來源組、31 個 single 配對及 192 個 multi 配對；混合組 `G520d60c9514c` 依型態建立兩個配對。每類總權重 50%、類內配對等權、每配對每 epoch 最多 256 視窗；fold 與統計單位仍為全域來源組。來源：`checks/regime_group_audit_summary.json`。
- 【事實】DEV-A event metadata 是 Stage 4 manifest 導出的 DEV-A 專用 289 列檔。特徵沿用 E21-A1 float16 grids 與 P1 cached layer-12 token 特徵；**新 encode forwards = 0**。來源：`checks/cache_prepare_summary.json`、`checks/input_provenance.json`。
- 【事實】DEV-B metadata 輸入只含 `id,T,train_end`。PROTO 敏感度排除組只依 Stage 4 E21 固定清單核對四個 group ID（46 條組內序列）；未讀其標籤或分數。來源：`checks/devb_proto_group_metadata_audit.json`、`checks/input_provenance.json`。
- 【事實】M5 為 EGR、組等權；M5b 為 EGR、型態平衡；M6 沿用 M4 架構並採型態平衡。使用五折 OOF，每 fold/model 訓練 10 epochs。來源：預登記及 `results/S5_P2_TRAINING_SUMMARY.csv`。

## 先決檢查與訓練完整性

- 【事實】`checks/p2_unit_checks.json`：配對數、50/50 類別總權重、類內等權、逐序列逐欄 average-tie rank/logit、EGR logits/gate 形狀與 softmax、M6/M4 輸出形狀皆 PASS。
- 【事實】`checks/one_epoch_smoke.json`：M5b fold 1 smoke PASS；179 steps，loss 全有限，固定加權 batch loss 由 1.01938 降至 0.83912。
- 【事實】15/15 個 fold × model 工作皆成功；共 150 epochs、15 checkpoints。每個訓練模型有 289 條有限 OOF 點分數，8 種方法皆有 289 條有限 per-series 指標。GPU ledger 有 15 筆成功紀錄且 `n_forward=0`；訓練與 OOF 預測合計 660.895 GPU 秒。
- 【事實】完整機器可讀稽核：`checks/final_integrity.json`；逐 job loss、參數數量及 checkpoint SHA：`results/S5_P2_TRAINING_SUMMARY.csv`。

## DEV-A 預登記篩選結果

指標為全長 VUS-PR（`sw=100`）；95% CI 以全域來源組 paired bootstrap 10,000 次、seed `202712080201` 計算。

【事實】下表是預登記判準的 DEV-A 結果。指標為全長 VUS-PR（`sw=100`）；95% CI 以全域來源組 paired bootstrap 10,000 次、seed `202712080201` 計算。完整表見 `results/S5_P2_GROUP_BOOTSTRAP.csv`。

| M5b − PCW_x30 | 點估計 | 95% CI | 門檻 | 結果 |
|---|---:|---:|---:|---|
| 全體 VUS-PR | +0.04541 | [+0.02686, +0.06342] | 點估計 ≥ +0.03 且下界 > 0 | 通過 |
| UCR VUS-PR | −0.08451 | [−0.15344, −0.01770] | 點估計 ≥ −0.05 | **未通過** |
| MULTI VUS-PR | +0.06513 | [+0.04635, +0.08328] | 點估計 ≥ −0.05 | 通過 |
| NONUCR VUS-PR | −0.02428 | [−0.09433, +0.03815] | 點估計 ≥ −0.05 | 通過 |

【推論】因此決策為 `STOP_AFTER_DEV_A`，`devb_authorized=false`。per-series 數據見 `results/S5_P2_PER_SERIES_OOF_METRICS.csv`。

### 補充比較

【事實】全體組等權平均（222 組）的 VUS-PR／AUC-PR：PCW_x30 0.75325／0.37931、M4 0.80184／0.42309、M5 0.81951／0.43402、M5b 0.79866／0.40495、M6 0.78645／0.40573。主要對比 AUC-PR 差異 M5b − PCW_x30 為 +0.02564，95% CI [+0.00585, +0.04488]。各方法和分層見 `results/S5_P2_METHOD_SUMMARY.csv`。

【事實】重要配對差異（VUS-PR）：

- M5 − M4：+0.01767，95% CI [+0.00315, +0.03320]。
- M6 − M4：−0.01539，95% CI [−0.03079, −0.00040]。
- M5b − M5：−0.02085，95% CI [−0.03465, −0.00722]。
- M5b − M6：+0.01221，95% CI [−0.00622, +0.03168]。
- M5b − RAW_k3：+0.07115，95% CI [+0.05376, +0.08832]。
- UCR anchor M5b − PCW_k3：−0.17009，95% CI [−0.24108, −0.10581]。

【事實】事件長度沿用 P1 分層切點：UCR 100、MULTI 3。主要對比差異在 UCR_LONG 為 −0.16796（11 組；95% CI [−0.22955, −0.10476]），MULTI_SHORT 為 +0.10882（114 組；95% CI [+0.09111, +0.12801]），MULTI_LONG 為 −0.00502（71 組；95% CI [−0.03866, +0.02585]）。操作點方面，ALL 的 M5b 平均 FAR／事件召回為 0.05097／0.69466，PCW_x30 為 0.06784／0.65339；完整分層結果見 `results/operating_points_by_stratum.csv`。

【事實】M5b 的組等權平均 gate 權重（ALL）為 RAW_k3 0.04564、RAW_x30 0.10478、PCW_k3 0.09708、PCW_x30 0.22895、appearance 0.52355。

【推論】預登記的描述性預測方向部分吻合：M5b UCR 的 PCW_k3 權重 0.10316，略高於 MULTI 的 0.09780；MULTI_SHORT appearance 權重 0.52181，高於 UCR_SHORT 的 0.44494。這些是描述性均值，未作推論檢定，不能據此宣稱專家選擇機制成立。各 strata／事件長度結果見 `results/gate_mean_by_stratum.csv`、`results/gate_mean_by_length_stratum.csv`。

## 評估程式修正與 provenance

【事實】首次 DEV-A 後處理因 gate 表一序列兩列、merge 驗證誤設 one-to-one 而中止；修正為 many-to-one 後以相同、已固定的 OOF 分數重跑，產生上列結果。此修正只影響 gate 摘要合併驗證，不改訓練或分數。另將未執行的 DEV-B PROTO 集合改為 Stage 4 E21 預先固定的四個 group ID。訓練程式 SHA-256 為 `18cc874c9ea2cab52ff1182de38807ecf9ec194fe5074777c126df8b582a74d6`；最終 DEV-A 評估程式 SHA-256 為 `93bcc1402adafd072b75a11deb2e2f567d0dae6518e00d14b11495bd9def8103`。逐輸入雜湊與 DEV-B 隔離紀錄見 `checks/input_provenance.json`。

## 交付檔

- 程式與 runner：`s5_p2.py`、`run_one.sh`、`run_oof_queue.sh`、`summarize_gate_weights.py`
- 預先檢查、GPU ledger、完整性與來源稽核：`checks/`、`logs/gpu_ledger_oof.jsonl`
- OOF 指標、判定、訓練摘要、bootstrap、操作點及 gate 摘要：`results/`
- 15 個 checkpoint、每個訓練模型的 289 條 OOF 分數及執行 log：`checkpoints/`、`points/`、`logs/`
