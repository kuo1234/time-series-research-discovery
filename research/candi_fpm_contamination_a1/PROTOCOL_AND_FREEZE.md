# PROTOCOL_AND_FREEZE（Stage 1/2）

機器可讀的版本是 `config.json`，兩者衝突時以 `config.json` 為準。本文件、`config.json`、`src/`、`tests/` 一起在 freeze commit 推送，然後才執行任何 Stage 2 arm。

## 1. 範圍（遵守 issue 預設上限）

- 2 個 case：**SMD_2-1**（論文 Table 3 的污染例證，hard 約 25%）與 **SMD_3-2**（預先選定的 held-out）。選 3-2 的理由：有 released checkpoint、與 2-1 和舊專案 anchor 1-8 屬於不同 SMD server group、沒有公開的污染計數、舊專案從未使用。透明聲明：選擇前我看過作者 cache 中各機台的彙總 AUROC/AUPRC（`results/*/MLP/5.0/test.txt`），但沒有看過任何污染或 harm 資訊。
- 2 個條件：α ∈ {1.0, 5.0}。5.0 是論文 Table 3 的分析條件，1.0 是主表的中間值。
- 3 個 seeds：{0, 1, 2}，只改 SANA 初始化，屬 technical replicates。
- SWaT 因資料需申請而 BLOCKED，不用其他資料替代。

## 2. Arms

相同 backbone、相同 SANA、相同 lr/STEPS/MIN_SAMPLES、相同評估。

| Arm | 選取 | 更新時程 | label |
|---|---|---|---|
| FROZEN | 無 | 無 | 無 |
| OFFICIAL | 官方 FPM | native（≥16） | 無 |
| REPLAY_ALL（seed 0） | OFFICIAL 的 ID | OFFICIAL 的時程 | 無；V3 驗證 |
| ORACLE_CLEAN_REPLAY | OFFICIAL 的 ID 扣掉真異常 | OFFICIAL 的時程（同樣的 optimizer step 數；buffer 若被清空則跳過並記錄） | 只用來 drop |
| PLACEBO_DROP_REPLAY | OFFICIAL 的 ID；每個 batch 隨機移除與 oracle **同樣數量**的 windows | OFFICIAL 的時程 | 只用來決定數量 |
| RANDOM_CM | 每個 batch 與 OFFICIAL 相同的 hard/mod 數量，batch 內均勻抽 | OFFICIAL 的時程 | 無 |
| SCORE_CM | 每個 batch 相同數量；hard 取 threshold 以上分數最低者，mod 取 threshold 以下分數最低者 | OFFICIAL 的時程 | 無 |
| ORACLE_ENDO（次要） | live FPM 加上 oracle 拒收 | native | 只用來 drop |

ORACLE arms 只是 diagnostic upper bound，不可當成 deployable baseline，也不參與任何選擇。

## 3. 主要指標與 harm 門檻（凍結）

- **Primary**：AUPRC，使用官方定義（sklearn PR curve + 梯形 auc），算在 score-before-update stream 上，window-any labels，不做 point adjustment。
- 對照 1：`dAUPRC_oracle = AUPRC(ORACLE_CLEAN_REPLAY) − AUPRC(OFFICIAL)`。
- 對照 2：`dAUPRC_placebo = AUPRC(ORACLE_CLEAN_REPLAY) − AUPRC(PLACEBO_DROP_REPLAY)`，用來排除「只是 buffer 變小」的效果。
- 條件 c 的 **material harm** 必須同時滿足：seed-mean `dAUPRC_oracle ≥ 0.02`、3/3 seeds `dAUPRC_oracle > 0`、seed-mean `dAUPRC_placebo ≥ 0.02`、OFFICIAL 在 3/3 seeds 的 committed 異常曝光 > 0。0.02 與舊專案 D-v2 的 margin 相同。
- 預期方向：若 H1 為真，ORACLE 高於 OFFICIAL 和 PLACEBO。

## 4. Verdict 規則（凍結）

1. V1–V4 任一失敗 → `PROTOCOL_INVALID`。
2. SMD_2-1 至少一個 α，**且** SMD_3-2 至少一個 α 達到 material harm，**且**沒有任何條件的 seed-mean `dAUPRC_oracle ≤ −0.02` → `HARMFUL_FPM_FAILURE_REPRODUCED`。
3. 否則 → `CONTAMINATION_BUT_NO_MATERIAL_HARM`（STOP）。只有單一機台達標也屬於這一類；文字可描述為 single-source signal，但 verdict 不變。

## 5. Validity gates

- V1：frozen 分數與作者 cache 的 max relative diff ≤ 1e-5（4 個條件）。
- V2：instrumented OFFICIAL 與未修改官方流程相比，score max abs diff = 0 且 final SANA hash 相同（seed 0，4 個條件）。
- V3：REPLAY_ALL 與 OFFICIAL 相比，max abs diff = 0 且 hash 相同（seed 0，4 個條件）。
- V4：未修改的官方流程中，交給 adapter 的 labels 經過 permutation 後，結果與未 permute 時逐位相同（SMD_2-1 α5 s0）。

## 6. 只做描述、不影響 verdict 的指標

AUROC；固定 threshold（官方 val-ratio threshold）下的 window recall、FPR、event recall、median detection delay；首次 contaminated update 之後異常 windows 的 alarm rate，以及相對 oracle 的 paired flips；old-normal retention（最終模型在 validation split 的 FPR）；selected / committed / weighted exposure / pending 污染；CPU 與 GB10 的 backend 差異；wall time。

## 7. 禁止

用 test label 選 threshold 或模型、point adjustment、事後改 margin、指標、case、α、seed，以及結果出來後新增 arm。所有 null 或負面結果都要完整列出。
