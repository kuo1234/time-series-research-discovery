# Stage 4 預先登記：ViT4TS token 幾何正規化（PCW）的真實資料確認

狀態：**已登記（記錄版）**。依 Owner 指示（2026-12-06）不另做逐檔 sha 凍結流程：方法、資料、指標與假說以本檔在確認資料任何 encode／評分之前的 commit 為準；實際執行的程式 sha256 由 `s4_confirm_run.py` 寫入輸出 manifest，並在報告中記錄。程式僅允許不改變數值定義的效能修改（分塊、向量化），需在重現序列上數值一致（逐點最大差 ≤ 1e-5）。
日期：2026-12-06｜主模型：Claude Code（OpenCode 執行環境，claude-opus-5-5）

## 0. 凍結前已知與未知

- 已知（全部來自已曝光開發資料）：DEV-A 探索（PROTO-12、E5 分層樣本 51 條、E12 UCR 76 條／18 組）與 DEV-B 內部重現（E13，判準事前寫入 `agents/S4_MAIN/MAIN_LOG.md`）。主要數字見 MAIN_LOG。
- 未知：確認資料（INCART、MCM）上**沒有**任何 encode、渲染、偵測器分數或指標；標籤由 S4_DATA 以隔離程式機械產生並封存（sha256 見 `agents/S4_DATA/confirm_incart_report_v1.md`、`confirm_acquisition_report_v1.md`）。
- 已揭露的例外：INCART 凍結前核對病患對照時，S4_DATA 的工作輸出意外包含部分診斷 metadata；未用於挑選記錄（`confirm_incart_report_v1.md`）。INCART 與 DEV 的病患層級互斥無法正式證明（UCR ECG 原始病患來源不明）；INCART 來自不同機構（St Petersburg），數值重疊稽核未命中。

## 1. 方法（凍結）

**M\*（主方法，`AP_k3_ovl_PCW`，P-only readout）**：上游 ViT4TS 渲染（`Own` 全序列 detrend＋min-max、240 點視窗、stride 60、marker 0.1，與 VLM4TS@0be0fc5 逐像素一致）→ frozen OpenCLIP ViT-B-16-plus-240 layer-12 patch token（上游契約）→ **每條序列**：(i) 對 15×15 每個 patch 位置減去該序列全部視窗在該位置的平均 token；(ii) 以置中後全部 token 的 population 共變異數做 ZCA 白化，shrinkage λ=0.1（Σ_s=(1−λ)Σ+λ·tr(Σ)/D·I）→ OEWK（每個參考視窗跨位置取最小 cosine 距離、跨參考視窗取第 3 小、排除時間重疊視窗；n ≤ 1,500 個視窗用全部參考，否則均勻抽 1,500 個）→ P-only readout → stitch。zero-shot self-reference、0 訓練、0 額外 encode。

**對照（同一次 encode）**：
- A1 `AP_k3_ovl`（P-only）：同上但不做 (i)(ii)——只改 token 幾何的對照。
- A2 `AP_k3_ovl`（LMP）：OEWK 的原生多尺度 readout。
- A3 `FIXED`（LMP）：上游 ViT4TS（M0 median memory，`isin(idx)` 修正）＝原始 ViT4TS anchor；另報 `ORIG`。
- 幾何消融：`AP_k3_ovl_W`（只做 ZCA）、`AP_k3_ovl_PC`（只做每位置置中）、`AP_k3_ovl_PCW` LMP readout。
- 強基線：TSB-AD 1.5 `MatrixProfile`（`find_length_rank` rank 1）、`Sub_PCA`、`POLY`、`IForest`、多尺度 discord、`NUM_knn1_m4`、`DIFF`；train 前綴契約的 stumpy AB-join 另列。

程式：`stage4/harness/`（凍結 commit 與 sha256 於凍結時填入）、確認執行器 `s4_confirm_run.py`、評估器 `s4_metrics.py`。

## 2. 資料（凍結）

| 角色 | 資料 | 統計單位 | 納入／排除 |
|---|---|---|---|
| 主要確認 | PhysioNet INCART v1.0.0，lead II，前 300 秒（77,100 點，257 Hz），`train_end`=15,420 | 病患（≤32 組） | 依凍結協定 `confirm_incart_protocol_v1.md`（sha256 `9eef3d17…cc130997`）的 sealed eligibility：前 60 秒含異常拍或標註轉換失敗者排除；評估段無任何正標籤的記錄 VUS 無定義，機械排除。75 筆全部 encode（label-free），只評估合格者。 |
| 次要確認 | Microsoft Cloud Monitoring（pinned `6a07a53c`），56 條通過 label-free 檢查 | domain（9 組） | 解封後無正標籤者機械排除。 |

PSM 不列入（單一 system group、system-level 標註）。

## 3. 指標與統計（凍結）

- 主要指標：TSB-AD 官方 VUS-PR（整條序列；slidingWindow 依 TSB-AD `find_length_rank` 慣例）。
- 次要：AUC-PR、test 段 VUS-PR／AUC-PR；合法操作點（門檻＝train 前綴分數 99.5% 分位）的事件召回（±8 點）、test 正常點 point FAR、false episodes／1k（gap ≤ 8 合併）。
- 統計：先在單位內（病患／domain）等權平均，再對單位做 paired bootstrap（10,000 次，seed 202712070001），報 95% percentile CI 與正／負單位數。

## 4. 假說與判準（凍結）

| 代號 | 內容 | 判準 |
|---|---|---|
| **H1（主要）** | INCART：M\* − A1（只改 token 幾何） | 病患平均 VUS-PR 差 > 0 且 95% CI 下界 > 0 |
| H2 | INCART：M\* − A3（原始 ViT4TS FIXED） | 差 > 0 且 CI 下界 > 0 |
| H3 | INCART：M\* − TSB-AD MatrixProfile | 差 > 0 且 CI 下界 > 0 |
| H4 | MCM：M\* − A1（不同領域是否傷害） | domain 平均 VUS-PR 差 ≥ −0.02（點估計） |
| H5（描述） | INCART：M\* 相對 Sub-PCA、POLY、IForest、多尺度 discord；幾何消融（W、PC、PCW-LMP）；操作點指標 | 只報告，不判定 |

H1 為唯一主要假說；H2–H4 為次要，不做多重比較校正，報告時明寫。

## 5. 執行順序

1. 凍結：本檔改為已凍結，填入 sha256，commit 並 push（遠端分支 `research/stage4-2026-12-06`）。
2. S4_BENCH 以 `s4_confirm_run.py` 對 INCART 75 筆與 MCM 56 條執行 label-free 評分，輸出分數與 manifest（含 code／權重／輸入 sha256）。
3. 主模型執行 `unseal_incart_labels.py`、`unseal_mcm_labels.py`，再以凍結評估器計算指標與判準。
4. 偏差一律記入 `stage4/CONF4_DEVIATIONS.md`；判準與方法不因結果修改。
