# PROTOCOL_AMENDMENT_1 — 執行 backend 由 CPU 改為 kuo GB10 GPU

日期：2026-10-23。本修改在任何 GPU 主 grid run 之前推送，並同步留言於 issue #5。

## 修改內容（只有這一項）

- `config.json` 的 `backend` 由本機 CPU 改為 **ssh:kuo 上的 NVIDIA GB10**。使用舊專案既有的 venv（torch 2.13.0+cu130）和一份官方 clone 的副本（`~/a1_candi/CANDI`，commit `28c9679e`，working tree 乾淨；checkpoint 與資料 sha256 和 `results/data_manifest.json` 一致）。
- GPU 模式下官方的 `.cuda()` 照原樣執行，不再 monkeypatch。harness 只做了與裝置相關的 indexing 修正（mask 建在同一個 device、`nonzero().cpu()`、index tensor 放在 `x.device`），選取與更新的數學不變。
- case、α、seeds、arms、RNG、primary metric、0.02 margin、verdict 規則、V1–V4 **全部不變**。新增一個只做描述的 V5：GPU OFFICIAL 與舊專案 C3 GB10 數值（SMD_2-1）的差異。

## 原因

使用者要求加速。CPU 上每個 SMD_2-1 run 約 40 分鐘，整批 81 個 run 預估 8 小時以上。

## 已存在的 CPU 部分結果

- 修改時 CPU grid 已完成 27/81 個 run（phase 1 的 17 個全部完成，phase 2 完成 10 個，都是 SMD_2-1 α1）。**我沒有讀取或計算任何 CPU 的 harm 對照**。只看過 V2/V4 這類 validity 數值：4/4 V2 與 V4 的 max abs diff 都是 0。
- CPU grid 會繼續跑，直到 GPU grid 通過 V1–V4，然後停止。CPU ledger 保留當作 backend 備援，**不進入 verdict**，也不會在 GPU 結果出來前被評估。
- 若 GPU 無法通過 V2/V3（GPU 不確定性），依原規則判為 `PROTOCOL_INVALID`；不會改用 CPU 結果去補。

## GPU preflight（只看官方 arm，未算任何 harm 對照）

SMD_2-1、α5、seed 0、GB10：未修改的官方流程 AUPRC_w_tta 0.3318、AUROC 0.7741，與舊專案 C3 GB10 seed0（0.33183、0.77414）一致。instrumented OFFICIAL 與未修改版本相比 max abs diff = 0.0、final SANA hash 相同（V2 預檢）。同一流程重跑兩次 max abs diff = 0.0。每個 run 約 27 秒。
