# 共同研究核心探索（2026-12-02）— 子代理共用工作說明

本檔是所有子代理的共用環境與規則說明，不含任何研究結論。

## 1. 共同研究問題

ViT4TS（VLM4TS 的 ViT 階段：時間序列 → 240×240 plot → frozen OpenCLIP ViT-B-16-plus-240 patch tokens → 正常記憶 kNN／OEWK → L/M/P 多尺度 LMP 讀出 → overlap stitch）在改善某些異常（例如頻率型）的辨識能力時，常同時破壞其他異常（短弱異常、強弱共存）的局部辨識能力，或增加誤報。

- 為什麼會這樣？共同的失效機制是什麼？
- 能否保留原始 ViT4TS 的全域與長事件辨識能力，同時改善短弱異常、頻率異常，以及強弱異常共存時的辨識與誤報？
- 目標是找出能整合既有成果、具實質效能增量與論文（碩士論文）價值的**共同研究核心**；可以推翻既有方向。

## 2. 程式與證據位置（全部唯讀）

| 內容 | 位置 |
|---|---|
| main（R1–R5、E-CAUSE、E-CTX、E-LAYER、E-READ、MM、Q-B、Round 1–5 等已歸檔研究） | `/Users/kuo/Desktop/code/tsrd-core`（`origin/main` 3d2465b；也是本輪輸出分支） |
| PR #99（Issue #98，R2：Haar/小波 → adapter pilot P1 → P2 EB/GP → P3 readout-aligned） | `/Users/kuo/Desktop/code/tsrd-i98/research/i98_r2_wavelet_temporal_adapter/`（`reviews/adapter_pilot`、`reviews/p2`、`reviews/p3`） |
| PR #101（Issue #100，R6-B calibration shift／halo） | `/Users/kuo/Desktop/code/tsrd-i100/research/i100_r6b_calibration_shift_2026_11_30/` |
| PR #103（Issue #102，Temporal Evidence Attribution、I1 固定 renderer 介入） | `/Users/kuo/Desktop/code/tsrd-i102/research/i102_temporal_evidence_attribution_2026_12_01/` |
| R1（#97，tile／R5／JOINT／decoder） | `tsrd-core/research/i96_r1_temporal_refinement_2026_11_27/`（含 `code/vendor_i94/` 合成夾具 `i94_fixture.py` 與評估 `i94_eval.py`） |
| R3（#93 masking）、R6（#92） | `tsrd-core/research/i91_r3_anomaly_masking_2026_11_25/`、`tsrd-core/research/i91_r6_context_rarity_2026_11_25/` |
| 其他 Draft PR（#95 i94 弱異常救援、#87 reassessment 等） | `git -C /Users/kuo/Desktop/code/tsrd-core show origin/<branch>:<path>`；分支清單 `git branch -r` |
| Issue／PR 內文與 Reviewer 意見 | `gh issue view <N> --comments`、`gh pr view <N> --comments`（repo `kuo1234/time-series-research-discovery`） |

## 3. 遠端計算（kuo）

- 連線：`ssh -o BatchMode=yes -J lab kuo '<cmd>'`（DGX Spark，NVIDIA GB10，20 核，121 GB RAM）。登入會印出 banner，可忽略。
- Python 環境：`source ~/vlm4ts_phase_r/venv/bin/activate`（torch、numpy、pandas、scipy）。
- 既有快取（**唯讀，不得修改或刪除**）：
  - `~/i96_r1/`：#97 P1 token cache（`p1/run/tokens`，6 DEV base × 24 條件）、Stage A/B/C/D、numeric scores、`code_v5`（i96_core）。
  - `~/i98_adapter/{pilot,p2,p3}`：#99 adapter checkpoint、score、H1/H2/H3 held-out token 與 score。
  - `~/i98_r2/`：#99 P0 時頻證據。
  - `~/i102/out/`：#103 factorial 與 I1 固定 renderer token（`i1/tokens`，108 檔）。
  - CLIP 權重：`~/.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt`；上游 VLM4TS 原始碼：`~/vlm4ts_repo/src`。
- 寫入：只能寫在 `~/core2612/<你的代理代號>/`。
- 資源禮節：GPU 與 CPU 由多個代理共用。每個行程 `OMP_NUM_THREADS`／`MKL_NUM_THREADS` ≤ 6，以 `nice` 執行；長工作用 `nohup … > log 2>&1 &`，之後再查；單次 SSH 指令加 timeout；不要長時間占滿 GPU。

本機（macOS）：`python3` 有 numpy、scipy、pandas、scikit-learn，沒有 torch。輕量模擬可在本機做。

## 4. 規則

1. **不得修改** PR #99／#101／#103 的分支或 worktree、main 的既有檔案；不得 `git commit`、`push`、`merge`（主模型統一提交）。
2. 交付物只寫在 `/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/agents/<你的代理代號>/`（程式、結果、報告）。大型中間檔放遠端 `~/core2612/<代號>/`，只把摘要與雜湊帶回本機。
3. **CONFIRM 資料維持封存**：不得讀取、生成或解封任何 CONFIRM namespace／seed。可用已曝光的 DEV、既有 held-out（H1/H2/H3，標明已曝光）與你自建的新合成資料。
4. **本階段不做新的 CLIP encode（重新 render + CLIP forward）與 adapter／backbone 訓練。** 允許：CPU 模擬、數學推導、重放既有 token／score cache、在既有 token 上用既有 checkpoint 推論、在合成資料上訓練小型玩具模型（不是 CLIP／ViT4TS adapter）。若你認為新 encode 或訓練是判定所必需，請寫成具體提案：假說、設計、encode 張數、GPU 時數、預先登記的判定規則與停止條件。
5. 統計單位是 base 序列，不把時間點當 iid；報配對差、bootstrap CI 與正／負 base 數。注意 DEV 已曝光、事後分析要標明。
6. 結論必須分級：**已驗證事實**（附檔案路徑、行號或數字來源）、**合理推論**、**未驗證假說**。負結果與反例照實報告，不要為了正向結果而硬湊。
7. 報告用**繁體中文** Markdown；程式註解可用英文。報告開頭先給一段 ≤15 行的摘要，再寫細節。
