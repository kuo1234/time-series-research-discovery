# Stage 3 — 子代理共用工作說明（ViT4TS 自主創新與研究突破）

日期：2026-12-05｜分支：`research/stage3-2026-12-05`（自 PR #104 HEAD `ec5890b` 分出，完成後匯回 PR #104；不 merge）
主模型：Claude Code（OpenCode 執行環境）負責分工、整合、交叉驗證與最終判決。
本檔只含環境與規則，**不含研究結論**。

## 1. 研究問題（中性描述）

ViT4TS：時間序列 x（T=1440）→ 全序列線性 detrend + min-max（`Own`）→ 21 個 240 點視窗（stride 60）各畫成 240×240 灰階折線圖 → frozen OpenCLIP ViT-B-16-plus-240 的 15×15 patch tokens（896 維）→ 對同序列「視窗不重疊」的參考 view 做 OEWK kNN（k=3，跨位置 min cosine 距離）→ L/M/P 多尺度距離圖平均（LMP）→ 每欄取前 25% rows 平均得到每 view 240 點向量 → 覆蓋同一時間點的 view 取平均（stitch）→ 點分數。

目前的困境：改善某類異常（短弱、頻率、局部）的方法，常破壞其他類（長事件內部覆蓋、低誤報 episode）。目標是找到能**保留原始 ViT4TS 有效能力、同時取得實質增量**、並具研究新穎性的方法。不要求所有資料族或指標都贏。

## 2. 環境

- 本機 repo（輸出）：`/Users/kuo/Desktop/code/tsrd-core`（分支 `research/stage3-2026-12-05`）。本機 `python3`：numpy 2.x、scipy、pandas、scikit-learn；**無 torch**。
- 遠端 GPU：`ssh -o BatchMode=yes -o ConnectTimeout=30 kuo '<cmd>'`（DGX Spark GB10，20 核，121 GB）。登入 banner 可忽略。Python：`~/vlm4ts_phase_r/venv/bin/python3`（torch 2.13.0+cu130、numpy 1.26.4、open_clip_torch 3.2.0、matplotlib 3.10.7）。
- 遠端唯讀快取（不得修改或刪除）：`~/i96_r1/`、`~/i98_adapter/`、`~/i98_r2/`、`~/i102/out/`、`~/core2612/<Stage1/Stage2 代號>/`、`~/vlm4ts_phase_r/`（含 Yahoo／NAB 等真實資料）、`~/datasets/`。CLIP 權重：`~/.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt`；上游原始碼：`~/vlm4ts_repo/src`。
- 遠端寫入：只能寫在 `~/core2612/S3_<你的代號>/`。本機寫入：只能寫在 `research/core_synthesis_2026_12_02/stage3/agents/<你的代號>/`。大型檔案（token、逐點分數）放遠端，本機只帶回摘要與雜湊。
- 資源禮節：每行程 `OMP_NUM_THREADS`／`MKL_NUM_THREADS` ≤ 6、`nice`；長工作用 `nohup … > log 2>&1 &` 再查；單次 SSH 加 timeout；不要長時間占滿 GPU。

## 3. 資料規則

| 資料 | 角色 |
|---|---|
| 6 個 DEV base（AR2/SEAS/RWS × 202612010001/2），per-view 分數在 `/Users/kuo/Desktop/code/tsrd-i102/research/i102_temporal_evidence_attribution_2026_12_01/results/factorial/*.npz` | 已曝光，自由探索 |
| CONF2（9 base，fixture v2：ARMA21_T／DUALDRIFT／SMOOTH_SV，seed 202701010001–009）——主模型重新 encode 並保存 token 與逐 view 分數 | **已曝光**：可作失效診斷與探索開發；**不得**再當新方法確認集 |
| Stage 1 原始 CONFIRM（i94 保留 seed） | **封存**：不得生成、讀取、解封或以其 seed 選方法 |
| 新確認資料（全新 seed／生成機制、以真實正常序列建構的半合成資料） | **只有主模型**可在候選與判準凍結後生成；子代理不得自行生成將用於確認的資料 |
| 真實資料（Yahoo A3/A4、NAB 等，皆曾在先前回合使用） | 已曝光，只能探索 |

子代理自建的玩具／模擬資料可自由使用，但需記錄 seed，且不得與上述 seed 重疊（建議 namespace `S3:TOY:<代號>`，seed 從 202712050001 起）。

## 4. 計算預算（硬性）

- Stage 3 主模型總額：新 CLIP forward ≤ 12,000（每張影像經過 vision tower 一次計 1，含 fork、smoke、重試）；GPU ≤ 8 device-hours。
- **子代理預設 encode 配額 = 0。** 只有主模型在任務中明確給予配額時才可 forward，且必須寫 ledger：遠端 `~/core2612/S3_LEDGER/stage3_ledger.jsonl` 與本機 `stage3/ledger/stage3_ledger.jsonl` 各追加一行 `{"agent","utc","purpose","n_forward","gpu_seconds","code_sha256","inputs_sha256"}`。
- 對既有 token 做 kNN／評分、訓練小型 readout（frozen CLIP）在 GPU 上執行不算 encode，但要記錄 GPU 秒數。

## 5. 評估契約

1. **Label-free routing**：候選對所有條件（N0、N1、BEN、W、S、WS、scope）走同一 pipeline，不得依條件名稱、事件類別、標籤或 oracle 資訊決定處理方式。
2. **合法門檻**：outer leave-one-base-out：held base 的門檻只用其他 base 的 N0/N1 經完整候選 pipeline 後的分數 pooled，取 1% FAR（候選內部若需 gate 門檻，同樣只用其他 base 的正常資料）。
3. **Matched-FP 診斷**（label-aware，只作診斷）：與合法門檻分開報告。
4. **必報指標**：WS 弱局部 AP、弱召回、強覆蓋、SHIFT128 inner64、point FAR、false-alarm episodes/1k、VUS-PR；S-only 強覆蓋／inner64／FAR；N0/N1/BEN/W 的 FAR、episodes；scope（BUMP16／VAR64／FREQ96）弱召回／AP。
5. **統計**：單位是 base；base 內條件等權平均；paired base bootstrap（10,000 次，固定 seed）95% CI 與正／負 base 數。事後分析明寫「事後」。
6. **強對照**：BASE_LMP（原 ViT4TS）、BASE_P、NUM_knn1_m4、ZFUSE_NUM，以及與新方法相關的同成本控制。

## 6. 交付

- 報告用**繁體中文** Markdown，開頭 ≤15 行摘要；結論分級【事實】（附檔案／數字來源）／【推論】／【假說】；負結果與反例照實報告。
- 註明實際執行模型與 variant；不默默降級。
- **不得** `git commit`／`push`／`merge`；不得修改 PR #99／#101／#103 的分支或 worktree、Stage 1/Stage 2 既有檔案。**不要再派生子代理。**
- 程式可重放：固定 seed、記錄輸入／輸出 sha256 與套件版本。
