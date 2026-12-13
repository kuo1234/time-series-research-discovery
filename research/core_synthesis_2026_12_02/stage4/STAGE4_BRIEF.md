# Stage 4 — 子代理共用工作說明（真實資料驅動的 ViT4TS 研究）

日期：2026-12-06｜本機分支：`research/stage4-2026-12-06`（自 PR #104 HEAD `bfbb9d9` 分出，完成後由主模型匯回 PR #104；不 merge）
主模型：Claude Code（OpenCode 執行環境，claude-opus-5-5）負責分工、整合、交叉驗證與最終判決。
本檔只描述環境與規則，**不含研究結論**。

## 1. 研究問題（中性描述）

ViT4TS（上游 VLM4TS@0be0fc5 的視覺篩選階段）：時間序列 x → 全序列線性 detrend + min-max（`Own`）→ 以 240 點視窗、stride 60 切段，每段畫成 240×240 灰階折線圖 → frozen OpenCLIP ViT-B-16-plus-240 的 15×15 patch tokens（896 維）→ 與同序列的其他視窗做參考記憶比對（上游 M0 為每位置 median memory；後續研究的 OEWK = 每個參考視窗做跨位置 min cosine distance、跨視窗取第 k=3 小、排除時間重疊視窗）→ L/M/P 多尺度距離圖 → 每 view 240 點向量 → 覆蓋同一時間點的 view 取平均 → 點分數。

本輪改以**具實際來源、標註可信的真實時序資料**作為方法探索、選模與驗證的主要依據。合成資料只用於機制隔離、反事實介入、反例與控制變因。目標是找到在真實資料上有實質增量、能泛化、具論文新穎性的方法；也要理解 ViT4TS 為什麼成功，不只是為什麼失敗。

## 2. 環境

- 本機 repo（輸出）：`/Users/kuo/Desktop/code/tsrd-core`（分支 `research/stage4-2026-12-06`）。
  - 系統 `python3`（3.14）：numpy 2.5、scipy、pandas 3、scikit-learn；**沒有 torch**。
  - 本機 venv（含 torch 2.15 MPS、open_clip 4.2.2、timm、stumpy 1.14）：`/private/tmp/claude-501/-Users-kuo-Desktop-code-time-series-research-discovery/5fb41114-37c0-41ee-8ecd-4fa51445ddbd/scratchpad/venv/bin/python`。CLIP 權重與遠端程式副本放在同一個 scratchpad 的 `assets/` 下（`assets/weights/`、`assets/remote/{vlm4ts_src,i96_code_v5,s2c,s2h}`）。本機 MPS 約 84 img/s，與遠端 CUDA token 的 cosine ≥ 0.9999997（不逐位相同）。
- 遠端 GPU：`ssh -o BatchMode=yes -o ConnectTimeout=30 kuo '<cmd>'`（DGX Spark GB10，20 核，121 GB 統一記憶體）。Python：`~/vlm4ts_phase_r/venv/bin/python3`（torch 2.13 cu130、open_clip 3.2.0、numpy 1.26、stumpy 1.14.1、numba 0.66；TSB_AD 套件在 `~/.local/lib/python3.12/site-packages/TSB_AD`）。CLIP 權重：`~/.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt`（sha256 `8fb26589…acba`）；上游原始碼：`~/vlm4ts_repo/src`。
- **遠端記憶體規則（硬性）**：
  - 遠端有 Owner 的 vLLM 服務（`vllm serve openai/gpt-oss-120b`，`--gpu-memory-utilization 0.75`）。**絕對不得終止、重啟或干擾任何 vLLM 程序**。
  - Owner 保留約 **30 GB** 給本研究使用（2026-12-06 由 20 GB 提高），所有代理共享。每個 GPU 程序開頭必須呼叫 `torch.cuda.set_per_process_memory_fraction(0.05)`（約 6 GB 上限），batch ≤ 128。
  - **2026-12-06 晚間更新：Owner 已釋放 vLLM 記憶體（available ≈ 103 GB）。** 新規則：全體同時最多**六個** GPU 程序，每個 `set_per_process_memory_fraction(0.08)`（約 10 GB），available < 20 GB 不啟動。S4_BENCH 最多四個，其餘兩個名額用 mkdir 鎖 `gpu_slot4.lock`、`gpu_slot5.lock` 共用。若 Owner 重新啟動 vLLM，立刻回到下列舊規則。
  - （舊規則）全體同時最多**三個** GPU 程序（2026-12-06 修訂：四程序並行時曾在載入權重時發生一次實際 CUDA OOM）。名額：S4_BENCH 兩個；第三個名額由其他所有代理共用，使用前必須以 `mkdir ~/core2612/S4_LEDGER/gpu_slot4.lock` 取得鎖（mkdir 失敗代表有人在用，請稍後再試），用完立刻 `rmdir`，並在鎖目錄內寫入代號與開始時間。啟動前先用 `free -g` 檢查，`available` < 10 GB 就不要啟動。遇到 OOM 立即停止並回報，不要重試到成功為止。一般程式錯誤請自行修正後繼續，不需要等主模型確認。
  - CPU 程序：`nice`；`OMP_NUM_THREADS`、`MKL_NUM_THREADS`、`NUMBA_NUM_THREADS` ≤ 6；單一程序 RAM ≤ 8 GB。長工作用 `nohup … > log 2>&1 &`，之後再查結果。每次 SSH 都要加 timeout。
- 遠端唯讀快取（**不得修改或刪除**）：`~/i96_r1/`、`~/i98_adapter/`、`~/i98_r2/`、`~/i102/out/`、`~/core2612/<S1/S2/S3 代號>/`、`~/vlm4ts_phase_r/`（Phase R、E-EXPAND、E-ENC、G1、MM、P3、SKAB 等歷史真實資料與分數）、`~/datasets/`、`~/aptr-shl/datasets/`、其他歷史目錄。
- 遠端寫入：只能寫在 `~/core2612/S4_<你的代號>/`。本機寫入：只能寫在 `research/core_synthesis_2026_12_02/stage4/agents/<你的代號>/`（主模型另行指定的 harness 路徑除外）。大型檔案（token、逐點分數）放遠端，本機只帶回摘要、程式與 sha256。
- 已知的真實資料位置（遠端）：UCR Anomaly Archive 2021 zip：`~/core2612/S3_DATA/ucr_raw/UCR_TimeSeriesAnomalyDatasets2021.zip`；TSB-AD-U zip：`~/vlm4ts_phase_r/e_expand/dl/TSB-AD-U.zip`（Eva／Tuning 清單 `TSB-AD-U-Eva.csv`、`TSB-AD-U-Tuning.csv`）；Yahoo／NAB／NASA：`~/vlm4ts_phase_r/`（見 `data_manifest.json`）；Seagate、PHM2018、voraus-AD、SECOM：`~/datasets/`。

## 3. 資料規則

| 資料 | 角色 |
|---|---|
| 歷史上曾經渲染、評分或讀過標註的所有真實資料（Yahoo A1–A4、NAB、NASA MSL/SMAP、TSB-AD-U Eva/Tuning、UCR、WSD、SMD 已讀部分、SKAB、CONF3 等） | **已曝光的開發資料**：可自由探索、診斷、選模，但**不得**當新的獨立確認集 |
| Stage 1 原始 CONFIRM（i94 保留 seed） | **封存**：不得生成、讀取或解封 |
| Stage 4 新確認資料（由 S4_DATA 盤點與取得） | **封存**：凍結前，只有 S4_DATA 能以「不讀標註」的方式取得原始檔，並且只能做雜湊、長度、取樣率這類 label-free 的完整性檢查。任何代理都不得在凍結前讀取確認集標註、對確認序列執行偵測器，或把確認序列渲染成圖 |
| 合成／玩具資料 | 可自由使用，但必須記錄 seed。namespace 用 `S4:TOY:<代號>`，seed 從 202712060001 起 |

分組原則：依原始記錄、訊號來源、設備、病患、衍生版本或資料族群做 group split。同一原始訊號的不同版本（例如 UCR 的 DISTORTED、noise 版本、同一 train 前綴）屬於同一組。

## 4. 計算規則

- 本輪沒有預先固定 encode 上限，但每一次 forward（每張影像經過 vision tower 一次計 1，含 smoke 與重試）都要記入 ledger：遠端 `~/core2612/S4_LEDGER/stage4_ledger.jsonl` 與本機 `stage4/ledger/stage4_ledger.jsonl` 各追加一行 `{"agent","utc","purpose","n_forward","gpu_seconds","device","code_sha256","inputs_sha256","status"}`。
- 子代理預設 encode 配額為 0；只有在任務中明確給了配額才可以 forward。訓練（adapter／小型模型）同樣要記錄 GPU 秒數、epoch 與資料。
- 用既有 token 做 kNN 或評分不算 encode，但要記錄 GPU 秒數。

## 5. 評估契約（基本要求）

1. **Anchor**：原始 ViT4TS（上游 FIXED 修正，M0 memory）與 OEWK memory 版本都要保留；本地重實作必須與歷史結果做 parity 檢查。
2. 優先比較相同資料、相同時間座標、相同評估契約、相同資料可用性的結果。要明寫契約：zero-shot self-reference／使用 train 前綴（正常資料）／監督。
3. 強基線：除了 NUM_knn1_m4，還要有周期尺度的 discord（MatrixProfile，m 依 TSB-AD `find_length` 或多尺度）、TSB-AD 的強基線（Sub-PCA、POLY、IForest、KShapeAD 等），以及與新方法同成本的控制。
4. 指標：TSB-AD 官方 VUS-PR（slidingWindow 依 TSB-AD 慣例）為主要排序指標，另報 AUC-PR、UCR top-1 命中（單一事件序列），以及合法操作點的事件召回、point FAR、false episodes。合法操作點的門檻只能用該序列 train 前綴（正常）或其他序列的正常資料決定。Matched-FP 屬於標註輔助診斷，只能與合法結果分開報告。
5. 統計單位是**資料組（group）**，不是單條序列或單一點。報逐序列結果、資料族群與來源；不要只報平均。
6. 保留逐 view、逐點分數、必要的 token、校準設定、資料來源與模型版本，確保事後可以診斷。

## 6. 交付

- 報告用**繁體中文** Markdown，開頭用 ≤15 行摘要；結論分級為【事實】（附檔案或數字來源）、【推論】、【假說】。負結果與反例照實報告。
- 註明實際執行的模型與 variant。無法核實的 variant 不要宣稱已啟用。
- **不得** `git commit`、`push` 或 `merge`。不得修改 PR #99、#101、#103 的分支或 worktree，也不得修改 Stage 1–3 既有檔案。**不要再派生子代理。**
- 程式必須可重放：固定 seed，記錄輸入與輸出的 sha256 以及套件版本。
