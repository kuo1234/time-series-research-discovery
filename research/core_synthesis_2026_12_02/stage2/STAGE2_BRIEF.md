# Stage 2（PR #104 Reviewer 授權後）— 子代理共用工作說明

日期：2026-12-03｜分支：`research/core-synthesis-2026-12-02`（PR #104，Draft，不 merge）｜主模型：OpenCode 主模型（負責分工、整合、判決與提交）

本檔是 Stage 2 所有子代理的共用規則。它**不含**研究結論；結論以主模型整合後的 README 追加段為準。

## 0. 必讀

1. Reviewer 原文（逐字）：[`REVIEW_PR104_2026-12-03.md`](REVIEW_PR104_2026-12-03.md)。這是本階段的授權與限制來源，與本檔衝突時以 Reviewer 原文為準。
2. 第一階段主報告：[`../README.md`](../README.md)（§0–§11），以及 `../agents/` 下各代理報告，特別是 `H3_headroom/`（`H3_HEADROOM_REPORT.md`、`H3_ADDENDUM_LOCAL_BOUNDARY.md`、`H3_ADDENDUM_FUSION.md` 與 `analyze_*.py`）。
3. 第一階段共用說明：[`../AGENT_BRIEF.md`](../AGENT_BRIEF.md)。環境描述沿用，但**遠端連線方式已變更**（見 §3）。

## 1. 本階段研究問題

ViT4TS（時間序列 → 240×240 plot → frozen OpenCLIP ViT-B-16-plus-240 patch tokens → 同序列 window-disjoint 參考 view 的 OEWK kNN → L/M/P 多尺度 LMP 讀出 → overlap stitch）中，視窗內 context 同時帶來「長事件內部／頻率型事件可偵測」與「強事件證據寫進鄰近正常 token（halo）、壓低共存弱事件」。

**優先問題：如何區分「局部證據不足」與「有用／有害的 context」。**

- LBCA（局部證據劃界 → 遮罩外 context 去耦合 → 與 TILE 做 ZFUSE 同式融合）只是有 oracle 動機的候選，**不是必走方案**。
- 可以推翻 Reviewer 與主模型先前的任何假說；可以提出完全不同的 representation／readout／時間狀態推斷路線。
- 原始 ViT4TS 保持為公平 anchor；不需要所有資料族都贏，也不一定保留 Adapter。若偏離主架構，必須寫清比較契約與增量。
- 不要為了新穎性硬湊複雜架構；若簡單控制已足夠，照實報告。
- 單一候選失敗只停止該候選，不否定所有方向；但也不得為通過 gate 製造正結果。

## 2. 第一階段結論的既定限定（Reviewer 已裁定，寫作時必須遵守）

| 項目 | 必須的措辭／限定 |
|---|---|
| H1 adapter 效應 | 「各臂自有 N0-IQR 尺度下的**相對分數效應放大**」；不等同 token 傳遞量，也不是唯一因果 |
| H2 context-matched memory | donor 用同 base 其他合成條件與真實 type/position，renderer 不同：只是 **mechanism control**，不是可部署方法，也不是完整 BoundarySupport 復現 |
| Leakage–coverage | **已測介入的經驗取捨**，不是普遍不可突破定理 |
| H3 / LBCA | **oracle-assisted headroom**，不是 deployable pass。CI 含 0 不是不劣證明。S-only 強覆蓋 −.062、SHIFT inner64 −.119 已超過 .05／.10 點估計容差 |
| OR_FULL | 對遮罩 margin 高度敏感（m0／m8 VUS .953／.790）；FZ_TRIM_TILE .801 > FZ_OR_TILE .798，表示這是**特定 oracle 參照，不是數學上界** |
| 兩層失效 | W-only .500 vs OR_FULL .417（條件不同、CI 跨零）；不能宣稱相等或兩失效機制因果獨立 |
| **Oracle leak（關鍵）** | H3 只在有 c̃ 的 S/WS 修補，36 個 N/BEN/W 無 c̃ 不修補（DET_TRIM 仍有 6/36 觸發）。N/BEN/W 等於 ZFUSE 是**分支契約，不是 no-harm 證據** |
| Raw parity | H3 本機重生 raw hash **0/108 exact match**（NumPy 平台版本不同）。新 encode 前必須在正確環境驗證全批 raw 與 renderer pixel parity；數值 score parity 不能取代 raw parity |
| 保留資訊 | F／H3 曾看到保留 seed 宣告（`i94_fixture.py` 內的 CONFIRM seed 常數）。不得寫成「完全未見保留資訊」；只能寫「未生成、未讀取、未解封 CONFIRM 資料／token／標籤」 |
| D 反例 | 改為 `GLOBAL_INVARIANCE_NO_GO / SELECTIVE_COUNTERFACTUAL_ADAPTATION_NOT_TESTED`；不預設 selective 版本會成功 |
| 文獻 | 有限範圍查核，不宣稱世界首創 |

## 3. 環境

### 本機（macOS）
- repo／輸出：`/Users/kuo/Desktop/code/tsrd-core`（PR #104 分支 worktree）。
- `python3`：numpy 2.5.3、scipy、pandas、scikit-learn；**沒有 torch**。15 核。
- 唯讀參考：`/Users/kuo/Desktop/code/tsrd-i98`（#99）、`tsrd-i100`（#101）、`tsrd-i102`（#103，含 `results/factorial/*.npz` 與 `results/i1/factorial/*.npz` 分數快取）。
- #97 評估快取：`research/i96_r1_temporal_refinement_2026_11_27/results/dev/eval_all.csv.gz`；合成夾具與評估：`research/i96_r1_temporal_refinement_2026_11_27/code/vendor_i94/`。
- **注意**：本機重生的 raw 與原始 raw 不逐位元相同（§2）。本機 CPU 重算數值分數只可作探索；凡要作為新 encode 輸入或確認證據，一律在遠端重生並核對雜湊。

### 遠端 GPU（kuo，DGX Spark，NVIDIA GB10，20 核，121 GB RAM）
- **連線（已變更）**：跳板 `lab` 目前 SSH banner timeout（2026-12-03 實測）。改用直連：`ssh -o BatchMode=yes -o ConnectTimeout=30 kuo '<cmd>'`。若直連失敗，再試 `-J lab`。登入 banner 可忽略。
- Python：`source ~/vlm4ts_phase_r/venv/bin/activate`（torch 2.13.0+cu130、numpy 1.26.4、open_clip_torch 3.2.0、matplotlib 3.10.7、pillow 12.0.0、scipy、pandas）。
- 唯讀快取（**不得修改或刪除**）：`~/i96_r1/`（#97 P1 token：`p1/run/tokens`，6 DEV base × 24 條件，global＋tile）、`~/i98_adapter/{pilot,p2,p3}`、`~/i98_r2/`、`~/i102/out/`（含 `i1/tokens` 108 個 c̃ global token 檔）、`~/core2612/<第一階段代理>/`。CLIP 權重：`~/.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt`；上游原始碼：`~/vlm4ts_repo/src`。
- 寫入：只能寫在 `~/core2612/S2_<你的代號>/`。
- 資源禮節：每個行程 `OMP_NUM_THREADS`／`MKL_NUM_THREADS` ≤ 6，以 `nice` 執行；長工作用 `nohup … > log 2>&1 &` 再查；單次 SSH 加 timeout；不要長時間占滿 GPU。

## 4. 資料與保留規則

- 探索資料：6 個已曝光 DEV base（`AR2/SEAS/RWS × 202612010001/202612010002`），每 base 24 條件（遠端 `~/i96_r1/p1/run/plan.json` 實測）：N0、N1、BEN_AMP、BEN_LVL、W×2（`SPIKE4_a0.4`、`SHIFT32_a0.4`）、S×6（強 `SPIKE4_a5`／`SHIFT128_a3` × SAME/NEAR/FAR）、WS×12（2 弱 × 2 強 × 3 位置），合計 144 條件；其中 108 個 S/WS 有 I1 c̃。T=1440，21 個 global view（240 點、stride 60），每 view 另有 4 個 zoom tile。H1/H2/H3 held-out 亦已曝光，只能探索。
- **CONFIRM 保持封存**：不得以 CONFIRM split、CONFIRM seed 或 unlock token 呼叫任何生成函式；不得讀取 CONFIRM 的資料、token、分數或標籤；不得用其 seed 選方法。
- 新資料（若需要）：必須使用主模型登記的新 seed namespace；**子代理不得自行生成將用於確認的新資料**。探索用的小型玩具資料可自建，但需在報告中註明 seed 且不得與 DEV／SMOKE／CONFIRM／H1–H3 seed 重疊。

## 5. 評估契約（所有候選一律適用）

1. **統一 label-free routing**：候選方法必須對 N0、N1、BEN、W、S、WS **全部條件**走同一條 pipeline。不得依條件類型、真實事件類別、標籤、或「是否存在 c̃／cache」決定是否修補或如何修補。正常條件若誤觸發，也必須經同一修補程序。
2. **門檻**：每個 held-out base，以其餘五個 DEV base 的 N0/N1 **經過完整候選 pipeline 後**的分數 pooled 校準（LOBO）；評估 1% FAR。偵測 gate 若用門檻，同樣只用其餘五 base 的正常資料（例如 0.1%）。合法門檻與 label-aware matched-FP 診斷要分開報告。
3. **Oracle 臂**（gold mask、I1 c̃、真實 span）一律標 `ORACLE_*`，只作參照，不得當候選或宣稱 deployable。注意 c̃ 修補同時移除了遮罩外殘留的強事件本體，因此對 halo 偏樂觀、對覆蓋偏悲觀。
4. **必報指標**（不得只報有利者）：
   - WS：弱局部 AP、弱召回@1%、聯合召回、強覆蓋、SHIFT128 inner64、far（所有事件 ±8 外的超門檻點比例）、false-alarm episodes/1k、VUS-PR；SAME／NEAR／FAR 分層。
   - S-only：強局部 AP、強覆蓋、SHIFT inner64、far。
   - N0、N1、BEN_LVL、BEN_AMP、W-only：point FAR、episodes/1k；W-only 弱召回。
   - 觸發統計：每條件類型的 gate 觸發率、遮罩 precision／recall（後者只作診斷）。
5. **統計**：單位是 base；每 base 先對條件等權平均；配對 base bootstrap（10,000 次，固定 seed）、95% CI、正／負 base 數。**CI 含 0 不是不劣證明**；不劣要用預先寫明的點估計容差＋CI 下界一起判讀。沒有多重比較校正時標明探索性。
6. **強對照**（依需要）：原 LMP（BASE_LMP）、BASE_P、TILE_P、JOINT_P、ZFUSE（LMP＋TILE）、`ZFUSE_NUM`（LMP＋NUM_knn1_m4，同式）、NUM_knn1_m4、適當頻率／預測控制、同成本／同修補對照（sham）。
7. 事後分析、改規則、改門檻都要明寫為事後。凡要做「預先規則」，必須在看新資料前寫入檔案並記錄 sha256。

## 6. 計算預算與 ledger（硬性）

- 本階段 Owner 授權總上限：**9,520 次新 encode**（探索 ≤ 7,000，含 smoke、失敗重試與所有變體；另保留 ≤ 2,520 供凍結後的新確認）。訓練 pilot：Frozen CLIP、每候選 ≤ 1M 可訓練參數、≤ 3 seeds、全階段新增 **GPU-device-hours ≤ 4**（含 encode、訓練、控制、重試）。
- **主模型採保守計數**：每一次 ViT forward（一張 240×240 影像經過 CLIP vision tower，**包含同一影像在不同 attention 介入下的 fork、smoke、parity 重編與失敗重試**）都計 1 次 encode；另記 GPU 秒數。不用 image 數隱藏 fork 成本。
- **預設每個子代理的 encode 配額為 0。** 只有主模型在任務中明確給予配額的代理可做 ViT forward，且不得超過配額。用 GPU 對既有 token 做 kNN／評分不算 encode，但要記 GPU 秒數並保持輕量。
- 每次 forward 都要在遠端 `~/core2612/S2_<代號>/ledger.jsonl` 與本機 `stage2/ledger/<代號>.jsonl` 追加一行：`{"agent","utc","purpose","n_forward","n_new_input_images","gpu_seconds","code_sha256","inputs_sha256"}`。

## 7. 交付與規則

1. 交付物只寫在 `research/core_synthesis_2026_12_02/stage2/agents/<你的代號>/`（程式、結果摘要 CSV、報告）。大型中間檔放遠端 `~/core2612/S2_<代號>/`，本機只帶回摘要與雜湊。
2. **不得** `git commit`／`push`／`merge`；不得修改 PR #99／#101／#103 的分支或 worktree、main 既有檔案、第一階段 `agents/` 下的既有檔案。
3. **不要再派生子代理**；需要協作時在報告中寫明，由主模型安排。
4. 報告用**繁體中文** Markdown；開頭 ≤ 15 行摘要。結論分級：**【事實】**（附檔案路徑、行號或數字來源）、**【推論】**、**【假說】**。負結果與反例照實報告。
5. 報告開頭註明你實際的執行模型／variant（工作代理應為 `openai/gpt-6-luna`，variant `xhigh`）；若不是，照實寫，不要默默降級。
   - 模型分工（Owner 2026-12-03 追加同意）：探索、實作、模擬、執行由 `openai/gpt-6-luna#xhigh` 負責；工作完成後，主模型可另派 `openai/gpt-6.2-sol#high` 做**獨立、唯讀**的審查（程式稽核、契約違反、統計與措辭過度）。審查意見由主模型依證據判決，不以多數決。
6. 程式要可重放：固定 seed、記錄輸入／輸出 sha256、套件版本；附最小測試。
