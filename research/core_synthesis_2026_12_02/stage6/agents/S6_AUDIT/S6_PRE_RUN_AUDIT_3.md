# Stage 6 第三次開跑前審查（小型差異複審）

**日期**：2026-12-10　**審查者**：獨立審查（唯讀）
**前次審查**：`S6_PRE_RUN_AUDIT_2.md`（FIX_BEFORE_RUN；中度 6、輕度 14）
**範圍**：`git diff 44486fc..19d8997` 在 `stage6/agents/S6_W0/` 的全部變動（`s6_runtime.py`、`launch_s6_kuo.sh`、`hydra_adapter.py`、`s6_scoring.py`、`s6_w3_scoring.py`、`run_s6_w1.py`、`run_s6_w1c.py`、`run_s6_w1_cross_backbones.py`、`run_s6_w3.py`、`run_w0_real.py`、`run_w0_gpu.sh`、`measure_s6_w3_memory.py`、新增與修改的測試、`S6_ANALYSIS_CONTRACT.md`、`S6_W0_REPORT.md`、`setup_s6_w3_lab_env.sh`），以及更新後的 `results/S6_W0_real_checks.json`、`results/S6_W3_memory_profile_650k.json`、`stage7/STAGE7_BRIEF.md` 的 lab 規則。
**未讀／未做**：任何 P5 結果、遠端內容（不 ssh）、不執行任何程式或測試。「遠端 54/54 通過」「HYDRA 煙霧測試通過」「650k 記憶體 6.38 GiB」都是引用報告與 JSON，我無法獨立重現。W0 JSON 我只核對了狀態、計數、雜湊與渲染裁切的技術診斷，沒有任何效果數字（`effect_metrics_computed=false`）。

## 摘要

| 等級 | 數量 | 說明 |
|---|---:|---|
| 嚴重 | 0 | |
| 中度 | 0 | M-A 至 M-F 全數已解決；M-A 仍有一個建議補的測試缺口（降為輕度 R1） |
| 輕度 | 8 | 見 §4（其中 R1–R4 為本次新增或殘留、值得在開跑前順手處理的建議） |

**整體判斷**：修正忠實、沒有引入依結果挑選的路徑。上次的必修項（銜接層測試、CUDA／CPU 對照、slot 鎖與 `free -g`、HYDRA 不得靜默略過、W0 補檢查實跑、PCW 容差、W3 的 LEFT／DENOISE 改為 k3）都已落實。Matrix Profile 在 65 萬點序列上的耗時，以 stumpy 官方基準推估是**幾十分鐘到一兩小時（單執行緒）**，不是阻礙。W3 在 kuo 上開跑前，建議先做一個短的計時預跑（§3）。

結論：**READY_TO_RUN**（W1、W1c［需先凍結 manifest］、跨骨幹探針可直接開跑；W3 建議先完成 §3 的預跑，不影響本判定）。

## 1. M-A～M-F 是否解決

| 項 | 判定 | 依據 |
|---|---|---|
| **M-A** 銜接層與 CUDA 計分路徑無測試 | **已解決（有殘留，見 R1）** | (1) CUDA／CPU 對照使用真實維度：`test_s6_device_parity.py:25–56`（225 patch × 896 維、`allowed` 遮罩、`keep` 遮罩、k3 與 x30，容差 1e-6）、`:58–72`（兩種裝置都要拒絕沒有合法參考的查詢）、`:74–110`（DENOISE 遮罩逐元素相等、W1c 視圖分數 CPU＝CUDA，768 維）。(2) 銜接層測試：`test_s6_runner_integration.py:90–161`（W1 兩趟流程、120 次錨點與 120 次計分呼叫、JSON 輸出）、`:163–211`（W1c 迴圈與 HYDRA 必要性）、`:213–283`（跨骨幹五個方法）、`:285–354`（`_score_method_group` 在 22×225×896 真實形狀的 CUDA 計分，並驗證 `sigma_seg`、PCW 比對）、`:357–438`（W1c `_score_group` 接上假編碼器與 CUDA 計分）、`:441–498`（跨骨幹 `_score_group`）。(3) 其他測試的 token 維度改為 896／768（`test_s6_scoring.py:23–27`、`test_s6_probe_backbones.py` 的 `(225, 896)`、`test_s6_w3_scoring.py` 的 896／768）。(4) 新增 CLIP 在跨骨幹與主要管線的錨點一致性測試（`test_s6_probe_backbones.py:23–50`，同時比對 PCW 狀態，容差 1e-10）。 |
| **M-B** slot 鎖、`free -g`、HYDRA 不得靜默略過 | **已解決** | `s6_runtime.py:13–86`：`kuo_gpu_slot_guard` 取 `gpu_slot0..5` 其中一個、寫 owner、檢查 `free -g` available ≥20 GiB，失敗時在 `finally` 釋放；W1（`run_s6_w1.py:728–733`）、W1c（`run_s6_w1c.py:431–436`）、跨骨幹（`run_s6_w1_cross_backbones.py:532–537`）都包在這個守衛裡；測試 `test_s6_runtime.py:19–61`（低記憶體釋放鎖、6 個 slot 全滿時失敗）。W3 沿用自己的 slot＋`free -g`（`run_s6_w3.py:357–400, 403–418, 541–544`）。HYDRA：`hydra_adapter.py:14–32` 在未設定、或官方檔案不齊（`HYDRA_loader.py`、`HYDRA_approx.py`、`HYDRA_exact.py`）時丟 `RuntimeError`／`FileNotFoundError`；W1c 在 `_run_unlocked` 開頭（`run_s6_w1c.py:378`）與每組開頭（`:182`）都檢查，W3 在 `run()` 開頭（`run_s6_w3.py:518`）與 `score_w3_feature_banks`（`s6_w3_scoring.py:370–378`）檢查；測試 `test_s6_runner_integration.py:209–211`、`test_s6_w3_scoring.py` 的 `test_w3_requires_a_hydra_source_before_any_scoring`。呼叫之後的例外才會被記為 INFEASIBLE 並附原因（`run_s6_w1c.py:316–366`；`s6_w3_scoring.py:503–540`），符合 A2.8「不可行就記錄原因」。啟動腳本 `launch_s6_kuo.sh:29–32` 對 W1c 要求 `HYDRA_REPO`。 |
| **M-C** lab 的 CPU／RSS 限制 | **已解決（規則已變更；W3 改在 kuo）** | Owner 取消 lab 使用量上限（`STAGE7_BRIEF.md`「使用量（2026-12-10 更新）」），固定執行緒與 12 GiB 上限已移除（`run_s6_w3.py` 刪除 `LAB_*` 常數與 `validate_lab_resource_snapshot`）。W3 整組指派在 kuo（`S6_ANALYSIS_CONTRACT.md` 執行段；`run_s6_w3.py:541–544`）：slot 鎖、`free -g`≥20、fraction 0.08、`NUMBA_NUM_THREADS` 預設 1。特徵庫改為分塊驗證（`s6_w3_scoring.py:52–58`，每 16 個視窗一檢）、逐骨幹用完即關閉 memmap（`:470–476, 506–511`）。實測 65 萬點合成序列：峰值 RSS 6.377 GiB、特徵庫 4.07 GiB、主機可用 118.6→118.5 GiB（`results/S6_W3_memory_profile_650k.json`；`measure_s6_w3_memory.py:44–160`，同樣包在 slot 鎖內）。若日後使用 lab，仍要求這份剖面並比對即時可用 RAM（`run_s6_w3.py:317–354`），不再有固定上限。 |
| **M-D** W0 補檢查未執行 | **已解決** | 更新後的 `results/S6_W0_real_checks.json`（`PASS_W0_TECHNICAL_CHECKS`；manifest SHA 與凍結值 `22713294…` 相符；`effect_metrics_computed=false`）：`w1a_q_target_pixels` PASS、40 組、欄位 [96,144)（`w0_checks.py:90–115`、`run_w0_real.py:244–261`）；`q_r_token_independence` 40 組皆通過，且每組 normal／weak 各有一筆以**實際編碼的乾淨 A 臂 token**擬合的 PCW 狀態指紋（22×225×896，共 80 筆；`run_w0_real.py:339–353`、`run_w0_gpu.sh` 的驗證條件）；`renderer_ylim_clipping` 為只報告的診斷。時間上：JSON（01:14）晚於 `w1_probes.py`（23:22），所以是用新的 R1／DF 建構檢查的。 |
| **M-E** PCW 跨兩趟比對 | **已解決** | `s6_scoring.py:28–52`：`compare_pcw_states` 對三個狀態分量取最大絕對差，容差 `PCW_STATE_ATOL=1e-6`，並回報雜湊與各分量差；`run_s6_w1.py:341–349` 以它取代雜湊逐位元相等，並另外保留「存檔狀態雜湊」檢查（`:350–354`）。`fixed_state_assertion` 改為接受**各臂實際使用的狀態**再各自雜湊（`s6_scoring.py:420–431`；`run_s6_w1.py:372–400`），有負向測試（`test_s6_scoring.py:44–51`：狀態偏移 2e-6 會失敗）與容差測試（`:55–63`）。 |
| **M-F** W3 LEFT／DENOISE 用 k3 | **已解決** | `s6_w3_scoring.py:453–476`：`left`、`denoise` 以 CLIP token、`statistic="k3"` 放入**共同契約 1**（`common_pipeline`）；原生契約不再有這兩個臂。`S6_ANALYSIS_CONTRACT.md` 已同步。 |

## 2. 輕度項處理情形（上次 L1–L14）

| 項 | 狀態 | 備註 |
|---|---|---|
| L1 per-arm 狀態雜湊 | **已解決** | 見 M-E。 |
| L2 讀出 parity 自洽 | **未變，已在報告揭露**（`S6_W0_REPORT.md`） | 仍是與重寫版比對的自洽檢查。 |
| L3 σ 未記錄 | **已解決** | `run_s6_w1.py:412–419`：每筆 W1a 記錄含 `sigma_seg` 與 `sigma_window`。 |
| L4 品質契約／raw-patch kNN | **未變**（刻意不改閘門） | |
| L5 MULTI 配額 | **已揭露**（報告列出 111／164 組與配額） | |
| L6 CLIP 兩條管線一致性 | **已解決（合成）** | `test_s6_probe_backbones.py:23–50`；真實分數比對留待開跑後。 |
| L7 LEFT 零參考視窗 | **未變，已在契約揭露**（`S6_ANALYSIS_CONTRACT.md`：前導視窗分數為 0 並計數） | 見 R3。 |
| L8、L9、L10 | **未變／待辦** | L10（W1c manifest 凍結）仍是開跑前的獨立步驟。 |
| L11 W3 的 CLEAR parity | **已解決** | `run_s6_w3.py:166–228, 603–620`：在 W3 所用主機、編碼前做 CLEAR 關閉＝標準編碼的逐位元檢查，失敗即中止，結果寫入輸出。 |
| L12 未用的 Stage 5 路徑與寫死常數 | **已解決** | `run_s6_w1.py` 移除 `STAGE5`；`p5_inputs` 改為文字說明。 |
| L13 隨機種子先平均、hub 未釘 | **已揭露，未變** | 契約已寫明；hub 仍載入 `main`（見 R4）。 |
| L14 主要指標與 `win_size` | **已揭露** | 契約：1% 候選召回為主、其餘為敏感度；`win_size=30` 有說明（`hydra_adapter.py:35–54`；契約）。 |

## 3. Matrix Profile 與長序列的執行時間

**現況**：W3 契約 2 的 raw 臂對每條序列的**整條**資料算一次 `stumpy.stump(z, m=64)`（`s6_w3_scoring.py:309–348`），HYDRA 與 VUS-PR 也各對整條序列算。30 條序列的長度為 2,264–650,000，其中 1 條 65 萬點、2 條 23.04 萬點，其餘不超過 4 萬點；Σn² ≈ 5.37×10¹¹，約為 65 萬點單條的 1.27 倍。stumpy 是精確的 O(n²) 演算法；65 萬點的記憶體只有 O(n)，不是問題。

**推估**（依據 stumpy 官方 README 的基準，m=50、隨機資料、2×Xeon E5-2650 v4 @2.2 GHz）：
- n=524,288：`STUMP.2`（2 核）25 分 35 秒；`STUMP.16`（16 核）3 分 57 秒。n=1,048,576：`STUMP.2` 1 小時 51 分。
- 以 n² 外推到 65 萬點：2 個舊核約 40 分鐘，約合 80 核·分鐘；m=64 對耗時影響很小。
- 現代核心通常快 2–3 倍，所以單條 65 萬點約 **25–40 核·分鐘**；30 條合計約 **35–50 核·分鐘**（舊核基準的上界約 100 核·分鐘）。
- kuo 上 `NUMBA_NUM_THREADS` 預設是 1（`run_s6_w3.py:542`，用 `setdefault`，所以事先 `export` 可覆蓋）：單執行緒總計約 **0.6–1.7 小時**；用 8 執行緒約 5–15 分鐘。
- 這是粗估：基準硬體與 kuo（ARM 架構的 GB10）不同，需實測確認。

**判斷**：**不構成阻礙**。W3 的 GPU 編碼本身約數十分鐘，MP 是同一量級。真正需要實測的是三個「從未在長序列上量過」的 CPU 工作：MP、HYDRA（官方只做過 120 點煙霧測試）、VUS-PR（固定 sw=100，對 65 萬點、每條序列約 20 組方法×契約）。

**建議（都不改變科學設計）**：
1. **在 kuo 上算，不要拆到 lab**（首選）。理由：W3 契約 2 的 raw 臂與視覺臂屬同一個比較，規則要求「同一比較不跨機器」；kuo 的耗時只有一兩小時，沒有必要承擔跨機器的複雜度。開跑前在 kuo 的環境 `export NUMBA_NUM_THREADS=4`（或 8；kuo 規則沒有 CPU 上限，但請 `nice` 並避開 Owner 的 vLLM）。MP 的輸出不依賴執行緒數（各執行緒只是分擔對角線，最後取最小值），所以改變執行緒數不影響結果。
2. **計時預跑（W3 開跑前）**：在 kuo 的實際環境中，先確認 `python -c "import stumpy, numba"` 成功（報告沒有說明 kuo venv 是否已安裝 stumpy；缺少時 W3 會在第一組評分時才失敗），再對合成序列量 n = 10 萬、23 萬，外推到 65 萬點；同時量 HYDRA 在 10 萬點上的耗時、`lab.vus_pr` 在 65 萬點上的耗時。若外推結果比上面的估計慢一個數量級以上，再考慮第二步。
3. **若一定要用 lab（例如為了 32 核）**：先用 3 條序列（建議 2,264 點、23.04 萬點各一條，另加一條中等長度）在 kuo 與 lab 各算一次 MP。注意兩者**不會逐位元相同**：stumpy 的核心用 `fastmath`，x86 與 ARM 的浮點運算順序與融合乘加不同，預期只差約 1e-9～1e-12；請以「最大絕對差 ≤ 1e-6、且 `argsort`／前 1% 排名相同」作判準，並把 MP 的主機與雜湊寫入輸出。通過後，等同把 MP 視為一個**與主機無關的 CPU 輸入檔**，其餘臂仍在 kuo。這比第 1 項麻煩，也更容易被批評為跨機器混算，所以不建議。
4. **stumpy 的 GPU 版（`gpu_stump`）**：基準中 GTX 1080 Ti 在 n=524,288 約 2 分鐘，確實快得多，但 (a) kuo 的 GB10（Blackwell）對 numba CUDA 的支援與雙精度效能未知；(b) lab 的 SSH 環境目前看不到 CUDA（報告：沒有 `nvidia-smi`）；(c) GPU 的運算順序又與 CPU 版不同。既然 CPU 版只要一兩小時，不值得為此引入第三種數值路徑。
5. **可選的運維優化**：目前 MP、HYDRA 都在 W3 主程序內、持有 GPU slot 的期間以 CPU 計算（每組一次）。若要禮讓 GPU 名額，可先在另一個只佔 CPU 的程序中把每組的 MP 與 HYDRA 存成檔案並記錄雜湊，W3 再讀取；演算法與輸出完全相同。這不是必要的。

## 4. 輕度項與建議

| 編號 | 說明 | 建議 |
|---|---|---|
| **R1** | 銜接層測試仍有大量 mock：`test_s6_runner_integration.py:90–161` 把 `_score_method_group`、`analyze_*`、`route_from_analyses` 都換掉，只驗證呼叫次數；真正執行 `_score_method_group` 的測試（`:285–354`）只含 A–D 四個臂，沒有 DF／DELETE／`A_X30`、W1b、DENOISE、CLEAR 分支，也沒有把輸出餵進 `analyze_w1a/b` 與 `route_from_analyses` 再做 `json.dumps(allow_nan=False)`。我逐行讀過這些分支，邏輯看起來正確，而且缺漏會以例外中止（例如缺少 DF 時 `analyze_w1a` 會報「missing W1a arms」）、發生在任何分析之前，不會產生錯誤結論。 | 開跑前補一個小測試：用 `_prepare_group` 的真實輸出（假 `draw`／假編碼器、22×225×896）跑完一組完整的 `_score_method_group`（`pcw_k3`、`denoise_pcw_k3`、含 W1b 適用與不適用），再接 `analyze_w1a`、`analyze_w1b`、`route_from_analyses` 與 JSON 序列化。成本低，且能把第一次真實執行的風險降到最小 |
| **R2** | W0 的渲染裁切診斷（只報告）顯示：W1a 的 Q1 目標在 76/80 筆被 ylim 裁切（+6σ 尖峰超出畫布，預期內），因此名目 +6σ 在像素上被截斷；W1b 有 23／160 個格子裁切 >10%，其中一組（`G3cc650798f69`，MULTI，通過品質契約，屬主要子集）的 W1b 窗幾乎整個在畫布外（遮罩臂最高 98%），原因是內容被減去的趨勢是 query 位置（t=1500…）而不是來源位置。這是渲染契約的後果，不是效果。 | 不要依結果刪除素材。**現在就把規則寫進分析契約**：「W1b 的敏感度分析，另報排除裁切比例 >50% 的組」，因為裁切比例是與效果無關的技術量，事前固定不屬結果依賴；Q 強度被畫布截斷這點寫進限制段 |
| **R3** | W3 的 LEFT 前導視窗（沒有合法左參考者）分數為 0 且被計入重疊平均（`s6_w3_scoring.py:123–161`），契約已揭露，但仍會系統性壓低序列開頭的 LEFT 分數。 | 報告 LEFT 時同時附「排除零參考視窗」版本，或改為 NaN 遮罩 |
| **R4** | 隨機 ViT 兩個種子先平均分數再算指標，仍未輸出各種子單獨的指標；DINO／DINOv2 以 `torch.hub` 的 `main` 載入，kuo 上有快取但未釘 commit（`profile_backbones.py:283–286`），報告也承認沒有 commit 資訊。 | 另存各種子單獨的 AP／VUS 作敏感度；記錄 hub 原始碼目錄的雜湊或 commit |
| **R5** | `compare_pcw_states` 的 1e-6 是絕對容差，施加在白化矩陣等狀態分量上；真實 token 的白化矩陣數值尺度未實測。失敗時會以明確訊息中止，不會靜默通過。 | 開跑後若在第一組中止，先看訊息中的實測最大差與各分量差再決定；不要在看到任何分數後才調整容差。也可在 W0 的 80 筆指紋中，先對任一組做兩次獨立編碼的比對來預知量級 |
| **R6** | W1c 的 HYDRA 在每組評分**之後**才呼叫，若 HYDRA 對所有組都丟例外，結果是 24 筆 INFEASIBLE（計畫允許並要求記原因）；`HYDRA_REPO` 在 W3 的啟動沒有包裝腳本（`launch_s6_kuo.sh` 只有 w1／w1c／cross）。 | W3 啟動時手動 `export HYDRA_REPO`，或把 w3 加入啟動腳本；開跑後檢查 `hydra_status_counts` |
| **R7** | 報告末段「Review gate」仍寫著要審查 lab 資源防護與「No commit was made」，與現況（W3 在 kuo、已有 commit）不一致。 | 更新文字，避免誤導 |
| **R8** | W1c manifest 仍未凍結（L10）：`prepare_w1c_materials.py` 拒絕覆寫已凍結檔，但沒有記錄 SHA 的步驟。 | 凍結後把 manifest 的 SHA-256 寫入 commit 說明，再執行 `run_s6_w1c.py` |

## 5. 是否引入新問題、有無依結果挑選的路徑

- **依結果挑選**：沒有。新增的分支都是資源性或前置性的：HYDRA 必要、slot／記憶體守衛、lab 剖面檢查、CLEAR parity、PCW 容差。W3 的 LEFT／DENOISE 只是搬到契約 1，對比清單仍然固定（`paired_w3_comparisons` 的比較器與指標不變）。`route_*`、`analyze_*` 沒有改動。
- **CLEAR 與 PCW 容差失敗時的行為**：都是中止，不是改走別的路徑；中止發生在任何分析之前。
- **HYDRA**：只有「呼叫後例外」才會記為不可行，且附例外類型與訊息；未設定或檔案不齊會在計分前中止。
- **slot 鎖的語意**：`kuo_gpu_slot_guard` 的 `finally` 會無條件 `rmdir`，若程序被 SIGKILL 會留下過期鎖，需要人工清理，這與先前 W0 腳本的行為一致。
- **規則遵守**：W3 整組在 kuo、不混算；沒有使用 lab；lab 路徑保留但要求 650k 剖面與即時 RAM 餘裕，且不終止或干擾他人程序（只讀 `nvidia-smi` 與記憶體）。符合 `STAGE7_BRIEF.md` 現行規則。
- **P5**：Stage 6 的 `.py`／`.sh` 仍沒有任何對 P5 結果、模型、EGR 的引用；W1 的 `METHODS` 只有三個零樣本方法。

## 6. 開跑建議順序

1. 補 R1 的端到端小測試（建議，不阻擋）。
2. 凍結 W1c manifest 並記錄 SHA（R8）；設定 `HYDRA_REPO`。
3. 用 `launch_s6_kuo.sh` 依序啟動 W1、跨骨幹、W1c（各自取 slot）。
4. W3：先做 §3 第 2 點的計時預跑與 `import stumpy` 檢查，再決定 `NUMBA_NUM_THREADS`，於 kuo 整組執行。

READY_TO_RUN
