# Stage 6 第二次開跑前審查（S6-A2／S6-A3 實作）

**日期**：2026-12-10　**審查者**：獨立審查（唯讀；不同於實作代理）
**前次審查**：`S6_PRE_RUN_AUDIT.md`（FIX_BEFORE_RUN；嚴重 2、中度 8、輕度 9）
**範圍**：`stage6/STAGE6_PLAN_DRAFT.md`（含 S6-A2、S6-A3）、`stage6/agents/S6_W0/` 的 `s6_scoring.py`、`s6_analysis.py`、`s6_evaluation.py`、`s6_w1c_scoring.py`、`s6_w3_scoring.py`、`s6_probe_backbones.py`、`run_s6_w1.py`、`run_s6_w1c.py`、`run_s6_w3.py`、`run_s6_w1_cross_backbones.py`、`prepare_w1c_materials.py`、`w1_probes.py`（變動處）、`w0_checks.py`、`run_w0_real.py`、`clearclip.py`、`hydra_adapter.py`、`setup_s6_w3_lab_env.sh`、`S6_ANALYSIS_CONTRACT.md`、`S6_W0_REPORT.md`、全部 `test_*.py`；以及 `stage7/STAGE7_BRIEF.md`、`rr_features.py`（PCW 擬合對照）、`i96_core.py`／`s2_fork_encoder.py`（編碼路徑對照）。
**未讀／未做**：任何 P5 結果、遠端內容（不 ssh）、不執行任何程式或測試。「遠端 40/40 通過」是引用 W0 報告（`S6_W0_REPORT.md:210`），我無法獨立驗證。`results/*.json` 只在上次核對過狀態欄位，這次未再讀；沒有看到任何效果數字。

## 摘要

| 等級 | 數量 | 說明 |
|---|---:|---|
| 嚴重 | 0 | 上次的兩項嚴重（計分管線不存在、ε_M 來源）都已解決 |
| 中度 | 6 | M-A 真實執行的銜接程式與 CUDA 計分路徑完全沒有測試；M-B W1／W1c／跨骨幹缺少 kuo 規則的啟動防護，且 HYDRA 未設定時靜默變成「不可行」；M-C lab 上的 W3 有 CPU（numba）與 RSS 風險；M-D A2.9 的 W0 補檢查尚未執行；M-E 跨兩趟的 PCW 雜湊嚴格相等，可能因批次組成不同而誤中止；M-F W3 的 LEFT／DENOISE 用 x30，與 S6-A1 的 k3 命名不符 |
| 輕度 | 14 | 見 §4 |

**整體判斷**：上次指出的設計偏離基本都已按 S6-A2／A3 修正，主要對比與分流為**固定列出**，沒有依結果選擇的路徑，交集檢定、Holm、ε_M 的實作正確。剩下的問題幾乎都是**機械性與運維性**，不涉及研究問題或主要判準。但真實執行用的銜接程式（約 1,700 行）與 CUDA 計分路徑**沒有任何測試**，這是第一次開跑就會暴露的風險，所以我仍給 `FIX_BEFORE_RUN`，並把必修項限縮在下面 §5 的五項，修完後只需對差異做小型複審。

## 1. 上次各項是否解決

### 嚴重

| 項 | 狀態 | 依據 |
|---|---|---|
| S1 計分與分析管線不存在 | **已實作；銜接層未測（見 M-A）** | `s6_scoring.py`（PCW、k3／x30、錨點、去重編碼）、`s6_analysis.py`（z、ε、bootstrap、交集、Holm、分流、W3）、`run_s6_w1.py`、`run_s6_w1c.py`、`run_s6_w3.py`、`run_s6_w1_cross_backbones.py`。目標分數位置已凍結：W1a [105,135)（`s6_analysis.py:21`）、W1b [108,132)（:22）；錨點槽位與計分見 `s6_scoring.py:343–388`；bootstrap 單位＝來源組、10,000 次、種子 20261216、雙尾 95% CI（`s6_analysis.py:16–19, 200–246`）。 |
| S2 ε_M 來源 | **已解決（S6-A2 第 1 點）** | `fit_method_scale_floor`（`s6_analysis.py:88–157`）只接受**原始 A 臂錨點分數**（11 個／組、40 組、各方法獨立），取 IQR 的線性內插第 10 百分位（:130）。`run_s6_w1.py:565–615` 的第一趟只計算乾淨錨點並凍結 ε_M，之後第二趟（:617–649）才計分介入臂。沒有任何程式讀 P5 結果（我搜尋 stage6 全部 `.py`／`.sh`，無 `S5_P5/results`、EGR、OOF 字樣；`run_s6_w1.py:23, 26–28` 把 Stage 5 目錄放進 `sys.path`，但沒有 import，見 L12）。每個表徵／種子的 ε 在跨骨幹腳本中各自計算（`run_s6_w1_cross_backbones.py:436–439`）。 |

### 中度

| 項 | 狀態 | 依據 |
|---|---|---|
| M1 LEFT-k3 在 W1 上等同 PCW-k3 | **已解決（A2.2）** | `run_s6_w1.py:63`：`METHODS = (pcw_k3, denoise_pcw_k3, clear_pcw_k3)`，沒有 LEFT；LEFT 只在 W1c（`s6_w1c_scoring.py:36–50`、`prepare_w1c_materials.py:117–126`）與 W3（`s6_w3_scoring.py:439–464`）。 |
| M2 DF 與 R1 不匹配 | **已解決（A2.3）** | `w1_probes.py:126–131`：T-weak 的 R1 為加法注入 `amp·(pattern+σ)`；`:137–155` DF 使用同槽的 `amp` 與 `shift`，同一個迴圈建構（:184–199）；T-normal 的 R1 維持「替換」（:121–125）；DF 只為 T-weak 建構（:194–199），分析端也只在 weak 計算 `df_minus_r1`（`s6_analysis.py:367–372`）。 |
| M3 W3 取整條序列 | **已解決（A2.4），衍生風險見 M-C** | `prepare_materials.py` 的 manifest 不變（SHA 仍為 `22713294…`）；`run_s6_w3.py:515` 用 `fixed_view_starts`（stride 60＋終端視窗）；無正例／無負例的序列在編碼前排除並計數（:507–514；`s6_evaluation.py:65–74`）。 |
| M4 分流表不完整 | **已解決（A2.5）；邊角見 L9** | `s6_analysis.py:687–783`：Q 的三項、R 的兩項**以固定字典列出**（:692–700）；單尾 p 取最大（:289）；兩路徑 Holm（:650–661）；`route_stage6`（:727–783）逐列對應 A2.5 的四列表。 |
| M5 W1c 素材未凍結 | **已解決（程式）；尚未實際凍結** | `prepare_w1c_materials.py:53–238`（24 個 MULTI 組、全部標註事件、stride-60 覆蓋視窗、種子 20261215＋每組每事件的衍生種子 :168–173、LEFT 專用池 :117–152）；拒絕覆寫已凍結檔案（:302–305）。這個腳本還沒跑，所以 manifest 尚不存在（見 L10）。 |
| M6 CLEAR／DENOISE／HYDRA 整合 | **大部分解決** | CLEAR：`clearclip.py:32–86` 新增 `clear_last`；`run_s6_w1.py:500–537, 583–587` 在開頭做「關閉修改＝標準編碼」的逐位元 parity，失敗即中止；各方法自行擬合 PCW（`run_s6_w1.py:297, :594–608`；W1c 的 CLEAR 用自己的乾淨 token，`run_s6_w1c.py:219–224`）。DENOISE：吃 PCW 後 token，且排除同視窗 patch（`w1_probes.py:477–555`）。HYDRA：`hydra_adapter.py:14–43` 只傳必填的 `win_size`，其餘用官方預設；W1c／W3 會呼叫（`run_s6_w1c.py:320–368`、`s6_w3_scoring.py:490–525`），**但未設定時靜默記為不可行**（M-B）。CLEAR parity 只在 W1 執行器跑，W1c／W3（含 lab）沒有（L11）。 |
| M7 Q0/Q1 像素與裁切 | **程式已加，尚未執行（M-D）** | `w0_checks.py:90–115`（目標欄 [96,144) 像素逐位元）、`:118–141`（裁切比例，只報告不篩選）、`run_w0_real.py:212–261`。 |
| M8 PCW 固定只是常數 | **部分解決** | 狀態雜湊 `s6_scoring.py:17–23`；第二趟重新由乾淨 token 擬合並與第一趟的雜湊比對（`run_s6_w1.py:339–346`）；但逐臂的 `fixed_state_check` 是把**同一個** `state_sha256(state)` 指派給每個臂再比對（:371、:394；`s6_scoring.py:391–398`），等於永遠通過（L1）。真正的保證來自「所有臂都用同一個 `state` 物件」的構造，這是合理的，只是這個檢查不具資訊量；W0 報告也已誠實改成 NOT_MEASURED（`run_w0_real.py:341–343`）。 |

### 輕度

| 項 | 狀態 |
|---|---|
| L1 讀出 parity 只是自洽 | **未變**（`w0_checks.py:144–224` 仍用重寫的參考實作；見 L2）。 |
| L2 σ 定義 | **未變**（`w1_probes.py:168` 仍是整段 σ；結果檔也沒有記錄 σ）。 |
| L3 品質契約範圍 | **未變**，仍與計畫字面一致（`w1_probes.py:381–405`）。 |
| L4 raw-patch kNN | **未變**（k=1、全域 z）。 |
| L5 MULTI 配額與丟棄數 | **未變**。 |
| L6 LEFT 少於 3 個參考 | **部分解決**：W1c 為 `k=min(3,c)`、0 個回報 NOT_APPLICABLE（`s6_w1c_scoring.py:84–95`）；W3 的 0 參考視窗被計數但分數留 0（L8）。 |
| L7 token 檢查近乎同義反覆 | **已解決**：`encode_unique_images` 以影像雜湊去重、每張唯一影像只編碼一次、全部臂共用同一份 token（`s6_scoring.py:66–100`）。 |
| L8 種子重用／hub 未釘 | **未變**，lab 上還要從 GitHub 下載 `main`（L13）。 |
| L9 E1-A 名單命名 | **未變**。 |

## 2. S6-A2 逐點核對

| # | 條文 | 判定 | 依據 |
|---|---|---|---|
| 1 | ε_M＝各方法在 40 組 A 臂錨點 IQR 的第 10 百分位，不依賴 P5 | **符合** | 見 §1 S2。注意錨點與 IQR 用 [105,135) 區間（`s6_analysis.py:21`；`run_s6_w1.py:305–311`）。 |
| 2 | LEFT-k3 不用於 W1，只在 W1c 與 W3 | **符合（W3 的 k3／x30 見 M-F）** | 見 §1 M1。 |
| 3 | DF 與 R1 建構一致；T-normal 的 R1 維持替換 | **符合** | 見 §1 M2。 |
| 4 | W3 額外 30 組取整條序列；無正例／負例的排除並計數 | **符合** | `run_s6_w3.py:472–474, 507–514`；`s6_evaluation.py:65–74, 129–182`（`excluded_groups` 逐一列出）。 |
| 5 | 分流表補全；雙尾 95% CI；交集用單尾 p 的最大值；兩路徑 Holm α=.05 | **符合** | `bootstrap_mean`（`s6_analysis.py:200–246`：單尾 p 為 `(尾部計數+1)/(B+1)`）；`_intersection` 的 `max(component_p.values())`（:289）；`_component_pass` 要求 CI 在正確一側**且** |估計| ≥ .25（:266–276）；Holm 只作用於 Q、R 兩個交集 p（:650–661），數值核對：`{.01,.04,.8}→{.03,.08,.8}` 正確（`holm_adjust` :249–263，測試 :192–195）。q3＝逐組 `c_ctx − c_ctx_mask`（:534）。 |
| 6 | W1c 素材凍結 | **符合（程式）／尚未執行** | 見 §1 M5。操作 (i)：每個覆蓋視窗各算一次分數並依 `contains_other_event` 分組（`run_s6_w1c.py:235–274`；`s6_evaluation.py:246–257`）。操作 (ii)：「最近 5 個」＝依起點距離，種子 20261215，兩種替換，不足 5 個即不可用而非補足（`prepare_w1c_materials.py:153–158`；`s6_w1c_scoring.py:98–115`）。 |
| 7 | CLEAR：PCW 用 CLEAR 自己的 token 重擬合；先通過 parity | **符合（W1）／W1c、W3 缺 parity（L11）** | 見 §1 M6。 |
| 8 | HYDRA：W3 與 W1c 必須實際呼叫；不可行要記原因 | **部分** | 呼叫路徑存在，例外會被記錄原因（`run_s6_w1c.py:363–368`；`s6_w3_scoring.py:503–508`）。但 `--hydra-repo`／`HYDRA_REPO` 未設定時，預設結果是 `INFEASIBLE: HYDRA_REPO was not configured`（`run_s6_w1c.py:312–319`、`s6_w3_scoring.py:490–493`），不會中止，也沒有啟動腳本會設定它，這會讓「必須呼叫」靜默失效（M-B）。 |
| 9 | W0 補檢查：目標欄像素、ylim 裁切、PCW 雜湊實測 | **程式已加；未執行（M-D）** | `S6_W0_REPORT.md:105–108` 自述「code-only；現有 JSON 在這些補充之前產生」。 |
| 10 | 計分與分析管線寫完後再經審查 | **本次審查** | |

## 3. S6-A3 逐點核對

| # | 條文 | 判定 | 依據 |
|---|---|---|---|
| 1 | 契約 1＝相同的零樣本管線（W240、stride 60、R=400、合法參考 \|Δstart\|≥240、PCW-k3、P-only），只換 token 來源；不採用轉導式共同 head | **符合** | `s6_w3_scoring.py:25–38, 88–169, 398–405`；合法參考規則 :137–139；各表徵各自擬合 PCW（:117）。 |
| 2 | raw 在契約 1：每 16 點欄＝16 個 z 值＋4 形態（振幅、平均斜率、\|二階差分\|平均、過零次數）＋4 個 FFT 幅值＝24 維、1×15 網格；欄分數展開到 16 點再重疊平均；1D encoder 不含 | **符合** | `s6_w3_scoring.py:172–215`（z 值、`[amp, mean diff, mean\|d²\|, zero crossings]`、`rfft(z)[1:5]`）、`:218–282`（PCW-k3、`np.repeat(grid,16)`、`stitch_window_points`）。振幅與斜率用未標準化的原始單位（z 值只在 16 個原始值部分），PCW 會對各維度重新縮放，可接受（L14）。 |
| 3 | 契約 2：視覺＝PCW-x30＋P-only（各自擬合）；raw＝stumpy MP m=64；HYDRA＝官方預設 | **符合** | `s6_w3_scoring.py:406–413`（x30）、`:309–348`（全序列 z 標準化後 `stumpy.stump`，各子序列距離平均到 64 點支援）、`hydra_adapter.py:35`（只給 `win_size`；數值 30 的來源未說明，L14）。 |
| 4 | W1a／W1b 探針的跨骨幹計分（CLIP、DINO v1、隨機 ViT×2、raw），Δ_Q、Δ_R、I、C_ctx、C_ctx_mask，各表徵各自 ε_M，描述性，不進分流 | **符合** | `run_s6_w1_cross_backbones.py:46–52`（五個方法，兩個隨機種子**各自**報告）、`:374–375`（只允許 kuo）、`:436–439`（各自 ε）、`:480–508`（只有均值，沒有 CI 或分流）；`s6_probe_backbones.py:139–212`。CLIP 在此重新實作了一次 PCW-k3 路徑（與 `run_s6_w1.py` 的 `pcw_k3` 是兩套程式），建議開跑後比對兩者的 CLIP 結果（L6）。 |
| 5 | PyTorch 相依測試須在遠端通過 | **自述通過，無法驗證** | `S6_W0_REPORT.md:210`：「remote 40/40 passed」。但這 4 個測試只涵蓋 CLEAR 與 DINO 的形狀（`test_w1_probes.py:241–390`），**不涵蓋實際計分用的 CUDA 路徑**（M-A）。 |
| 6 | W3 整組比較在同一台機器、不混算；lab 資源限制 | **大致符合；有缺口（M-C）** | 見 §4.3。 |

## 4. 特別檢查

### 4.1 主要對比是否固定列出、有無依結果挑選的路徑 → **符合**

- W1a／W1b 的估計量名稱固定：`delta_q`（greater）、`delta_r`（less）、`interaction`（two-sided）、`delete_x30`、`df_minus_r1`（只有 weak）、`c_ctx`（greater）、`c_ctx_mask`（two-sided）、`c_ctx_minus_mask`（greater）（`s6_analysis.py:392–438, 563–624`）。
- 分流用的五個分量是寫死的字典（`s6_analysis.py:692–706`），只有 `pcw_k3` 產生路由，其餘方法一律 `DESCRIPTIVE_ONLY_NO_ROUTING`（`run_s6_w1.py:671–680`）。
- W3 的比較器固定為 `("dino","random_vit","raw")`（`s6_analysis.py:942`）、契約固定兩種、骨幹主要方法固定四個（`s6_evaluation.py:14–18`）；`run_s6_w3.py:496–502` 的 `paired` 同樣固定。
- 局部偵測器：對 manifest 中出現的**全部**特徵逐一報告（`s6_analysis.py:587–623`），沒有取最大／最佳。
- 我用關鍵字（argmax、best、top、select 等）搜尋所有新程式，沒有找到任何以結果為依據的選擇。
- 唯一的結果依賴分支是分流規則本身（計畫規定）與 `quality_pass` 子集（label-free、與效果無關）。

### 4.2 交集檢定與 Holm → **符合**
見 §2 第 5 點。補充兩個邊角（L9）：三項皆成立但 Holm 未通過時，結果落入通用的 `NARROW_ANTI_HALO_W2_Q`；W1b 的 q2 CI 含 0 並含 +0.25 但不含 −0.25 時，不會被標成「證據不足」（因為程式要求兩端同時越過 ±.25，`s6_analysis.py:709–712`），也會落到通用分支。兩者都不影響 FULL／NO 的判定。

### 4.3 ε_M 只用 A 臂錨點 → **符合**
`fit_method_scale_floor` 的介面只收 `{group: 11 個錨點分數}`（`s6_analysis.py:88–118`），錨點由乾淨參考視窗（槽 0,2,3,4,6,15,16,18,19,20,21）互相計分得到（`s6_scoring.py:343–388`：每個錨點只用與它相距 ≥240 的其他乾淨視窗，k＝min(3,c)），完全不碰介入臂。第一趟結束、ε_M 凍結後才開始計分介入臂（`run_s6_w1.py:610–649`）。

### 4.4 合成測試是否使用真實的資料形狀 → **部分**
- 符合：patch 網格 225、參考 22 個且起點為 60 的倍數（`test_s6_scoring.py:22–27, 88–98`）、W3 視窗 26 個、raw token `[26,15,24]`（`test_s6_w3_scoring.py:129–154`）、1,740 點與 240 視窗、W1c 的 10,000 點多事件序列（`test_w1c_materials.py`）、錨點槽位與計數 11／40 組（`test_s6_analysis.py:21–32`）、W1a 七個臂與 DF 只在 weak。
- 不足：(a) token 維度只有 7–12，不是 896／768（PCW 的白化、`eigh` 在真實維度上的耗時與記憶體沒有被演練）；(b) **沒有任何測試 import `run_s6_w1.py`、`run_s6_w1c.py`、`run_s6_w1_cross_backbones.py`**（我 grep 過全部 `test_*.py`），也就是真實計分的銜接層沒有用假編碼器跑過一次；(c) 所有計分測試都走 `device="cpu"` 的 numpy 路徑，真實執行卻全部走 `device="cuda"` 的 `_torch_patch_grid`（`s6_scoring.py:235–286`）與 DENOISE 的 GPU 分支（`w1_probes.py:516–546`），這兩條沒有任何測試，也沒有與 numpy 路徑的對照。我讀過這兩段，邏輯看起來與 numpy 版一致（遮罩維度、`kthvalue`／排序、x30 的 `rank`），但這是未驗證的路徑。

### 4.5 lab 的使用是否遵守 `STAGE7_BRIEF.md` → **大部分符合，W3 在 lab 上有兩個缺口**
| 規則 | 判定 | 依據 |
|---|---|---|
| W3 整組在同一台機器；不混算 | **符合** | `--host kuo|lab`（`run_s6_w3.py:671–681`）；輸出目錄的 host manifest 拒絕混用（:191–219；測試 `test_s6_w3_scoring.py:114–127`）；W1／W1c 不提供 lab，跨骨幹探針硬性限定 kuo（`run_s6_w1_cross_backbones.py:374–375, :536`）；需要逐位對齊的工作留在 kuo。 |
| 啟動前 GPU 可用 ≥16 GB、使用率不是滿載 | **符合（偏弱）** | 三次取樣（間隔 3 秒）取最小可用量與最大使用率，使用率 ≥95% 拒絕（:234–261）。「長時間滿載」只用 6 秒窗口判斷。 |
| 每程序 `set_per_process_memory_fraction(0.25)` | **符合** | :454（lab 分支不呼叫會覆寫成 0.08 的 `lab.enc()`，:475–480）。 |
| 同時最多 2 個 GPU 程序 | **部分** | 以專屬鎖 `~/HDD/locks/s6_w3_lab.lock` 保證 S6 只有 1 個（:270–278），但沒有偵測 Stage 7 等其他自家程序，總數可能超過 2。 |
| 主機記憶體合計 ≤12 GB | **有風險（M-C）** | 只檢查本程序 RSS（:222–231, 264–267）。 |
| CPU ≤16 核 | **有缺口（M-C）** | `torch.set_num_threads(16)`、`threadpoolctl(16)`（:437–451），但 **`NUMBA_NUM_THREADS` 沒有設定**（`setup_s6_w3_lab_env.sh:35` 只匯出 OMP／MKL／OPENBLAS）。W3 契約 2 的 `stumpy.stump` 使用 numba 平行，預設會用 lab 的全部 32 核。 |
| 專用環境、不動既有環境 | **符合** | `setup_s6_w3_lab_env.sh:6`：`~/HDD/envs/s6-w3`；尚未執行。 |
| 每次使用記入 ledger（主機欄 `lab`） | **符合** | `run_s6_w3.py:143–158`。 |
| kuo 規則（slot 鎖、`free -g` ≥20、fraction 0.08） | **W3 符合；W1／W1c／跨骨幹沒有防護** | W3：`:280–292, 316–331, 457`。其餘三個執行器靠 `lab.enc()` 內建的 0.08，但沒有 slot 鎖與 `free -g` 檢查，也沒有啟動腳本（M-B）。 |

### 4.6 W1 中需要 P5 模型的臂是否仍不執行 → **符合**
`METHODS` 只有三個零樣本方法（`run_s6_w1.py:63`）；stage6 全部 `.py`／`.sh` 沒有 EGR、OOF、P5 模型載入或 P5 結果路徑。

## 5. 發現與建議

### 中度（M-A 至 M-F）

| 編號 | 計畫條文 | 實作行為 | 影響 | 建議（類別） |
|---|---|---|---|---|
| **M-A** | S6-A2 第 10 點：計分與分析管線需在審查後才可執行；合成測試應使用真實形狀 | 真實執行的銜接層（`run_s6_w1.py` 的 `_prepare_group`／`_score_method_group`／`run`、`run_s6_w1c.py`、`run_s6_w1_cross_backbones.py`）沒有任何測試；`_torch_patch_grid` 與 GPU 版 DENOISE 沒有測試，也沒有與 numpy 路徑的對照 | 第一次真實執行就是這些程式的第一次執行。多數錯誤會以例外中止（fail-closed），但 GPU 路徑若有細微錯誤會**靜默**影響所有分數 | **實作修正（必修）**：(1) 加一個 CPU 與 `_torch_patch_grid(device="cpu")`（及 DENOISE 的 torch 分支）逐元素比對的測試，含 k3、x30、keep 遮罩、不合法參考；(2) 用假編碼器＋合成序列把 `run_s6_w1._score_method_group` 與 `run` 跑一遍（40 組可縮小，但 22 參考／225 patch／D≥數百不要縮），驗證 JSON 可序列化（`allow_nan=False`）與路由可執行；W1c 與跨骨幹各一個同類測試；(3) 在遠端執行並貼出結果 |
| **M-B** | A2.8「W3 與 W1c 的描述性臂必須實際呼叫 HYDRA」；Stage 5／7 的 kuo 運算規則 | `HYDRA_REPO` 未設定時結果為 INFEASIBLE 並繼續（`run_s6_w1c.py:312–319`、`s6_w3_scoring.py:490–493`）；W1、W1c、跨骨幹沒有 slot 鎖／`free -g` 檢查，也沒有啟動腳本 | 可能在沒有 HYDRA、也沒有遵守名額規則的情況下跑完，事後才發現 | **實作修正（必修）**：提供啟動腳本（仿 `run_w0_gpu.sh`：slot 鎖、`free -g`≥20、`S4LAB_*`、`HYDRA_REPO`），並在 W1c／W3 的執行器中，在 HYDRA 預期可用的主機上將「未設定」視為錯誤（或需要明確旗標 `--no-hydra` 並記錄理由）；先在小序列上做一次 HYDRA 煙霧測試。HYDRA 的 `win_size=30` 來源請在報告中說明（L14） |
| **M-C** | Stage 7 規則：lab 的 CPU ≤16 核、主機記憶體 ≤12 GB；A2.4 整條序列 | (1) `NUMBA_NUM_THREADS` 未限制，`stumpy` 會用滿 lab 核心。(2) W3 特徵庫以 float16 memmap 儲存，最長序列（65 萬點）約 10,800 個視窗，單一骨幹約 4.3 GB；六個骨幹的 memmap 同時保留（`run_s6_w3.py:519–533, 541`），而 `_validate_starts` 對整個 memmap 做 `np.isfinite`（`s6_w3_scoring.py:52`）。檔案映射的頁面會計入 RSS，`_check_lab_process_memory`（12 GiB，:264–267、:135–136）很可能在該序列上觸發而中止 | 違反借用規則（CPU）；或在 lab 上跑到最長序列時失敗，需整組重跑 | **實作修正（若要用 lab 則必修）**：在 `setup` 與 `run` 中於 import numba 之前設 `NUMBA_NUM_THREADS=16`（`run_s6_w3.py` 的 `run()` 內設環境變數已經太晚，因為 numpy／numba 在檔頭已匯入，需放在檔案最上方或啟動腳本）；對大序列改為分塊讀取、逐骨幹處理後釋放映射，或在合成的大序列上實測 RSS。若不想處理，最簡單的替代是**整組 W3 改在 kuo 上跑**（規則允許，且 kuo 沒有 12 GB 限制，但要遵守 slot 與 `free -g`）。另外 lab 上的 DINO 會從 GitHub 下載未釘版本的 `main`（L13） |
| **M-D** | A2.9 W0 補檢查 | 新程式未執行；現有 `S6_W0_real_checks.json` 在這些補充與 `build_w1a` 變更之前產生（`S6_W0_REPORT.md:105–108`） | Q0／Q1 目標欄像素是否逐位元相同、ylim 裁切比例仍未知；W1a 的 token 獨立性也是用舊的建構器檢查的 | **實作修正（必修）**：以更新後的 `run_w0_real.py --encode-token-contract` 在 kuo 重跑，要求 `w1a_q_target_pixels` 為 PASS 才能開跑 W1；裁切比例只報告。此步驟與效果無關 |
| **M-E** | PCW 統計量固定且可實測 | 第二趟以 22 張乾淨參考重新編碼並要求狀態雜湊與第一趟**逐位元相同**（`run_s6_w1.py:339–344`）。兩趟的批次組成不同（第一趟 22 張，第二趟是去重後約 90 張，批次邊界位移），GPU 批次大小改變時逐位元結果不保證相同 | 可能在第一組就以「PCW state changed between passes」誤中止，浪費第一趟的計算（不影響科學結論，但會導致臨時改規則） | **實作修正**：第一趟保存乾淨參考 token 並在第二趟直接重用；或改為 `allclose` 並同時比對狀態雜湊以外的容差。順便把 `fixed_state_check` 改成比對各臂**實際使用**的 state 物件（L1） |
| **M-F** | S6-A1：LEFT-k3、DENOISE-k3「其餘同 PCW-k3」；A3 契約 2 為 x30 | W3 中的 `left`、`denoise` 用 **x30**，且只用 CLIP、只在原生契約（`s6_w3_scoring.py:439–464`）；W1c 才是 k3 | 命名與統計量不一致，結果難以對照計畫 | **實作修正或澄清**：將輸出標籤改成 `left_x30`／`denoise_x30`，或在契約 1（k3）也各算一次；在 `S6_ANALYSIS_CONTRACT.md` 寫明 |

### 輕度（L1–L14）

| 編號 | 說明 | 建議 |
|---|---|---|
| L1 | `fixed_state_assertion` 與 `run_s6_w1.py:371, 394` 把同一個雜湊指派給每個臂再比對，永遠通過（`s6_scoring.py:391–398`）。 | 見 M-E；並把測試 `test_s6_scoring.py:43–45` 改成能失敗的版本 |
| L2 | 讀出 parity 仍是與同一作者的重寫自洽；LMP 仍是三個隨機格網的平均（`w0_checks.py:144–224`）。 | 報告中稱「自洽檢查」，或用 Stage 4 的既有輸出比對 |
| L3 | σ（1σ、6σ）用整段標準差，結果檔沒有記錄 σ（`w1_probes.py:168`；`run_s6_w1.py` 無相關欄位）。 | 在每組記錄中加 σ_seg 與視窗 σ |
| L4 | 品質契約只看拼接外緣兩個跳躍（`w1_probes.py:381–405`）；raw-patch kNN 為 k=1、全域 z。 | 報告中寫明；不改閘門（改了會變動 24 組子集） |
| L5 | MULTI 為比例配置（WSD 15／24，七個族為 0），稽核檔未記被剔除的組數。 | 在報告的限制段寫明 |
| L6 | 跨骨幹路徑對 CLIP 重新實作 PCW-k3；與主要路徑可能分歧。 | 開跑後比對 CLIP 兩邊的分數（同表徵、同 ε_M），不應有實質差異 |
| L7 | W3 的 0 參考視窗（LEFT 的最前 4 個視窗）分數為 0 並參與重疊平均（`s6_w3_scoring.py:123, 140–161`），只是被計數。 | 改成 NaN 遮罩並從重疊平均中排除，或在報告中說明這個偏差 |
| L8 | 種子重用：20261213／20261214 同時用於抽樣、隨機 ViT、HYDRA 預設（已移除）等，不同產生器，無實質影響。 | 說明即可 |
| L9 | 分流邊角：三項成立但 Holm 未過、q2 的 CI 含 0 並含 +0.25 但不含 −0.25，都落入通用 `NARROW_ANTI_HALO_W2_Q`；`route_from_analyses` 在 W1b 主要子集為空時由執行器改回報 `W1B_NOT_ESTIMABLE`（`run_s6_w1.py:673–678`）。 | 在契約文件補一句 |
| L10 | W1c manifest 尚未凍結；腳本只在輸出裡寫 `status` 字串。 | 凍結後把 manifest 的 SHA-256 寫入 commit 說明，再開跑 |
| L11 | CLEAR parity 只在 W1 執行器跑一次（kuo），W1c 與 W3（尤其 lab）沒有；lab 的 RTX A6000 與 kuo 的 GB10 是不同硬體，kuo 上的 parity 結果不能代表 lab。 | 在 W3 的 lab 路徑前加同樣的 `clear_last=False` 逐位元檢查 |
| L12 | `run_s6_w1.py` 把 Stage 5 目錄加入 `sys.path`（:23, 26–28）但沒有使用；報告欄位 `no_p5_results_read: True` 是寫死的常數（:699）。事實上目前正確。 | 移除未用的路徑；常數改成「由程式靜態檢查」或刪除 |
| L13 | 隨機 ViT 的兩個種子在 W3 中「先平均分數再算指標」（`s6_evaluation.py:35–51, 87–91`），與「先各自算指標再平均」不同，前者近似集成；DINO／DINOv2 以 `torch.hub` 的 `main` 載入且未釘 commit（`profile_backbones.py:283–286`）。 | 另外輸出各種子單獨的指標作敏感度；記錄 hub 原始碼目錄雜湊 |
| L14 | W3 的 18 個 CI（3 指標×3 比較器×2 契約）沒有指定主要指標與多重性處理；VUS-PR 用固定 sw=100（`lab.vus_pr`），65 萬點序列上耗時未知；W1c 對每個覆蓋視窗重新擬合 PCW（`s6_w1c_scoring.py:83`，可快取）；raw 的振幅／斜率用原始單位；HYDRA 的 `win_size=30` 來源未說明。 | 在報告中標「描述性、候選召回 p=1% 為主」；先在最長序列估計 VUS 時間；快取 PCW 狀態 |

## 6. 開跑前最小修正清單（修完後只需對差異做小型複審）

1. **M-A**：CPU／torch 路徑對照測試；`run_s6_w1`、`run_s6_w1c`、跨骨幹各一個用假編碼器與真實形狀（22／225／高維）的端到端合成測試；遠端通過後附結果。
2. **M-B**：為 W1／W1c／跨骨幹提供含 slot 鎖與 `free -g` 的啟動腳本；HYDRA 未設定時不得靜默略過；先做一次 HYDRA 煙霧測試。
3. **M-C**：決定 W3 在哪台機器跑。若用 lab：限制 `NUMBA_NUM_THREADS`、處理大序列的 RSS；若改用 kuo：遵守 slot 與記憶體規則即可，且整組同機。
4. **M-D**：用更新後的 `run_w0_real.py` 重跑 W0，要求 Q0／Q1 像素檢查 PASS。
5. **M-E／M-F**：改掉雜湊嚴格相等的脆弱點；統一 W3 的 LEFT／DENOISE 命名。

M-E 與 M-F 即使不修，失敗也是 fail-closed、不會產生錯誤結論；M-A 至 M-D 因為涉及未驗證的計分路徑、規則遵守與前置檢查，建議在開跑前完成。

FIX_BEFORE_RUN
