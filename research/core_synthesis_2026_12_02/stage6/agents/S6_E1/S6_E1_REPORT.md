# S6_E1 實作報告：W1b′ 探針與 E1 末層分解（S6-A6／A7／A8 版）

**狀態：IMPLEMENTED_TESTED_NOT_RUN（第二版，已對齊 S6-A8）。** 沒有計算任何 W1b′／E1 的研究分數；只跑了合成序列（脈衝列）上的單元測試、
純幾何的 W1b′ 計數，以及批次數值探測。日期：2026-12-10。
未修改 `S6_W0`（三處主機上的 S6_W0 檔案 SHA 與本機逐檔一致，已核對）、計畫檔、`PREREG_*`；未 commit／push。
第一版（`30ea310`）之後的改動全部在 `S6_E1/`，下表逐項對照 S6-A8。

## 0. 與 S6-A8 的逐項對照

| S6-A8 | 要求 | 實作位置 | 驗證 |
|---|---|---|---|
| 1. 主要子集 | 主要＝週期契約＋像素檢查＋渲染條件（13 組）；接縫品質改共變量；7 組為敏感度；輸出 7 組與 13 組兩個點估計是否同號；完整 W2-Q 另需同號 | `e1_probes.audit_group`（`primary`／`seam_sensitivity`）、`e1_analysis.analyze_w1bp`（subset、`seam_sign_check`、逐組 `seam_quality_pass`、`seam_covariate`）、`route_w1bp`（原規則 FULL_W2_Q 但同號不成立 ⇒ 降為 `NARROW_ANTI_HALO_W2_Q_SEAM_SENSITIVITY_SIGN_DISAGREES`／`…NOT_ESTIMABLE`；欄位 `decision_original_rule` 保留原判）| `test_e1_numpy.W1bpSubsetAndRoutingTests`（子集定義、13／7、同號與反號、無接縫子集、降級、無主要組）；重新計數 13／7（§3）|
| 2. key-block 對照 | K＝8 組隨機欄集合（seed 20261216）；欄數同尖峰集合、與尖峰欄及計分欄不相交；輸出尖峰縮減−對照縮減平均、8 組分布與極值 | `e1_variants.random_control_column_sets`（`sha256(group|spike)` 與 seed 一起播種的 `default_rng`、8 組互異、可重現）、`e1_analysis.specific_reduction`、`e1_keyblock` | `RandomControlSetTests`（8 組互異／同大小／不相交／可重現／阻擋數量相同／KB_TARGET 只擋計分欄 query）、`SpecificReductionTests`（手算值）、torch／backbone 測試中對全部 8 組驗證阻擋權重逐位元為 0 |
| 3. 條件 | `KB_S2_ALL` 只作 sanity：輸出計分欄 ΔQ 是否為 0；主要讀數＝`KB_TARGET` 特異縮減（分骨幹）| `e1_keyblock.DEFAULT_CONDITIONS=("KB_TARGET","KB_S2_ALL")`；`KB_S2_ALL` 只跑尖峰鍵、不跑對照集；輸出 `sanity_checks.KB_S2_ALL.{scored_columns_delta_q_is_zero, scored_column_tokens_bitwise_equal, max_abs_delta_q_raw, max_token_difference_scored_columns_q1_vs_q0}`。`KB_S2_CLSOPEN` 仍在 `KB_CONDITIONS` 可選，但**不在預設** | `test_e1_backbones`（隨機 ViT／DINOv1 的 ΔQ＝0，token 逐位元相同）、`PipelineIntegrationTests`（CLIP）|
| 4. ΔR | 另加對稱版本（參考也套用同樣欄遮罩），只作描述 | `e1_keyblock`：每個 (條件, 鍵集) 只編碼一次——該目標的**全部**影像（查詢＋參考）在同一遮罩下；`query_only` 版本用遮罩後查詢＋未遮罩參考，`symmetric` 版本用全遮罩 token。PCW 狀態兩版皆為未遮罩乾淨參考狀態。報告以 `versions.{query_only,symmetric}` 分列，ΔQ、ΔR、I、DF−R1 皆有 | `test_e1_backbones.KeyBlockStudyEndToEndTests`（兩版皆有 8 組控制與特異縮減）|
| 5. 變體 | (b)(c) 依原文式 2、3；新增 (f)（保留 residual 與 FFN，只把 affinity 改為 q-q）列入預設；`e_proj` 只在管線契約 | `e1_variants.SPEC_VARIANTS=a–f`、`DEFAULT_VARIANTS=a–f＋e_proj`；`e1_analysis.paired_variant_contrasts` 增加 f−a 與 `affinity_x_removal_interaction`＝(e−d)−(f−a) | `test_f_is_qq_with_residual_and_ffn_kept`（用官方 `custom_attn` 重建 x+a_qq 再加 FFN，kuo 最大差 0）、`test_f_equals_a_when_the_affinity_is_unchanged`（K＝Q 時 f＝a，7.6e-6）、f 與 a、e 皆不同 |
| 6. 其他 | key-block 全部 12 層；遮罩臂仍含兩接縫與 20 點近端 context（依 R10 W1-3 標明）；anchors 改用 [104,136) 重新讀出；批大小固定 8，同一比較不得混用 | 12 層：`encode_variants`／DINO block 皆每層加遮罩；anchors：`e1_scoring.group_anchors_two_zones`（一個 k3 網格同時讀 [105,135)［W1a］與 [104,136)［W1b′］，各自 ε_M，W1b′ 的 z 與基準只用後者）；批大小：`e1_variants.lock_batch_size`／`assert_batch_size`（`encode_variants` 與 `fixed_batches` 每次都檢查）、`execute` 非 8 直接拒絕（測試專用旗標除外）並於結束時釋放鎖；報告欄位 `batch_size` | `test_mask_reaches_every_layer`（三骨幹）、`AnchorZoneTests`（與 `score_common_anchors` 逐 zone 相同，atol 1e-12）、`test_w1bp_primary_scale_uses_its_own_anchor_zone`、`BatchLockTests`、`test_batch_lock_released_and_mixing_is_rejected` |

## 1. 檔案清單（`stage6/agents/S6_E1/`）

| 檔案 | 內容 |
|---|---|
| `e1_probes.py` | W1b′ 建構（donor [80,160)、crossfade [80,84)／[156,160)）、週期契約、第 6–8 欄逐位元像素檢查、接縫品質、局部／接縫偵測器、`audit_group` |
| `e1_variants.py` | 末層變體 a–f（＋敏感度 e_proj）、q-q attention、共享 11 層的多變體前向、Stage 2 key-block 遮罩（`KB_S2_ALL`／`KB_S2_CLSOPEN`／`KB_TARGET`）、K＝8 隨機對照欄集合（鏡射對照函式保留但不再使用）、批大小鎖 |
| `e1_backbones.py` | S6-A7：CLIP、隨機 ViT（seed 20261213）、DINOv1 的同介面編碼器；DINO 的可遮罩 attention |
| `e1_keyblock.py` | 單一骨幹的 key-block 研究：無遮罩／尖峰鍵／8 組對照集 × query-only／symmetric × KB_TARGET／KB_S2_ALL，sanity check |
| `e1_scoring.py` | W1a／W1b′ 評分（管線／歸因契約、最近參考身分與切換、z 與 raw）、雙 zone anchors |
| `e1_analysis.py` | 組級 bootstrap（10,000）、raw／z／z_std、變體配對對比（含 f）、W1b′ 三個子集與同號檢查、S6-A8 路由、接縫共變量、特異縮減 |
| `e1_reference.py` | 官方 ClearCLIP `custom_attn` 的逐字副本（只供測試當外部真值） |
| `e1_env.py`、`run_e1.py`、`launch_e1_kuo.sh` | 環境輔助、runner（`--authorized-by` 必填，未授權不得執行）、kuo 啟動腳本 |
| `count_w1bp.py`、`count_w1bp_kuo.sh` | W1b′ 開跑前計數（只用幾何、標籤、渲染器；無模型） |
| `test_e1_numpy.py`、`test_e1_torch.py`、`test_e1_backbones.py`、`run_e1_tests.sh`、`probe_batch_numerics.py` | 測試與批次數值探測 |
| `results/S6_E1_W1bp_precount.json`、`logs/*` | 計數結果、各主機測試日誌 |

## 2. 測試結果（真實形狀：240×240、15×15×D、凍結 CLIP ViT-B-16-plus-240；序列為合成脈衝列，不含研究素材）

主機記錄：`kuo`＝S6 正式主機（GPU slot 鎖＋≥20 GiB RAM 預檢）；`lab`＝第二台主機（RTX A6000，自建 `~/HDD/envs/s6-e1`，
torch 2.15.0+cu132；kuo 為 torch 2.13.0+cu130）。兩台各自跑完整套；**同一個比較不跨主機**。

| 檔案 | 項數 | 內容 |
|---|---:|---|
| `test_e1_numpy` | 41 | 週期契約（與獨立重算一致、與 W1 同一 P、半週期反相、tie 上取整）、W1b′ 手算 crossfade、[84,156) 字面相同、相位關係、接縫位置、`local48_*` 對比恰為 0、**W1b 舊建構在第 6–8 欄檢查失敗（負對照）**、單像素翻轉能被偵測、`key_block` 全層外部遮罩與 Stage 2 `build_forbidden_mask` 逐位元相同、**K＝8 隨機對照集（互異／同大小／不相交／可重現／阻擋數量相同／KB_TARGET 只擋計分欄 query）**、**批大小鎖**、**W1b′ 子集定義（13／7）、同號檢查、S6-A8 路由降級**、**特異縮減手算值** |
| `test_e1_torch` | 35 | (a)＝標準 CLIP、(a)＝W0 `clear_last=False`、**(d)＝現行 CLEAR（批 8／批 32／原單批路徑）逐位元相同**、(e)＝官方 ClearCLIP 程式、(e_proj)、**(f)＝官方 q-q attention＋residual＋FFN 重建**、**K＝Q 時 f＝a**、變體 c 與 hook 量到的 skip 分支、q-q 小型手算例、K=Q 時等於 `nn.MultiheadAttention`、加性遮罩作用於 q-q logits、批次等價（固定批形狀）、共享前向＝單變體呼叫、阻擋權重逐位元為 0（含全部 8 組對照）、讀出只用第 6–8 欄、`reference_profile`＝k3、**雙 zone anchors＝`score_common_anchors`**、整條 `execute` 與 S6_W0 `_score_method_group` 的 raw 分數比對、W1b′ z 用自己的 anchors、JSON 序列化、**批大小鎖釋放與拒絕混用**、**骨幹工廠逐個建立並釋放** |
| `test_e1_backbones` | 15 | 隨機 ViT、DINOv1 各：token＝跨骨幹探針編碼器、權重只依 seed、遮罩進入**每一層**、阻擋權重逐位元為 0、KB_S2_ALL 下非 key 位置 Q0≡Q1、對照（隨機集）留有尖峰路徑、數量相同；端到端 `run_key_block_study`：兩版（query-only／symmetric）皆有 8 組對照與特異縮減、KB_S2_ALL 的 ΔQ＝0 |

### 2.1 最終數字（S6-A8 版程式）

| 主機 | torch／numpy／open_clip | 結果 | 耗時 | 日誌 |
|---|---|---|---:|---|
| kuo（持 `gpu_slot0.lock`；只刪自己的鎖；測試期間另有他人 S4_BENCH 程序、host load 16–26）| 2.13.0+cu130／1.26.4／3.2.0 | **91／91 通過**（41＋35＋15）| 1,090 s（閒置時同套 90 項約 258 s）| `logs/kuo_tests_a8_v3.txt` |
| lab（RTX A6000，load ≈ 25）| 2.15.0+cu132／1.26.4／3.2.0 | **91／91 通過**（同一套）| 781 s | `logs/lab_tests_a8_v3.txt` |

回歸與等價性的實測差異（`logs/e1_test_log_{kuo,lab}.json`、`logs/e1_test_log_backbones_{kuo,lab}.json`）：

| 比較 | kuo 最大絕對差 | lab 最大絕對差 |
|---|---:|---:|
| (a) 對標準 CLIP `encoder.tokens` | 0（逐位元）| 0（逐位元）|
| (a) 對 W0 `clearclip_visual_tokens(clear_last=False)` | 0 | 0 |
| **(d) 對 W0 CLEAR**：批 8／批 32／原單批路徑 | 0／0／0 | 0／0／0 |
| (e) 對官方 ClearCLIP `custom_attn`（最小 cosine）| 0（0.99999994）| 3.8e-6（0.99999982）|
| (e_proj) 對官方（含 `@ proj`）| 0 | 3.3e-6 |
| **(f) 對「官方 q-q attention＋residual＋FFN」重建** | 0 | 3.8e-6 |
| **(f) 在 K＝Q 的 attention 下對 (a)** | 7.6e-6 | 7.6e-6 |
| 隨機 ViT／DINOv1 token 對 S6_W0 跨骨幹探針編碼器 | 0／0 | 0／0 |
| DINO 零遮罩 attention 對函式庫 attention | 0 | 0 |
| 整條 `execute`（a、d）的 W1a raw 分數對 S6_W0 `_score_method_group`（吃相同 token）| 0 | 0 |
| 固定批形狀：不同 N、不同批內順序（bitwise）| 0 | 0 |
| 無作用遮罩（全 False）對無遮罩 | 0 | 2.3e-5 |
| **KB_S2_ALL：計分欄 ΔQ（raw）最大絕對值（隨機 ViT／DINOv1，合成序列）** | 0／0 | 0／0 |

key-block 在三個骨幹上「阻擋確實生效」：

| 骨幹 | 遮罩進入的層 | 阻擋後權重逐位元為 0 | KB_S2_ALL：非 key 位置 Q1−Q0 最大位移 | 阻擋數量 spike＝8 組對照 |
|---|---|---|---:|---|
| CLIP | 12／12（Stage 2 路徑，對 `build_forbidden_mask` 逐位元相同；8 組對照逐一驗證權重為 0）| 是 | 0.0 | 是 |
| 隨機 ViT（seed 20261213）| 12／12（hook 逐層確認）| 是 | 0.0 | 是 |
| DINOv1 | 12／12（spy 逐層確認；零遮罩對函式庫 attention 逐位元相同）| 是（逐層）| 0.0 | 是 |

（合成脈衝列上的 key-block 縮減數字只用於確認管線輸出欄位齊全，不是研究數字，不解讀。）

### 2.2 測試期間的錯誤與修正（工具／環境類，已修；皆在任何研究計分之前）
1. **批次數值**：CUDA kernel 的最後幾位隨 *batch size* 變（kuo 最大 1.3e-3；A6000 在批 4 有一次 0.53 的離群；`probe_batch_numerics.py`），但**不隨 batch mate 或 N 變**
   （同批大小、不同批內順序＝0）。原本最後一批較小而導致同一影像在不同 N 下 token 不同。修正：`encode_variants`／`fixed_batches` 讓每批固定大小
   （最後一批用複本補齊並丟棄補的部分）。正式執行固定 batch_size=8，與 W1 的 `encoder.bs = 8` 相同；
   (d) 與 W1 的 CLEAR（`clearclip_visual_tokens` 預設批 32）逐位元相同是在**批 32 完整批**下驗證。
   後果量測：把 11 個 anchor 用不同批大小重算，分數最大差 6.2e-5（對照 anchor IQR 0.056），不影響任何結論，但**同一比較必須用同一批大小**。
2. 測試呼叫 W0 函式要在 `torch.inference_mode()` 內（W1 就是這樣呼叫）；`no-op mask` 與無遮罩的差異（<2e-3）來自
   `nn.MultiheadAttention` 有 `attn_mask` 時走非融合 kernel。兩者都是測試的修正，不是程式邏輯變更。
3. lab 上 CUDA 記憶體上限（`lab.enc()` 固定 0.08 ＝ 3.6 GiB）讓同時建立 3 個 CLIP 大小模型 OOM；測試改為一次一個，**CLI 也改為以工廠逐個建立並釋放隨機 ViT 與 DINOv1**（有測試）。
4. S6-A8 版開發期間：(f) 測試的形狀 bug（`mine` 為 [8,225,D]、`a` 為 [8,15,15,D]），已修；測試期間 `execute` 的牆鐘受他人程序影響（見 §4）。

## 3. W1b′ 開跑前計數（只用幾何、標籤、Stage 4 渲染器；未載入任何模型；kuo CPU，`results/S6_E1_W1bp_precount.json`，已依 S6-A8 重新計算）

| 項目 | 組數（共 40；UCR 16＋MULTI 24） |
|---|---:|
| 原 W1b 規則（ACF ≥ .5，P ∈ [30,240]）適用 | 33 |
| P 落在搜尋邊界（全部為 P＝30）| 18（其中 17 組原本屬適用）|
| 內部但非嚴格局部極大 | 0 |
| ACF(P) < .5 | 7 |
| ACF(⌊P/2⌉) > 0（半週期未反相）| 24 |
| **新週期契約全部通過** | **13**（UCR 9、MULTI 4）|
| 其中第 6–8 欄像素逐位元相同（W0 檢查；建構無效者排除並計數）| 13／13（0 組建構無效）|
| 其中渲染條件通過（四格各 ≤ 50% 畫布外；最大 13.75%）| 13 |
| **W1b′ 主要子集（S6-A8：週期＋像素＋渲染）** | **13**（UCR 9、MULTI 4）|
| 共變量：接縫品質通過（跳躍 ≤ 2× 乾淨 |Δ| 第 95 百分位，位置 79→80、159→160）| 7（UCR 5、MULTI 2）|
| **敏感度子集（主要 ∩ 接縫品質）** | **7**（UCR 5、MULTI 2）|

- 逐位元相同的像素範圍實測為 `[85–90, 153–155)`，包住 [96,144)；兩端至少留有 6 px 與 9 px 餘裕。
- 通過的 13 組的 P：191, 111, 111, 142, 154, 167, 178, 35, 80, 152, 168, 37, 173。
- 失敗原因統計不互斥：邊界 18、ACF<.5 共 7（其中 1 組同時為邊界）、半週期 >0 共 24（其中 17 組同時為邊界）；`reasons` 欄位逐組列出。
- 揭露（同 S6-A8）：主要子集的決定是在看到此計數之後、看到任何效果之前做的；來源族偏向 UCR（9／13）。
- 路由：完整 W2-Q 需 q1、q2′、q3′ 在 13 組上依原規則成立，**且** 7 組子集 C_ctx′ 與 C_ctx′−C_ctx′_mask 的點估計與 13 組同號（嚴格非零同號）；否則降為狹義 anti-halo。結果欄位：`analysis.<contract>.<variant>.w1bp.seam_sign_check` 與 `.routing.routing.Q`（只有 `a`／管線契約是預先登記的路由，其餘格子為描述）。

## 4. 估計成本（S6-A8 版；來源：kuo 最終測試的真實 ledger 與計時）

kuo 測試中 3 組合成序列的實測（`logs/e1_test_log_kuo.json`、`logs/e1_test_log_backbones_kuo.json`）：

| 項目 | 3 組實測 | 外推 40 組 |
|---|---|---|
| 主程序（7 個末層輸出：a–f＋e_proj，W1a＋W1b′）＋CLIP key-block，所有編碼的 GPU 秒（72 次呼叫、2,292 張）| 28.0 s | **約 373 s**（粗分：主程序約 120–150 s、CLIP key-block 約 230–250 s）|
| 隨機 ViT key-block（2,079 張）| 21.5 s | 約 287 s |
| DINOv1 key-block（2,079 張）| 14.0 s | 約 187 s |
| **GPU 合計** | | **約 850 s ≈ 14 分鐘**（含 cudnn 暖機；保守取 15 分鐘）|
| 牆鐘：主程序＋CLIP key-block | 93 s | 約 21 分鐘 |
| 牆鐘：隨機 ViT＋DINOv1 key-block（`KeyBlockStudyEndToEndTests` 整體 231 s，含載入）| 約 38 s／組／骨幹 | 約 26 分鐘／骨幹，約 51 分鐘 |
| bootstrap 與 JSON | | 幾分鐘 |
| **牆鐘合計** | | **約 75–90 分鐘**（kuo 閒置時；host load 高時會慢數倍）|

- **牆鐘對主機負載非常敏感**：同一個 3 組 `execute` 整合測試，kuo 閒置時 93 s，測試期間另有他人 S4_BENCH 程序（host load 16–26）時 864 s，lab（load ≈ 25）345 s；上表用閒置值，開跑前請先看 `uptime`。GPU 秒數不受影響。
- 與第一版相比：key-block 從 6 次遮罩編碼×4 張增為「KB_TARGET 尖峰＋8 組對照＋KB_S2_ALL 尖峰＝10 個遮罩，每個遮罩編碼該目標的**全部**影像（查詢＋參考，normal 29 張、weak 34 張）」
  ＝每組約 630 張遮罩編碼，用來同時支撐 query-only 與 symmetric（對稱 ΔR）兩版；加上變體 f（共享 11 層，主程序約 +6%）。
  牆鐘主要是 CPU 端：PCW 的 896 維 `eigh` 與 float64 白化、k3 評分；`score_w1a_group` 現在對每個 token 陣列只做一次 PCW 轉換（以記憶體位址記憶化）。
- GPU 規則：一個 slot（`kuo_gpu_slot_guard`：mkdir 鎖＋owner 檔＋`free -g` available ≥ 20 GB，只刪自己的鎖）；`lab.enc()` 固定 CUDA 比例 0.08；
  三個骨幹同程序，比例仍 0.08（測試在此上限下通過；隨機 ViT／DINO 與 CLIP 不同時常駐也能過）。總比例請開跑時再核對（本次測試時 kuo 無任何其他 GPU 程序或鎖）。
- 峰值 RAM：kuo 上 key-block 端到端測試最大駐留約 3.2 GB；正式 40 組不累積影像字典以外的大型陣列。

## 5. ClearCLIP 原文逐項對照

來源：Lan et al., ECCV 2024，arXiv:2407.12442v1 §3.1–3.3、Tab. 1 與官方程式
（`github.com/mc-lan/ClearCLIP`，`open_clip/transformer.py`：`VisionTransformer.forward(model_type='ClearCLIP', ignore_residual=True, last_n_layers=1)` 與 `custom_attn`；2026-12-10 取得）。
原文區塊記號：X_sum＝X_res＋X_attn＝X＋Proj(Attn_qk·v)（式 2）；X＝X_sum＋FFN(LN(X_sum))（式 3）；ClearCLIP：X_visual＝X_attn＝Proj(Attn_(·)(·)·v)（式 6，預設 Attn_qq）。

| 項目 | 原文／官方程式 | (a) 標準 | (b) | (c) | (d)＝現行 CLEAR | **(e) 本實作** | 差異與備註 |
|---|---|---|---|---|---|---|---|
| 修改範圍 | 只改**最後一個** block（`last_n_layers=1`）；前 11 層不動 | — | 末層 | 末層 | 末層 | 末層 | 一致 |
| 殘差連接（X_res） | 移除（`ignore_residual=True`：只累加 `custom_attn` 輸出，不加 x） | 保留 | **移除**（本實作：X_sum＝X_attn） | 保留 | 移除 | 移除 | 一致 |
| FFN | 移除（輸出不含 `blk.mlp`） | 保留 | 保留（含 FFN 自身的 skip：X＝X_sum＋FFN(LN(X_sum)) 逐式 3） | 移除（輸出＝X＋X_attn） | 移除 | 移除 | 一致；(b)(c) 為 2×2 的另兩格，對應原文 Tab. 1 的 RC✗FFN✓ 與 RC✓FFN✗（原文表為 q-q attention；此處 attention 固定 q-k，以隔離單因子） |
| attention affinity | self-self：`softmax(q qᵀ · head_dim^-0.5)`，預設 q-q；v、out_proj 為預訓練值；logits 含 CLS 在內的全部 226 個 token | q-k | q-k | q-k | **q-k（未改）** | **q-q** | **(d) 與原文差在此一項**，也是 R10 W1-6 的指控；本實作 (e) 已改 |
| 輸入給 attention 的正規化 | `blk.ln_1(x)` 後做 q、k、v 投影 | 相同 | 相同 | 相同 | 相同 | 相同（q、v 取自 `ln_1(x)`；k 不使用）| 一致 |
| 輸出投影 | `attn_layer.out_proj`（`custom_attn` 內） | 內建 | 內建 | 內建 | 內建 | `out_proj` | 一致 |
| 輸出後處理 | `ln_post` → `@ proj`（640 維） | `ln_post`（S6 慣例：896 維，**無 proj**）| 同 | 同 | 同 | `ln_post`，無 proj | **差異 1：S6 與 ViT4TS 讀 896 維 ln_post token，不做 `proj`；`e_proj`（敏感度）補上 `@ visual.proj`**，二者都與官方程式比對（最大差 3.8e-6／0）|
| 其他前處理／推論設定 | 輸入短邊 448、滑動視窗、內插位置編碼、OpenAI／LAION 權重 | 240×240、15×15、同一組凍結 LAION 權重 | 同 | 同 | 同 | 同 | **差異 2：影像是時間序列折線圖，不是自然影像；差異 3：沒有文字對齊；差異 4：骨幹是 ViT-B-16-plus-240（寬 896），非論文的 B/16、L/14**。論文指出殘差移除的幅度因模型大小而異 |
| 驗證 | 官方 `custom_attn` 逐字副本（`e1_reference.py`）在凍結 CLIP 上的 patch token | — | — | — | 與 W0 `clearclip.py` 逐位元相同（批 8／批 32／單批原始路徑，kuo） | 與官方程式：kuo 最大差 0、lab 3.8e-6，每個 token 的 cosine ≥ 1−1.8e-7 | |

結論：現行 CLEAR（d）＝「ClearCLIP 式的部分末層刪除」（殘差＋FFN，未改 affinity）。(e) 與官方程式一致，只差上表的差異 1–4。

## 6. 設計選擇（計畫沒寫死、我先定的；請審查者確認）

1. **PCW 契約**：管線契約＝各變體以自己的 22 個乾淨參考 token 擬合；歸因契約＝以**標準 CLIP（a）**的同組乾淨參考擬合的狀態套用到各變體 token。
   (a) 兩種契約相同（程式斷言）；`e_proj`（640 維）無法套標準 CLIP 的 896 維狀態，只做管線契約。
2. **尺度與 anchors（S6-A8 item 6）**：每個（變體，契約）各用全 40 組 A 臂 anchors 算 IQR 與 ε_M（S6-A2）。**W1a 的 anchors 讀 [105,135)，W1b′ 另以同一組 k3 網格讀 [104,136)，各自一套 ε_M 與基準**
   （`calibration` 與 `calibration_w1bp` 兩個欄位；W1b′ 的 z 與 z_std 只用後者）。另報 `z_std`（標準 CLIP 同契約同 zone 的尺度）與 `raw`。
3. **預計算的對比**：b−a、c−a、d−a、e−a、**f−a**、e−d；殘差主效應 ((b−a)+(d−c))/2、FFN 主效應 ((c−a)+(d−b))/2、交互作用 (d−c)−(b−a)；
   **affinity × 移除交互作用 (e−d)−(f−a)**（affinity 在殘差與 FFN 都移除下的增量，相對於都保留下的增量）。無任何門檻、顯著性檢定；CI 為雙尾 95% 百分位。
4. **W1b′ 子集與路由（S6-A8 item 1）**：`analyze_w1bp` 以 `analyze_w1b` 為底（接縫品質暫設為通過，使其「primary」＝渲染條件），逐組加註 `seam_quality_pass`；
   7 組敏感度子集另做一次完整分析；`seam_sign_check` 逐項（C_ctx′、C_ctx′−C_ctx′_mask）給出 13 組與 7 組的點估計與是否「嚴格非零同號」。
   「同號」我定為兩估計皆非 0 且 sign 相等；7 組子集為空時視為不成立（降級為 `…NOT_ESTIMABLE`）。路由沿用 `route_from_analyses` 的原規則（含 Q/R 兩路 Holm），再套 S6-A8 降級；欄位 `decision_original_rule` 保留原判。
5. **key-block（S6-A8 item 2–4）**：
   - 阻擋集合 F＝Q0 與 Q1 渲染差異所觸及的 patch 欄（與 Stage 2 `raster_diff_footprint(patch_expand=0)` 同義）；F 與計分欄 6–8 相交時該組記為無效並計數（`KB_TARGET` 要求）。
   - 條件（皆全部 12 層）：`KB_TARGET`＝只有計分欄 6–8 的 query 不能 attend 到 F（CLS 也不能看 F）；`KB_S2_ALL`＝Stage 2 `KB_ALL`（所有非 F 的 query 都不能看 F，CLS 雙向關閉），只作 sanity。
   - 對照：K＝8 組互異的隨機欄集合，欄數同 F，與 F 及欄 6–8 不相交；以 `sha256(group_id|F)` 與 seed 20261216 播種，同一組兩個目標若 F 相同則對照相同。不夠 8 組互異集合時該組無效並計數。
   - 兩個版本共用同一次編碼：該目標的全部 W1a 影像（查詢＋參考＋DF）在同一遮罩下編碼一次。`query_only`＝遮罩後查詢＋**未**遮罩參考；`symmetric`＝全部遮罩。
     PCW 狀態在兩版皆為未遮罩乾淨參考擬合的狀態（Q/R 獨立設計；對稱版本中參考分布改變，PCW 不重估）。
   - 讀數（`specific_reduction`）：縮減＝1−mean_g(阻擋)/mean_g(未阻擋)（raw 尺度）；特異縮減＝尖峰縮減−8 組對照縮減的平均；同時輸出 8 組各自的縮減、min／max／mean／sd、組級 bootstrap（joint）CI，以及 raw 平均。
     估計量：normal／weak 的 ΔQ、ΔR 與 DF−R1。分母（未阻擋均值）接近 0 時比值不穩（例如 normal ΔR）；`reduction` 在分母為 0 時為 `null`，raw 平均永遠並列。
   - 另有 `paired`（spike−none、control_mean−none、spike−control_mean 的 bootstrap）與 `summary`（none／spike／control_mean 的 raw 與 z 估計）。
   - `KB_S2_ALL` 的 sanity：輸出 Q1 與 Q0 在計分欄 token 的最大差（預期 0，逐位元）與 raw ΔQ 最大絕對值；`scored_columns_delta_q_is_zero`＝(max|ΔQ_raw| ≤ 1e-6)。
6. **S6-A7**：同一個 `run_key_block_study` 用在 CLIP（預訓練）、隨機 ViT（`profile_backbones._clip_random_visual(20261213)`）、DINOv1（`_dino_hub_model('facebookresearch/dino:main','dino_vitb16')`＋`_dino_input(size=240)`＋最終 norm patch token）；載入與前處理與既有跨骨幹探針相同（測試逐位元比對）。每個骨幹自己的 PCW、anchors、ε_M。
7. 所有結果欄位另含：**最近參考的身分直方圖、k=1／k=3 最近距離、尖峰副本槽（8–12）占比、跨臂切換比例**（`nearest_reference_identity_w1a`；W1b′ 記錄於各組 `identity`）。
8. `score_probe` 的回傳：E1 的所有呼叫都經 `scored_value()` 檢查（`status != SCORED` 或 `score is None` 即中止；E1 的 22 個參考均合法，不預期出現）。
9. **批大小**：`execute` 只接受 8（`allow_noncanonical_batch_size` 僅供測試）；鎖在整個比較（所有變體、契約、骨幹、條件）內生效，任何不同批大小的編碼呼叫直接 `RuntimeError`；報告記錄 `batch_size`。
10. **PCW 轉換記憶化**：`score_w1a_group` 對每個 token 陣列單獨轉換一次（以記憶體位址為鍵）。與 W0 把 22 個參考疊在一起轉換的差異只在 float64 BLAS 分塊（再轉 float32）；測試顯示 kuo 上與 `_score_method_group` 的 raw 分數差仍為 0，容忍度設為 1e-6。

## 7. S6-A8 之後仍然不清楚或需審查者確認之處（**我沒有改計畫檔**）

1. **特異縮減的比值在小分母下不穩。** 合成測試中 DINO 的 `weak_dq` 尖峰縮減＝1.5、對照分布 [−1.1, 4.5]（3 組合成序列，非研究數字）：未阻擋均值接近 0 時比值無意義。
   報告同時給 raw 平均與 CI（無法估時為 `null`）；請決定是否需要預先寫定「未阻擋 |均值| < ε 時該估計量不解讀」的規則（我沒有自行訂門檻）。
2. **對照集與 KB_TARGET 的相鄰性。** 隨機欄集合可能緊鄰計分欄 6–8 或尖峰欄；距離不匹配。若要匹配距離，需另訂分層規則（例如與計分欄的距離分佈相同）。目前只匹配欄數。
3. **對稱版本的 PCW。** 參考也被遮罩後，其 token 分布與 PCW 擬合時（未遮罩）不同；我保持 PCW 不重估（與 Q/R 獨立設計一致）。若要重估，需另訂。
4. **`seam_sign_check` 的「同號」。** 我採嚴格非零同號；估計值恰為 0（例如退化資料）會算不一致。另外 7 組是 13 組的子集，兩個估計並非獨立。
5. **路由的適用格子。** `route_w1bp` 對每個（變體，契約）都算，但只有 `a`／管線契約是預先登記的路由；其餘為描述。若不希望產生多餘的路由輸出可刪。
6. **W1b′ 遮罩臂**仍含兩個接縫與 20 點近端 context（S6-A8 item 6 已要求標明）；報告 `contract.primary_subset`／`seam_quality` 已寫入，請在論文／報告中同樣標註。
7. **`KB_S2_CLSOPEN`** 已不在預設，但程式仍可選。若審查者要完整對照 Stage 2，可再加。
8. **批大小 8 的鎖**只保護本程式內的編碼；與 W1 既有結果比較時，W1 當時 CLEAR 用批 32：(d) 的批 32 完整批與批 8 在 kuo 上逐位元相同（測試記錄 `d_bs{16,32}_vs_bs8`＝0，變體 a–e 同），在 A6000 上不保證。
9. **GPU 比例**：整個 E1 以單一程序、單一 slot、0.08 內運行；CLIP 常駐，隨機 ViT 與 DINOv1 以工廠先後載入並釋放（lab 的 0.08＝3.6 GiB 下測試通過）。

## 8. 重現

```
# 單元測試（kuo：持 gpu_slot 鎖；lab：自建環境）
ssh kuo  'bash ~/core2612/S6/agents/S6_E1/run_e1_tests.sh kuo'
ssh lab  'bash ~/HDD/s6_e1_test/agents/S6_E1/run_e1_tests.sh lab'
# W1b′ 計數（kuo CPU）
ssh kuo  'bash ~/core2612/S6/agents/S6_E1/count_w1bp_kuo.sh'
# 計分（未授權前不要跑）：
#   E1_AUTHORIZED_BY="<誰/何時>" bash ~/core2612/S6/agents/S6_E1/launch_e1_kuo.sh
```

kuo 上的路徑：`~/core2612/S6/agents/S6_E1/`（程式、`results/`、`logs/`）；lab 的測試環境與資產：`~/HDD/s6_e1_test/`、`~/HDD/envs/s6-e1/`、
`~/.cache/torch/hub`（只放 DINOv1 repo 與權重，從 kuo 複製）。測試用的 lab 私有 ledger 為 `~/HDD/s6_e1_test/ledger/e1_test_ledger.jsonl`（未寫入 Stage 4 ledger）。
