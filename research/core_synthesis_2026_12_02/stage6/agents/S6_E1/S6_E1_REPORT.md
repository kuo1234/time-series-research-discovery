# S6_E1 實作報告：W1b′ 探針與 E1 末層分解（S6-A6／A7／A8 版）

**狀態：已執行（2026-12-10；Owner 指示不等交叉審查即正式計分）。** 本檔 §0–§8 為實作與測試（S6-A8 版）；**§9 為正式計分的結果**；§10 為交叉審查（`S6_AUDIT/S6_E1_CROSS_REVIEW.md`）後的修正（`KB_TARGET` 不得阻擋 CLS）與重跑。
未修改 `S6_W0`（三處主機上的 S6_W0 檔案 SHA 與本機逐檔一致，已核對）、計畫檔、`PREREG_*`；未 commit／push。
第一版（`30ea310`）之後的改動全部在 `S6_E1/`，下表逐項對照 S6-A8。

## 0. 與 S6-A8 的逐項對照

| S6-A8 | 要求 | 實作位置 | 驗證 |
|---|---|---|---|
| 1. 主要子集 | 主要＝週期契約＋像素檢查＋渲染條件（13 組）；接縫品質改共變量；7 組為敏感度；輸出 7 組與 13 組兩個點估計是否同號；完整 W2-Q 另需同號 | `e1_probes.audit_group`（`primary`／`seam_sensitivity`）、`e1_analysis.analyze_w1bp`（subset、`seam_sign_check`、逐組 `seam_quality_pass`、`seam_covariate`）、`route_w1bp`（原規則 FULL_W2_Q 但同號不成立 ⇒ 降為 `NARROW_ANTI_HALO_W2_Q_SEAM_SENSITIVITY_SIGN_DISAGREES`／`…NOT_ESTIMABLE`；欄位 `decision_original_rule` 保留原判）| `test_e1_numpy.W1bpSubsetAndRoutingTests`（子集定義、13／7、同號與反號、無接縫子集、降級、無主要組）；重新計數 13／7（§3）|
| 2. key-block 對照 | K＝8 組隨機欄集合（seed 20261216）；欄數同尖峰集合、與尖峰欄及計分欄不相交；輸出尖峰縮減−對照縮減平均、8 組分布與極值 | `e1_variants.random_control_column_sets`（`sha256(group|spike)` 與 seed 一起播種的 `default_rng`、8 組互異、可重現）、`e1_analysis.specific_reduction`、`e1_keyblock` | `RandomControlSetTests`（8 組互異／同大小／不相交／可重現／阻擋數量相同／KB_TARGET 只擋計分欄 query）、`SpecificReductionTests`（手算值）、torch／backbone 測試中對全部 8 組驗證阻擋權重逐位元為 0 |
| 3. 條件 | `KB_S2_ALL` 只作 sanity：輸出計分欄 ΔQ 是否為 0；主要讀數＝`KB_TARGET` 特異縮減（分骨幹）。**交叉審查後 `KB_TARGET` 修正為只擋計分欄 patch query（CLS 列不擋，§10）；第一版（含 CLS 阻擋）改名 `KB_TARGET_CLSBLOCK`** | `e1_keyblock.DEFAULT_CONDITIONS=("KB_TARGET","KB_S2_ALL")`；`KB_S2_ALL` 只跑尖峰鍵、不跑對照集；輸出 `sanity_checks.KB_S2_ALL.{scored_columns_delta_q_is_zero, scored_column_tokens_bitwise_equal, max_abs_delta_q_raw, max_token_difference_scored_columns_q1_vs_q0}`。`KB_S2_CLSOPEN` 仍在 `KB_CONDITIONS` 可選，但**不在預設** | `test_e1_backbones`（隨機 ViT／DINOv1 的 ΔQ＝0，token 逐位元相同）、`PipelineIntegrationTests`（CLIP）|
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

---

## 9. 正式計分結果（W1b′＋E1；2026-12-10，kuo）

### 9.0 執行記錄

| 項目 | 內容 |
|---|---|
| 授權 | `main-model per Owner instruction 2026-12-10 (run now)`；程式與 commit `3c98801` 的 `S6_E1` 逐檔 SHA 相同（17 檔核對）|
| 開跑前核對 | kuo `uptime` load 0.24；`free -g` available 117 GB；無 `gpu_slot*.lock`、無 GPU 程序、無 vLLM；CUDA 比例 0.08（單程序）|
| 主程序 | `run_e1.py`，batch 8，40 組、7 個末層輸出（a–f＋e_proj）、W1b′ 13 組、三個骨幹 key-block；約 93 分鐘牆鐘（host load 12–35）；runner SHA `f1c3fe9c…17fac`；材料 manifest SHA `22713209…6ad6179`（與 W1 相同）|
| GPU 時間（主程序，ledger 實測）| 變體 70.8 s＋CLIP key-block 240 s＋隨機 ViT 334 s＋DINOv1 387 s＝**約 1,032 s（17 分鐘）**（高於 §4 預估的 14 分鐘，host 忙碌時每張較慢）|
| `KB_TARGET` 重跑 | 三個骨幹各一個程序（`--backbones`，`OMP_NUM_THREADS=8`，三個 slot），約 30 分鐘；每骨幹約 25,200 張遮罩編碼，約 300–365 s GPU（CLIP 的 ledger 總數含一次中止的先前嘗試，不重算）|
| 重跑對照 | 重跑中重算的**未阻擋**估計與主程序逐位元相同（三個骨幹 `max_abs_difference_raw_estimate = 0`，`compare_with_main`）|
| 結果檔 | `results/S6_E1_scores_analysis.json`（16.7 MB，SHA-256 `eea53d42bec54aea…`）、`results/S6_E1_keyblock_target_fixed.json`（及三個骨幹單檔）、`results/S6_E1_result_tables.md`（全部表格，由 `e1_result_tables.py` 自動產生）|
| 錯誤 | 無（兩次執行皆未中斷）；我中止了第一次 `KB_TARGET` 重跑（單程序循序太慢，host load 34），改為三程序並行後重跑，數值不受影響（骨幹彼此獨立；未阻擋估計逐位元相同）。中止留下我自己的一把過期鎖（pid 已不存在），只刪了那一把 |

所有 CI 為 10,000 次組級 bootstrap 的雙尾 95% 百分位區間；**z**＝以該（變體，契約）自己的 A 臂 anchor IQR（S6-A2）為單位，**raw**＝分數差。下面照實列出，不論方向。

### 9.1 W1b′（預先登記：a／管線契約）：q2′、q3′、交集檢定、同號檢查、分流

| 檢定分量 | n 組 | 估計（z） | 95% CI | 單尾 p |
|---|---:|---:|---|---:|
| q1：W1a 正常 ΔQ > 0 | 40 | +1.358 | [+1.038, +1.737] | 1.0e-4 |
| **q2′：C_ctx′ > 0** | 13 | **+2.529** | [+1.605, +3.464]（`analyze_w1b` 的分流用 bootstrap；§9.2 表用 E1 摘要的另一組種子，[+1.586, +3.466]）| 1.0e-4 |
| **q3′：C_ctx′ − C_ctx′_mask > 0** | 13 | **+2.158** | [+1.376, +2.939] | 1.0e-4 |
| r1：弱目標 ΔR < 0（遮蔽發生）| 40 | −3.770 | [−4.845, −2.803] | 1.0e-4 |
| r2：DF−R1 > 0 | 40 | +2.539 | [+1.665, +3.538] | 1.0e-4 |

- 三個 Q 分量與兩個 R 分量都滿足「CI 不含 0、方向正確、|z| ≥ 0.25」；Holm 後的交集 p：**Q 0.00020、R 0.00020**（bootstrap-tail 近似，p 下限＝1/10,001，因此是「小於 1e-4」的量級，不是精確值）。
- **7 組接縫品質子集的同號檢查：通過。** C_ctx′：13 組 +2.529／7 組 +1.598 [+0.543, +2.689]；C_ctx′−C_ctx′_mask：+2.158／+1.444 [+0.500, +2.489]（兩個估計都嚴格非零且同號）。
- **分流（S6-A8）：Q＝`FULL_W2_Q`**（原規則成立且同號檢查通過；`decision_original_rule` 亦為 `FULL_W2_Q`）；**R＝`W2_R`**。`w1b_effect_small`＝False，`w1b_evidence_insufficient`＝False。
- 其餘 W1b′ 數字（13 組；每組 `period`、C_ctx′ 皆在 JSON `analysis.pipeline.a.w1bp.primary.groups`）：
  - C_ctx′_mask ＝ +0.371 [+0.175, +0.583]（遮罩臂保留 [60,180)，含兩個接縫；該臂只剩約 15% 的效應，表示效應主要依賴 [60,180) 以外的 context）；
  - 逐組：C_ctx′ 為正者 12／13（負的一組為 P＝37，−0.33）；C_ctx′−C_ctx′_mask 為正者 11／13；
  - 渲染條件通過 13／13，因此「全部適用組」與主要子集相同（13 組）；
  - **W1b 舊結果對照**：舊 W1b 主要子集 C_ctx＝+0.833（n＝23）；W1b′（接縫移出計分欄）為 +2.529（n＝13，不同組集合，不可直接相減）。

#### 局部與接縫對照（描述性；S6-A6 item 2）
- **局部 [96,144) 對照（建構上恰為 0 的 sanity check）：六個偵測器（振幅、曲率、頻譜 1–3、raw-patch kNN）的 C_local 全部為 0，AUC＝0.5。**
- **接縫區對照**（支持 [76,92)、[148,164)）：raw-patch kNN 的 C_local 在左接縫 **+1.468 [+1.015, +1.895]**（AUC 0.90）、右接縫 **+0.803 [+0.431, +1.160]**（AUC 0.90）：接縫處的偵測器**能**區分相容／不相容，也就是說不相容格的接縫確實比相容格更「不尋常」，這在構造上與 context 不可分離。其他偵測器：左接縫的曲率 +10.95 [+0.38, +29.6] 與頻譜 1 +2.67 [+0.38, +5.04] 的對比為正且 CI 排除 0，振幅為負（−422 [−1274, +10]）且 CI 含 0，其餘多數 CI 含 0（`analysis.pipeline.a.w1bp.primary.estimates.local_detectors`）。
- 接縫共變量（13 組，Spearman）：C_ctx′ 與接縫總跳躍量的平衡對比 ρ＝−0.21；與左／右接縫 kNN 對比 ρ＝−0.04／+0.08；與左／右接縫振幅對比 ρ＝+0.34／+0.34。通過接縫品質的 7 組平均 C_ctx′＝1.60，未通過的 6 組＝3.62。
- 結論範圍：**像素相同的計分欄（第 6–8 欄）在不同 context 下得到不同分數，且該差異在 [60,180) 以外的 context 被遮蔽後消失約 85%。** 這排除了「讀出用到像素不同的欄」，但**不能**排除「模型使用接縫的不連續」作為 context 效應的中介（接縫與 context 相容性共變；組間相關弱但 n＝13）。

### 9.2 E1：末層變體 (a)–(f)（W1a 40 組、W1b′ 13 組）

下表 z 尺度；每格為該（變體，契約）自己的 anchor IQR 單位。raw 尺度與全部契約／子集見 `results/S6_E1_result_tables.md`。a＝標準 CLIP；b＝移除 residual（保留 FFN）；c＝移除 FFN（保留 residual）；d＝兩者移除（現行 CLEAR）；e＝忠於原文 ClearCLIP（q-q）；f＝保留 residual＋FFN、只改 q-q。

**管線契約（各變體以自己的 token 重新擬合 PCW）— z**

| 估計量 | a | b | c | d | e | f | e_proj |
|---|---|---|---|---|---|---|---|
| 正常 ΔQ | +1.358 [1.039, 1.727] | +0.841 [0.495, 1.212] | +1.337 [1.058, 1.645] | +0.743 [0.525, 0.985] | +1.025 [0.767, 1.303] | +1.282 [0.991, 1.603] | +1.096 [0.812, 1.412] |
| 正常重複 ΔR（B−A） | −0.732 [−1.084, −0.410] | −1.474 [−2.328, −0.757] | −0.702 [−1.011, −0.402] | −1.568 [−2.355, −0.885] | −0.713 [−1.058, −0.394] | −0.638 [−0.931, −0.353] | −0.655 [−0.998, −0.343] |
| 弱目標 ΔQ | +0.300 [0.191, 0.420] | +0.229 [0.073, 0.384] | +0.282 [0.194, 0.380] | +0.248 [0.133, 0.373] | +0.441 [0.282, 0.605] | +0.258 [0.168, 0.355] | +0.453 [0.268, 0.634] |
| 弱目標 ΔR（遮蔽） | −3.770 [−4.833, −2.798] | −8.804 [−11.547, −6.288] | −3.673 [−4.638, −2.778] | −9.809 [−12.469, −7.349] | −4.564 [−5.610, −3.606] | −3.246 [−4.002, −2.534] | −4.245 [−5.311, −3.284] |
| DF−R1（弱） | +2.539 [1.647, 3.524] | +4.108 [1.098, 7.126] | +2.533 [1.693, 3.455] | +4.839 [1.963, 7.624] | +2.472 [1.390, 3.597] | +2.082 [1.386, 2.842] | +2.326 [1.255, 3.447] |
| I（正常） | +0.030 [−0.137, 0.208] | −0.189 [−0.756, 0.376] | +0.066 [−0.129, 0.277] | −0.444 [−1.104, 0.140] | −0.200 [−0.635, 0.158] | +0.090 [−0.089, 0.271] | −0.150 [−0.548, 0.186] |
| I（弱） | −0.346 [−0.596, −0.123] | −3.291 [−5.060, −1.754] | −0.336 [−0.552, −0.150] | −3.536 [−5.163, −2.076] | −1.694 [−2.444, −0.996] | −0.595 [−1.248, −0.110] | −1.723 [−2.418, −1.072] |
| **C_ctx′（13 組）** | **+2.529 [1.586, 3.466]** | +0.507 [0.334, 0.661] | +2.681 [1.726, 3.654] | +0.523 [0.328, 0.741] | +1.224 [0.839, 1.635] | +2.642 [1.702, 3.588] | +1.297 [0.886, 1.732] |
| C_ctx′−C_ctx′_mask | +2.158 [1.378, 2.942] | +0.496 [0.323, 0.655] | +2.298 [1.517, 3.101] | +0.524 [0.224, 0.838] | +1.165 [0.804, 1.533] | +2.354 [1.476, 3.286] | +1.211 [0.824, 1.603] |

(a 與 d 的 W1a 數字重現先前 W1 的 PCW-k3 與 CLEAR-k3：ΔQ 1.358／0.743，ΔR −3.770／−9.809。）

**歸因契約（以標準 CLIP 的 PCW 統計量轉換各變體 token）— raw（z 見 `result_tables.md`）**

| 估計量 | a | b | c | d | e | f |
|---|---|---|---|---|---|---|
| 正常 ΔQ | +0.013 | +0.012 | +0.016 | +0.012 | +0.014 | +0.019 |
| 正常重複 ΔR | −0.004 | −0.000 | −0.000 | −0.000 | −0.000 | −0.001 |
| 弱目標 ΔQ | +0.002 | +0.009 | +0.004 | +0.008 | +0.006 | +0.005 |
| 弱目標 ΔR | −0.028 | −0.002 | −0.008 | −0.002 | −0.005 | −0.022 |
| DF−R1（弱）| +0.019 | +0.003 | +0.008 | +0.003 | +0.006 | +0.018 |
| C_ctx′（13 組）| +0.030 | +0.019 | +0.033 | +0.018 | +0.021 | +0.037 |

（CI 與 z 在 `result_tables.md`；歸因契約下 a 與管線契約相同。注意歸因契約把偏離標準分佈的 token 以標準 CLIP 的白化轉換，距離尺度本身可能被扭曲，下述解讀要保守。）

**配對對比（管線契約、raw、95% CI；負＝該變體相對 a 降低）**

| 對比 | 正常 ΔQ | 弱目標 ΔR | C_ctx′ | C_ctx′−mask |
|---|---|---|---|---|
| b−a（移除 residual）| −0.006 [−0.010, −0.003] | −0.038 [−0.050, −0.027] | −0.024 [−0.035, −0.014] | −0.020 [−0.029, −0.012] |
| c−a（移除 FFN）| +0.001 [+0.000, +0.001] | −0.001 [−0.001, −0.000] | +0.001 [+0.000, +0.001] | +0.001 [+0.000, +0.002] |
| d−a（現行 CLEAR）| −0.007 [−0.011, −0.004] | −0.046 [−0.057, −0.034] | −0.025 [−0.036, −0.014] | −0.020 [−0.030, −0.011] |
| e−a（q-q 全套）| −0.002 [−0.006, +0.002] | −0.020 [−0.027, −0.014] | −0.013 [−0.020, −0.006] | −0.010 [−0.016, −0.004] |
| f−a（只改 q-q）| +0.000 [−0.001, +0.001] | +0.002 [−0.000, +0.004] | +0.001 [−0.000, +0.001] | +0.001 [+0.001, +0.002] |
| e−d（q-q，已移除 residual＋FFN）| +0.005 [+0.003, +0.008] | +0.026 [+0.018, +0.034] | +0.011 [+0.006, +0.017] | +0.010 [+0.006, +0.016] |
| 殘差主效應 | −0.007 [−0.011, −0.004] | −0.042 [−0.053, −0.030] | −0.025 [−0.036, −0.015] | −0.021 [−0.030, −0.012] |
| FFN 主效應 | −0.000 [−0.001, +0.001] | −0.004 [−0.006, −0.003] | +0.000 [−0.000, +0.001] | +0.000 [−0.001, +0.001] |
| residual×FFN 交互 | −0.001 [−0.003, −0.000] | −0.007 [−0.010, −0.004] | −0.001 [−0.004, +0.001] | −0.001 [−0.004, +0.001] |
| affinity×移除交互 (e−d)−(f−a) | +0.005 [+0.003, +0.007] | +0.024 [+0.016, +0.032] | +0.011 [+0.005, +0.016] | +0.009 [+0.004, +0.014] |

**最近參考的身分與距離（管線契約，W1a，40 組平均）**

| 變體 | 弱目標 B 臂：最近參考在副本槽的 patch 比例 | top-3 含副本槽 | A→B 最近參考切換比例 | A→B 平均 d3 變化 | 正常 B 臂：最近參考在副本槽比例 |
|---|---:|---:|---:|---:|---:|
| a | 0.688 | 0.854 | 0.617 | −0.0333 | 0.229 |
| b | 0.978 | 0.999 | 0.890 | −0.0722 | 0.435 |
| c | 0.698 | 0.857 | 0.626 | −0.0341 | 0.232 |
| d | 0.992 | 1.000 | 0.910 | −0.0791 | 0.489 |
| e | 0.864 | 0.947 | 0.772 | −0.0591 | 0.342 |
| f | 0.681 | 0.857 | 0.611 | −0.0318 | 0.237 |
| e_proj | 0.852 | 0.941 | 0.763 | −0.0562 | 0.330 |

**其他分流輸出**：七個變體在兩種契約下 `routing.Q` 的原規則皆為 `FULL_W2_Q`（q1、q2′、q3′ 成立，且 7 組同號）；只有 a／管線契約是預先登記的路由，其餘為描述。ε_M 與低 IQR 組數：所有（變體，契約）皆 4／40 組低於 ε_M（`calibration`、`calibration_w1bp`）。W1a 的 Q1 尖峰被 ylim 截斷 38／40 組（與 W1 相同，未排除）。

#### 依 S6-A6 事前寫定的判讀
1. **「若 (b) 單獨就重現取捨，歸因指向 residual 路徑」——在管線契約下成立。** 只移除 residual（b）已使正常 ΔQ 由 1.358 降到 0.841、弱目標 ΔR 由 −3.770 加重到 −8.804、C_ctx′ 由 2.529 降到 0.507，與 (d)（0.743／−9.809／0.523）幾乎同型；只移除 FFN（c）與只改 q-q（f）則與 (a) 幾乎無差（c−a、f−a 的 raw 對比皆接近 0）。FFN 主效應接近 0，殘差主效應則顯著。
2. **「只有 (e) 或 key-block 能移動 ΔQ 而不加重 ΔR」**：
   - (e)：相對 (a) 的 ΔQ 差 CI 含 0（raw −0.002 [−0.006, +0.002]），ΔR 反而更負（−0.020 [−0.027, −0.014]）；相對 (d)，(e) 把 ΔQ 與 C_ctx′ 往回推而 ΔR 較不負。所以 (e) 是在「(d) 的取捨曲線上往 (a) 回一部分」，**不是**「降低 ΔQ 而不加重 ΔR」。
   - **只改 affinity（f）沒有效應。**（因此 attention affinity 在這個設定下不是獨立的作用點；q-q 的作用只在 residual 已移除時才出現，交互作用 (e−d)−(f−a)＝+0.005／+0.024 的 CI 排除 0。）
   - key-block（§9.3，修正版）：在 CLIP 與 DINOv1，阻擋計分欄對尖峰欄的**直接** attention 使 ΔQ 降低約一半，而 ΔR 只有極小（≤ 6%）或不顯著的變化：這符合「key-block 能移動 ΔQ 而不實質加重 ΔR」。
3. **「若所有變體都只沿同一條取捨曲線移動」**：(a, c, f) 在曲線的一端，(b, d) 在另一端，(e) 居中（ΔQ 1.025、ΔR −4.564）；排序大致單調，但變體間並非嚴格同一曲線（b、d 的 ΔR 更負但 DF−R1 與 I 也變大；e 的 C_ctx′ 1.224 介於兩端）。**這是描述，不是結論**。
4. **管線契約與歸因契約不同調（描述，推論標為推論）**：以標準 CLIP 的 PCW 統計量轉換時，(b)(d) 的正常 ΔQ（raw 0.012）不再低於 (a)（0.013），弱目標 ΔR（raw −0.002）也遠比 (a)（−0.028）小。也就是說管線契約下看到的「ΔQ 降、ΔR 加重」取捨**依賴各變體用自己的 token 重新擬合 PCW 後的幾何**；token 本身在固定（標準）幾何下並未表現出同樣的取捨。**【推論】** 這可能反映末層 residual 移除主要改變了 token 分佈（均值／協方差），而 PCW 重擬合與最近鄰集中到副本槽（上表 b、d 的 0.98–0.99）放大了遮蔽；但歸因契約把偏離標準分佈的 token 用標準白化轉換，距離尺度本身可能被扭曲，這一點需另行檢驗（例如對照各變體 token 的 PCW 後均值／方差）。

### 9.3 key-block（三個骨幹）

**修正版 `KB_TARGET`**＝只阻擋計分欄（第 6–8 欄）的 patch query 對尖峰欄／對照欄 key 的 attention，**全部 12 層**，CLS 與其他 patch 的 attention 都不阻擋；尖峰 vs. K＝8 組隨機欄集合（seed 20261216）；`query_only`（遮罩查詢＋未遮罩參考）與 `symmetric`（參考也套同遮罩，描述性 ΔR）。40 組、無無效組。縮減＝1−mean(阻擋)/mean(未阻擋)；特異縮減＝尖峰縮減−8 組對照縮減的平均；**比值閘（S6-A8.7）**：該骨幹該目標的未阻擋 ΔQ raw CI 下界 > 0 才解讀比值。**raw 特異差**＝對照平均−尖峰（>0 表示尖峰阻擋比對照多降低該估計量）。

**ΔQ（比值閘三個骨幹、兩種目標皆通過）— `query_only`**

| 骨幹 | 目標 | 未阻擋 | 尖峰阻擋 | 8 組對照均 | 尖峰縮減 | 對照均縮減 | **特異縮減** | raw 特異差 [CI] | 8 組對照縮減 min…max |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| CLIP | 正常 | +0.0131 | +0.0060 | +0.0111 | 0.541 | 0.154 | **0.388** | +0.0051 [+0.0036, +0.0067] | 0.11…0.21 |
| CLIP | 弱 | +0.0024 | +0.0009 | +0.0021 | 0.624 | 0.135 | **0.489** | +0.0012 [+0.0006, +0.0019] | 0.01…0.20 |
| DINOv1 | 正常 | +0.0133 | +0.0073 | +0.0112 | 0.449 | 0.156 | **0.293** | +0.0039 [+0.0018, +0.0061] | 0.09…0.22 |
| DINOv1 | 弱 | +0.0028 | +0.0016 | +0.0028 | 0.430 | 0.011 | **0.419** | +0.0012 [+0.0004, +0.0020] | −0.06…0.14 |
| 隨機 ViT | 正常 | +0.0109 | +0.0104 | +0.0100 | 0.044 | 0.081 | **−0.037** | −0.0004 [−0.0042, +0.0034] | −0.14…0.34 |
| 隨機 ViT | 弱 | +0.0061 | +0.0088 | +0.0060 | −0.448 | 0.013 | **−0.460** | −0.0028 [−0.0069, +0.0011] | −0.35…0.26 |

**ΔQ — `symmetric`（參考也被遮罩）**

| 骨幹 | 目標 | 特異縮減 | raw 特異差 [CI] | 8 組對照縮減 min…max |
|---|---|---:|---|---|
| CLIP | 正常 / 弱 | 0.555 / 0.615 | +0.0073 [+0.0054, +0.0093] / +0.0015 [+0.0009, +0.0022] | −0.07…0.10 / −0.29…0.16 |
| DINOv1 | 正常 / 弱 | 0.353 / 0.562 | +0.0047 [+0.0026, +0.0069] / +0.0016 [+0.0008, +0.0024] | 0.05…0.24 / −0.49…0.13 |
| 隨機 ViT | 正常 / 弱 | +0.310 / +0.257 | +0.0034 [−0.0008, +0.0080] / +0.0016 [−0.0023, +0.0055] | −0.49…−0.17 / −0.95…−0.27 |

**ΔR（描述性；`query_only`／`symmetric`）**：弱目標 ΔR 的 raw 特異差：CLIP +0.0016 [+0.0007, +0.0025]／+0.0008 [+0.0000, +0.0016]（未阻擋均值 −0.0279，約 6%／3% 的變化）、DINOv1 +0.0005 [−0.0001, +0.0013]／−0.0003 [−0.0011, +0.0006]、隨機 ViT +0.0006 [−0.0009, +0.0024]／−0.0006 [−0.0031, +0.0019]。正常目標的 ΔR 與 DF−R1 的特異差 CI 皆接近 0（CLIP 的 DF−R1 query-only −0.0010 [−0.0020, −0.0002]）。隨機 ViT 的正常 ΔR 與 DF−R1 未阻擋 ΔR 的 CI 含 0，比值依閘標為「不解讀」，只看 raw 差。（比值閘對 ΔR／DF−R1 的套用是我的延伸，不在 S6-A8.7 條文內，已在 JSON `ratio_interpretation.rule` 標明。）

**`KB_S2_ALL` sanity check（三個骨幹皆通過）**：計分欄 Q1 與 Q0 的 token 逐位元相同（最大差 0.0），計分欄 ΔQ（raw）最大絕對值＝0（容忍度 1e-6）。（CLIP／隨機 ViT／DINOv1，40 組。）

#### 依 S6-A8 第 3 點的判讀（事前寫定的兩條）
- 「若三個骨幹的特異縮減都大，halo 主要經由**直接** attention 傳遞」——**不成立**：預訓練的兩個骨幹（CLIP、DINOv1）特異縮減約 0.29–0.62，且 raw 特異差的 CI 排除 0；**隨機 ViT 的 query-only 特異縮減約 0 或為負（正常 −0.04、raw 差 CI 含 0；弱目標 −0.46、CI 含 0）；symmetric 版為 +0.31／+0.26，但 raw 差 CI 皆含 0**。
- 「若特異縮減小、ΔQ 在 KB_TARGET 下仍然存在，halo 經由多跳間接混合」——**對預訓練骨幹部分成立**：阻擋直接路徑後仍留下約 40–55% 的 ΔQ（CLIP 正常 0.0060／0.0131；DINOv1 0.0073／0.0133），這部分走的是間接路徑（保留的 CLS／其他 patch 路徑）或位置／全域混合。**隨機 ViT 的 ΔQ 完全不受計分欄對尖峰欄的直接阻擋影響**（弱目標阻擋後反而更大），其 halo 不經由「計分欄直接看尖峰欄」的路徑。
- 隨機 ViT 與預訓練骨幹的差異只作描述，不設門檻。

### 9.4 與前述「含 CLS 阻擋」版本的差別
主程序（執行時的 `KB_TARGET`）除了阻擋計分欄 query，還阻擋 CLS query 對同一組 key。該版本結果（現命名 `KB_TARGET_CLSBLOCK`，位於 `S6_E1_scores_analysis.json` 的 `key_block.backbones.*.conditions.KB_TARGET`，**僅供對照**）與修正版**幾乎相同**：

| ΔQ 特異縮減（query-only）| CLIP 正常／弱 | DINOv1 正常／弱 | 隨機 ViT 正常／弱 |
|---|---|---|---|
| 修正版 `KB_TARGET` | 0.388／0.489 | 0.293／0.419 | −0.037／−0.460 |
| 含 CLS 阻擋 | 0.426／0.503 | 0.473／0.555 | −0.027／−0.446 |

差別集中在 DINOv1 的正常目標（0.293 vs 0.473）：含 CLS 阻擋時多關了尖峰→CLS→計分欄的中繼，縮減較大，表示 DINOv1 有一部分的尖峰影響經 CLS 傳到計分欄；CLIP 的差別小（0.388 vs 0.426）。

### 9.5 限制與注意
1. W1b′ 主要子集 13 組偏向 UCR（9／13）；S6-A8 已揭露此選擇在看到計數後、看到結果前做出。13 組中有 1 組 C_ctx′ 為負。
2. W1b′ 的 context 效應**不能**與接縫不連續完全分離（§9.1）。
3. 管線契約與歸因契約對「取捨」給出不同圖像（§9.2 第 4 點），解讀未定。
4. key-block 是 oracle 診斷（阻擋集合由 Q0/Q1 的渲染差異得知），不是可部署的方法；隨機對照只匹配欄數，不匹配與計分欄的距離。
5. 比值閘通過不表示比值精確：未阻擋均值很小（弱目標 ΔQ raw 約 0.002–0.006），請同時看 raw 差。
6. 所有結論都是 40 組（W1b′ 13 組）人工介入素材上的**探索性**結果；沒有新的獨立資料確認。
7. 目前無法確認的是 luna 審查的其他項目是否影響以上數字：審查報告只有兩項（嚴重：KB_TARGET 的 CLS；中：解讀閘未落到輸出），皆已處理（§10）；W1b′ 與變體分數不受影響。

## 10. 交叉審查後的修正

審查 `stage6/agents/S6_AUDIT/S6_E1_CROSS_REVIEW.md`（`3c98801`，結論 FIX_BEFORE_RUN）共兩項，**主計分未中斷、先跑完**，之後只重跑 `KB_TARGET`。

| 審查項 | 處理 |
|---|---|
| 【嚴重】`KB_TARGET` 也阻擋 CLS 對 key 的 attention | `e1_variants.KB_CONDITIONS["KB_TARGET"]` 改為 `("target_only","none")`：只阻擋計分欄（6–8）所有列的 patch query；**CLS 列與其他 patch 列完全不擋，CLS 也不被擋成 key**。第一版改名 `KB_TARGET_CLSBLOCK`。測試：`test_e1_numpy`（遮罩逐元素期望：CLS 列全 False、非計分列全 False、第一版與新版差剛好 15 個 CLS→key 元素；8 組對照同樣 CLS 列為空）、`test_e1_torch.test_kb_target_leaves_cls_and_other_patch_queries_open`（真實 attention 權重：CLS 與非計分 query 對 key 的權重 >0，計分 query 為 0；尖峰與 8 組對照）、`test_e1_backbones`（隨機 ViT 同上；DINOv1 逐層確認：開放列的權重與未遮罩 attention **逐位元相同**，計分列為 0）、`KbRerunTests`（重跑與主程序未阻擋逐位元相同；修正版與含 CLS 阻擋版的結果不同）。重跑：`run_e1_kb_rerun.py`（三個骨幹、尖峰＋8 組對照、兩版），結果見 §9.3、§9.4 |
| 【中】S6-A8.7 解讀閘沒落到輸出 | `e1_analysis.apply_ratio_gate`：每個（骨幹、目標、估計量）輸出 `ratio_interpretation`（`interpreted`／`not_interpreted`；以未阻擋 raw ΔQ 的 95% CI 下界 > 0 為唯一通過條件；ΔR／DF−R1 為標明的延伸）；另輸出 `raw_difference`（尖峰−未阻擋、對照均−未阻擋、對照−尖峰的特異 raw 差與 CI、8 組對照各自）。測試：通過、未通過、CI 下界恰為 0 不通過（嚴格 >）、raw 差手算值。第一版 JSON 沒有這兩欄，§9.4 的第一版數字是由結果 JSON 用同一規則後處理而得（`e1_result_tables.py`），其 raw 差欄位缺 |

審查者認為「其餘項目」通過（W1b′ 建構、W1 一致性、變體與契約、key-block 其他契約）；以上兩項之外未發現會使結果失效的問題。**我自己的補充檢查**：重跑中重算的未阻擋估計與主程序逐位元相同（三個骨幹）；W1a 的 a／d 重現先前 W1 的 PCW-k3／CLEAR-k3 數字（§9.2）。

### 10.1 修正後的測試（`KB_TARGET` 修正、解讀閘、重跑程式）

| 主機 | 結果 | 項數（numpy／torch／backbones）| 耗時 | 日誌 |
|---|---|---|---:|---|
| kuo（持 slot 鎖；host load 14–38）| **99／99 通過** | 43／37／19 | 3,573 s | `logs/kuo_tests_kbfix.txt` |
| lab（RTX A6000）第一次完整跑（`KB_TARGET` 修正後）| 98／99：唯一失敗是我新寫的 DINO 測試用了「開放列權重 > 0」，DINO 在 layer 0 有權重因 softmax 下溢為 0（測試問題，不是遮罩問題）；已改成「開放列的權重與未遮罩 attention 逐位元相同」，該測試類別在 lab 單獨重跑 9／9 通過 | 99 | 1,767 s | （第一次的日誌被後續覆蓋；以上為當時輸出）|
| lab 最終完整跑 | **報告時仍在執行**（host 繁忙，CPU 受限；kuo 上的 99／99 已完整通過同一份程式）| 99 | — | `~/HDD/s6_e1_test/agents/S6_E1/logs_lab_tests_kbfix_final.txt` |

kuo 上的新測試記錄（`logs/e1_test_log_kuo.json`）：`KbRerunTests` 中，CLIP 的 normal ΔQ 尖峰阻擋平均在修正版為 0.00697、含 CLS 阻擋為 0.00716（合成序列；兩版不同、與重跑對主程序未阻擋逐位元相同的斷言皆通過）。

### 10.2 本次執行的檔案（新增或變更）
`e1_variants.py`（`KB_TARGET` 修正、`KB_TARGET_CLSBLOCK`）、`e1_analysis.py`（`apply_ratio_gate`、raw 差）、`run_e1_kb_rerun.py`／`launch_e1_kb_rerun_kuo.sh`／`merge_kb_rerun.py`（重跑與合併）、`e1_result_tables.py`（結果表產生）、測試三檔；結果與日誌在 `results/`、`logs/`。kuo 上 `main_run_code/` 保存主程序當時的程式副本（與 `3c98801` SHA 相同）。主程序的 `S6_E1_scores_analysis.json` 是以該版程式（`KB_TARGET`＝含 CLS 阻擋）產生；其中 `key_block…conditions.KB_TARGET` 一律應讀作 `KB_TARGET_CLSBLOCK`。
