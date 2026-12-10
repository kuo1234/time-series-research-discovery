# S6_E1 實作報告：W1b′ 探針與 E1 末層分解（含 S6-A7 key-block 擴充）

**狀態：IMPLEMENTED_TESTED_NOT_RUN。** 沒有計算任何 W1b′／E1 的研究分數；只跑了合成序列（脈衝列）上的單元測試、
純幾何的 W1b′ 計數，以及批次數值探測。日期：2026-12-10。
未修改 `S6_W0`（三台主機上的 S6_W0 檔案 SHA 與本機逐檔一致，已核對）、計畫檔、`PREREG_*`；未 commit／push。

## 1. 檔案清單（`stage6/agents/S6_E1/`）

| 檔案 | 內容 |
|---|---|
| `e1_probes.py` | W1b′ 建構（donor [80,160)、crossfade [80,84)／[156,160)）、週期契約、第 6–8 欄逐位元像素檢查、接縫品質、局部／接縫偵測器、`audit_group` |
| `e1_variants.py` | 末層變體 a–e（＋敏感度 e_proj、參考用 f）、q-q attention、共享 11 層的多變體前向、Stage 2 key-block 遮罩（含 `KB_S2_ALL`／`KB_S2_CLSOPEN`／`KB_TARGET`）、鏡射對照欄 |
| `e1_backbones.py` | S6-A7：CLIP、隨機 ViT（seed 20261213）、DINOv1 的同介面編碼器；DINO 的可遮罩 attention |
| `e1_keyblock.py` | 單一骨幹的 key-block 研究（無遮罩／阻擋尖峰／阻擋對照）、ΔQ／ΔR／I／DF−R1 |
| `e1_scoring.py` | W1a／W1b′ 評分（管線契約／歸因契約、最近參考身分與切換、z 與 raw） |
| `e1_analysis.py` | 純描述性分析：組級 bootstrap（10,000）、raw／z／z_std 三種尺度、變體配對對比、2×2 主效應與交互作用、縮減比例、接縫共變量 |
| `e1_reference.py` | 官方 ClearCLIP `custom_attn` 的逐字副本（只供測試當外部真值） |
| `e1_env.py`、`run_e1.py`、`launch_e1_kuo.sh` | 環境輔助、runner（`--authorized-by` 必填，未授權不得執行）、kuo 啟動腳本 |
| `count_w1bp.py`、`count_w1bp_kuo.sh` | W1b′ 開跑前計數（只用幾何、標籤、渲染器；無模型） |
| `test_e1_numpy.py`、`test_e1_torch.py`、`test_e1_backbones.py`、`run_e1_tests.sh`、`probe_batch_numerics.py` | 測試與批次數值探測 |
| `results/S6_E1_W1bp_precount.json`、`logs/*` | 計數結果、各主機測試日誌 |

## 2. 測試結果（真實形狀：240×240、15×15×D、凍結 CLIP ViT-B-16-plus-240；序列為合成脈衝列，不含研究素材）

主機記錄：`kuo`＝S6 正式主機（GPU slot 鎖＋≥20 GiB RAM 預檢）；`lab`＝第二台主機（RTX A6000，自建 `~/HDD/envs/s6-e1`，
torch 2.15.0+cu132；kuo 為 torch 2.13.0+cu130）。兩台各自跑完整套；**同一個比較不跨主機**。

| 檔案 | 測項 | kuo | lab |
|---|---|---|---|
| `test_e1_numpy` | 25 項：週期契約（與獨立重算一致、與 W1 同一 P、半週期反相、tie 上取整）、W1b′ 手算 crossfade、`[84,156)` 字面相同、相位關係、接縫位置、`local48_*` 對比恰為 0、**W1b 舊建構在第 6–8 欄檢查失敗（負對照）**、單像素翻轉能被偵測、`key_block` 全層外部遮罩與 Stage 2 `build_forbidden_mask` 逐位元相同（Stage 2 檔案 SHA 在 kuo 與本機相同）、阻擋數量與對照相同 | 見 §2.1 | 見 §2.1 |
| `test_e1_torch` | 28 項：(a)＝標準 CLIP、(a)＝W0 `clear_last=False`、**(d)＝現行 `clearclip.py` CLEAR（批 8／批 32／原單批路徑）逐位元相同**、(e)＝官方 ClearCLIP 程式、(e_proj)、變體 c 與 hook 量到的 skip 分支、q-q 小型手算例（2 token、1 head 純數字）、迴圈實作對照、K=Q 時等於 `nn.MultiheadAttention`、加性遮罩作用於 q-q logits、批次等價、共享前向＝單變體呼叫、key-block 阻擋（權重逐位元為 0）、對照數量相同、讀出只用第 6–8 欄（單欄擾動測試）、`reference_profile`＝評分用 k3、整條 `execute` 與 S6_W0 `_score_method_group` 的 raw 分數比對、JSON 序列化 | 見 §2.1 | 見 §2.1 |
| `test_e1_backbones` | 15 項（隨機 ViT、DINOv1 各一組）：token＝跨骨幹探針編碼器、權重只依 seed、遮罩進入**每一層**（forward hook／spy）、阻擋權重逐位元為 0、KB_ALL 下非 key 位置 Q0≡Q1、對照留有尖峰路徑、數量相同、整個 `run_key_block_study` 端到端 | 見 §2.1 | 見 §2.1 |

### 2.1 最終數字

| 主機 | torch／numpy／open_clip | 結果 | 耗時 | 日誌 |
|---|---|---|---:|---|
| kuo（持 `gpu_slot0.lock`；只刪自己的鎖；host load 一度 26） | 2.13.0+cu130／1.26.4／3.2.0 | **68／68 通過**（25＋28＋15）| 625 s | `logs/kuo_tests_final.txt` |
| lab（RTX A6000） | 2.15.0+cu132／1.26.4／3.2.0 | **68／68 通過**（同一套）| 585 s | `logs/lab_tests_final.txt` |

回歸與等價性的實測差異（`logs/e1_test_log_{kuo,lab}.json`、`logs/e1_test_log_backbones_{kuo,lab}.json`）：

| 比較 | kuo 最大絕對差 | lab 最大絕對差 |
|---|---:|---:|
| (a) 對標準 CLIP `encoder.tokens` | 0（逐位元）| 0（逐位元）|
| (a) 對 W0 `clearclip_visual_tokens(clear_last=False)` | 0 | 0 |
| **(d) 對 W0 CLEAR**：批 8／批 32／原單批路徑 | 0／0／0 | 0／0／0 |
| (e) 對官方 ClearCLIP `custom_attn`（token 最大值 13.3；最小 cosine）| 0（0.99999994）| 3.8e-6（0.99999982）|
| (e_proj) 對官方（含 `@ proj`）| 0 | 3.3e-6 |
| 隨機 ViT／DINOv1 token 對 S6_W0 跨骨幹探針編碼器 | 0／0 | 0／0 |
| DINO 零遮罩 attention 對函式庫 attention | 0 | 0 |
| 整條 `execute`（a、d）的 W1a raw 分數對 S6_W0 `_score_method_group`（吃相同 token）| 0 | 0 |
| 固定批形狀：不同 N、不同批內順序（bitwise）| 0 | 0 |
| 不同 *批大小*（1／4）對批 8，變體 a | 1.3e-3／1.2e-3 | 1.2e-3／**0.53**（見 §2.2 第 1 點；A6000 在批 4 走不同 conv 演算法；正式只用批 8）|
| 無作用遮罩（全 False）對無遮罩 | <2e-3（非融合 kernel）| 2.3e-5 |

key-block 在三個骨幹上的「阻擋確實生效」（合成脈衝列；raw、組級；非研究數字）：

| 骨幹 | 遮罩進入的層 | 阻擋後權重逐位元為 0 | KB_S2_ALL：非 key 位置 Q1−Q0 最大位移 | 阻擋數量 spike＝對照 |
|---|---|---|---:|---|
| CLIP | 12／12（Stage 2 路徑，測試逐位元對 `build_forbidden_mask`）| 是 | 0.0 | 是 |
| 隨機 ViT（seed 20261213）| 12／12（hook 逐層確認）| 是 | 0.0 | 是 |
| DINOv1 | 12／12（spy 逐層確認）| 是（逐層）| 0.0 | 是 |

### 2.2 測試期間的錯誤與修正（工具／環境類，已修；皆在任何研究計分之前）
1. **批次數值**：CUDA kernel 的最後幾位隨 *batch size* 變（kuo 最大 1.3e-3；A6000 在批 4 有一次 0.53 的離群；`probe_batch_numerics.py`），但**不隨 batch mate 或 N 變**
   （同批大小、不同批內順序＝0）。原本最後一批較小而導致同一影像在不同 N 下 token 不同。修正：`encode_variants`／`fixed_batches` 讓每批固定大小
   （最後一批用複本補齊並丟棄補的部分）。正式執行固定 batch_size=8，與 W1 的 `encoder.bs = 8` 相同；
   (d) 與 W1 的 CLEAR（`clearclip_visual_tokens` 預設批 32）逐位元相同是在**批 32 完整批**下驗證。
   後果量測：把 11 個 anchor 用不同批大小重算，分數最大差 6.2e-5（對照 anchor IQR 0.056），不影響任何結論，但**同一比較必須用同一批大小**。
2. 測試呼叫 W0 函式要在 `torch.inference_mode()` 內（W1 就是這樣呼叫）；`no-op mask` 與無遮罩的差異（<2e-3）來自
   `nn.MultiheadAttention` 有 `attn_mask` 時走非融合 kernel。兩者都是測試的修正，不是程式邏輯變更。
3. lab 上 CUDA 記憶體上限（`lab.enc()` 固定 0.08 ＝ 3.6 GiB）讓同時建立 3 個 CLIP 大小模型 OOM；測試改為一次一個。

## 3. W1b′ 開跑前計數（只用幾何、標籤、Stage 4 渲染器；未載入任何模型；kuo CPU，`results/S6_E1_W1bp_precount.json`）

| 項目 | 組數（共 40；UCR 16＋MULTI 24） |
|---|---:|
| 原 W1b 規則（ACF ≥ .5，P ∈ [30,240]）適用 | 33 |
| 其中 P 落在搜尋邊界（全部為 P＝30）| 18（其中 17 組原本屬適用）|
| 內部但非嚴格局部極大 | 0 |
| ACF(P) < .5 | 7 |
| ACF(⌊P/2⌉) > 0（半週期未反相）| 24 |
| **新週期契約全部通過（W1b′ 適用）** | **13**（UCR 9、MULTI 4）|
| 其中第 6–8 欄像素逐位元相同（W0 檢查）| 13／13（無建構無效）|
| 其中接縫品質通過（跳躍 ≤ 2× 乾淨 |Δ| 第 95 百分位，位置 79→80、159→160）| 7 |
| 其中渲染條件通過（四格各 ≤ 50% 畫布外）| 13（最大 13.75%）|
| **W1b′ 主要子集（週期＋像素＋接縫＋渲染）** | **7**（UCR 5、MULTI 2）|
| 敏感度子集（週期＋像素）| 13 |

- 逐位元相同的像素範圍實測為 `[85–90, 153–155)`，包住 [96,144)；兩端至少留有 6 px 與 9 px 餘裕。
- **主要子集只有 7 組，低於 S6-A2 第 5 點的「適用且通過品質契約的組 < 8」門檻**，依 §3 分流表會落入「樣本不足」分支（見 §7 修正案 1）。
- 通過的 13 組的 P：191, 111, 111, 142, 154, 167, 178, 35, 80, 152, 168, 37, 173。
- 失敗原因統計不互斥：邊界 18、ACF<.5 共 7（其中 1 組同時為邊界）、半週期 >0 共 24（其中 17 組同時為邊界）；`reasons` 欄位逐組列出。

## 4. 估計成本

來源：測試中真實的 ledger（`/tmp/e1_*` 於 kuo，purpose 欄分段）與 `probe_batch_numerics.py`。以每組平均 71 張不同影像（22 張乾淨參考＋49 張介入影像；W1b′ 適用時 +8）估：

| 項目 | 影像數（40 組） | 每張 GPU 秒（實測） | GPU 秒 |
|---|---:|---:|---:|
| 主程序：6 個末層變體共享 11 層（a,b,c,d,e,e_proj）；22＋41 張＋W1b′ 的 8 張 | 2,840＋至多 104 | 0.037（含 6 個末層分支） | 約 105–110 |
| key-block／CLIP：22 anchors＋41 張 W1a＋6 次遮罩編碼×4 張＝87 張／組 | 3,480 | 0.0084／0.0115／0.0148 | 約 40 |
| key-block／隨機 ViT | 3,480 | 0.0102／0.0112／0.0258 | 約 52 |
| key-block／DINOv1 | 3,480 | 0.0060／0.0066／0.0133 | 約 29 |
| **GPU 合計** | | | **約 230 秒 ≈ 4 分鐘（含第一組 cudnn 暖機；保守取 5 分鐘）** |

- 牆鐘時間受 CPU 端 PCW（896 維 `eigh` ×每組 10 次）與 k3 評分支配：測試中 3 組的主程序＋CLIP key-block 為 80 s（kuo 閒置時；kuo load 26 時 505 s；lab 284 s），隨機 ViT＋DINO key-block 另約 2×36 s／3 組。
  外推 40 組：主程序約 18 分鐘；兩個額外骨幹每（組×骨幹）約 10–36 s（kuo／lab 實測範圍），約 13–48 分鐘；**合計約 30–65 分鐘，加 bootstrap 幾分鐘**。GPU 時間占比很小，瓶頸是 CPU 端 PCW 與 k3 評分。
- GPU 規則：一個 slot（`kuo_gpu_slot_guard`：mkdir 鎖＋owner 檔＋`free -g` available ≥ 20 GB，只刪自己的鎖）；`lab.enc()` 固定 CUDA 比例 0.08；
  三個骨幹（CLIP＋隨機 ViT＋DINO）同程序，單程序比例仍 0.08（測試在此上限下通過）。總比例請開跑時再核對（本次實作時 kuo 無任何 GPU 程序與鎖）。
- 峰值 RAM：影像字典＋token（W1a 約 49 張×225×896×4 B≈40 MB/組），遠小於 20 GB。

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

## 6. 設計選擇（S6-A6 沒寫死、我先定的；請審查者確認）

1. **PCW 契約**：管線契約＝各變體以自己的 22 個乾淨參考 token 擬合；歸因契約＝以**標準 CLIP（a）**的同組乾淨參考擬合的狀態套用到各變體 token。
   (a) 兩種契約相同（程式斷言）；`e_proj`（640 維）無法套標準 CLIP 的 896 維狀態，只做管線契約。
2. **尺度**：每個（變體，契約）各自用全 40 組 A 臂 anchors 算 IQR 與 ε_M（S6-A2 第 1 點）；另報 `z_std`（以標準 CLIP 同契約的尺度，讓變體共用一把尺）與 `raw`。三種尺度都有 bootstrap CI。
3. **預計算的對比**：b−a、c−a、d−a、e−a、e−d（affinity 在殘差＋FFN 已移除下的增量）、殘差主效應 ((b−a)+(d−c))/2、FFN 主效應 ((c−a)+(d−b))/2、交互作用 (d−c)−(b−a)。**沒有任何門檻、顯著性檢定或分流**；CI 為雙尾 95% 百分位。
4. **key-block 規格**（S6-A6 第 3 點的操作化）：
   - 阻擋集合（keys）＝Q0 與 Q1 影像**渲染差異**所觸及的 patch 欄，行主序展開成 token（`raster_diff_columns`，與 Stage 2 `raster_diff_footprint(patch_expand=0)` 相同定義，測試中以真實渲染驗證）；
   - 三種條件：`KB_S2_ALL`＝Stage 2 的 `KB_ALL`（所有非 key 的 patch query 都不能看 key，CLS 雙向關閉；與 Stage 2 `build_forbidden_mask` 逐位元相同）；`KB_S2_CLSOPEN`；`KB_TARGET`＝只阻擋**被評分欄 6–8** 的 query 對 key 的 attention（字面最貼近「目標 patch 對共窗尖峰 patch」）。三者都在**全部 12 層**；
   - 對照：把 spike 欄以目標中心欄 7 **鏡射**得到同數量欄（15×k 個 token）、與 spike 及被評分欄不相交；鏡射超出格或重疊時該組記為無效並計數；
   - 查詢 token 重新編碼，參考 token 與 PCW 狀態不變（W0 的 Q/R 獨立設計）；ΔQ、ΔR、I、DF−R1 同 W1a。
5. **S6-A7**：同一個 `run_key_block_study` 用在 CLIP（預訓練）、隨機 ViT（`profile_backbones._clip_random_visual(20261213)`，與跨骨幹探針同一載入函式）、DINOv1（`_dino_hub_model('facebookresearch/dino:main','dino_vitb16')`＋`_dino_input(size=240)`＋最終 norm 的 patch token）。
   每個骨幹自己的 PCW、anchors、ε_M（管線契約）。輸出各條件的 ΔQ（無遮罩／阻擋尖峰／阻擋對照）與縮減比例 `1 − mean(阻擋)/mean(無遮罩)`（raw 尺度，組級 bootstrap）。
   測試確認 DINO 的 `dino_masked_attention` 在零遮罩時與函式庫 attention 逐位元相同，遮罩進入全部 12 層。
6. 所有結果欄位另含：**最近參考的身分直方圖、k=1／k=3 最近距離、尖峰副本槽（8–12）占比、跨臂切換比例**（`nearest_reference_identity_w1a`；W1b′ 記錄於各組 `identity`）。
7. `score_probe` 回傳的 `status`：E1 的所有呼叫都經 `scored_value()` 檢查（`status != SCORED` 或 `score is None` 即中止）；E1 的 22 個參考均合法，不預期出現。

## 7. 我認為 S6-A6／A7 不清楚或不可行之處（修正案草稿；**我沒有改計畫檔**）

### 草稿 S6-A8（供主模型審視）

1. **W1b′ 主要子集只有 7 組（< 8）。**
   - 事實：新週期契約把原本 33 組適用壓到 13 組（18 組 P＝30 邊界被排除，24 組半週期未反相）；再加接縫品質（跳躍 ≤ 2×q95，位置 79→80、159→160）只剩 7 組，UCR 5、MULTI 2。
   - 建議（擇一，須在任何 W1b′ 數字前寫定）：
     - (a) 接受 S6-A2 第 5 點的字面結果：7 < 8 ⇒ 「樣本不足」分支 ⇒ `W2-Q-narrow`，W1b′ 只作描述；
     - (b) 在**看到數字之前**把 W1b′ 的主要子集明訂為「週期契約＋像素檢查＋渲染條件」（13 組），接縫品質改為共變量與敏感度（接縫對照本來就逐組報告）；
     - (c) 另補來源。**我不建議臨時以效果挑組。** 在 (b) 下仍需註明：q2′、q3′ 仍須在 Holm 前交集檢定成立；13 組中 UCR 9／MULTI 4，來源族分佈偏 UCR。
2. **「同數量的無關位置」需明訂。**
   - 單一位置（鏡射欄）會讓對照的結果取決於該欄內容。我在合成測試看到：同一個鏡射對照對 DINO 的 ΔQ 就有 0.94 的縮減、對隨機 ViT 0.48（K=3 組合成資料，非研究數字），表示**單一鏡射對照並不「無害」**，且位置不同結果差異可能很大。
   - 建議：(i) 對照＝K 組（例如 K＝4）**隨機**的、與 spike 及被評分欄不相交的同數量欄集合（固定 seed，例如 20261216），報告縮減比例的 K 組分佈與最大／最小；(ii) 以「spike 縮減 − 對照縮減分佈」為描述量；(iii) 明寫位置單位為**欄**（15 個 token 一欄），因渲染差異天然以欄為單位。GPU 成本線性增加約 K/1×（key-block 部分約 +3 分鐘×(K−1)／骨幹）。
   - 若維持單一鏡射對照，請在報告中保留「單位置對照」的限定語。
3. **「在 W1a 上阻擋目標對尖峰的 attention」的含義與 ΔR。**
   - Q 的尖峰只存在於 Q1；阻擋集合取自 Q0/Q1 的渲染差異，因此在 Q0 影像也會阻擋同一組欄（它在 Q0 沒有尖峰）。
   - ΔR（B−A，Q0 下）會同時受「Q0 查詢被阻擋後與未阻擋的參考 token 分布不同」影響；對照可抵消一部分，但不是完全。
   - 建議：ΔR 在 key-block 下的解讀限定為描述；或另加「參考也套同樣欄遮罩」的對稱版本（約 +22 張／組／條件）。請決定是否要此對稱版本。
4. **KB 的層級：「所有層」是否包含最後一層。** 我包含（共 12 層，`KB_S2_*` 與 Stage 2 相同）。
5. **(b)(c) 的語意。** 區塊有兩條 skip；我採原文式 2、3 的字面解讀（(b)＝X_attn＋FFN(LN(X_attn))；(c)＝X＋X_attn）。若要「兩條 skip 都拿掉」是另一個變體（FFN(LN(X_attn)) 單獨），請說明是否需要。(f)（保留 residual＋FFN，只改 q-q）已實作但**預設不跑**；它是「affinity 單獨效果」的最乾淨對照，建議加入，成本約 +6%（共享 11 層）。
6. **W1b′ 遮罩臂的內容。** 遮罩保留 [60,180)，仍包含兩個接縫（[80,84)、[156,160)）與 20 點的近端 context；因此 C_ctx′ − C_ctx′_mask 仍測的是「[60,180) 以外的 context」的增量，不是「context 對接縫的調制被完全移除」。與 R10 W1-3 對舊 W1b 的批評相同，建議在報告中同樣標明。
7. **z 的基準區域不一致（繼承自 W1b）。** A 臂 anchors 用 [105,135) 計分，W1b′ 的格子用 [104,136)；平衡對比 C 的基準會抵消，所以 C 不受影響，但「各格的 z 絕對值」有 ≤ 0.5% 的帶區差。若要完全一致可另建 [104,136) 的 anchors（無需新編碼，只需重新讀出）。**建議採用，成本可忽略。**
8. **批大小固定為 8**（`encoder.bs = 8`、固定批形狀）；建議把「同一比較不得混用不同批大小」寫進契約，因為 kernel 數值差可達 1e-3（對 anchor 分數 ≤ 6e-5）。
9. **S6-A7 的隨機 ViT 判讀。** 「key-block 把 ΔQ 降到接近 0」在 KB_S2_ALL 下是**構造上必然**（非 key 位置的 token 不依賴 key 位置的像素，Q0/Q1 在被評分欄的 token 逐位元相同；測試已證實，CLIP／隨機 ViT／DINO 皆為 0）。
   所以該條件的「降到 0」對任何骨幹都為真，無法區分架構性與學到的表徵。**有資訊量的是對照縮減**（matched control 能不能也降下來）以及 `KB_TARGET`（只阻擋被評分欄對 key 的 attention，不是構造上必為 0）。建議把事前判讀改為以 `KB_TARGET` 與對照縮減為主、KB_S2_ALL 只作 sanity check。
10. **契約下的 e_proj**：只在管線契約；歸因契約不適用（維度不同）。若不需要可刪。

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
