# Stage 2 Encode Pilot（V1′）預先登記 — 凍結版

凍結規則：本檔與 `FREEZE_BUNDLE_V1P.json` 經 Sol R4 確認後，以推送到 PR #104 分支的 git commit 為凍結時點；之後不得修改本檔。若執行中必須偏離，另寫 `PILOT_DEVIATIONS.md`（附時間、原因、是否已看到任何 pilot 輸出），不得事後改判定規則。本檔內容＝草案 v4 正文；§8 與前文衝突時以 §8 為準（草案歷程見文末附註）。

**精確 forward 計數（S2C manifests，保守計數）**：smoke 54；M 2,139（KB_ALL／KB_CLSOPEN／KB_EARLY／KB_LATE 各 366、DISP 274、ID3 218、INTERP 183）；D 主臂 1,352（D_KB 676＋D_INTERP 676）；D sham 條件式每臂 676（上限 700）。本階段歷史已用 182。

資料：6 個已曝光 DEV base（AR2/SEAS/RWS × 202612010001/2）。全部結果屬**探索性**。新資料確認另立 `PREREG_CONFIRM.md`。

## 0. 設計理由（凍結前已知證據）

- S2B followup2：stitched-only 主候選 `STITCHED_PRESERVE_DET_TRIM_NUM` 在 24 個未用於規則開發的合成 DEV base 上通過預註冊 22/22 判準（相對 `ZFUSE_NUM`：WS 強覆蓋 +.102、inner64 +.239、VUS +.022；weak AP +.007 未顯著）。這是**已曝光合成資料上的預先指定重現**，不是確認。
- S2B followup1 與 Sol R2 §2：同遮罩 c̃ score-splice 相對 0-encode 路由的差異很小（SCALE_SAFE 族 VUS +.002 [−.017,+.019]、weak AP +.021；同族 view-exclusion 診斷 VUS +.007、weak AP +.027）。這是**特定 score-splice 參照**，不是任何影像修補的上界。
- 因此本 pilot 只問兩個辨識性問題，不做方法 sweep：
  - **M**：強事件的證據是否經由 attention 改變事件外、像素不變的 token？
  - **D**：在固定的同一融合族內，實際、label-free、所有條件一致套用的影像修補，是否比 0-encode 路由在弱事件局部排序上有可證明的增量？

## 1. 共同契約

1. 技術前置（任一失敗即停止，不得改規則續跑）：遠端 raw／render parity 全數 exact；fork encoder 無介入 parity max|Δ|≤1e-4、min cos≥0.9999；評分程式對既有分數 parity ≤1e-5；所有安全檢查以顯式例外實作（不得依賴 `assert`）。
2. **Manifest 先行**：所有臂的 view 清單、token 集 K、遮罩陣列、sham 放置都由凍結版程式在 CPU 上產生，存成檔案並記 sha256，之後才能 encode。只編 raster-diff 非空的 view。
3. **Ledger**：所有 runner 共用遠端單一 canonical lock，cap 檢查與預留在同一原子交易；本機以相同 batch ID 鏡像。失敗／中止的預留照算，GPU 時數另記。
4. 評分：query 端只替換受介入的 view；reference 為原 c 的 FINAL token（ref=c）；其餘 view 沿用快取。另報 ref=c̃_FINAL 的敏感度（0 forward）。
5. 統計：base 為單位；base 內條件等權；paired base bootstrap 10,000、seed `20261204`；報正／負 base 數。CI 含 0 不是不劣，也不是「無增量」。

## 2. Block M｜attention 路徑（S 條件、oracle footprint）

- 條件：6 base × S×{SPIKE4_a5, SHIFT128_a3}×{SAME, NEAR, FAR} = 36。
- K（每 view）：c 與 I1 c̃ 影像 pixel 有差的欄 → patch 欄 × 15 列。只編 K 非空的 view（歷史 raster 計數 183；SHIFT128 子集 109；以 §6 manifest 為準）。
- **事件外 token 集 O**：同一 view 中，c 與 c̃ 的 16×16 patch 像素**逐位元相同**的 patch（先驗證；不同者排除）。
- 介入一律成對作用於 **c 與 c̃**（同 view、同 K、同介入）：

| 代號 | 介入 | 角色 |
|---|---|---|
| `KB_ALL` | `key_block` 層 1–12，`cls_mode=both` | **主臂** |
| `KB_CLSOPEN` | 層 1–12，`cls_mode=none` | CLS 政策敏感度（描述） |
| `KB_EARLY` | 層 1–6，`both` | 層段敏感度（描述） |
| `KB_LATE` | 層 7–12，`both` | 層段敏感度（描述） |
| `DISP` | 層 1–12 `both`，但被阻擋的是同 view 中**與 K 等數量、等欄寬、不與 K 相鄰**的位移欄（固定 seed、CPU 先產生） | 空間特異性 sham |
| `ID3` | 末 3 層完全 identity（`include_cls=True`），只做 SHIFT128 子集 | 非事件特異對照（描述） |
| `INTERP` | 固定 renderer 線性內插重繪（oracle 遮罩）；c̃ 側同樣套用 | 像素修補對照（描述） |

- **主量（task-free，token 層）**：layer-12 讀出，對 O 中 token 計 Δ_arm = 平均 (1 − cos(c_arm, c̃_arm))；**配對移除比例** ρ_arm = 1 − Δ_arm／Δ_FINAL（每 base 先對條件與 token 等權平均後再取比例）。另依 O 中 patch 與 K 的欄距（1、2–4、≥5 欄）分層描述。
- **次量（分數層）**：H1 = 與強事件 span 距離 d∈[8, 60] 的時間點。Q_arm^pair = s(c_arm, ref c) − s(c̃_arm, ref c) 在 H1 的平均；LMP 讀出為主、P-only 為次；單位為原始分數與**共同** BASE N0-IQR（不用各臂自有 IQR：M 無正常條件介入）。配對移除比例 R_arm = 1 − Q_arm^pair／Q_FINAL。若某 base 的 Q_FINAL ≤ 0.05×（該 base 中位 N0-IQR），該 base 的 R 標為不可評估，只報絕對差。
- **判定（事前凍結）**：
  - **路徑成立**：`KB_ALL` 的 base 平均 ρ 的 bootstrap CI 下界 > 0、點估計 ≥ .50、≥5/6 base ρ>0；**且** R_KB_ALL 點估計 ≥ .50、CI 下界 > 0；**且** 空間特異：ρ_KB_ALL − ρ_DISP 的 CI 下界 > 0。
  - 只有 token 層成立、分數層未成立：判「token 路徑成立，但對 ViT4TS 分數的傳導未證實」。
  - 未成立：判「本介入未證實路徑」，只限 `key_block` 這種介入；不否定其他機制（Reviewer）。
  - 層段、CLS、ID3、INTERP 一律只作描述；early/late 差異不作層級因果定位（後續層可重寫）。
- 不以 token norm 位置指稱 registers；只報高範數 token 是否落在 K 內（S2D 警示）。

## 3. Block D｜可部署修補 vs 0-encode 路由（144 條件、label-free 遮罩）

- 遮罩：v2 `DET_TRIM_NUM`，每個 outer fold 用該 fold 的凍結 gate 產生；存陣列。修補 view：`linear_interp` 重繪與原圖 raster-diff 非空的 view（歷史計數 676；以 §6 manifest 為準）。`D_KB` 使用與 `D_INTERP` 相同的 view 與 patch 欄。
- **共同融合族與拼接順序（所有 D 臂相同，只差「遮罩外 LMP 來源」）**：
  1. 由來源 X 取得各 view 的 OEWK 分數（未受影響的 view 用快取），照原 stitch 得 LMP_X(t)。
  2. 遮罩內點 **還原** 為原始 stitched LMP(t)（逐值相同）。
  3. 全序列 robust-z（v2 定義）→ 與 full-series robust-z `NUM_knn1_m4` 等權平均。
  4. 遮罩內 clamp：`max(score, rz_orig(LMP))`，rz_orig 用原始 LMP 的全序列統計（與主候選相同）。
  5. 各臂自有 outer-LOBO 1% tau（gate 與 tau 只用其餘五 base 完整輸出）。

| 代號 | 遮罩外 LMP 來源 X | forward |
|---|---|---:|
| `D_NONE` | 原 view（＝主候選；no-op 控制：程式須逐值重現主候選分數） | 0 |
| `D_VIEWEX` | 排除與遮罩±16 相交的 query view；無存活 view 的點以 rz 對齊後的 NUM 取代 | 0 |
| `D_GATE` | 遮罩外、可及點的 LMP 以 rz 對齊後的 NUM 取代（普通 score gating） | 0 |
| `D_KB` | 修補 view 以 `key_block` 層 1–12、`both`（K＝raster 欄）重編 | ≈ 676 |
| `D_INTERP` | 修補 view 以固定 renderer 線性內插重繪後重編 | ≈ 676 |

- 便宜對照（0 forward，同表報）：`BASE_LMP`、`BASE_P`、`TILE_P`、`NUM_knn1_m4`、`ZFUSE`、`ZFUSE_NUM`、`JOINT_P`。Oracle 參照：`ORACLE_SAMEMASK_CT`（僅 S/WS 有 c̃，明標分支契約）、`ORACLE_GOLD`。
- 全部 144 條件同一 routing；N0/N1/BEN/W 誤觸發也照樣修補（manifest 依 fold 列出）。
- **單一主終點**：WS weak local AP。主比較：`D_KB − D_VIEWEX`、`D_INTERP − D_VIEWEX`，兩臂以 Holm 校正（以 bootstrap percentile 的調整信賴水準實作：較小 p 用 97.5%、另一用 95%）。
- **判定類別（事前凍結）**：
  - **安全失敗**：任一守門未過——S-only 強覆蓋差 CI 下界 < −.05 或 inner64 差 CI 下界 < −.10（相對 `D_VIEWEX`）；N0、N1、BEN_LVL、BEN_AMP、W 任一組 point FAR 差 CI 上界 > +.01 或 episodes/1k 差 CI 上界 > +.50。
  - **增量已證實**：未安全失敗，主終點 Holm 校正後 CI 下界 > 0，且（若執行）位移 sham 的點估計 < 該臂增量點估計的 50%。
  - **增量未證實**：其他情形。只有當主終點 90% CI 完全落在 [−.02, +.02] 時，才可另稱「與路由等價（±.02）」；否則稱「未證實、不確定」。
- 次要（全部報表，不影響判定）：VUS、強覆蓋、inner64、far、episodes、joint recall、W-only 弱召回、WS SAME/NEAR/FAR、gate 觸發與遮罩 precision/recall、label-aware matched-FP 診斷（與合法 tau 分開）；另報 `D_KB − D_NONE`、`D_INTERP − D_NONE`、`D_GATE − D_VIEWEX`。
- **條件式 sham**（只在某臂「增量已證實」時執行）：在 CPU 上、看任何 D 結果前，盲建 sham manifest——把該條件的**整個遮罩形狀**平移到不與 gate 段相交的位置，要求 raster 非空 view 數與主臂相同（固定 seed `20261204`，列出所有可行平移）；無法等數者事前列為不可配對子集，sham 比較只在可配對子集進行並對主臂重算同子集。上限 1,400 forward。

## 4. 範圍與不做的事

- 本 pilot 的 144 條件只含 BEN 與一強一弱；**FREQ、contextual、多事件邊界不在範圍**，不得據此下結論（列為未測；新資料確認另行處理 scope 條件）。
- 不做多參數 sweep、不調 margin、不在結果後改判定、不重編 tile、不訓練、不使用 CONFIRM、不生成新 seed 資料。

## 5. Encode 配額（保守計數；以 §6 manifest 取代歷史估計）

| Block | 計算 | 上限 |
|---|---|---:|
| 技術前置 smoke | 21 無介入 parity＋21 全允許 parity＋少量 fork 檢查 | 60 |
| M | 6 個成對臂 × 183 × 2（c、c̃）＋ ID3 109 × 2 ＝ 2,196＋218 | 2,450 |
| D 主臂 | 2 × 676 | 1,400 |
| D 條件式 sham | 0 或 ≤ 1,400 | 1,400 |
| **合計上限** | | **3,910（＋條件式 1,400）** |

- 探索額度 7,000 − 182 − 3,910 = 2,908（若 sham 觸發為 1,508）留作重試與確認擴充；**另保留 2,520 供新資料確認，不得挪用於 pilot**。
- Phase 上限：smoke 失敗即停；M 超過 2,450 或 D 超過 1,400 即停該 block，不得跨 block 借用。GPU-device-hours 全階段 ≤ 4。

## 6. 凍結前必須完成的 CPU 工作（0 encode）

1. S2C：canonical lock 與原子 cap 交易；正式 runner／gate artifacts 路徑凍結；顯式例外取代 assert；同一正式命令的 CPU preflight。
2. S2C：M manifest（K、O 及像素逐位元相同驗證、DISP 欄、ID3 子集）與 D manifest（每 fold 遮罩陣列、raster 非空 view、key 集）＋精確 forward 計數。
3. S2B：D 的拼接與評分程式（依 §3 步驟 1–5），以快取驗證 `D_NONE` 逐值重現主候選、`D_VIEWEX`／`D_GATE` 可重放；條件式 sham 的盲建 manifest。

## 7. v3 補充：凍結前待決項的決定（取代 v2 中相應的模糊敘述）

### 7.1 Manifest 的正式來源

- **D 主臂**：S2B `agents/S2B_routing/pilot_d/d_manifest.json`（sha256 `5be3405e…066fd`）與 S2C `agents/S2C_forkenc/manifests/d_fold_views.csv`（sha256 `aa2e657c…566c5`）由兩個代理獨立產生；主模型逐列比對 676 個 (fold, 條件, view)、key token、patch 欄、pixel 欄**全部一致**。兩者使用同一遮罩檔 `d_fold_masks.npz`（sha256 `d42c4830…815741ea`）。執行時以 S2C 的 `d_fold_views.csv` 為派送清單，S2B 的 `d_manifest.json` 為評分端核對；兩者任一 sha 改變即停止。
- **M**：S2C `manifests/m_manifest.json`、`m_view_manifest.jsonl`、`m_token_masks.npz`（sha 見 S2C Erratum 2），另加 §7.2 的 INTERP 部分。

### 7.2 M `INTERP` 的遮罩定義（oracle，只作機制描述）

- 遮罩＝條件 metadata 中的強事件 span `[start, end)`（label-aware，僅限 Block M）。
- c 側：`x_interp[t] = x[start−1] + (x[end] − x[start−1])·(t − start + 1)/(end − start + 1)`，t∈[start, end)；以 c 的 `Own` fit 重繪。c̃ 側：對 c̃ 的同一 span 做同一內插，仍以 c 的 `Own` fit 重繪。
- 編碼 view：`render(c_interp)` 與 `render(c)` raster-diff 非空的 view（c 與 c̃ 兩側用同一 view 清單）。
- token 層主量照 §2 的 O 定義計算；INTERP 不進入任何判準。
- **退化說明（S2C Erratum 3 實測）**：因內插只用事件外端點，c_interp 與 c̃_interp 的 raw 與影像逐位元相同（366 個輸入去重為 183 forward），所以 INTERP 的配對 Δ 恆為 0、ρ 恆為 1，**沒有資訊量，不報告為移除比例**。INTERP 改報「修補誤差」：O 集上 d(c_interp, c̃_FINAL) = 平均 (1 − cos)，與 d(c_FINAL, c̃_FINAL) 及 d(c_KB_ALL, c̃_FINAL) 並列（後兩者同為相對無介入 c̃ 的距離，只作描述）。

### 7.3 D sham 的觸發、配對與配額

- 正式 sham 清單：S2B `pilot_d/sham_manifest.json`（sha256 `21f3c4b1…3aca0`），盲建於任何 D 結果之前；114 個有遮罩的條件全部可配對，每臂 676 個 view（raster 數與主臂逐條件相同）。
- **逐臂觸發**：`D_KB` 若判「增量已證實」，執行 `D_SHAM_KB`（同一 `key_block` 作用於平移後遮罩）；`D_INTERP` 同理執行 `D_SHAM_INTERP`。兩臂各自上限 700 forward，合計不超過 D_sham phase 上限 1,400。
- 判讀：sham 臂走與主臂完全相同的拼接、融合與 outer-LOBO；若 sham 臂相對 `D_VIEWEX` 的 WS weak local AP 點估計 ≥ 主臂增量點估計的 50%，撤回該臂的「增量已證實」，改判「增量未證實（非事件特異）」。

### 7.4 M `DISP` 的可解子集

- S2C manifest：183 對中 137 對可放置位移欄，46 對不可。空間特異判準 ρ_KB_ALL − ρ_DISP **只在 137 對可解子集上計算**，且 ρ_KB_ALL 在同一子集上重算；全樣本 ρ_KB_ALL 照常報告。

### 7.5 Smoke 清單（凍結）

- 條件 `AR2_202612010001|S|SHIFT128_a3|SAME`：(a) 21 個 view 無介入，對 P1 快取 max|Δ|≤1e-4、min cos≥0.9999；(b) 同 21 view 全允許遮罩，與 (a) 逐值相同；(c) 該條件 M manifest 中 K 非空 view 的 `KB_ALL`（c 側）與 `ID3`（c 側）各一次，要求輸出有限且 O 中 token 的 cos(c_KB, c_FINAL) 不全為 1。合計 ≤ 60。任何一項失敗即停止。

### 7.6 更新後的 forward 計數（以 manifest 為準）

| Phase | 內容 | forward |
|---|---|---:|
| smoke | §7.5 | ≤ 60 |
| M | KB_ALL、KB_CLSOPEN、KB_EARLY、KB_LATE 各 366；DISP 274；ID3 218；INTERP 依 §7.2 manifest（預估 ≤ 400） | ≤ 2,450 |
| D 主臂 | D_KB 676＋D_INTERP 676 | 1,352 |
| D sham（條件式） | 每臂 ≤ 700 | ≤ 1,400 |

若 INTERP 的 manifest 使 M 超過 2,450，刪去 INTERP（它不進入判準），不得改其他臂。

### 7.7 分析程式須在凍結前完成並以快取測試

- `analyze_block_m.py`：O 集 token 距離與 ρ、成對 Q（ref=c，LMP 與 P-only；另報 ref=c̃_FINAL 敏感度）、DISP 子集、base bootstrap 與 §2 判定；以「arm token ＝ FINAL token」的 no-op 輸入測試 ρ=0、R=0。
- `score_block_d.py`／`decide_block_d.py`：S2B 已完成並通過 8 項 CPU 測試（`pilot_d/PILOT_D_SCORER.md`）。

## 8. v4 補充（回應 Sol R3；與前文衝突時以本節為準）

### 8.1 凍結程序（解除 prereg ↔ manifest 的循環依賴）

1. 主模型把本草案定稿為 `PREREG_V1P.md`（去掉 DRAFT 字樣，內容不再含任何會隨程式變動的 sha），寫 `PREREG_V1P.sha256`。
2. 之後產生 `FREEZE_BUNDLE_V1P.json`：綁定 prereg sha、所有 manifest、遮罩、sham 清單、runner、gate、dispatcher、worker、`analyze_block_m.py`、`score_block_d.py`、`decide_block_d.py`、canonical ledger policy 的 sha。runner 只認 bundle；bundle 任一 sha 不符即拒絕。
3. 以 bundle 執行**端到端 CPU dry-run**（mock encoder、fake ledger RPC）：smoke 成功 → M → D 兩臂 → 合成結果的 decide → 條件式 sham 觸發與拒絕路徑 → M／D 分析輸出；全部通過才算可執行。
4. Sol 以 bundle 與 dry-run 紀錄做 R4 確認；通過後主模型 commit＋push（凍結時間以 git 為準），之後才允許 encode。凍結後若需改任何 bundle 內程式，必須記錄為偏差、重建 bundle、重做 dry-run，且不得在看到任何 pilot 輸出後改判定規則。

### 8.2 Ledger 與執行

- 歷史 import 固定為 182；其餘依 phase 已結案 receipt 與 cap 放行（smoke 成功 receipt 是 M／D 的前置）。
- D sham 以 `(phase, arm)` 為單位**原子累計**檢查上限 700（含失敗預留）；同一臂最多重試一次且不得超過 700，否則該臂 sham 判「不可評估」。
- 遠端舊入口（`~/core2612/S2_S2C_forkenc/gpu_pilot.py` 等）不屬於本 pilot，正式命令只能是 bundle 中的 canonical runner。

### 8.3 Smoke（取代 §7.5 (c)）

- `KB_ALL`（c 側）與 `ID3`（c 側）在該條件 K 非空 view 上各一次，兩者都必須：輸出全為有限值，且 O 集中至少一個 token 的 `1 − cos(arm, FINAL) > 1e-6`（float32 計算後轉 float64 比較）。

### 8.4 Block M 補強

- **三個分開的判決**，各自報告，不互相替代：
  1. **token 路徑**：ρ_KB_ALL 點估計 ≥ .50、CI 下界 > 0、≥5/6 base ρ>0。
  2. **分數傳導**：R_KB_ALL 點估計 ≥ .50、CI 下界 > 0；可評估 base（Q_FINAL > .05×該 base 中位 N0-IQR）少於 5 個時判「不可評估」，不得以少數 base 的 CI 判通過。
  3. **空間特異**：在 DISP 可解的 137 對上，同一 O 集逐條件計算 Δ_KB、Δ_DISP、Δ_FINAL，ρ_KB − ρ_DISP 的 CI 下界 > 0；可評估 base 少於 5 個時判「不可評估」。
  - 總結稱「路徑成立」需三者皆過；只過 1 時稱「token 層路徑成立，分數傳導／特異性未證實」，依實際通過項目精確表述。
- 主量使用事前 O；另報 O\K（像素不變且不在被阻擋 key 集內的 patch）作描述。ref=c̃、欄距分層、CLS／early／late、ID3 一律描述。
- INTERP：只報 §7.2 的三個單側距離（同一原始 O、同權重），不報 ρ、R 或成對 Q。
- 分析器須驗證每臂、每側（c／c̃）的 token 鍵與 manifest **完全相同**；只有未被派送的 view 可沿用 FINAL；任何多出或缺少的鍵即停止。

### 8.5 Block D 補強

- **Holm（逐步）**：兩臂各以 base bootstrap 計單側 p（H0：增量 ≤ 0；p = bootstrap 中差值 ≤ 0 的比例，含 0）。依 p 由小到大排序（同值時以 `D_KB` 優先）；第一順位以 97.5% 單側水準檢定（CI 下界 > 0 等價於 p < .025），**未拒絕則停止，第二順位一律不通過**；第一順位拒絕後，第二順位以 95%（p < .05）檢定。
- `D_GATE`：遮罩外、可及點（以 ±16 擴張遮罩定義，同 `D_VIEWEX`）的 LMP 以 `rz_aligned_to(NUM, LMP)` 取代。
- **Sham 一致性**：sham 臂在 §3 步驟 1–5 中一律使用**平移後的遮罩**（步驟 2 的還原、步驟 4 的 clamp、可及區定義），由原遮罩＋`chosen_shift` 重生並核對 `chosen_mask_sha256`；比較只在 114 個可配對條件上進行，同子集重算主臂與 `D_VIEWEX`。
- **Sham 觸發（機械）**：`decide_block_d.py` 對每個主臂輸出 `SAFETY_FAIL`、`NOT_DEMONSTRATED` 或 `PENDING_CONDITIONAL_SHAM`（未安全失敗且 Holm 通過）。只有 `PENDING_CONDITIONAL_SHAM` 的臂可產生 sham 觸發檔；觸發檔綁定 decide 輸出 sha、兩主臂結果 sha 與 bundle sha。**主模型**簽核觸發檔，只確認證據完整，不得選擇或略過任何 PENDING 臂；Sol 只做獨立審查，不是執行審批者。sham 完成後重跑 decide，輸出最終 `DEMONSTRATED`／`NOT_DEMONSTRATED_NONSPECIFIC`／`SHAM_NOT_EVALUABLE`。
- 修補分數快取只接受 runner result manifest 驗證過 fold／arm／view／ref／pixel／score provenance 的檔案；scorer 在讀任何結果前驗證 frozen prereg 與 bundle sha。
- 次要報表須含 WS SAME／NEAR／FAR 的 base 層級統計。

---

附註（草案歷程）：草案 v1–v4 保存在同目錄的 `PREREG_V1P_DRAFT.md`；審查紀錄 `reviews/SOL_R2_REVIEW.md`、`reviews/SOL_R3_REVIEW.md`、`reviews/SOL_R4_REVIEW.md`。
