# MM（memory matching）線與 E 系列證據筆記

範圍：Issue #58 docs-only 證據稽核。0 GPU、0 encode、0 新下載、0 標籤存取；全部內容來自 `git show origin/...` 讀取的已提交檔案。
Refs：`origin/main`（tip d75623c，含 PR #2..#53）、`origin/research/e-layer-midlayer`（0997d52，Draft PR #55）、`origin/research/e-hyb-fusion`（75afb72，Draft PR #57）。
未對 repo 做任何寫入／checkout／fetch。所有數字逐字取自 committed 檔案（路徑 + 最後觸及該檔的 commit 列在 `evidence_rows_MM_E.csv` 的 `source_files_with_commit`）。
**不在 committed 檔案中的數字，一律標 `RECOMPUTED`（本次由 committed per-series CSV 唯讀重算）或 `NOT_ASSESSED`。** 重算數字不是封存／已提交的統計量，只作描述。

## 0. 產出檔與重算說明
- `evidence_rows_MM_E.csv`：26 列（MM-01…MM-15、E-01…E-11）。
- 支撐表：`oewk_vs_m0_all_families.csv`（表 B 全文）、`p3_arm_vs_M0_per_family.csv`（表 C）、`p3_extra_contrasts_recomputed.csv`、`p1_oewk_vs_m0_recomputed.csv`、`mm1_oewk_vs_m0_recomputed.csv`。
- 重算方式與驗證：
  1. P3：用 `p3_metrics.py::boot`（10,000 次，seed 20261102，cluster=`stat_cluster_final`）。對已 committed 的 4 個對比（UCR/WSD 的 AP_k3_ovl−M0、AP_k1_ovl−M0）mean、95% CI、97.5% CI 全部逐位重現（`True`）。
  2. A3/A4/NABDEV/NABU：用 `mmr_local.py::boot`（2,000 次，seed 20261031，series 重抽）。重現 MMR 表 VUS／M2／M1 的 AP_k3_ovl−M0 全部 12 個 mean 與 CI。
  3. NAB 五個 family 以檔名前綴分組（同 `rxf/posthoc/mm_sensitivity.py`）。合併 NAB 的重算 CI 為 [+0.0574, +0.1606]，committed 為 [+0.0575, +0.1563]（MM-D §4），差異來自 bootstrap 抽樣順序，故 family 列只作描述、不當封存結果。
  4. P1 與 MM-1 的 OEWK−M0：P1 macro VUS 0.682／0.543 與 `P1_RESULT.md` §2 一致；MM-1 為 AP(EWMA)，不是 VUS。cluster=(背景, seed)（P1 15 個、MM-1 35 個）。OEWK 不在 MM-1 預註冊假說內。

## 1. 各研究「可以主張／不可以主張」

### MM-1（合成）— `EXPLORATORY`
- 可以：在純正弦＋AR 的合成背景上，多相位背景的相位混合會影響偵測（H2 +0.061 [0.052, 0.071]，n=180）；LEVEL 型事件上洩漏很大（k1_self − k1_ovl = −0.393）；kNN 在重複異常時退化（k1_ovl − M0 LEVEL R=1/4/12 = +0.120、−0.015、−0.067）。
- 不可以：把合成結果外推到真實資料；把 H1 寫成 PASS（依規則 FAIL，原因是基準選錯）；把「相位條件化是唯一滿足三點的 memory 改動」當真實資料結論（MM-2/MM-R 在真實資料上沒有獨立增益）。

### MM-2 + MM-R（真實、全部已讀）— `EXPLORATORY` / `AUDIT_ONLY`
- 可以：在已讀 NAB 上，排除時間重疊的 window-kNN（AP_k3_ovl/AP_k1_ovl）相對 M0 為正（VUS：NABDEV +0.2056 [+0.0706, +0.3576]、NABU +0.0702 [+0.0348, +0.1106]）；A3/A4 的 M2 差 |Δ| ≤ 0.004。
- 不可以：「PCWK 是唯一……」（勘誤 E1）、「勝過 POLY」（NABU M2 +0.0395 [−0.0371, +0.1123]，含 0）、相位條件化有獨立增益（PCWK−AP_k3_ovl NABU M2 −0.0067 [−0.0149, −0.0012]）、用 F1-max over α 當可部署表現。
- 資料帳：嚴格判定「沒有任何未碰過的資料集，預設狀態為 `CONFIRM_BLOCKED`」。

### MM-D、RXF 與事後敏感度— `EXPLORATORY` / `AUDIT_ONLY`
- 可以：在這批已讀 NAB 上，排除重疊鄰居是觀察到的主要機制（RXF F1 +0.0263 [+0.0104, +0.0438]；乾淨的 cardinality 效果 F2 +0.0013 [−0.0012, +0.0046]）；k=1 的時間排除效果更大（NABU +0.0593 [+0.0365, +0.0827]）。
- 不可以：
  1. 「增益的 95% 來自時間排除」當不變量（RXF S1：代數恆等式，僅限這三個 arm 與這批 NAB）。
  2. 「cardinality 效果普遍為 0」（S2；98% 來自單一序列 exchange-3_cpc_results）。
  3. 跨 family 穩健（Tweets +0.0006、Traffic +0.0106，D1 的 Traffic −0.0043）。
  4. NABU 在 k=3 已確認（+0.0126 [−0.0026, +0.0286]）。
  5. k=3 優於 k=1（NAB macro VUS AP_k1_ovl 0.4867 vs OEWK 0.4830；AP_k3_ovl−AP_k1_ovl −0.0036 [−0.0134, +0.0076]）。
  6. 方法新穎性（MP exclusion zone、MuSc、ViT4TS all-pairs 均有先例）。

### P0（資格稽核）— `AUDIT_ONLY`
- 可以：把凍結名單 UCR 83／WSD 79 作為 `SEQUENCE_DISJOINT_WITHIN_FAMILY_VALIDATION`；UCR 152 條非 eval 候選中 58 條（約 38%）與已讀 Eva 內容重疊。
- 不可以：source-disjoint／新 family；用 `ucr_source` 欄（`UNTRUSTED_FALLBACK_TO_CONTENT_CLUSTERS`，tr 一致率 0.00877）；假設內容群集等於病人／機台獨立。

### P1（合成否證）— `EXPLORATORY`
- 可以：事前計數模型被否證（k=3 在 R=2 幾乎不被 masking：masking 比 0.962 vs k1 0.854）；H1a +0.0685 [+0.0357, +0.1046]，但在 R=1 k1 較好（k3−k1 −0.015 [−0.028, −0.001]）；kNN 對稀有正常模式誤報較高（前 q 名落在稀有正常段 0.60 vs median 0.45）。
- 不可以：H2 寫成「沒有自我遮蔽」（有方向、未達門檻：比例 0.60 > 0.5）；解釋 k3 例外時引用「每窗口獨立 min-max」（P51 R1 勘誤）；把 H1a 當真實資料泛化（BURST +0.109 vs BUMP +0.028；OU +0.142、RG +0.044、TT +0.020，事後）。

### P3 UCR — `CONFIRMED_WITHIN_SCOPE`
- 可以：在 P0 凍結、P2 封存的 82 條 UCR 上，OEWK−M0 = +0.2901，97.5% CI [+0.2177, +0.3650]，73/6，且每個 domain 單獨與任一 leave-one-domain-out 下界皆 >0（Medical +0.2870、Facility +0.3116、HumanActivity +0.2496）。
- 不可以：
  1. source-disjoint 或新 family 的 holdout（82 條=82 個內容群集，cluster bootstrap 等同逐序列）。
  2. 把 +0.2901 全部歸因於時間排除（S1 +0.0016 [−0.0087, +0.0124]）或單純 k-th aggregation（固定路徑算術拆解：原型壓縮 +0.1235、距離聚合 +0.1650；第一步同時混入 self-matching set 的變化，不是隔離的因果比例）。
  3. 穩健勝過 MP（95% [+0.0041, +0.1724]，97.5% [−0.0087, +0.1853]；Facility −0.0695，7/14）；MP 只是 TSB-AD 預設 MP，非 UCR 上最強的 MP／DAMP。
  4. k=3 較好（k1 好 0.0328，60/10）。
  5. 速度／部署優勢（GPU encode 466.7 s 不是端到端；arm 4,870.7 s；峰值 29,187.7 MiB）。

### P3 WSD — `INCONCLUSIVE`
- 可以：OEWK−M0 = +0.0203，97.5% CI [−0.0323, +0.0757]，36/39（主要判定不確定）；時間排除對 k=3 有效（S1 +0.0443 [+0.0270, +0.0643]）；k3 比 k1 好（+0.0457 [+0.0273, +0.0670]）。
- 不可以：說 OEWK 在 WSD 改善 ViT4TS；把 S3「BEATS POLY」當增量（M0−POLY 已 +0.241）；用 α=0.01 的 F1（0.602 vs 0.395）取代主要判定。median 類 arm 最好（AP_med_self 0.6625 > OEWK 0.6464）。

### P51 勘誤與 claim 限縮 — `AUDIT_ONLY`
- 可以：引用其更正（preprocess 為整條序列 detrend+MinMax、ylim (0,1)；29,187.7 MiB 非 GB；軸分解）。
- 不可以：把任何一件事推論成另一件：合併 PR、主判定 PASS、統計獨立性、方法新穎性、部署優勢。目前不存在不看標籤的 k 選擇機制，不可事後改選 k。

### E-CTX-0（合成）— E1 `CONFIRMED_WITHIN_SCOPE`、E2 `NEGATIVE_STOP`
- 可以：在 7 個合成背景、28 個 series、w240 下，改變一個 patch column 會改變遠處 pixel-identical patch 的 token（E1 0.0421 [0.0407, 0.0436] = 0.18 Ḡ；C0 為 0 ⇒ 來自 attention）；patch 層級 FAR 沒有因此上升（E2 −0.0010 [−0.0021, +0.0001]）；`REPRODUCED_EXACT`。
- 不可以：說 context leakage 有害（E2 未達）；resolution vs attention 的任何主張；融合時間分數遠端位移、mid-layer 較局部／較敏感（post hoc，未檢定）；推廣到真實資料。
- 程序註記：執行是 owner 在 Reviewer `NO_PROTOCOL_SEAL / GPU_NO_GO` 之後授權的，不是 Reviewer PASS。

### E-LAYER — Stage A `EXPLORATORY`；Stage B0 `NEGATIVE_STOP`；Stage B `HARM`
- 可以：Stage A：B6−A0 在已讀 A3 +0.0297 [+0.0017, +0.0511]（82/100）；Stage B（unread SMD 為主，n=44）：B6−A0 −0.0501 [−0.0889, −0.0124]（11/44）⇒ `STAGE_B_HARM`；machine-cluster（27）下仍為負（−0.0507 [−0.0950, −0.0118]）。
- 不可以：把 B6 當改進；把 Stage A 訊號視為成立（它在 Stage B 反轉）；把 SMD 結果當標準 SMD benchmark（標籤是 interpretation_label 聯集的 proxy）；視其為 label-blind 選取（以有標記點預篩）；以 SMD（40/44）泛化到其他來源。

### E-HYB — Stage A `EXPLORATORY`（`NO_NONINFERIOR_CANDIDATE`）；Stage B `NOT_RUN`
- 可以：在已讀資料上，所有 label-free 融合在 NAB／SMD 上至少一個 group 劣於 A0（無 admissible candidate）；H_max 在 A3/A4 +0.376／+0.349，但 NABDEV／NABU／ELB_SMD −0.072／−0.106／−0.076；只有以 dataset identity 為依據的 router 處處獲勝。
- 不可以：任何改進主張；說 spike gate 可行（κ 中位數 A3 1.71、SMD 7.79，方向錯）；說 Stage B 已驗證非劣（未執行，B1 偏離計畫）。

## 2. (b) OEWK（AP_k3_ovl）vs M0 跨族「大贏／小輸」表（表 B）
標籤規則（本次手工、機械式）：BIG_WIN = Δ ≥ 0.05 且 95% CI 下界 > 0；SMALL_WIN = 下界 > 0 但 Δ < 0.05；NO_DIFFERENCE = CI 含 0；LOSS = Δ < 0 且 CI 上界 < 0；`NEG_POINT_EST` = Δ < 0 但 CI 含 0（負向點估計／未確認損失，原名 SMALL_LOSS）。F1 列無 CI，標 `NEG_POINT_EST_NO_CI`，僅表方向。
指標以 VUS-PR 為主（MM-1 例外為 AP-EWMA）。A3/A4 VUS 與 M2、固定 α=0.01 F1 方向不一致，並列。

| family | metric | n | OEWK_macro | M0_macro | delta_OEWK_minus_M0 | CI | better_worse | label | provenance |
|---|---|---|---|---|---|---|---|---|---|
| UCR (P3) | VUS-PR | 82 | 0.4826 | 0.1924 | +0.2901 | 97.5% [+0.2177, +0.3650]; 95% [+0.2262, +0.3557] | 73/6 | BIG_WIN | COMMITTED |
| WSD (P3) | VUS-PR | 79 | 0.6464 | 0.6261 | +0.0203 | 97.5% [-0.0323, +0.0757]; 95% [-0.0258, +0.0680] | 36/39 | NO_DIFFERENCE (INCONCLUSIVE) | COMMITTED |
| A3 (Yahoo, MM-2/MM-D/MMR) | VUS-PR | 100 | 0.455 | 0.4404 | +0.0146 | 95% [+0.0020, +0.0275] | 60/37 (3 ties) | SMALL_WIN | COMMITTED |
| A3 | M2 (EWMA AP) | 100 | NOT_ASSESSED | NOT_ASSESSED | +0.0010 | 95% [-0.0018, +0.0038] | 62/37 (1 tie) | NO_DIFFERENCE | COMMITTED |
| A3 | fixed α=0.01 pooled F1 | 100 | 0.412 | 0.435 | -0.023 (F1 difference; no CI) | NOT_ASSESSED | TP/FP/FN 255/45/684 vs 273/44/666 | NEG_POINT_EST_NO_CI（原 SMALL_LOSS） | COMMITTED |
| A4 (Yahoo, MM-2/MMR) | VUS-PR | 100 | 0.2796 | 0.2684 | +0.0112 | 95% [-0.0064, +0.0320] | 54/45 (1 tie) | NO_DIFFERENCE | COMMITTED |
| A4 | fixed α=0.01 pooled F1 | 100 | 0.282 | 0.291 | -0.009 (F1 difference; no CI) | NOT_ASSESSED | 145/49/690 vs 150/45/685 | NEG_POINT_EST_NO_CI（原 SMALL_LOSS） | COMMITTED |
| NABDEV (Art 6 + AdEx 5) | VUS-PR | 11 | 0.5415 | 0.336 | +0.2056 | 95% [+0.0706, +0.3576] | 9/2/0 | BIG_WIN (n=11) | COMMITTED |
| NABU (AWS 16 + Traffic 7 + Tweets 10 labeled) | VUS-PR | 33 | 0.4635 | 0.3934 | +0.0702 | 95% [+0.0348, +0.1106] | 26/7/0 | BIG_WIN (moderate) | COMMITTED |
| NAB combined (NABDEV+NABU) | VUS-PR | 44 | 0.483 | 0.379 | +0.1040 | 95% [+0.0575, +0.1563] | NOT_ASSESSED (本次重算 35/9) | BIG_WIN | COMMITTED |
| NAB family: Art | VUS-PR | 6 | 0.6798 | 0.3037 | +0.3761 | 95% [+0.2136, +0.5745] (series bootstrap 2,000, seed 20261031) | 6/0 | BIG_WIN (n=6) | RECOMPUTED |
| NAB family: AdEx | VUS-PR | 5 | 0.3756 | 0.3746 | +0.0010 | 95% [-0.0420, +0.0364] (series bootstrap 2,000, seed 20261031) | 3/2 | NO_DIFFERENCE | RECOMPUTED |
| NAB family: AWS | VUS-PR | 16 | 0.4919 | 0.3876 | +0.1044 | 95% [+0.0402, +0.1824] (series bootstrap 2,000, seed 20261031) | 11/5 | BIG_WIN | RECOMPUTED |
| NAB family: Traffic | VUS-PR | 7 | 0.5576 | 0.5689 | -0.0113 | 95% [-0.0692, +0.0284] (series bootstrap 2,000, seed 20261031) | 5/2 | NEG_POINT_EST（未確認損失；CI 含 0；原 SMALL_LOSS） | RECOMPUTED |
| NAB family: Tweets | VUS-PR | 10 | 0.3522 | 0.2798 | +0.0724 | 95% [+0.0522, +0.0938] (series bootstrap 2,000, seed 20261031) | 10/0 | SMALL_WIN | RECOMPUTED |
| NAB combined (NABDEV+NABU) | fixed α=0.01 pooled F1 | 44 | 0.626 | 0.455 | +0.171 (F1 difference; no CI) | NOT_ASSESSED | TP/FP/FN 62/42/32 vs 60/110/34 | BIG_WIN | COMMITTED |
| UCR (P3) | fixed α=0.01 pooled F1 | 82 | 0.293 | 0.128 | +0.165 (F1 difference; no CI) | NOT_ASSESSED | 60/268/22 vs 37/461/45 | BIG_WIN | COMMITTED |
| WSD (P3) | fixed α=0.01 pooled F1 | 79 | 0.602 | 0.395 | +0.207 (F1 difference; no CI) | NOT_ASSESSED | 225/120/178 vs 142/174/261 | BIG_WIN (secondary metric only) | COMMITTED |
| Synthetic P1 (H1+H2, T=6000, 390 series) | VUS-PR | 390 | 0.682 | 0.543 | +0.1389 | 95% [+0.0354, +0.2528] (cluster=(bg,seed) 15, 2,000 resamples, seed 20261102) | 265/125 | BIG_WIN (pooled) | RECOMPUTED |
| Synthetic P1 R=1 | VUS-PR | 120 | NOT_ASSESSED | NOT_ASSESSED | +0.2271 | 95% [+0.1250, +0.3442] | 109/11 | BIG_WIN | RECOMPUTED |
| Synthetic P1 R=2 | VUS-PR | 90 | NOT_ASSESSED | NOT_ASSESSED | +0.2108 | 95% [+0.0863, +0.3444] | 66/24 | BIG_WIN | RECOMPUTED |
| Synthetic P1 R=3 | VUS-PR | 90 | NOT_ASSESSED | NOT_ASSESSED | +0.1075 | 95% [+0.0075, +0.2133] | 56/34 | SMALL_WIN | RECOMPUTED |
| Synthetic P1 R=5 | VUS-PR | 90 | NOT_ASSESSED | NOT_ASSESSED | -0.0191 | 95% [-0.1203, +0.0899] | 34/56 | NO_DIFFERENCE | RECOMPUTED |
| Synthetic P1 R=5,L>=120 | VUS-PR | 60 | NOT_ASSESSED | NOT_ASSESSED | -0.0665 | 95% [-0.1273, -0.0032] | 20/40 | LOSS | RECOMPUTED |
| Synthetic MM-1 (315 anomalous series; 非 VUS) | AP (EWMA) | 315 | 0.2808 | 0.2645 | +0.0164 | 95% [+0.0029, +0.0305] (cluster=(bg,seed) 35, 2,000, seed 20261031) | 123/171 | SMALL_WIN (pooled) | RECOMPUTED |
| Synthetic MM-1 SPIKE | AP (EWMA) | 105 | NOT_ASSESSED | NOT_ASSESSED | -0.0129 | 95% [-0.0143, -0.0114] | 7/78 | LOSS (小幅，點異常地板) | RECOMPUTED |
| Synthetic MM-1 LEVEL R=1 | AP (EWMA) | 35 | NOT_ASSESSED | NOT_ASSESSED | +0.1055 | 95% [+0.0526, +0.1638] | 25/9 | BIG_WIN | RECOMPUTED |
| Synthetic MM-1 LEVEL R=12 | AP (EWMA) | 35 | NOT_ASSESSED | NOT_ASSESSED | -0.0585 | 95% [-0.0790, -0.0366] | 5/30 | LOSS | RECOMPUTED |
| Synthetic MM-1 PHASE R=1 | AP (EWMA) | 35 | NOT_ASSESSED | NOT_ASSESSED | +0.1091 | 95% [+0.0484, +0.1819] | 31/4 | BIG_WIN | RECOMPUTED |
| Synthetic MM-1 PHASE R=12 | AP (EWMA) | 35 | NOT_ASSESSED | NOT_ASSESSED | -0.0119 | 95% [-0.0271, +0.0030] | 14/21 | NO_DIFFERENCE | RECOMPUTED |

### 讀法
1. **大贏集中在三處：** UCR（+0.2901）、NAB 的 Art／AWS（Art +0.3761、AWS +0.1044，RECOMPUTED）、合成 R≤3 的 P1／LEVEL・PHASE R=1。
2. **小輸／無差異：**
   1. A3/A4 的 M2 與 VUS 近 0（A3 VUS +0.0146 [+0.0020, +0.0275]；A4 +0.0112 [−0.0064, +0.0320]）。
   2. 固定 α=0.01 的 F1 在 A3（0.435 → 0.412）、A4（0.291 → 0.282）反而下降。
   3. NAB Traffic（−0.0113，RECOMPUTED，CI 含 0）、AdEx（+0.0010）。
   4. 合成 SPIKE（−0.0129 [−0.0143, −0.0114]，7/78）、LEVEL R=12（−0.0585）、P1 R=5 且 L≥120（−0.0665 [−0.1273, −0.0032]，20/40；committed macro：R=5,L=120 OEWK 0.5253 vs M0 0.5741，L=240 0.5182 vs 0.6023）。
3. **WSD 是反例：** VUS +0.0203 無法與 0 區分，但 α=0.01 F1 為 0.602 vs 0.395（TP 225 vs 142）。兩個指標在同一 family 不一致，不得只引用其中一個。
4. **UCR 的大贏部分反映 M0 在該 family 本來就弱**（解讀，非檢定）：UCR M0 macro 0.1924 < MP 0.3951；M0−MP = −0.2026 [−0.299, −0.108]。WSD 的 M0 為 0.6261，M0−POLY +0.241。

### 表 C：P3 各 family 每個 arm 對 M0（VUS，配對差；`prov`=COMMITTED 者為已提交統計量，RECOMPUTED 者為本次重算）
MP／POLY 的 committed 版本是 M0−X，下表符號已反轉；詳見 `p3_arm_vs_M0_per_family.csv` 的 provenance 欄。AP_med_self 的 committed 來源為 `p51_review/out/r3_matched_contrasts.csv@f6a7cb4`。

| family | arm | macro_VUS | mean | CI95 | CI97.5 | b/w | prov |
|---|---|---|---|---|---|---|---|
| UCR | AP_k3_ovl | 0.4826 | 0.2901 | [0.2262, 0.3557] | [0.2177, 0.365] | 73/6 | COMMITTED |
| UCR | AP_k1_ovl | 0.5153 | 0.3229 | [0.256, 0.3907] | [0.246, 0.3998] | 73/6 | COMMITTED |
| UCR | AP_med_self | 0.3159 | 0.1235 | [0.0809, 0.17] | [0.0746, 0.1773] | 62/15 | COMMITTED |
| UCR | AP_med_ovl | 0.3158 | 0.1233 | [0.0808, 0.1698] | [0.0744, 0.1769] | 62/15 | RECOMPUTED |
| UCR | AP_k3_self | 0.481 | 0.2885 | [0.2231, 0.3551] | [0.2135, 0.3654] | 71/10 | RECOMPUTED |
| UCR | AP_k1_self | 0.4367 | 0.2442 | [0.1715, 0.3181] | [0.1619, 0.3289] | 66/16 | RECOMPUTED |
| UCR | MP | 0.3951 | 0.2026 | [0.108, 0.299] | [0.0943, 0.3123] | 53/28 | COMMITTED |
| UCR | POLY | 0.135 | -0.0574 | [-0.129, 0.0117] | [-0.1398, 0.0211] | 37/45 | RECOMPUTED |
| UCR | DIFF | 0.0479 | -0.1445 | [-0.2019, -0.0925] | [-0.212, -0.0854] | 20/62 | RECOMPUTED |
| WSD | AP_k3_ovl | 0.6464 | 0.0203 | [-0.0258, 0.068] | [-0.0323, 0.0757] | 36/39 | COMMITTED |
| WSD | AP_k1_ovl | 0.6007 | -0.0254 | [-0.0791, 0.0293] | [-0.0856, 0.0367] | 32/43 | COMMITTED |
| WSD | AP_med_self | 0.6625 | 0.0363 | [0.0162, 0.0596] | [0.0139, 0.0634] | 48/24 | COMMITTED |
| WSD | AP_med_ovl | 0.6618 | 0.0357 | [0.0157, 0.0589] | [0.0133, 0.0626] | 48/24 | RECOMPUTED |
| WSD | AP_k3_self | 0.6021 | -0.0241 | [-0.0699, 0.0233] | [-0.0767, 0.0303] | 32/44 | RECOMPUTED |
| WSD | AP_k1_self | 0.5039 | -0.1222 | [-0.167, -0.0769] | [-0.1731, -0.0694] | 21/57 | RECOMPUTED |
| WSD | MP | 0.0249 | -0.6012 | [-0.6632, -0.5379] | [-0.6704, -0.53] | 2/77 | RECOMPUTED |
| WSD | POLY | 0.3851 | -0.241 | [-0.3336, -0.1498] | [-0.3473, -0.1361] | 23/56 | COMMITTED |
| WSD | DIFF | 0.1707 | -0.4555 | [-0.5142, -0.3954] | [-0.5214, -0.388] | 3/76 | RECOMPUTED |

額外重算（`p3_extra_contrasts_recomputed.csv`）：UCR OEWK−AP_med_self +0.1666 [+0.1234, +0.2129]（75/3）；WSD OEWK−AP_med_self −0.0161 [−0.0670, +0.0356]（31/43），即 WSD 上 OEWK 不優於 median-self。

### 固定 α=0.01 pooled F1（committed）
| family | M0 | OEWK | AP_k1_ovl | 來源 |
|---|---|---|---|---|
| UCR | 0.128 | 0.293 | 0.313 | p3_summary.json@ba37afc |
| WSD | 0.395 | 0.602 | 0.575 | p3_summary.json@ba37afc |
| A3 | 0.435 | 0.412 | 0.375 | MMR_RECONCILIATION.md@4632a75 |
| A4 | 0.291 | 0.282 | 0.267 | MMR_RECONCILIATION.md@4632a75 |
| NABDEV | 0.545 | 0.625 | 0.647 | MMR_RECONCILIATION.md@4632a75 |
| NABU | 0.442 | 0.626 | 0.615 | MMR（0.626）／MMD（0.627） |

## 3. UCR 來源身分缺口與 within-family sequence-disjoint 資格
1. **來源對照不可信：** `ucr_tr_match_rate` = 0.008771929824561403（=2/228，遠低於預先門檻 0.9）⇒ `ucr_source_mapping` = `UNTRUSTED_FALLBACK_TO_CONTENT_CLUSTERS`（`p0_final.json@c9b2448`）。
   - `same_source_as_read`、`strict_eligible`：`NOT_ASSESSED`。
   - `p0_eligibility.csv` 的 `ucr_source` 欄「不得使用」。
2. **群集數＝序列數：** UCR 83=83、P3 範圍 82=82；WSD 79=79。因此 P3 的 cluster bootstrap 等同逐序列 bootstrap，不保證不同病人／設備／原始來源。
3. **資格條件（P0 §1 四項）：** 從未被本專案讀過、未用於模型選擇（Tuning 排除：UCR 6／WSD 5）、與已讀序列無內容重疊（containment <0.05；ELIGIBLE 最大 UCR ≤0.041、WSD ≤0.043）、候選間無重疊。UCR 另有 58 條與已讀重疊、11 條候選間重複被排除；WSD 6 與 1。
4. **只能稱** `SEQUENCE_DISJOINT_WITHIN_FAMILY_VALIDATION`：UCR Eva 70 與 WSD Eva 20 已在 E-EXPAND X 讀過（90 條）。
5. **未覆蓋：** 同病人、同機台但內容不重疊的片段；UCR domain 僅 3 個（Medical 54／Facility 22（P3 為 21）／HumanActivity 7），WSD 只有 WebService 一個 domain；成本政策（n_windows ≤4000）排除 1 條 Facility 序列（`76dee32c07a9`，14,958 窗口）。
6. **敏感度：** containment <0.01 的子集 UCR 75／WSD 69（P0 只報告，未用於 P3 結論）。

## 4. (c) 矛盾與缺口
1. **C1 README 與 main 狀態不一致。** `mm/README.md`（最後觸及 commit f6a7cb4）仍寫 PR #51「維持 Draft」，但 main 已含 `04b9d86 Merge pull request #51`，且 E-CTX 預註冊也稱「after PR #51 merge」。README 該句屬過時，不是新判定。
2. **C2 機制歸因逐階段改寫。**
   1. MM-2：排除重疊的 window-kNN 是穩定贏家。
   2. RXF（NAB）：時間排除是主要機制。
   3. P3_RESULT 初稿（UCR）：重疊排除對 k3 無效，「增益來自 median→kNN」。
   4. P51 R3：沿固定路徑的算術拆解為原型壓縮 +0.1235、距離聚合 +0.1650、時間排除約 0；不是隔離的因果比例（M0→AP_med_self 同時改變 self-matching set）。
   結論：機制依 family 不同（NAB／WSD：時間排除；UCR：壓縮＋聚合），沒有單一主要機制。P3_RESULT 的原句已被更正但原文保留（以 P51 為準）。
3. **C3 k 的選擇證據互相矛盾。** k=3 的選擇理由是抗 masking：P1 合成支持（+0.0685），但 R=1 時 k1 較好（−0.015）；UCR（每條恰 1 事件）k1 較好（k3−k1 −0.0328，10/60）；WSD（事件數中位 4）k3 較好（+0.0457）；已讀 NAB 兩者無差（−0.0036）。E-CTX 預註冊把這個模式稱為「consistent with an event-count hypothesis；not causally isolated」。目前沒有不看標籤的 k 規則（P51 R6）。
4. **C4 同一個事實錯誤跨文件。** P1_DESIGN §2 與 P1_RESULT §3.1 的「每窗口獨立 min-max」、以及 E-CTX v0 §1.1 的「重複波形跨窗口 pixel-identical」；上游實為整條序列 detrend+MinMax、ylim (0,1)。kuo 端 `preprocess.py` bytes `NOT_ASSESSED`（`SHA256SUMS` 未記錄）。另有 P3_RESULT「29.2 GB」應為 29,187.7 MiB。
5. **C5 資料帳（read-status）連鎖消耗。**
   1. P3 的 UCR 82／WSD 79 現已讀過；P0 排除的 UCR 候選（58 近重複＋11 候選間＋Tuning 6）不是乾淨資料。
   2. E-LAYER Stage B 的 46 條 SMD 等為 unread confirm，之後 ELB44 在 E-HYB Stage A 被當選擇資料而成為已讀。
   3. B0 v3 的 720 條 `NOT_SELECTED_QUOTA` SMD 通道仍未被內容測試、渲染或評分（E-HYB B1），但已依非常數＋`interpretation_label` ≥ 1 點預篩；分屬 28 台 machine，E-LAYER 未讀的只有 5 台（R2 更正）。
   4. P0 的分類已窮盡：UCR 非 eval 152 = 83 ELIGIBLE + 58 近重複已讀 + 11 候選間重複；WSD 非 eval 86 = 79 + 6 + 1（P0_RESULT.md@c9b2448 §2 的算術核對）。P3 之後 UCR/WSD 沒有剩餘的已稽核乾淨序列。
6. **C6 E 系列因果鏈被打斷。** E-CTX 的 mid-layer 觀察（B6 較局部、較敏感）是合成、post hoc，並成為 E-LAYER 的動機；E-LAYER Stage A（A3 +0.0297）在 Stage B 反轉成 −0.0501。E-CTX E2 本身為 NEGATIVE_STOP（未觸發 E-CTX-1）。
7. **C7 S3「必須擊敗」的語意。** UCR 對 MP 在 95% 為 BEATS，97.5% CI 含 0，Facility 為負，去 Medical 或 HumanActivity 後含 0；WSD 對 POLY 的 BEATS 是因 POLY 本來就弱（M0−POLY +0.241）。P2 指定比較對象的依據（E-EXPAND：MP 0.340／POLY 0.411）屬已讀資料，本次未重驗（`NOT_ASSESSED`）。
8. **C8 CI 慣例不一。** P3 主要判定：10,000 次、cluster、97.5%（Bonferroni）；MM-2／MMR／MMD：2,000 次、series、95%；P1：15 clusters、2,000 次；E-CTX：28 series、stratified；E-LAYER 的 sealed bootstrap 把 channel 當獨立，事後才有 machine-cluster。不同研究之間的 CI 不可直接比較。
9. **C9 指標方向不一致。** A3/A4：VUS 小正、固定 α F1 下降；WSD：VUS 不確定、F1 大贏；F1-max over α 是看標籤選出的操作點，勘誤 E4 已棄用。
10. **C10 判定統計量歧義。** MM-D D3/D4 依 |mean Δ| PASS，依 mean|Δ| 則 D3 0.0210、D4 0.0102 FAIL；「約一半」與「約 95%」都是代數分解，不是因果比例。
11. **C11 Reviewer 標籤缺口。** committed 檔案中有逐字標籤的：MM-1/2（`MM1_MM2_EXPLORATORY_ACCEPTED / MM3_PROTOCOL_REVISION_REQUIRED`）、MM-D、RXF、P3/P51 gate、E-CTX v0（`NO_PROTOCOL_SEAL / GPU_NO_GO`）。沒有逐字標籤的（`NOT_ASSESSED`）：MMR 本身、P0、P1、E-CTX v1 結果與 repro（review 5754763953）、E-LAYER（review 5756080754）、E-HYB。本次依政策未讀 PR／issue 留言。
12. **C12 NOT_ASSESSED 清單（需要重新 encode 或額外資料）：**
    1. 原型壓縮 vs 自身排除的分離（需 M1 arm，`mmx_score.py` 未輸出）。
    2. size-matched 隨機參考、打亂相位對照。
    3. AP_med_self 是否等於論文 all-pairs。
    4. 渲染時間與端到端成本。
    5. 修正契約後的相位條件化（MM_NEXT v2 §3，未授權）。
    6. A4 在 MM-D／RXF 未納入。
    7. MM-1 doc 稱 16 個 arm，per-series CSV 只有 15 個 arm label（小問題；未查明差異）。
13. **C13 E-LAYER Stage B 的選取路徑。** 依序：B0 v1 不足 → A1（修正排除規則）→ B0 v2 仍不足 → A2（owner 授權新外部資料 SMD，forward cap 3,000→25,000）。SMD 為 label-presence 預篩、proxy 標籤、transductive 評分、40/44 同一來源，且每機台 ≤2 條（17 台 2 條）。這是 owner 授權的 amended unread-source evaluation，不是 Reviewer PASS。
14. **C14 E-HYB 偏離。** Stage B 因預註冊沒有規範 `NO_NONINFERIOR_CANDIDATE` 的後續而被 B1 取消（揭露的偏離）；理由合理（保留 unread SMD），但代表 P1／P2 標籤從未檢定。

## 5. 最重要的數字（15 個；完整含 commit 見 submit 的 key_numbers）
1. UCR OEWK−M0 +0.2901，97.5% CI [+0.2177, +0.3650]，73/6（p3_summary.json@ba37afc）。
2. WSD OEWK−M0 +0.0203，97.5% CI [−0.0323, +0.0757]，36/39 ⇒ INCONCLUSIVE（同）。
3. UCR S1 +0.0016 [−0.0087, +0.0124]；WSD S1 +0.0443 [+0.0270, +0.0643]（同）。
4. UCR OEWK−MP +0.0875，95% [+0.0041, +0.1724]，97.5% [−0.0087, +0.1853]；Facility −0.0695（r2_ucr_domain_lodo.csv@f6a7cb4）。
5. UCR S2 k3−k1 −0.0328 [−0.0470, −0.0206]；WSD +0.0457 [+0.0273, +0.0670]（p3_summary.json@ba37afc）。
6. UCR 軸分解 +0.1235／+0.1650／+0.0016（r3_matched_contrasts.csv@f6a7cb4）。
7. RXF F1 +0.0263 [+0.0104, +0.0438]；F2 +0.0013 [−0.0012, +0.0046]（RXF_RESULT.md@6c6e519）。
8. MM-D D1 +0.0142 [+0.0013, +0.0291]；拿掉 art_daily_nojump +0.0092 [−0.0008, +0.0191]（MMD_RESULT.md@6c6e519）。
9. P1 H1a +0.0685 [+0.0357, +0.1046]；H1c R=1 −0.015 [−0.028, −0.001]（p1_summary.json@fc617e8）。
10. P0：UCR 83／WSD 79；tr 一致率 0.00877（p0_final.json@c9b2448）。
11. E-CTX E1 0.0421 [0.0407, 0.0436]；E2 −0.0010 [−0.0021, +0.0001]（E_CTX_RESULT.md@479ac40）。
12. E-LAYER Stage A B6−A0（A3）+0.0297 [+0.0017, +0.0511]（E_LAYER_A_RESULT.md@e1d7600）。
13. E-LAYER Stage B B6−A0 −0.0501 [−0.0889, −0.0124]，11/44 ⇒ STAGE_B_HARM（E_LAYER_B_RESULT.md@1bc1a6c）。
14. E-LAYER machine-cluster −0.0507 [−0.0950, −0.0118]（E_LAYER_B_APPENDIX.md@20140e4）。
15. E-HYB H_max A3 +0.376／A4 +0.349，NABDEV −0.072／NABU −0.106／ELB_SMD −0.076；G_10 ELB_SMD −0.054 [−0.080, −0.027]（E_HYB_A_RESULT.md@75afb72）。
