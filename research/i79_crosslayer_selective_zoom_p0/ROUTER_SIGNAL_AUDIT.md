# ROUTER_SIGNAL_AUDIT — 可部署 router 分數的定義、證據與結構障礙

所有表格由 `p0_evidence/p0_evidence.py` 從已提交 CSV 算出；那些 CSV 由已讀標籤產生 → 本文件所有數值皆 **EXPLORATORY / POST-HOC**，不得作為確認證據。程式出處以 `檔案:行` 標註（我在 main @ `ce7dcf7`、PR #77 @ `ef74fb0`、PR #78 @ `3a68735` 的原始碼上複核過）。

## 1. 可部署分數的定義（若要做 F0，必須逐字沿用）

| 項目 | 定義 | 出處／理由 |
|---|---|---|
| 影像 | 上游 `draw_image`，240 點窗、step 60、240×240、1 px/pt，**整條序列** detrend＋min-max | `pxd1.py:29,37`；`mm_common.py:7-9`。整條序列正規化 ⇒ **只能離線**。 |
| 層 | B3 = `ln_post(x3)[:,1:]`、B6 = `ln_post(x6)[:,1:]`、FINAL = `ln_post(x12)[:,1:]`（open_clip `encode_image` 未投影 token），皆 225×896，共用 `ln_post` | `eread_score.py:2-4,43-58`；E-READ 閘門 GA 0.0（`EREAD_RESULT.md` §1）。**不得**混用 E-LAYER 的無 LN B6 或 G2 的 unit-LN B3。 |
| 一次 forward | 三層由同一次 hooked forward 取得，encode 不增加；但 matching 成本 ×層數 | `eread_score.py:43`；`REPO_CONTRACT_AUDIT.md` §D(ii) |
| 記憶 | OEWK：對窗 i 的 patch p，`d=0.5·min_r(1−cos)` 掃過窗 j 的全部 token，`|i−j|>3`，取第 `k=min(3,m)` 小 | `mm_score.py:56-68,81`。**transductive**：參考是同序列其他窗，含未知異常。 |
| 尺度 | 只用 P 尺度（避免 L/M 池化的 48/32 px 低通混入層效應）；現行 incumbent `FINAL|OEWK|LMP` 只作比較臂 | E-READ：把 `B6|OEWK|P` 的尺度改回 LMP 損失 0.0913（報告寫作 reversion +0.0913，`EREAD_RESULT.md` §2） |
| 讀出 | bilinear 15×15→240×240，每欄取最大 60 列平均，4 窗等權縫合 | `eread_score.py:85-93` |
| 層別校準 | 每序列每層 robust-z：`z_ℓ(t)=(u_ℓ(t)−median)/(1.4826·MAD)`，母體＝該序列全部點 | 同 `dx2.py:42-43`。**這不是只用正常資料的校準**：真實序列沒有無標籤可得的正常參考段；正確名稱是「transductive robust calibration」。issue §4.3 要求的「以各自正常參考校準」在真實資料上**沒有可部署的定義**，只在合成 fixture（參考段）可做。MAD = 0 時該序列該層的 z 設為 0 並記錄比例。 |
| 跨層分歧（主） | `D6(t) = z_B6(t) − z_FINAL(t)`，tile 分數＝tile 內最大值 | 事前固定；理由：E-READ 中 B6 是唯一在 TARGET 有用且 GUARD 傷害較小的深度（B3 GUARD −0.161） |
| 跨層分歧（次） | `D3 = z_B3 − z_FINAL`；`D6⁺ = z_B6 · 1[z_FINAL < Q_0.9(z_FINAL)]`（「淺層高、深層低」） | 只作描述，不參與 STOP 判定 |
| 資料可用時間 | 離線、整條序列（transductive 記憶＋整條序列 min-max＋整條序列 robust-z）。**因果串流版本未定義、未評估** | issue §4.7 要求明確區分 |

**禁止作為 router 的量**：配對乾淨反事實 `h_ℓ(x_abn) − h_ℓ(x_clean)`（PR #76 waveform probe 是 oracle）；GT 事件位置；attention map；兩層原始向量差或 `cos(h_B6, h_FINAL)`（兩層幾何不同，不是異常分數）；任何以標籤挑層、挑權重、挑門檻、挑資料族；benchmark 身分。

## 2. 由程式契約可證明的結構障礙

1. **選擇性 fine 的記憶庫不存在。** PXD-1 的 T60 分數是對「同序列所有其他 tile、`|i−j|>3`」做 k3（`pxd1.py:102`），bank 少於 3 就整條 SKIP（`pxd1.py:103`）。只編碼選中 tile 時，A3 型序列（T=1680，28 個 tile）在 ρ=5/10/20% 只有 2/3/6 個 tile（`T5_cost_arithmetic.csv`：Yahoo 序列 100% 少於 8 個選中 tile），而且若 router 選的 tile 聚在同一事件附近，`|i−j|>3` 會使它們彼此不能互為參考（此點為推論，未量測）。⇒ 必須另外編碼參考 tile，這是新的契約（F1 才處理）。
2. **校準母體被選擇過。** 只有被選 tile 有 fine 分數時，robust-z 的中位數／MAD 若取自被選點，母體已被 coarse 高分條件化；若沿用 G2-P0 的 moment matching（`g2/G2_P0_MEMORY_FIDELITY_PROTOCOL.md` §3 步驟 D），fine 振幅資訊被抹掉。
3. **成本優勢在絕對值上很小。** coarse 24,057 張；fine-everywhere（1 版 tile）25,533 張；ρ=10% 時選擇性總量 1.115× coarse，dual-everywhere 2.061×；若每序列補 16 個參考 tile，選擇性升到 1.337×（`T5_cost_arithmetic.csv`）。E-READ 一次 hooked forward（含 identity-attention 重跑）平均 12.2 ms／窗，encode 只佔逐序列計時總和的 16.9%（293.8 s / 1,740.7 s，`info.json` 加總，`T5b_measured_eread_timing.json`；報告的整體牆鐘 1,752.6 s 另含載入與閘門），其餘是 matching／讀出。⇒ 對 492 條序列，fine-everywhere 的額外 encode 是分鐘等級。
4. **coarse 定位粒度。** 理想 patch 偵測器經上游讀出的 FWHM：P-only ≈20 點、FIXED 融合 ≈29.5 點（repo P0-C；`REPO_CONTRACT_AUDIT.md` §D(iv)）。60 點 ROI 只有 2–3 個 FWHM 寬，ROI 邊界不確定性與 FWHM 同級，需要 padding，而 padding 消耗預算。
5. **E-CAUSE 的 fine 增益多屬定位而非偵測**：高幅 1/4 點尖峰的 tile 總增益在 EVT（±8）只有 +0.040 [+0.025, +0.056]，在 exact AP 是 +0.332（`ECAUSE_REPORT.md` §3.5；本腳本 T4 parity 通過）。「可救回」若以 ±8 事件層級定義，可救回的事件本來就很少。

## 3. series 層級證據（描述性；**不是** router 測試，也**不是** router 上限）

488 條已標註 paper-11 序列（DEV 245 + HOLD 243），11 benchmark 等權。INC = `FINAL|OEWK|LMP|TOP25|MEAN`（現行）；INC+T60 = Addendum B `Z2_DENSE_MEAN`（＝DX-2 `ZMEAN_T60_PONLY`，fine-everywhere 融合）；INC+B6 = `Z2_DEPTH_MEAN`；B6P、B3P、FINP = 單層 P 尺度視角；INC+DIFF、INC+CHR = Addendum A 的 z-mean 融合。注意小樣本：NAB_AdEx n=5、NAB_Art 6、NAB_Traffic 7、NAB_Tweets 10、NAB_AWS 16。

### 3.1 Zoom 的效益幾乎由資料族決定 — `T3b`
Zoom 融合（INC+T60 − INC）在 VUS 上 > +0.02 的序列比例：A3 98/100、A2 86/100、A4 81/100、A1 34/64（53%）；< −0.02 的比例：SMAP 34/53（64%）、MSL 13/27（48%）、NAB_AWS 10/16、NAB_Tweets 9/10、NAB_Art 5/6。ALL11 等權：fine-everywhere VUS 0.540 vs INC 0.530；Yahoo4 0.638 vs 0.523；非 Yahoo7 0.484 vs 0.533（`T1`）。
⇒ 「哪裡值得 Zoom」首先是**資料族**問題。location router 必須勝過 series 層級的族群判別；本 repo 先前沒有找到可用的 label-free 族群判別：E-HYB 的 κ（max/p99 of DIFF）方向錯誤，只有使用資料集身分的 router 處處勝出（`ehyb/resultsA/E_HYB_A_RESULT.md` L30、L39）；PAPER11-SCALE-P0 的 L/P 幅度比逐 benchmark 符號不一、屬 Simpson 型，因此不提出 adaptive fusion（`paper11_scale_p0/result/PAPER11_SCALE_P0_RESULT.md` L15、L101–103）。（κ 是「尖峰門控的融合開關」，與本案 router 的單位不同；這裡只引用其「series 層級 label-free 判別未成立」的結論。）

### 3.2 逐序列 oracle 包絡 — 為何**不能**當成 router 天花板（`T1`、`T1b`）
以標籤逐序列挑較佳者得到 oracle{INC, X}。草稿曾用它比較「Zoom router 上限 vs B6／DIFF／Chronos router 上限」，紅隊指出這不成立：oracle 增益 = E[(X−INC)⁺]，會隨逐序列差異的離散度上升。實測（VUS，11 benchmark 等權）：INC+T60 平均差 +0.010、SD 0.085、oracle 增益 +0.049；INC+CHR 平均差 −0.059、SD 0.200、oracle 增益 +0.114；B6P 平均差 −0.030、SD 0.152、oracle 增益 +0.051。**高離散的視角天生有較大的 oracle 包絡**，這不表示它比較容易被路由。再者 DEV 與 HOLD 的排序並不一致：VUS 上 oracle{INC,B6P} vs oracle{INC,INC+T60} 在 DEV 為 0.608 vs 0.597、在 HOLD 為 0.543 vs 0.551（反轉）；AP 兩半同序（DEV 0.450 vs 0.486、HOLD 0.397 vs 0.442）。
⇒ `T1` 只保留為描述；**本審查不以 oracle 包絡排序作為判定依據**。

### 3.3 深度增益與 Zoom 增益是否在同一批序列出現 — `T2`、`T2b`
兩邊都是以標籤算出的 series 層級效能差，所以這只是「若跨層訊號有用，至少應看到某種共變」的必要條件篩檢。同 benchmark 內 Spearman，11 benchmark 平均（VUS／AP）：

| 預測量 | VUS | AP |
|---|---|---|
| 安慰劑：−INC 本身 | 0.118 | 0.231 |
| B6P − FINP（只改深度，不含 INC） | 0.351 | 0.322 |
| B6P − FINP，控制 INC（rank-partial） | 0.316 | 0.230 |
| B3P − FINP，控制 INC | 0.262 | 0.174 |
| FINP − INC（只改尺度），控制 INC | 0.445 | 0.323 |
| B6P − INC，控制 INC | 0.448 | 0.372 |

讀法：深度效應與 Zoom 效應有中等正共變（0.32–0.35），**存在必要條件層級的訊號**。草稿原本說「深度共變比尺度共變弱、所以分歧只是尺度代理」，紅隊指出 `FINP − INC` 與 outcome 共用 −INC 項、比較不對等；控制 INC 後尺度差仍為 0.445／0.323、深度差 0.316／0.230，方向未反轉，但由於共用項只能部分移除，我**撤回「深度不如尺度」的結論**，只保留：**沒有證據顯示深度差比尺度差更專一地預示 Zoom 效益**，因此 F0 必須把尺度差 R_SCALE 列為必備對照。

### 3.4 兩個局部視角在分數層級大致重複 — `T3`
ALL11 等權：Zoom 融合 +0.010 VUS／+0.032 AP；深度融合 +0.002／−0.011；在 Zoom 融合之上再加深度視角 −0.000 VUS／−0.005 AP。Yahoo A3、A4 上加深度 +0.017／+0.018 VUS，AP 為 0.000／−0.003。與 PR #77 Addendum B 一致。

## 4. 合成 fixture 上「router 分數本身」vs Zoom — `T4`（E-CAUSE，POST-HOC）

issue §2 RQ-B 要求 Zoom 必須勝過「路由分數本身」。若 router 已經算了 B6，最直接的對手就是單次 coarse 的 `A|B6|OEWK|P|V4`。CONFIRM（30 base，family 分層 bootstrap，4,000 次）：

| 對比 | 指標 | R_PT 高幅 1/4 點 | R_PT_LO 低幅 | R_SHAPE4 | R_MID 16 點 | R_LONG 64 點 |
|---|---|---|---|---|---|---|
| coarse B6 − incumbent | EVT | +0.050 [+0.037, +0.064] | +0.099 [+0.070, +0.126] | +0.062 [+0.039, +0.084] | +0.045 [+0.032, +0.058] | +0.027 [+0.013, +0.040] |
| zoom(FINAL tile V4) − incumbent | EVT | +0.040 [+0.025, +0.056] | +0.110 [+0.082, +0.138] | +0.101 [+0.078, +0.125] | +0.003 [−0.018, +0.024] | −0.038 [−0.056, −0.020] |
| zoom(FINAL tile V4) − coarse B6 | EVT | −0.010 [−0.018, −0.003] | +0.011 [−0.014, +0.038] | +0.038 [+0.012, +0.066] | −0.042 [−0.062, −0.022] | −0.065 [−0.088, −0.042] |
| zoom(FINAL tile V4) − coarse B6 | APT（±8） | −0.191 [−0.214, −0.165] | −0.086 [−0.120, −0.053] | −0.108 [−0.137, −0.076] | −0.143 [−0.162, −0.123] | −0.108 [−0.123, −0.093] |
| zoom(FINAL tile V4) − coarse B6 | AP（exact） | +0.235 [+0.209, +0.260] | +0.115 [+0.093, +0.135] | +0.151 [+0.128, +0.171] | −0.118 [−0.136, −0.098] | −0.129 [−0.145, −0.112] |
| zoom(B6 tile V4) − coarse B6 | EVT | −0.001 [−0.007, +0.004] | +0.048 [+0.021, +0.076] | +0.034 [+0.008, +0.061] | −0.026 [−0.042, −0.011] | −0.060 [−0.082, −0.037] |

DEV 種子方向全部相同（`T4` 的 set=DEV 列）。CI 由本腳本從已提交的 `cf_metrics_*.csv.gz` 以 family 分層 bootstrap 重算（4,000 次，種子 79）；紅隊因 bundle 缺此檔只核對了點估計。讀法：
- 在 ±8 容忍的事件層級，**單次 coarse B6 已拿到 Zoom 的大部分甚至全部偵測增益**；Zoom 相對 coarse B6 的淨偵測增益只出現在 4 點形狀事件（+0.038）與低幅尖峰（B6 tile：+0.048）。
- Zoom 的優勢集中在 exact AP，也就是**定位銳利度**；在 APT（±8）下 Zoom 全面輸給 coarse B6。
- 這是合成 fixture、reference-only 記憶、fine-everywhere（非選擇性）的結果，不測 router，也不能外推到真實資料。**在該 fixture 上**，多數事件類型中「把預算花在 Zoom」在 ±8 指標下不如「直接使用 router 已經算好的 B6 分數」。

## 5. 反例清單（每一項都可能單獨推翻 H1 或 H2；標示證據層級）

| # | 反例 | 證據 | 層級 | 推翻 |
|---|---|---|---|---|
| CE1 | 淺層對正常的尖銳結構也大幅偏離 → 分歧把預算花在正常段 | E-READ B3 GUARD −0.161、B6 GUARD −0.052（`EREAD_RESULT.md` §3）；G2 像素測試中 B3 對遠端 flank 仍有反應 | 真實（已讀）＋像素測試 | H1 |
| CE2 | 可救回性主要由資料族決定 | §3.1 | 真實（已讀），series 層級 | H1（須勝過族群判別） |
| CE3 | 在 coarse 已標出的候選上，選擇性細看沒有勝過全面細看 | S2（A3 pilot 20 條、w28 fine、K=10 coarse top-K 候選、事件 F1@α=0.01）：全細看 0.523、只細看 ccon 較高一半 0.430、隨機一半 0.429（`S2_RESULT.md` L21、L38、L48）。**範圍限制**：S2 只測已被 coarse 標出的候選，不涵蓋 coarse 漏判的救回；S2 修正文件把 NAB 精確天花板改為 +0.080 並撤回「NAB 沒有空間」（`S2_RESULT.md` L3、`S2_REVIEW_AMENDMENT.md`） | 真實（已讀），候選層級 | H2（部分） |
| CE4 | router 分數本身已足夠 | §4（合成，±8 指標） | 合成 | H2 |
| CE5 | 數值第二視角在 Yahoo 更強 | E-READ HOLD TARGET：DIFF 0.803、CHRONOS 0.815 vs 最佳 CLIP 單視角 0.533（`EREAD_RESULT.md` §2）；E-CAUSE 數值 kNN 13/14 類不輸 tile | 真實（已讀）＋合成 | 方法價值 |
| CE6 | 省下的計算很少，bank 又吃掉一部分 | §2.3 | 算術＋實測計時 | RQ-D |
| CE7 | 選擇性 bank 在 Yahoo 長度下不可行 | §2.1 | 程式契約 | H2 的可部署版本 |
| CE8 | 分歧可能只是「尖銳度」或「讀出更局部」的代理 | §3.3：尺度差共變不弱於深度差；E-CAUSE R_PT 上 DIFF 0.463、NK4R 0.741 | series 層級＋合成 | H1（須勝過 R_DIFF、R_SCALE、R_B6） |
