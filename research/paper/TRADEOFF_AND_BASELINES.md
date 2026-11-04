# D3 — TRADEOFF_AND_BASELINES（Paper-P0，Issue #58）

> 基準：main d75623c；PR #55 head 0997d52；PR #57 head 75afb72。主要指標都是 **Stage 1 raw 分數的 VUS-PR**（TSB-AD `generate_curve(..., 'opt', 250)[7]`），除非另外註明。
> `prov` 欄：`C` = 已提交統計量；`R` = 以已提交逐序列 CSV 唯讀重算（只作描述，論文正文不引用）。逐列完整版：`appendix/oewk_vs_m0_all_families.csv`、`appendix/p3_arm_vs_M0_per_family.csv`。

## 1. OEWK vs M0：各 family 的配對比較（大贏／小輸）

標籤規則是機械式的：BIG_WIN = Δ ≥ 0.05 且 CI 下界 > 0；SMALL_WIN = CI 下界 > 0 但 Δ < 0.05；NO_DIFF = CI 含 0；`NEG_POINT_EST` = Δ < 0 但 CI 含 0，意思是**負向點估計／未確認損失**，不是已證實的退步（原標籤名 `SMALL_LOSS`，依 Reviewer 5762959811 §1 改名）。沒有 CI 的 F1 差值一律標 `NEG_POINT_EST_NO_CI`。

| family | 讀取狀態 | n | OEWK | M0 | Δ | CI | 好／差 | 標籤 | prov |
|---|---|---|---|---|---|---|---|---|---|
| **UCR（P3）** | **封存確認** | 82 | 0.4826 | 0.1924 | **+0.2901** | 97.5% [+0.2177, +0.3650] | 73／6（3 平） | **BIG_WIN** | C |
| WSD（P3） | 封存確認 | 79 | 0.6464 | 0.6261 | +0.0203 | 97.5% [−0.0323, +0.0757] | 36／39（4 平） | NO_DIFF（INCONCLUSIVE） | C |
| NAB 合計 | 已讀 | 44 | 0.483 | 0.379 | +0.1040 | 95% [+0.0575, +0.1563] | — | BIG_WIN（探索） | C |
| NABDEV（Art＋AdEx） | 已讀 | 11 | 0.5415 | 0.336 | +0.2056 | 95% [+0.0706, +0.3576] | 9／2 | BIG_WIN（n 小） | C |
| NABU（AWS＋Traffic＋Tweets） | 已讀 | 33 | 0.4635 | 0.3934 | +0.0702 | 95% [+0.0348, +0.1106] | 26／7 | BIG_WIN | C |
| ↳ Art | 已讀 | 6 | 0.6798 | 0.3037 | +0.3761 | 95% [+0.2136, +0.5745] | 6／0 | BIG_WIN | R |
| ↳ AdEx | 已讀 | 5 | 0.3756 | 0.3746 | +0.0010 | 95% [−0.0420, +0.0364] | 3／2 | NO_DIFF | R |
| ↳ AWS | 已讀 | 16 | 0.4919 | 0.3876 | +0.1044 | 95% [+0.0402, +0.1824] | 11／5 | BIG_WIN | R |
| ↳ Traffic | 已讀 | 7 | 0.5576 | 0.5689 | −0.0113 | 95% [−0.0692, +0.0284] | 5／2 | `NEG_POINT_EST`（未確認損失） | R |
| ↳ Tweets | 已讀 | 10 | 0.3522 | 0.2798 | +0.0724 | 95% [+0.0522, +0.0938] | 10／0 | BIG_WIN | R |
| A3 | 已讀 | 100 | 0.455 | 0.4404 | +0.0146 | 95% [+0.0020, +0.0275] | 60／37 | SMALL_WIN | C |
| A4 | 已讀 | 100 | 0.2796 | 0.2684 | +0.0112 | 95% [−0.0064, +0.0320] | 54／45 | NO_DIFF | C |

**次要指標：固定 α = 0.01 的 pooled Orion F1（已提交，無 CI）**

| family | M0 | OEWK | AP_k1_ovl | 方向 |
|---|---|---|---|---|
| UCR | 0.128 | 0.293 | 0.313 | 大贏 |
| WSD | 0.395 | 0.602 | 0.575 | 大贏（VUS 不確定） |
| NABDEV | 0.545 | 0.625 | 0.647 | 贏 |
| NABU | 0.442 | 0.626 | 0.615 | 贏 |
| A3 | 0.435 | 0.412 | 0.375 | **負向點估計**（`NEG_POINT_EST_NO_CI`，無 CI、未確認） |
| A4 | 0.291 | 0.282 | 0.267 | **負向點估計**（`NEG_POINT_EST_NO_CI`，無 CI、未確認） |

**「大贏小輸」的實際形狀：**
1. 大贏在 UCR（封存確認）以及 NAB 的 Art／AWS／Tweets（已讀）。
2. 損失都很小：A3／A4 的 VUS 近 0，但 F1 −0.023／−0.009；NAB Traffic −0.0113（R，CI 含 0；負向點估計，**不是已證實的退步**）。所有 family 都沒有出現 CI 上界 < 0 的 VUS 損失。
3. 合成資料上可以看到損失的邊界（R，只作機制說明）：重複異常很多時 OEWK 會輸，例如 MM-1 LEVEL R=12 −0.0585、P1 R=5 且 L≥120 −0.0665 [−0.1273, −0.0032]；點尖峰也會小輸（MM-1 SPIKE −0.0129）。這與 k-th NN「重複 ≥ k 次就不再被視為異常」的設計一致。

## 2. P3 內部的 arm 對照（拆解 OEWK 是哪個部件在起作用）

> 讀法（Reviewer 5762959811 §3）：沿固定路徑 M0 → AP_med_self（+0.1235）→ AP_k3_self（+0.1650）→ AP_k3_ovl（+0.0016）的差值是**算術拆解**，不是隔離的獨立因果比例；第一步同時改變了原型形式（逐座標 median 合成窗 vs 逐參考窗 min）與 self-matching set（M0 的 median 含 query 本身）。UCR 的 k1（0.5153）高於預封存的 k3（0.4826），論文方法主表必須並列；MM-3 主判定仍以 k3 為準。

| family | arm | macro VUS | 相對 M0 | CI 97.5% | prov |
|---|---|---|---|---|---|
| UCR | AP_k1_ovl | 0.5153 | +0.3229 | [0.246, 0.3998] | C |
| UCR | **OEWK（AP_k3_ovl）** | 0.4826 | +0.2901 | [0.2177, 0.365] | C |
| UCR | AP_k3_self（不排除重疊） | 0.481 | +0.2885 | [0.2135, 0.3654] | R |
| UCR | MP | 0.3951 | +0.2026 | [0.0943, 0.3123] | C |
| UCR | AP_med_self（P3_RESULT 視同論文 all-pairs；嚴格等價 `NOT_ASSESSED`） | 0.3159 | +0.1235 | [0.0746, 0.1773] | C |
| UCR | M0 | 0.1924 | 0 | — | — |
| UCR | POLY | 0.135 | −0.0574 | [−0.1398, 0.0211] | R |
| UCR | DIFF | 0.0479 | −0.1445 | [−0.212, −0.0854] | R |
| WSD | AP_med_self | 0.6625 | +0.0363 | [0.0139, 0.0634] | C |
| WSD | **OEWK** | 0.6464 | +0.0203 | [−0.0323, 0.0757] | C |
| WSD | M0 | 0.6261 | 0 | — | — |
| WSD | AP_k3_self | 0.6021 | −0.0241 | [−0.0767, 0.0303] | R |
| WSD | AP_k1_ovl | 0.6007 | −0.0254 | [−0.0856, 0.0367] | C |
| WSD | POLY | 0.3851 | −0.241 | [−0.3473, −0.1361] | C |
| WSD | DIFF | 0.1707 | −0.4555 | [−0.5214, −0.388] | R |
| WSD | MP | 0.0249 | −0.6012 | [−0.6704, −0.53] | R |

**讀法：**
1. UCR 上，從 median 改成 order statistic 是主要差異（AP_med_self 0.316 → AP_k3_self 0.481），時間排除幾乎沒有作用（+0.0016）。
2. WSD 上，時間排除有效（S1 +0.0443），但 median 類 arm 最好；OEWK 不比 AP_med_self 好（R：−0.0161 [−0.0670, +0.0356]）。
3. 對數值基線：UCR 上 OEWK 對 MP 只是**勉強勝出**（+0.0875，95% [+0.0041, +0.1724]、97.5% 含 0；Facility −0.0695）。WSD 上所有視覺 arm 都遠勝數值基線，但這是因為 M0 在 WSD 本來就強（M0−POLY +0.241），**不是 OEWK 的增量**。

## 3. 視覺 vs 數值：同 split 比較（FIXED／A0 vs 最佳數值基線）

**E-CONFIRM／baseline audit（同評估器，raw VUS-PR，`ec_per_series.csv`@4a70127）**

| family | FIXED | DIFF | MP | SubPCA | POLY | Chronos | 最佳數值 | FIXED − 最佳 |
|---|---|---|---|---|---|---|---|---|
| A3 | 0.4404 | **0.9027** | 0.4764 | 0.1677 | 0.2900 | 0.8808 | DIFF | −0.4623 |
| A4 | 0.2684 | 0.6890 | 0.4576 | 0.0977 | 0.1684 | **0.7391** | Chronos | −0.4707 |
| NAB Art | 0.3037 | 0.1363 | **0.7203** | 0.4004 | 0.4996 | 0.1507 | MP | −0.4166 |
| NAB AWS | 0.3876 | 0.1506 | 0.1815 | 0.3448 | **0.4648** | 0.1666 | POLY | −0.0772 |
| NAB AdEx | **0.3746** | 0.1689 | 0.1511 | 0.3051 | 0.3460 | 0.1851 | POLY | +0.0286 |
| NAB Traffic | **0.5689** | 0.1847 | 0.1515 | 0.5084 | 0.5385 | 0.2022 | POLY | +0.0304 |
| NAB Tweets | **0.2798** | 0.1276 | 0.0962 | 0.2188 | 0.2572 | 0.1336 | POLY | +0.0226 |

**E-LAYER Stage B（unread，n = 44，SMD 40 為主，proxy 標籤）：** A0 0.426 vs DIFF 0.165／MP 0.090。這是描述性結果，不是預註冊主張。

**E-EXPAND（P 與 X 族；10 個非視覺基線含 TimesFM-2.5／Chronos）：** FIXED 在 12 個 X 族中只有 4 族（IOPS、SMD、WSD、CATSv2［n = 1］）勝過所有非視覺基線。P 組中，FIXED 在 MSL、SMAP 勝出，在 A1（TimesFM）、A2（Chronos）落後。

**E-HYB Stage A（已讀）：** 取 max 融合 H_max 在 A3 +0.376、A4 +0.349，但 NABDEV −0.072、NABU −0.106、ELB_SMD −0.076。沒有 label-free 規則能在每個 group 都非劣，只有用 dataset identity 當 router 的規則處處獲勝。

## 4. 競爭解釋（每個附反例）

### I1「OEWK 修正了 median-reference 在含異常記憶下的穩健性缺陷」（方法解釋）
- 支持：UCR 封存確認 +0.2901；median → order statistic 是主軸；k-th NN 對自我遮蔽的穩健性已在合成資料（P1 H1a +0.0685）上看到。
- **反例 1：** WSD 上 median 類 arm 最好（AP_med_self 0.6625 > OEWK 0.6464），OEWK 的增益不確定。
- **反例 2：** 重複異常多時 OEWK 輸（P1 R=5，L≥120 −0.0665）；UCR 上 k1 比 k3 好，表示「抗重複」不是 UCR 增益的來源。

### I2「UCR 的大贏主要反映 M0 在 UCR 特別弱，以及 UCR 本身就是 discord 型資料」（資料解釋）
- 支持：UCR 上 M0 0.1924 < MP 0.3951（M0−MP −0.2026 [−0.299, −0.108]）；UCR archive 是以單一 discord 為核心設計的；OEWK 與 MP 在概念上都是最近鄰距離。
- **反例 1：** NAB AWS／Tweets（已讀）上 M0 並不弱，但 OEWK 仍有 +0.104／+0.072（R）。
- **反例 2：** 每個 UCR domain 單獨看都 >0（Facility +0.3116），所以增益不是由單一 domain 撐起來的。不過 Facility 對 MP −0.0695，這一點支持 I2。

### I3「視覺 vs 數值的排序由異常類型（point vs contextual）決定」（跨 family 解釋）
- 支持：A3（合成點異常）上 DIFF 0.903 遠勝視覺；SMD（伺服器、regime 型）上 A0 0.426 遠勝 DIFF 0.165。
- **反例 1：** 在 NAB Art（合成、多為 level／contextual）上，MP 0.7203 遠勝 FIXED 0.3037。
- **反例 2：** E-HYB 的尖峰度 κ 方向與預期相反（A3 中位數 1.71 < SMD 7.79），所以「尖峰性」這個可觀測代理指標無法把序列分到正確的方法；SYN-1 的週期性解釋也被否證。
- **結論：** I3 只能當描述；family 同時改變了太多因素（G-d）。

## 5. 與先例的關係（詳見 `appendix/prior_art_positioning.md`）

| 先例 | 重疊 | 我們的差異（可寫）／不可寫 |
|---|---|---|
| **VLM4TS all-pairs vs median-reference**（2506.06836 附錄） | OEWK 與附錄的 all-pairs 屬同一條設計線 | 可寫：把跨窗聚合從 median 改成 order statistic，並加入重疊排除；直接以 AP_med_self 為消融基線（與論文 all-pairs 的嚴格等價 `NOT_ASSESSED`，論文需先核對實作）（UCR 0.316 vs OEWK 0.483）。不可寫：all-pairs 是我們提出的 |
| **MuSc**（2401.16753，ICLR 2024） | 無標註測試影像互相打分；VLM4TS 的跨窗比較同屬 mutual scoring 原則 | 可寫：在時序折線圖上，比較「聚合規則」的效果與失敗模式。MuSc 的聚合公式本次 `NOT_VERIFIED`，寫差異前需讀其 §3 |
| **Matrix Profile／DAMP／k-th NN discord**（Keogh 組；2409.09298） | exclusion zone、twin-freak、k-th NN 都是既有概念 | 不可寫新穎性；MP 要當數值基線（UCR 上 OEWK vs MP 勉強勝出，Facility 輸） |
| **PatchCore**（2106.08265） | NN 記憶庫評分 | 差異：我們的記憶來自無標註、可能含異常的目標序列本身 |
| **TSB-AD**（NeurIPS 2024 D&B） | 指標（VUS-PR）與基線標準 | 我們採用 VUS-PR 為主要指標；基線取 TSB-AD 預設超參數 |
| **MSAD／TSB-AutoAD**（VLDB 2023／2025） | 模型選擇與集成 | E-HYB 的結果（只有 dataset-identity router 獲勝）與 TSB-AutoAD「超過一半的自動化方案不勝隨機選擇」同向；不可寫「模型選擇是新問題」 |
| **SMD／OmniAnomaly**（KDD 2019） | 資料來源 | 標準 machine-level 偵測（T-M）的 GT 是 `test_label`；我們 E-LAYER 用的 channel 層級標籤是 `interpretation_label` 建的 attribution proxy（T-C），只能主張代理任務（D2 G-b 統一定義） |
| **2503.21833**（LLM 複核偵測器候選） | Stage 2 delete-only 過濾 | i46／i48 只是 12 條已讀序列上的小型複核 |
| **2608.23299、2607.04894**（2026 預印本） | 影像記憶庫在污染下的設計 | 只作概念相鄰的當代文獻；設定是乾淨正常訓練＋影像，同儕審查狀態 `NOT_VERIFIED` |

> 檢索限制：先例查證以 web_search 進行，部分項目為 `NOT_VERIFIED`。「ViT4TS 式視覺分數 × 原始值偵測器的分數層融合」在本次有限檢索中沒有找到直接先例（最接近的是 VETime 2602.16681，模型內特徵融合）。這只是「本次沒找到」，不是「不存在」。
