# I65 修訂 1 — 回應 Reviewer（PR #66 comment 6702468004）：勘誤與 claim 收窄

> **Append-only。** `I65_DIAGNOSIS.md` 原文保留，只在檔首加一行指向本檔。`p0c/` 下的所有 P0-C 檔案（宣告、腳本、SHA、輸出）一律未修改。
> **本輪只做了：** 文件修訂，以及一個 2 行的代數界線計算（§R2，不跑模型、不讀資料）。0 CLIP、0 encode、0 GPU、0 kuo、0 token cache、0 標籤、0 新的合成執行。
> Reviewer 判定：`DIAG_READOUT_PRIORITY_ACCEPTED_WITH_SCOPE / RO1_PROTOCOL_REVISION_REQUIRED / NO_RO1_EXECUTION_AUTHORIZED`。修訂後的 RO-1 協定見 [`RO1_PROTOCOL_v2.md`](RO1_PROTOCOL_v2.md)。原 `I65_DIAGNOSIS.md` §9 的 RO-1 v1 **作廢，不執行**。

## 逐項回應

| Reviewer 項 | 處置 | 同意程度 |
|---|---|---|
| A1–A4 已核對的事實 | 接受；數字與已提交輸出一致 | 同意 |
| R1「上限／ceiling」須加條件 | 勘誤 E1、E2 | 同意 |
| R2 C1 的前處理耦合 | 勘誤 E3；附代數界線與偏差方向 | 同意，並補上偏差方向 |
| R3 A2/A3 與監督 probe 的可比性 | 勘誤 E4、E5 | 同意 |
| C：R_INK 引入影像旁資訊；R_SHUF 不保證相同壓低分佈 | RO-1 v2 拆成 RO-PURE（主要）與 RO-INK（次要、探索）；placebo 改為置換**乘數本身** | 同意；另記一項有限度的保留（下方 D1） |
| C：`NO_MATERIAL_EFFECT` 不能證明讀出不是瓶頸 | 勘誤 E6；v2 標籤改名 | 同意 |
| C：P-only 不是只換 kernel | v2 不把 PONLY 當讀出臂，只當描述性的已知對照 | 同意 |
| D：不得把讀出當唯一瓶頸 | 勘誤 E6 | 同意 |

### D1（對 Reviewer 切分方式的保留，只記錄，不改協定）

Reviewer 要求 RO-PURE 固定 L/M/P 的分數，只改 patch→pixel→point 的時間重建。我照做。但要記錄一件事：在 C2 的 specified-oracle 中，時間擴散最大的來源是 L/M 的 harmonic 回投（L-only FWHM 43–48 點；P-only 只有 20），而不是 bilinear 或 stitch。harmonic 回投把 pooled 分數投回 patch，概念上也是一種讀出；但改它會改變多尺度評分的語義，所以不放進「純讀出」臂。

結果是：RO-PURE 只能檢驗讀出中**較小**的那一段。即使 RO-PURE 沒有效果，L/M 回投的貢獻仍是 `NOT_ASSESSED`。PONLY 的已知 +0.055 同時移除了 L/M 的偵測脈絡，不能拿來替代。

## 勘誤

**E1（R1）— 「理想偵測器上限」改稱 specified-oracle readout response。**
- 原文 §0-3、§0-4、§5、§8、§10 與圖 `fig_readout_ceiling.png` 中的「上限／ceiling／天花板」，一律讀作「**在指定合成設定下**的 oracle patch response 經上游 operator 傳播的結果（conditional oracle benchmark）」。
- 該設定包括：已知事件位置與 stroke 規則 ink > 0.2、b = a = 0.1、OR／MEAN 兩種 pooling、雜訊 s、K = 10、間距 ≥ 130、讀出路徑。
- 這**不是**對所有可能的 patch score map 或特徵編碼取的上確界，也不是 ViT4TS AP／VUS 的數學上限。圖中的 "Ceiling" 標籤請照此讀；圖檔未修改。

**E2（R1）— FWHM 與 VUS 容忍不能直接比。**
- 原文 §0-3 說 27–30 點「超過 A3 VUS 的最大容忍 ±12 點」。這只是幾何比較，不能推出 VUS 無法容忍；Addendum 2 本身就顯示 FIXED 在該 oracle 下的 VUS 為 0.72–0.75。
- C2 的事前標籤 `READOUT_BROADENS_BEYOND_TOLERANCE` 不改（它是封存規則的輸出），但它的意義僅限「FWHM ≥ 24」。
- 原文 §0-5「真實 A3 FIXED VUS 0.440 只有理想上限的六成」只是兩個數的比值。它**不代表**保留了 60% 的 token 資訊，也不是可加總的損失分解。

**E3（R2）— C1 不是獨立的像素可分性證明。**
- `p0c_run.py::c1_job` 對三條序列（事件、正常脈衝雙胞胎、雜訊雙胞胎）各自呼叫整條序列的 `PREP`（全序列 detrend＋min-max）。所以雙胞胎之間除了事件區，全序列的正規化也可能不同。
- 代數界線（本輪計算；OLS 一條直線、多一個高 h 的點、T = 1680）：detrend 造成的變化 ≤ 0.0052 原始單位。相對於全距約 5.6，約 0.0009，約 0.2 px。
- min-max 這一項沒有通用界線：當事件或脈衝剛好是全序列最大值時（15 個同高結構之一，所以約佔 7–13% 的配對），全距可能改變到約 5%。這會讓區域 R 內的背景筆畫垂直位移數 px。
- 兩項都只會**增加** D_N（事件 vs 脈衝的差），所以 CNR 若有偏差，是偏高。也就是說「WEAK」可能還高估了純事件對比。
- CNR 是**既定 pipeline 下的像素 L1 代理量**，不是最佳辨識率，不能證明任何 CLIP 層看不到訊號。原文 §4 H-R 與 §8「任何層都受此限制」改為：「在此 pipeline 與 L1 代理量下，事件與正常脈衝的像素差與雜訊差同量級」。

**E4（R3）— A2／A3 的解讀。**
- 原文 §3.2 說 A2 是「斜率**不足以**判斷的點異常族」。依據只是 A2 上 DIFF 的 VUS（0.656）較低。這**沒有**證明 A2 事件與正常轉折在斜率上可混淆，也沒有證明 CLIP token 帶有超出斜率的獨立增量。
- 改為：「A2 上同一管線的 FIXED 高於 DIFF 與 PIX；原因未辨識」。
- 原文 §0-2「Issue 指定的目標族群在 A3 不存在」改為：「在 AUDIT-2 PH2 的選樣契約下（正例 = 事件 stroke patch；負例 = 每個遠離事件的 column 取一個內點，排除事件 ±1 patch column），沒有觀察到斜率可混淆的負例」。這不能推廣到整個 A3 家族。

**E5（R3）— 監督 probe 0.955 vs 無監督 M0 距離 0.750。** 兩者之間同時改了 memory／metric 與可用的標籤（訓練與決策規則）。原文 §0-5、§3.3、§4 H-M 中「指向 memory／metric」的語氣改為：「這個落差可能來自 memory、距離度量，或監督／無監督本身，**不能唯一歸因**」。

**E6 — 讀出的定位。**
- 原文 §0 的「讀出是**已經被模型無關地證明**的上限」改為：「在指定的合成 oracle 下，讀出 operator **足以**產生與 G1 同量級的指標差異（existence／sufficiency）；這不是實際 G1 增益的原因或佔比，也不是已辨識的因果讀出貢獻」。
- 讀出不是已確認的唯一瓶頸；memory／metric 保留為競爭路線。
- RO-1 v1 的 `RO_NO_MATERIAL_EFFECT →「讀出不是約束」` 作廢。v2 的對應標籤只表示「**受測的特定 operator** 沒有產生預定的實質改善」。
