# AUDIT77_B — PR #77 統計契約 / 混淆 / 先前重疊審計

範圍:`research/independent_review_2026_11_14/`(EREAD、addenda A/B)、`research/discovery_2026-11-10/`(PXD-1、DX-1/2/3)、E-LAYER、Paper11-Scale。
全部數字由我在本地 CPU 上用 repo 內已提交的 CSV 重算(pandas/scipy;bootstrap seed 固定,2,000–20,000 次重抽樣)。沒有使用遠端運算、GPU、標籤或資料集下載;保留種子 7201–7220 未觸碰。
**關於 CI 的註記**:我的 bootstrap 與 repo 的 `eread_stats.py` 實作不同(我用 numpy RNG 的分層 series bootstrap),重算出的 CAND_LOCAL TARGET Δ 與 repo 一致(DEV +0.1305 [0.101,0.153];HOLD +0.1602 [0.136,0.187]);CI 邊界差異 ≤0.001。
分類:CONFIRMED_DEFECT / EVIDENCE_SUPPORTED / UNVERIFIED_HYPOTHESIS。「未能挑出毛病」的項目列在 §7。

## 0. 結論摘要(一屏)

1. CAND_LOCAL(B6|OEWK|P) 相對 incumbent 的 TARGET 增益在計算上是穩固的(DEV +0.1305、HOLD +0.1602;A3、A4 各自 DEV/HOLD 同號(正/負序列 49/1、48/2、42/8、47/3,sign test p<1e-5)),且**沒有可見的 winner's curse**(DEV 選出者在 HOLD 仍排第 1,DEV–HOLD Spearman 0.975)。
2. 但這個增益**不是「點異常」增益**,而是 **A3/A4 這兩個合成生成器**的增益:POINT 層、非 TARGET 的 82 條序列(A1+A2)增益 = +0.001 [−0.027, +0.021];LONG 層 121 條 = −0.078 [−0.108,−0.048];GUARD 9 組 benchmark 等權 DEV −0.074 / HOLD −0.066。
3. 「TARGET = A3+A4 由先前記錄定義」**不是合法的事前規格**:定義依據是這些序列上 DIFF 打贏 CLIP 的標籤結果(已被 DX-1 / Paper11-Scale / E-LAYER 反覆讀取);其中 P-only 一半(Paper11-Scale P_ONLY、DX-1 CLIP_OEWK_PONLY)與 E-LAYER 的 B6 一半在 A3 上都已看過。DEV/HOLD 只是在同一批已曝光序列內做隨機對半(label-free hash),不提供來源獨立性。
4. 重疊:`FINAL|OEWK|P|TOP25|MEAN` 與 Paper11-Scale `P_ONLY`、DX-1 `CLIP_OEWK_PONLY` 是**同一向量**(488 條,VUS max|Δ| 2.8e-5,AP vs M1 max|Δ| 6.2e-7);`B6RAW|M0|LMP` 與 E-LAYER `B6` 在 A3 的 100 條上**逐位元相同**(max|Δ|=0);`Z2_DENSE_MEAN` ≡ DX-2 `ZMEAN_T60_PONLY`(max|Δ|=0)。PR #77 的新意只有「B6(帶 ln_post)× P」的組合與 DUAL/Z3 融合。
5. E-LAYER Stage B(**未讀資料**,44 條序列)中 B6 − A0 = −0.0501 [−0.0889,−0.0124](`STAGE_B_HARM`);PR #77 的 HOLD GUARD −0.066 與之同號。B6 的 A3 正訊號在未讀資料上反轉過一次,而 E-READ 的選擇網格包含了那個已知對 A3 有利的臂。
6. 對 owner 的五因子問題(committed data 能說的):**「patch 有效時間跨度/像素密度」這一束(兩者在 16-px patch 下共線)是主因**(T60_PONLY − W240_1V_PONLY = +0.230 [0.202,0.260] TARGET);**encoder context(a)不是主因**(WIDE_tile − T60,context 60→240 點,P-only TARGET +0.027 [0.007,0.048],A3 +0.053、A4 +0.002、A2 −0.018 — 符號不穩,且被位置編碼 regime 的 ±0.09 效應淹沒);**scale readout(e)是次要且與 views 有交互作用**(P − FULL:1 視圖 +0.036、4 視圖 +0.065,交互項 +0.028 [0.018,0.039]);**views(d)在 W240 內的效果為正,方向對密度論不利**(4v − 1v:TARGET +0.038~+0.067)。但密度 vs patch 時間跨度、density vs tile/window 記憶單位與排除區,**從未被單獨變動**(§3、§5)。

## 1. 'B6 + patch-scale-only' 增量的穩健性(從 `eread_per_series_arm_{DEV,HOLD}.csv` 重算)

arm 定義:CAND = `B6|OEWK|P|TOP25|MEAN`,INC = `FINAL|OEWK|LMP|TOP25|MEAN`;只用 `labeled==True`(DEV 245、HOLD 243)。

### 1.1 逐 benchmark(VUS-PR,CAND − INC)

| benchmark | n(DEV/HOLD) | ΔVUS DEV | ΔVUS HOLD | median DEV | median HOLD | +/− DEV | +/− HOLD |
|---|---|---|---|---|---|---|---|
| A3 | 50/50 | +0.154 | +0.162 | +0.170 | +0.148 | 49/1 | 48/2 |
| A4 | 50/50 | +0.107 | +0.158 | +0.095 | +0.132 | 42/8 | 47/3 |
| A2 | 50/50 | +0.040 | +0.048 | +0.012 | +0.015 | 32/16 | 36/12 |
| A1 | 31/33 | -0.005 | -0.017 | +0.000 | -0.000 | 15/15 | 12/17 |
| MSL | 14/13 | +0.064 | -0.080 | +0.116 | -0.035 | 11/3 | 5/7 |
| SMAP | 27/26 | -0.058 | -0.103 | -0.061 | -0.090 | 8/17 | 5/21 |
| NAB_AWS | 8/8 | -0.155 | -0.102 | -0.184 | -0.095 | 3/5 | 2/6 |
| NAB_AdEx | 3/2 | +0.006 | -0.121 | +0.026 | -0.121 | 2/1 | 0/2 |
| NAB_Art | 3/3 | -0.259 | -0.089 | -0.204 | -0.095 | 0/3 | 0/3 |
| NAB_Traffic | 4/3 | -0.170 | -0.047 | -0.209 | -0.050 | 1/3 | 1/2 |
| NAB_Tweets | 5/5 | -0.133 | -0.082 | -0.121 | -0.078 | 0/5 | 0/5 |

(+/− = 非零差中的正/負序列數。NAB_Art/AdEx/Traffic/Tweets 的 n 只有 2–5,逐 benchmark 統計沒有力量。)

### 1.2 regime 層級:加權方式、中位數、sign test、bootstrap 單位(VUS-PR)

| split | reg | n | series-weighted | benchmark-equal | CI(series bootstrap, bench-equal) | CI(benchmark = unit) | median | pos | neg |
|---|---|---|---|---|---|---|---|---|---|
| DEV | TARGET | 100 | +0.1305 | +0.1305 | [0.101,0.153] | n/a(2) | +0.1533 | 91 | 9 |
| DEV | A1-A4(Yahoo) | 181 | +0.0822 | +0.0739 | [0.056,0.090] | [0.017,0.130] | +0.0701 | 138 | 40 |
| DEV | GUARD | 145 | -0.0150 | -0.0744 | [-0.125,-0.023] | [-0.143,-0.008] | +0.0000 | 72 | 68 |
| DEV | ALL11 | 245 | +0.0444 | -0.0372 | [-0.078,0.003] | [-0.110,0.034] | +0.0264 | 163 | 77 |
| HOLD | TARGET | 100 | +0.1602 | +0.1602 | [0.136,0.187] | n/a(2) | +0.1435 | 95 | 5 |
| HOLD | A1-A4(Yahoo) | 183 | +0.0976 | +0.0878 | [0.065,0.108] | [0.015,0.160] | +0.0837 | 143 | 34 |
| HOLD | GUARD | 143 | -0.0263 | -0.0659 | [-0.092,-0.040] | [-0.095,-0.030] | -0.0009 | 61 | 75 |
| HOLD | ALL11 | 243 | +0.0505 | -0.0247 | [-0.047,-0.003] | [-0.078,0.037] | +0.0324 | 156 | 80 |

讀法:
- **加權敏感**:ALL11 在 series 加權下為 **正**(DEV +0.044、HOLD +0.051),在 benchmark 等權下為 **負**(−0.037 / −0.025)。符號因權重翻轉,因為 Yahoo A2–A4 共 300 條序列在 series 加權下占多數。PR #77 以 benchmark 等權報告是正確且保守的,但 ALL11 的 CI 上界在 DEV 為 +0.003、在 benchmark-單位 bootstrap 下 DEV [−0.110,+0.034] / HOLD [−0.078,+0.037] 均跨 0 — 「ALL11 −0.025 [−0.047,−0.003] 排除 0」依賴 series 作為重抽樣單位。
- **Sign test**:TARGET 91/9 (DEV)、95/5 (HOLD) 正/負序列,p<1e-15 級;GUARD 72/68、61/75,p=0.80、0.26 — GUARD 的 *中位數* ≈ 0(−0.0009),負平均來自少數大幅下跌序列與 NAB 小組。
- **Bootstrap 單位**:TARGET 只有 2 個 benchmark,benchmark 當單位時 CI **不可定義**(n=2)。可做的只有:A3、A4 各自(DEV/HOLD 同號,A3 +0.154/+0.162,A4 +0.107/+0.158),以及把 Yahoo A1–A4 四組當單位:HOLD VUS [0.015, 0.160]、DEV [0.017, 0.130](仍排除 0,但那是含 A1≈0、A2 小增益的混合)。A3/A4 的 100 條序列來自同一生成器(`YAHOOA3/A4`):series 重抽樣的 CI 回答「同一生成器的新抽樣」,不回答「新來源」。這是 TARGET 結論的有效範圍上限。
- **VUS vs 點 AP**(secondary):TARGET AP Δ DEV +0.0248 [−0.0005,+0.0451](**CI 含 0**)、HOLD +0.0313 [0.021,0.043];VUS Δ 約為 AP Δ 的 5×(0.1305/0.0248=5.3;0.1602/0.0313=5.1)。ALL11 AP(benchmark 等權):DEV −0.055、HOLD −0.051,CI 排除 0(負)。也就是說 VUS-PR 的大增益主要是**範圍容忍度**(VUS 的 buffer 窗內定位)的增益,點級 AP 只有 +0.03(基準 0.096 → 0.124,DIFF 0.525)。這與 PR 自己的 AP 欄位一致,但敘事標題用 VUS。

### 1.3 DEV vs HOLD 一致性與 winner's curse

- 160 個 grid arm 的 TARGET VUS(benchmark 等權):DEV–HOLD Spearman = 0.975(前 20 名 0.916)。CAND 在 DEV、HOLD 皆排第 1;第 2 名 `B6RAW|OEWK|P|TOP25|MEAN`(DEV 0.4841 / HOLD 0.5249),第 3 名 `…|MIN`。
- CAND 對 runner-up 的優勢 DEV→HOLD:#2 0.0084→0.0079;#3 0.0187→0.0130;#4 0.0239→0.0218;#5 0.0301→0.0323;#6 0.0403→0.0321。**無收縮**(優勢在 HOLD 與 DEV 同量級)。
- 絕對值:HOLD TARGET 對全部 160 arm 平均比 DEV 高 0.025(HOLD 的 A3/A4 序列較易),所以「DEV 0.4925 → HOLD 0.5329」的上升不是 CAND 的特性。incumbent 在 grid 內 DEV 排第 63、HOLD 第 82。
- 結論:selection 偏誤在這份資料內**量不出來**。真正的選擇偏誤來自 §1.4(先驗知識),不是 160-arm 搜尋。另注意 160 arm 並非獨立:有效自由度約為 {特徵(10)}×{記憶(2)}×{readout 三個二元},且 TARGET 效應幾乎只來自兩個因子(B6、P)。

### 1.4 「TARGET = A3+A4 由先前記錄定義」的合法性

- 定義(EREAD_PROTOCOL §2):numeric DIFF 在這兩組 ≥94% 序列上贏過每個 CLIP 臂。我重算 DIFF > incumbent 的序列比例:A3 0.97、A4 0.94(A1 0.56、A2 0.08、MSL 0.07、SMAP 0.06、NAB 組 0–0.20)。數字與協定相符,**但這個劃分本身用了這些序列的標籤與分數**(已讀、Paper11-C / DX-1 / Paper11-Scale 都用過)。
- 它是**結果依賴的 regime**(以「DIFF 贏」切),再在同一批序列上以 TARGET VUS 做 argmax 選臂 — 協定把「regime 選擇」與「arm 選擇」都放在已曝光資料上,DEV/HOLD 僅是同生成器內對半(`eread_split.csv`:sha256 序列名奇偶),不能提供獨立性。協定自己也承認「All of it is previously exposed … nothing here is a source-disjoint confirmation」;因此 `LOCAL_GO_SCOPED` 的 *GO* 一詞超過證據等級(EVIDENCE_SUPPORTED = 同生成器內的描述性複製)。
- 候選的兩個因子**事前已知**:P-only 在 A3/A4 的 VUS 增益 Paper11-Scale 已報告 +0.0515 / +0.0781(P_ONLY − FULL,488 條全體);B6 在 A3 的增益 E-LAYER Stage A 已報告 +0.0297 [0.0017,0.0511]。所以 E-READ 的 grid 找到 B6×P 是「把已知有利於 A3/A4 的兩因子組合」,不是無先驗的發現。
- 反證 regime 不等於「點異常」:POINT 層序列(事件長度 ≤2)在 TARGET 內 200 條 CAND−OEWK_FULL = +0.145 [0.127,0.163];POINT 但非 TARGET(A1:15、A2:67)82 條 = +0.001 [−0.028,+0.020](A2 的 incumbent 已 0.872,有天花板;A1 n=15 太小)。對照密度路線:T60_PONLY − OEWK_FULL 在 POINT 非 TARGET 為 +0.044 [0.006,0.075](A1 +0.113 [0.024,0.210]、A2 +0.029 [−0.010,+0.060])。也就是說 **局部 readout 路線(B6×P)的增益沒有轉移到 A1/A2 的點異常,密度路線有部分轉移** — 兩條路線不是同一機制。

## 2. DUAL_MAX 的統計契約(補充)

DUAL_MAX − incumbent(VUS):DEV benchmark 等權 +0.0132(series 加權 +0.0382),series 分層 bootstrap [0.001,0.026],但 **benchmark 為單位(n=11)的 CI 為 [−0.0099,+0.0389]**;HOLD +0.0094 [0.0019,0.0167] vs benchmark 單位 [−0.0142,+0.0370]。逐 benchmark:HOLD 只有 4/11 為正(A1 +0.014、A2 +0.026、A3 +0.094、A4 +0.096;MSL −0.038、NAB_Tweets −0.030、SMAP −0.022)。AP:ALL11 DEV −0.0054 [−0.016,+0.005]、HOLD −0.0072 [−0.015,+0.0006]。`DUAL_GO_EXPLORATORY` 的 ALL11 CI>0 閘門只在 series 單位下通過,且 ALL11 增益 ≈ 全部來自 A3/A4(+0.09)。

## 3. 混淆矩陣(讀 code:`pxd1.py` place()/colscores()/fwd()、`dx2.py`、`dx3.py`、`eread_score.py`、`mm_score.py`、`p11_common.py`)

欄位縮寫:ctx = 每張影像的時間點數;px/pt = 水平像素密度(y 方向永遠 240 px、全域 min-max,所有臂皆同);P/M/L span = P、M、L 一個 token 涵蓋的時間點(16-px patch;M = 2×2、L = 3×3 token 池化 → 32/48 px);views = 覆蓋每個時間點的影像數;phase = 覆蓋同一點之各影像的 patch 格相位數;unit = 記憶單位;excl = 參考排除規則(點);bank = 每個 query 的合格參考數(k=3 固定);PE = 位置編碼。

**共用事實(皆由程式推導):**
- W240/s60:每點由 4 個窗口覆蓋;窗口起點 = 60·j,patch=16 pt,60 mod 16 = 12 → 起點 mod 16 ∈ {0,12,8,4} → **4 個不同 sub-patch 相位**。`MIN` stitch = 相位交集(`eread_score.py` readouts());MEAN = 4 視圖平均。
- W240_1V(PXD):每 4 個窗口取 1 個(起點 = 240·j,≡0 mod 16)→ 1 視圖、1 相位;記憶庫仍用全部窗口 `vsets(n)`(|i−j|>3 → 起點距 ≥240 → **參考窗口不與 query 重疊,間隙 0**)。
- T60:tile 起點 60·i,patch = 4 pt,60 mod 4 = 0 → 相位固定、1 視圖;`V[i] = {j : |i−j|>3}`(tile 索引)→ 起點距 ≥240、tile 長 60 → **參考 tile 與 query 的間隙 ≥180 點**(排除區以點計是 W240 的「不重疊」規則的 3 倍以上寬)。unit 數:nt = T//60 vs W240 n = (T−240)/60+1(差 3);每 unit 都是 225 token。
- WIDE:4 個相鄰 tile 拼成 240×960(900 token),PE 內插/平鋪;每個 tile 只取第一次出現的 token(`filled`)→ 1 視圖;L/M 池化在每 tile 15×15 內進行。
- T60/WIDE 的 `place()` 不做重疊平均;W240_1V 以 `place(span=240)` 填洞。ER 的 4 視圖用 stitch MEAN。
- 渲染 gate:w240 渲染包裝與快取影像逐像素相同(0.0);custom forward 與 open_clip(gate);AGG_GATE 對已存 OEWK(4e-17)。所以像素/聚合端的實作等價性已被驗證(不是 defect)。

| 臂對 (a vs b) | ctx(點) | px/pt | P / M / L span(點) | views / phase | scale readout | unit & excl & bank | PE / canvas | 同時改變的因子 |
|---|---|---|---|---|---|---|---|---|
| W240 FULL → W240 P-only (ER 4v) | 240=240 | 1=1 | 16/32/48 → 16 | 4/4 | **LMP→P** | 同 | 同 | 單因子(readout)— 乾淨 |
| FINAL → B6 (ER 4v;B6RAW 控 LN) | 240 | 1 | 同 | 4/4 | 同 | 同 | 同 | 單因子(depth);B6−B6RAW 另控 ln_post |
| T60_FULL vs W240_1V_FULL | **60 vs 240** | **4 vs 1** | **4/8/12 vs 16/32/48** | 1/1 vs 1/1 | LMP=LMP(但以點計 span 全變) | **60-pt tile vs 240-pt 窗;excl gap 180 vs 0;bank nt−7 vs n−7(≈等數)** | 原生=原生 | ctx + density + patch span + unit 長度 + 排除區 + forward 路徑(自寫 vs 快取,已 gate)—**6 項同時改變** |
| T60_PONLY vs W240_1V_PONLY | 同上 | 同上 | 4 vs 16 | 1 vs 1 | P=P | 同上 | 同 | 同上 |
| WIDE_interp / WIDE_tile vs T60 | **240 vs 60** | 4=4 | 4=4 | 1/1 | 同 | unit 同(tile),excl 同,bank 同 | **interp / tile vs 原生;canvas 240×960 vs 240×240;token 900 vs 225** | ctx + token 數 + canvas 長寬比 + PE regime(三者共線;兩種 PE 均超出預訓練分布) |
| WIDE_tile vs WIDE_interp | 同 | 同 | 同 | 同 | 同 | 同 | **PE 平鋪 vs 內插** | 單因子(PE) |
| WIDE_tile / interp vs W240_1V | 240=240 | 4 vs 1 | 4 vs 16 | 1 vs 1 | 同 | tile vs 窗;excl 180 vs 0 | **非原生 PE / canvas vs 原生** | density + patch span + unit/excl + canvas/PE |
| W240_1V vs OEWK_FULL(4v−1v) | 240 | 1 | 同 | **1 vs 4;phase 1 vs 4** | 同 | 同庫 | 同 | views × phase × 平均化(三者共線);庫相同 |
| DX-2 ZMEAN/ZMAX(T60_*) vs OEWK_FULL | 240 + 60 | 1 + 4 | 16-48 + 4-12 | 4 + 1(融合) | FULL 或 P | 兩種 unit | 原生 | 加入第二視圖(density/patch/ctx/unit/excl 全變)+ **融合規則(robust-z)**+ views 4→5;無「對自己融合」控制(單調變換不影響 rank 指標,故非問題)|
| DX-3 ZMEAN(W240_1V_*) vs ZMEAN(T60_*) | 240 vs 60 | 1 vs 4 | 16 vs 4 | 4+1 vs 4+1 | 同 | W240_1V partner 與 OEWK_FULL 是**同影像同窗口的子集**(高度冗餘),T60 partner 是獨立渲染 | 原生 | density + patch + ctx + unit/excl,但 partner 冗餘度也不同 |
| PR#77 DUAL_MAX / Z2_DEPTH | 240 | 1 | 16 / 16-48 | 4+4(同影像) | P + LMP | 同 | 原生 | depth(B6)+ scale(P)+ 融合規則;**不增加任何新影像資訊** |
| Z2_DENSE | — | — | — | — | — | — | — | **≡ DX-2 ZMEAN_T60_PONLY**(重複,非新臂) |
| Z3 | 240+60+240 | 1+4+1 | — | — | — | — | — | 三視圖 z-mean/max;新組合,事後(addendum B) |

**已存在的(近)單因子對比:** readout(FULL vs P:ER、PXD 於 1px/T60/WIDE)、depth(B6 vs FINAL;B6 vs B6RAW)、memory(OEWK vs M0)、PE(WIDE_tile vs interp)、row/stitch operators(ER 網格)、views×phase×平均化 **成束**(4v vs 1v)。
**從未單獨變動過:**
1. 密度 vs patch 時間跨度:以 16-px patch 為凍結模型,px/pt = 16/span,兩者完全共線;從未用「最近鄰上採樣 1 px/pt 影像」(密度變、資訊不變)等控制拆開。
2. 1 px/pt 下縮短 ctx(60 點 canvas 上採樣到 240 px 無此臂)。
3. 4 px/pt 下 views 數(T60 每點 1 視圖;無 stride<60 的 T60 臂)。
4. phase diversity 與 view 數分開(例:stride=48 的 ≡0 mod 16 同相位多視圖)。
5. 排除區(以點計)與 unit 長度:T60 的 ±180 點排除、W240 的「不重疊」從未在同一密度下比較。
6. y 解析度(240 px 固定)、線寬/anti-alias、k(固定 3)與 bank 數量相對於 k 的關係。
7. context 與 canvas/token 數/PE:WIDE 兩種 PE 均超出預訓練分布,context 的「乾淨」估計不存在。

## 4. 重疊:PR #77 vs 先前實驗(重算)

| PR #77 臂 | 先前臂 | 範圍 | max|ΔVUS| | 結論 |
|---|---|---|---|---|
| `FINAL|OEWK|LMP|TOP25|MEAN` | DX-2 `OEWK_FULL` = Paper11-Scale `FULL` | 488 | 3.8e-6 | 同一向量(float32 差) |
| `FINAL|OEWK|P|TOP25|MEAN` | Paper11-Scale `P_ONLY`;DX-1 `CLIP_OEWK_PONLY` | 488 | 2.8e-5(AP vs M1:6.2e-7) | **同一向量** — 「patch-scale-only」不是 PR#77 新增 |
| `FINAL|M0|P|TOP25|MEAN` | Paper11-Scale `PONLY_M0`;E-LAYER `PONLY` | 488 / A3 100 | 1.1e-5 / 1.4e-5 | 同 |
| `FINAL|M0|LMP` (FIXED), ORIG, DIFF | Paper11-Scale | 488 | 1.9e-4 / 1.1e-4 / 0 | 同 |
| `B6RAW|M0|LMP|TOP25|MEAN` | E-LAYER `B6` | A3 100 | **0.0** | 同一向量(E-LAYER 的 LN confound 以 B6RAW 重現) |
| `B6|M0|LMP` (含 ln_post) | E-LAYER `B6` | A3 100 | 0.30(單序列)/ 均值 −0.0078 | 不同(LN 影響小,TARGET +0.010) |
| `Z2_DENSE_MEAN` | DX-2 `ZMEAN_T60_PONLY` | 488 | **0.0** | 同一向量(addendum B 的 parity 自證) |
| `Z2_DEPTH_MEAN/MAX` | DUAL_MEAN / DUAL_MAX | 488 | 0.0 | 同一向量 |
| DUAL_MAX 融合規則 | DX-2 ZMAX | — | — | 規則重複(addendum A 已承認);第二視圖不同 |
| **真正新** | `B6|OEWK|P|TOP25|MEAN`、DUAL、Z3 | | | B6(LN)×P 組合;DUAL(深度視圖);Z3(事後) |

## 5. 從已提交資料分離各因子(配對對比;regime 為 benchmark 等權;CI = 分層 series bootstrap)

### 5.1 PXD/DX/ER 對比(VUS 與 AP;TARGET = A3+A4,A2 單列,GUARD9 = 其他 9 組)

| contrast (a − b) | VUS TARGET | VUS A2 | VUS GUARD9 | AP TARGET | AP GUARD9 |
|---|---|---|---|---|---|
| scale@1px,ctx240,1v : W240_1V P − FULL | +0.036 [+0.027,+0.046] | +0.006 [-0.014,+0.024] | -0.032 [-0.046,-0.018] | +0.005 [+0.002,+0.008] | -0.033 [-0.048,-0.020] |
| scale@4px,ctx60 : T60 P − FULL | +0.040 [+0.030,+0.050] | +0.024 [+0.005,+0.039] | -0.018 [-0.024,-0.012] | +0.041 [+0.034,+0.049] | +0.008 [+0.001,+0.015] |
| scale@4px,ctx240 : WIDE_interp P − FULL | +0.067 [+0.052,+0.083] | +0.107 [+0.064,+0.154] | -0.012 [-0.026,-0.001] | +0.044 [+0.037,+0.053] | +0.004 [-0.010,+0.016] |
| scale@4px,ctx240,tilePE : WIDE_tile P − FULL | +0.057 [+0.047,+0.068] | +0.072 [+0.055,+0.090] | -0.016 [-0.026,-0.006] | +0.037 [+0.030,+0.046] | +0.003 [-0.009,+0.014] |
| views 4v−1v (FULL,1px,ctx240) : OEWK_FULL − W240_1V_FULL | +0.038 [+0.026,+0.053] | +0.069 [+0.054,+0.089] | +0.057 [+0.038,+0.075] | +0.031 [+0.017,+0.046] | +0.070 [+0.052,+0.091] |
| views 4v−1v (P-only) : ER FINAL|OEWK|P(4v) − W240_1V_PONLY | +0.067 [+0.052,+0.082] | +0.101 [+0.074,+0.127] | +0.059 [+0.045,+0.075] | +0.042 [+0.030,+0.057] | +0.071 [+0.055,+0.087] |
| phase-intersection MIN vs MEAN (P,4 views) | -0.022 [-0.032,-0.010] | -0.084 [-0.114,-0.058] | -0.076 [-0.104,-0.053] | -0.019 [-0.036,-0.001] | -0.081 [-0.109,-0.059] |
| density+ctx+patch: T60_FULL − W240_1V_FULL | +0.227 [+0.201,+0.255] | +0.111 [+0.092,+0.131] | -0.063 [-0.089,-0.036] | +0.119 [+0.099,+0.143] | -0.031 [-0.059,-0.004] |
| density+ctx+patch: T60_PONLY − W240_1V_PONLY | +0.230 [+0.203,+0.260] | +0.129 [+0.094,+0.160] | -0.049 [-0.074,-0.025] | +0.155 [+0.133,+0.178] | +0.010 [-0.015,+0.034] |
| ctx 60→240 @4px (interp PE): WIDE_interp_PONLY − T60_PONLY | -0.064 [-0.090,-0.038] | -0.018 [-0.056,+0.018] | +0.021 [+0.003,+0.039] | -0.024 [-0.040,-0.009] | +0.025 [+0.008,+0.043] |
| ctx 60→240 @4px (interp PE): WIDE_interp_FULL − T60_FULL | -0.091 [-0.116,-0.067] | -0.101 [-0.157,-0.051] | +0.014 [-0.008,+0.039] | -0.028 [-0.045,-0.014] | +0.029 [+0.007,+0.053] |
| PE regime @ctx240,4px: WIDE_tile_PONLY − WIDE_interp_PONLY | +0.091 [+0.071,+0.112] | -0.000 [-0.040,+0.039] | -0.014 [-0.033,+0.004] | +0.046 [+0.033,+0.060] | -0.013 [-0.031,+0.003] |
| density+patch @ctx240: WIDE_interp_PONLY − W240_1V_PONLY | +0.167 [+0.142,+0.190] | +0.111 [+0.065,+0.158] | -0.029 [-0.057,-0.004] | +0.131 [+0.111,+0.151] | +0.036 [+0.010,+0.059] |
| density+patch @ctx240: WIDE_interp_FULL − W240_1V_FULL | +0.136 [+0.113,+0.160] | +0.010 [-0.048,+0.068] | -0.048 [-0.075,-0.022] | +0.092 [+0.073,+0.108] | -0.002 [-0.027,+0.022] |
| T60_PONLY − 4-view OEWK_FULL (as used in PR#77 narrative) | +0.229 [+0.201,+0.258] | +0.066 [+0.036,+0.092] | -0.137 [-0.170,-0.106] | +0.129 [+0.108,+0.151] | -0.093 [-0.127,-0.062] |
| W240_1V_PONLY − OEWK_FULL (1v P-only vs production) | -0.002 [-0.019,+0.014] | -0.063 [-0.091,-0.038] | -0.088 [-0.106,-0.072] | -0.026 [-0.041,-0.013] | -0.103 [-0.122,-0.086] |
| fusion DX3 ZMEAN_T60_PONLY − ZMEAN_W240_1V_PONLY (density in fusion) | +0.140 [+0.122,+0.159] | +0.104 [+0.085,+0.128] | +0.003 [-0.008,+0.014] | +0.101 [+0.084,+0.120] | +0.055 [+0.043,+0.067] |
| fusion DX3 ZMEAN_T60_PONLY − OEWK_FULL | +0.158 [+0.142,+0.176] | +0.080 [+0.063,+0.098] | -0.023 [-0.036,-0.012] | +0.084 [+0.067,+0.102] | +0.020 [+0.007,+0.032] |
| fusion DX3 ZMEAN_W240_1V_PONLY − OEWK_FULL (same-density 2nd view) | +0.018 [+0.010,+0.026] | -0.024 [-0.044,-0.010] | -0.026 [-0.033,-0.019] | -0.017 [-0.028,-0.008] | -0.035 [-0.043,-0.027] |
| fusion DX3 ZMEAN_W240_1V_FULL − OEWK_FULL | -0.007 [-0.014,+0.000] | -0.025 [-0.046,-0.011] | -0.016 [-0.024,-0.008] | -0.021 [-0.033,-0.012] | -0.022 [-0.032,-0.013] |
| fusion DX3 ZMEAN_T60_FULL − OEWK_FULL | +0.131 [+0.113,+0.149] | +0.056 [+0.042,+0.073] | -0.023 [-0.036,-0.011] | +0.064 [+0.047,+0.083] | -0.004 [-0.016,+0.008] |
| fusion DX3 ZMEAN_WIDE_interp_PONLY − OEWK_FULL | +0.139 [+0.126,+0.152] | +0.095 [+0.071,+0.123] | -0.007 [-0.018,+0.004] | +0.078 [+0.062,+0.093] | +0.040 [+0.029,+0.051] |
| fusion DX3 ZMEAN_WIDE_tile_PONLY − OEWK_FULL | +0.195 [+0.178,+0.210] | +0.103 [+0.080,+0.131] | -0.002 [-0.015,+0.012] | +0.096 [+0.081,+0.111] | +0.045 [+0.031,+0.060] |
| W240 P-only 4v − FULL 4v (ER, scale readout, 4 views) | +0.065 [+0.055,+0.076] | +0.038 [+0.011,+0.063] | -0.029 [-0.042,-0.017] | +0.016 [+0.009,+0.024] | -0.033 [-0.046,-0.020] |
| B6 P − FINAL P (4v) | +0.081 [+0.063,+0.097] | +0.006 [-0.014,+0.028] | -0.040 [-0.069,-0.014] | +0.012 [-0.001,+0.022] | -0.037 [-0.062,-0.012] |
| B6 LMP − FINAL LMP (4v) | +0.063 [+0.051,+0.075] | +0.026 [+0.017,+0.037] | -0.049 [-0.077,-0.022] | +0.018 [+0.012,+0.026] | -0.048 [-0.073,-0.023] |
| CAND_LOCAL − incumbent | +0.145 [+0.127,+0.164] | +0.044 [+0.027,+0.061] | -0.069 [-0.102,-0.040] | +0.028 [+0.015,+0.040] | -0.070 [-0.099,-0.042] |
| CAND_LOCAL − T60_PONLY (depth view vs density view, single each) | -0.083 [-0.108,-0.058] | -0.022 [-0.044,+0.005] | +0.068 [+0.035,+0.103] | -0.101 [-0.123,-0.082] | +0.023 [-0.008,+0.057] |


### 5.2 補充對比(含 A3/A4 分列與交互作用)

| contrast | VUS TARGET | VUS A3 | VUS A4 | VUS A2 | VUS GUARD9 | AP TARGET |
|---|---|---|---|---|---|---|
| INTERACTION (P−FULL)@4v minus (P−FULL)@1v, 1px ctx240 | +0.028 [+0.018,+0.039] | +0.021 [+0.012,+0.030] | +0.036 [+0.019,+0.056] | +0.032 [-0.001,+0.064] | +0.003 [-0.005,+0.011] | +0.011 [+0.005,+0.020] |
| WIDE_tile_PONLY − T60_PONLY (ctx 240 vs 60 at 4px, PE tiled=native-like) | +0.027 [+0.007,+0.048] | +0.053 [+0.036,+0.070] | +0.002 [-0.037,+0.039] | -0.018 [-0.050,+0.009] | +0.007 [-0.017,+0.030] | +0.022 [+0.006,+0.035] |
| WIDE_tile_FULL − T60_FULL | +0.010 [-0.014,+0.031] | +0.063 [+0.043,+0.082] | -0.043 [-0.085,-0.005] | -0.067 [-0.093,-0.043] | +0.005 [-0.023,+0.033] | +0.025 [+0.010,+0.038] |
| T60_PONLY − W240_1V_PONLY | +0.230 [+0.202,+0.260] | +0.272 [+0.248,+0.296] | +0.189 [+0.139,+0.240] | +0.129 [+0.097,+0.161] | -0.049 [-0.073,-0.027] | +0.155 [+0.133,+0.179] |
| WIDE_tile_PONLY − W240_1V_PONLY (density+patch @ctx240, tile PE) | +0.258 [+0.233,+0.281] | +0.325 [+0.298,+0.350] | +0.190 [+0.149,+0.232] | +0.111 [+0.076,+0.142] | -0.042 [-0.071,-0.015] | +0.177 [+0.155,+0.198] |
| WIDE_interp_PONLY − W240_1V_PONLY | +0.167 [+0.141,+0.192] | +0.239 [+0.208,+0.268] | +0.094 [+0.055,+0.135] | +0.111 [+0.065,+0.156] | -0.029 [-0.056,-0.004] | +0.131 [+0.112,+0.150] |
| OEWK_FULL(4v) − W240_1V_FULL | +0.038 [+0.026,+0.053] | +0.047 [+0.028,+0.073] | +0.030 [+0.014,+0.046] | +0.069 [+0.054,+0.091] | +0.057 [+0.040,+0.074] | +0.031 [+0.017,+0.046] |
| ER P(4v) − W240_1V_PONLY | +0.067 [+0.052,+0.083] | +0.067 [+0.048,+0.093] | +0.066 [+0.045,+0.088] | +0.101 [+0.074,+0.129] | +0.059 [+0.045,+0.075] | +0.042 [+0.029,+0.056] |
| T60_PONLY − ER P-only 4v (single 4px view vs 4v 1px P-only) | +0.164 [+0.135,+0.191] | +0.205 [+0.178,+0.230] | +0.123 [+0.074,+0.172] | +0.028 [+0.006,+0.047] | -0.108 [-0.141,-0.079] | +0.113 [+0.089,+0.136] |
| T60_PONLY − CAND_LOCAL | +0.083 [+0.056,+0.108] | +0.098 [+0.070,+0.126] | +0.068 [+0.027,+0.112] | +0.022 [-0.006,+0.045] | -0.068 [-0.103,-0.032] | +0.101 [+0.081,+0.121] |


### 5.3 各因子的證據與剩餘混淆

| 因子 | 最佳對比 | TARGET 估計 | 剩餘混淆 | 判定 |
|---|---|---|---|---|
| (a) encoder context(窗長) | WIDE_tile_P − T60_P(同像素、同密度) | +0.027 [0.007,0.048];A3 +0.053 [0.036,0.070]、A4 +0.002 [−0.037,+0.039]、A2 −0.018;WIDE_interp − T60:−0.064 | token 數、canvas 長寬比、PE regime(均 OOD);兩 PE 的差 = +0.091,大於 context 效應本身 | EVIDENCE_SUPPORTED:context 不是增益來源(縮短 context 並未帶來增益),但**無乾淨估計**;符號因 benchmark 而異 |
| (b) 像素密度 | T60_P − W240_1V_P | +0.230 [0.202,0.260](DEV 0.223、HOLD 0.238);GUARD9 −0.049 | 與 (c) 共線;另帶 ctx(≤0.03)、unit/excl、forward 路徑 | EVIDENCE_SUPPORTED:這一束是最大效應;DX-3 內 ZMEAN_T60_P − ZMEAN_W240_1V_P = +0.140 |
| (c) patch 有效時間跨度 | T60_FULL(span 4/8/12)− W240_1V_P(span 16):+0.191 [0.163,0.219] | 同上 | 與 (b) 共線;「FULL 但 span 全 ≤12 點」勝過「P-only span 16 點」說明跨度比 readout 重要 | UNVERIFIED_HYPOTHESIS(跨度 vs 密度未分開) |
| (d) 視圖數 | OEWK_FULL(4v) − W240_1V_FULL;ER P(4v) − W240_1V_P | +0.038 [0.026,0.053];+0.067 [0.052,0.083];GUARD +0.057/+0.059 | views × phase × 平均化共線 | EVIDENCE_SUPPORTED:W240 內 4v 優於 1v(正向);故 T60 單視圖 vs 4v 的比較對 T60 *不利* — T60_P − 4v P-only = +0.164 [0.135,0.191],T60 增益**不能**由多視圖解釋 |
| (e) scale readout | P − FULL:W240 4v +0.065、1v +0.036;T60 +0.040;WIDE_tile +0.057 | 交互 (4v−1v) +0.028 [0.018,0.039] | span 集合隨密度改變(1px:16/32/48;4px:4/8/12),故「P vs FULL」在不同密度不是同一個 estimand | EVIDENCE_SUPPORTED:有正效應,約為密度束的 1/4–1/6;GUARD 一致負(−0.012 ~ −0.032) |
| 另(PR#77):depth(B6) | B6 P − FINAL P | +0.081;B6 LMP − FINAL LMP +0.063 | LN(B6−B6RAW +0.010) | EVIDENCE_SUPPORTED(A3/A4 內);E-LAYER Stage B 在未讀資料 −0.050 |

DEV/HOLD(同一批已曝光序列的對半)一致:T60_P − W240_1V_P TARGET DEV 0.223 / HOLD 0.238;WIDE_tile_P − T60_P 0.026 / 0.029;ZMEAN_T60_P − OEWK_FULL 0.143 / 0.173;4v−1v FULL 0.043 / 0.033。

與 PXD 報告(`RESEARCH_DISCOVERY_REPORT.md` §E.2)的差異:該報告 regime 為 Yahoo 群組,本表為 A3+A4;context 效應在 Yahoo 群為 WIDE_tile − T60 −0.019 [−0.034,−0.002],在 A3+A4 為 +0.027(P)/+0.010(FULL,n.s.)— **符號因 regime 定義而翻**,再次顯示 context 估計不穩。

## 6. 受控階乘設計需求

1. **凍結並寫入協定的資料**:使用**未曝光來源**(非 Yahoo A3/A4 合成生成器;或用新種子的合成生成器 + 獨立真實來源),並把 regime 以**事件長度分層(POINT/SHORT/LONG)而非 benchmark 名稱**事前定義;分析單位至少含「生成器/來源」層級,報告 series-bootstrap 與 benchmark/生成器單位兩種 CI。
2. **共用基礎**:同一影像像素基底、同一 y-scale、同一 k=3、同一 bank 規則與排除區(**以點計**),同一 stitching 規則(含 phase 與 view 數);全部臂用同一 forward 路徑(避免快取 vs 自寫差異)。
3. **因子與水平**(完全階乘或可識別的部分階乘):
   - density/patch span 解耦:{1 px/pt、4 px/pt、1 px/pt 的 4× 最近鄰上採樣(資訊不變)}。
   - ctx:{60、240} 點,**於同一 canvas 長寬比與 PE regime**(例如用 padding/重複 tile 使 token 數固定;或各 ctx 對應的原生 224/240 canvas)。
   - views:{1、4},並在 1/4 視圖下各有 {同相位 stride(≡0 mod patch)、4 相位 stride} 兩種。
   - readout:{LMP、P},且 L/M 核以**點**而非 token 為單位對齊(例如 4 px/pt 下 L/M 核放大 4× 以保持 48/32 點)。
   - 記憶:unit 長度與排除區以點對齊(T60 的 180-點排除 vs 窗口不重疊)。
   - depth:{FINAL、B6}(含 B6RAW 作為 LN 控制)。
4. **公平的數值基線集**:DIFF、|diff|-smoothed(平滑視窗隨 patch span 對齊)、RAWD(DX-1 的 16-pt 差分,以及對應 4-pt 版)、Matrix Profile(window 與 span 對齊)、Chronos(已有)、以及「CLIP 特徵關閉/隨機初始化 ViT」同管線對照,以估計管線本身(排除區+kNN+top-25%)相對 encoder 的貢獻。報告每個基線在相同 stitching/VUS buffer 下的值。
5. **可識別的 estimand**:readout 主效應與 views×readout 交互;depth 主效應;PE regime 主效應;ctx 在固定 PE/canvas 下的效應;density(含 patch span)束效應 — 其 patch-span 與 density 的分離只有在加入「上採樣控制」時才可識別;三階以上交互不應宣稱。
6. **統計契約**:事前列出主對比與 Holm 家族;**把 regime 與選臂分開在兩個階段**;DEV/HOLD 按「序列來源/生成器種子」切,而不是 hash 奇偶;AP 與 VUS 並列為共同主要指標(VUS-PR 增益約為 AP 增益的 5×);報告 benchmark/來源單位 CI;保留種子不用於任何選擇。

## 7. 未能挑出毛病之處

- E-READ 重算數字與 repo 報告吻合(CAND TARGET Δ、DEV/HOLD 值;DIFF 評估器 parity 0)。
- Winner's curse:未見收縮(§1.3)。
- 評估器/載體等價:ER 各臂與 Paper11-Scale/DX-1/DX-2/addendum B 同定義處數值 ≤2.8e-5(float32 級);DX-2 融合與 addB 重現為逐位元相同。
- PXD 的像素/聚合 gate(w240 渲染 0.0、自寫 forward、AGG_GATE 4e-17)—未見 defect。
- PR#77 以 benchmark 等權報告 regime 均值(比 series 加權保守);並在 EREAD_RESULT/addenda 揭露了「探索性、已曝光、DX-2 融合規則非新」。這些限制揭露是充分的 — 我挑的是用語(`GO`)與 regime 的合法性,不是揭露的缺失。

## 8. 發現清單(對應 submit_output)
見回傳摘要。另存:`contrasts_ci.csv`、`contrasts_extra_ci.csv`。

## 9. 資料範圍聲明
- 全部 488 條有標籤序列(DEV 245/HOLD 243;PXD/DX 為 488 條無分割,依 `eread_split.csv` 的 hash 分割進行 DEV/HOLD 對比)。未縮減。
- bootstrap 次數:2,000–3,000(對比表)、20,000(benchmark 單位);CI 端點有 ≈±0.002 的蒙地卡羅不確定度。
- 混淆矩陣的 context/span/phase 數字由 code 與步幅算術推導,**未**由執行驗證(無 GPU/無 kuo);標為 EVIDENCE_SUPPORTED(讀 code)。
