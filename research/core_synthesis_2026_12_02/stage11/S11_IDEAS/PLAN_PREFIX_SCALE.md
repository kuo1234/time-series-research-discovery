# PLAN_PREFIX_SCALE：凍結視覺編碼器的縱軸尺度污染小試

## 狀態與資訊界線

- 本計畫寫於本輪實驗執行及其結果產生之前；方向選擇已受既有 DEV 報告影響，**這是適應性探索，不是確認性檢驗**。
- 僅用自建合成資料及已曝光 DEV（S4_BENCH P5，共 511 條／381 個來源組）。不讀 CONFIRM、EDB、封存目錄或標註保管區。
- 僅在 lab2 用單一、低優先權 CPU 程序；不碰其他人的程序、不用 GPU、不重算 CLIP、不訓練模型。
- 唯一問題：同一序列中一個遠端強極值是否會因全序列 min–max 縱軸壓縮弱事件的可見像素高度；以前段 robust scale 替代全序列範圍是否能改善幾何可見性，且不使正常背景大幅飽和。
- DEV 標籤只用於事後事件定位／分層及描述性統計，不挑尺度、參數或子集。指標單位以序列為本、來源組等權；區間用來源組 bootstrap。

## 動機與既有新意邊界

Stage 7 的既有 renderer 契約為全序列 detrend 後 min–max；ViT4TS 將局部時間窗畫成線圖，再取凍結的 patch 表示。若異常事件振幅差距極大，全序列極值可能決定縱軸範圍，將較弱事件縮成少數像素。這與「patch-level 表示可定位短異常」並不矛盾：本小試只問輸入圖中有沒有足夠的幾何動態範圍，**不推論 ViT 一定會或不會辨識該訊號**。

不主張 robust scaling、min–max 繪圖或多視圖本身新穎。M4（Jugel et al., PVLDB 2014, <https://www.vldb.org/pvldb/vol7/p797-jugel.pdf>）已研究像素欄位的極值保留抽樣；VLM4TS/ViT4TS（He et al., AAAI 2026, <https://doi.org/10.1609/aaai.v40i26.39319>）已用線圖、重疊視窗及 patch-level 表示。此處只評估一個未經模型驗證的、特定於現行 full-series min–max renderer 的**失效假說與後續 encode 值不值得做**。

**既有工作補註（未改下列門檻）**：Stage 7 `COMPONENT_CATALOG.md` §T10 已明確提出「強尖峰壓縮其餘振幅」及 1–99% 分位裁切，並因改變渲染語意、可能削除尖峰而評為高風險／不建議。故本計畫不是新方法提案；只作為既有工程假說的低成本像素幾何診斷，不能覆蓋 T10 的風險判斷。

## 凍結的比較

對每條序列先套用相同的 `scipy.signal.detrend`，只改縱軸座標：

1. **GLOBAL**：以整條 detrended 序列的 `min`／`max` 線性映至 240 px 高；這是現行全序列 min–max 的幾何代理。
2. **PREFIX-ROBUST**：以 detrended `x[:train_end]` 的中位數及 `1.4826 × MAD` 設定對稱範圍 `median ± 3 × 1.4826 × MAD`，超出範圍視為 clipping。尺度不讀 DEV 標籤。

事件垂直高度定義為事件中相對於 train-prefix 中位數的最大絕對偏差，映至 y 軸後的像素數，最高截為 239 px；GLOBAL 以全序列 min–max 範圍換算，PREFIX-ROBUST 以 `6 × 1.4826 × MAD` 範圍換算。事件長度採相鄰正標籤連續區段長度；只納入完全位於 `train_end` 之後的事件，跨界事件另計排除數。正常背景飽和率定義為 `train_end` 之後、未標註事件的點落在 PREFIX-ROBUST 軸界外比例。此為標籤知情的描述性可見性檢查，不是偵測器效能。

## 事前假說、指標及可否證判定

### A. 合成配對測試

- 產生 256 個固定 seed 的配對序列；每條含正常前綴、長度 4 且振幅 `0.5 ×` 前綴標準差的弱目標事件，以及另一處長度 1、振幅 `+64 ×` 前綴標準差的遠端強事件。另產生只有弱事件的無強極值負對照。
- 噪音標準差、基線週期相位、弱／強事件位置均依固定 seed 變動；不得依結果重抽 seed。
- **合成通過條件（全部必要）**：
  1. 強事件配對中，GLOBAL 的弱事件高度中位數 `< 2 px`，PREFIX-ROBUST 的弱事件高度中位數 `≥ 8 px`，且至少 90% 配對的高度提升 `≥ 2×`；
  2. PREFIX-ROBUST 在正常前綴的 clipping 比例 `< 1%`；
  3. 無強極值負對照中，PREFIX-ROBUST 弱事件高度中位數不得比 GLOBAL 低超過 10%。
- 任一條件未達即判 `SYNTHETIC_FAIL`，不以實資料結果覆寫。

### B. 已曝光 DEV P5 幾何診斷

- 固定納入 `geo_pilot/out_full/scores/` 中有既有分數檔名的 511 個序列；只借檔名限定 cohort，**不讀取該目錄分數內容**。使用對應的 S4_BENCH `x`、`label`、`train_end` 及來源組資料。
- 主分析事件子集：長度 `≤16` 點的標籤事件。主事件指標為「GLOBAL 高度 `<2 px` 且 PREFIX-ROBUST 高度 `≥4 px`」的事件比例，先序列內平均，再來源組等權。另報反向損害（GLOBAL `≥4 px` 而 PREFIX-ROBUST `<2 px`）。
- 正常背景飽和率：每條序列先算 test 正常點的 clipping 比例，再序列內／來源組等權。
- 以來源組為 bootstrap 抽樣單位，10,000 次、seed `2026121501`、百分位 95% CI；不把事件或時間點當 iid。`train_end` 非正、MAD 為 0／非有限或資料／標籤長度不符者依預先列明理由排除並報數，不插補。
- 多事件序列另作純描述性子分析：若同序列最大事件峰值至少為最小事件峰值的 4 倍，定義為強弱共存；報最弱短事件的像素救援比例，不作額外通過閘門。
- **DEV 通過條件（全部必要）**：
  1. 短事件主指標的來源組等權點估計 `≥10%`，且 95% CI 下界 `>0`；
  2. 短事件反向損害比例 `≤5%`；
  3. 正常背景來源組等權 clipping 率 `≤5%`，且 95% CI 上界 `≤10%`；
  4. 主方向在非 UCR 與 UCR 兩層均不得呈現「損害比例高於救援比例」。
- 任一條件未達，判 `DEV_GEOMETRY_FAIL`；全數達標也只判 `GEOMETRY_SIGNAL_ONLY`，**不等於 ViT score／VUS 增益**。

### C. 後續升級閘門（本輪不執行）

只有 A、B 都通過，才提案在一個未觸及新 cohort 上做固定 frozen ViT 的雙 renderer 小型 encode。至少比較原 renderer、PREFIX-ROBUST renderer 及同時計分／不融合對照；先凍結新資料範圍、render parity、標籤隔離、CI 與傷害門檻。不能因本輪 DEV 幾何結果而宣稱模型效益。若未獲明確授權則不 encode。

即使通過，也只代表可另行請求驗證 T10 的具體像素尺度機制，不代表方法新穎或推翻其風險結論；encode 是否執行仍需獨立授權。

## 執行及資源

- 腳本：`run_prefix_scale.py`；輸出僅寫入本目錄。
- 遠端輸入：兩份 DEV manifest；序列從 `~/core2612/S4_BENCH/data/series/` 讀取，既有 P5 score 檔名僅作 cohort allowlist。
- 遠端工作目錄：`~/core2612/S11_IDEAS/`。
- 執行限制：`nice -n 15`、`OMP_NUM_THREADS=1`、`MKL_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`，單程序；正式啟動前確認 lab2 核數／load 與使用者自有 CPU 行程。
- 結果須明確區分已驗證幾何事實、合理推論、未驗證假說；DEV 所有估計均標為適應性探索。
