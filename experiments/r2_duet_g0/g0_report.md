# G0 報告：DUET CCM 通道關係度量（Issue #1，R2-1 / G0）

**結果狀態：`G0_NO_COMPELLING_SIGNAL`**（依預先凍結的判準，見 `config.json`）

- 分支：`experiments/r2-duet-g0`；判準與程式在看到 G0.1 結果**之前**已凍結並推送：commit `39038c9`。
- 範圍：只做 CPU 計算；未下載整份資料集；不訓練、不微調；無 GPU；無付費 API。
- 本報告中的 M0 是 **DUET-style untrained amplitude proxy（A=I）**，**不是訓練後的 DUET**。G0 的任何結果都不能用來推論與訓練後 DUET 的優劣。

## 1. G0.0：來源、圖與資料檢查 — PASS

| 項目 | Bavaria-Donau | Bavaria-Iller |
|---|---|---|
| 時序檔（MixBench-TS 官方 `data/coupled.tar.gz`） | `bavaria_Donau.csv`，31,250 × 11 | `bavaria_Iller.csv`，59,502 × 4 |
| 時間範圍 | 2020-08-03 08:45 – 2021-06-24 21:00 | 2020-11-24 00:15 – 2022-08-05 19:30 |
| 採樣間隔 | 全部 15 分鐘，無缺口 | 全部 15 分鐘，無缺口 |
| 缺值 | 0 | 0 |
| 欄名 → CausalRivers 節點 ID | 128–138（`R=Donau`，original_id id_10026301 … id_10092000） | 333–336（`R=Iller`） |
| 與 CausalRivers 原始 `rivers_ts_bavaria.csv` 逐值比對 | 31,250 列全部相同，最大差 0 | 59,502 列全部相同，最大差 3e-6（float32 轉換誤差） |
| 是否為這組 ID 最長的無缺值區段 | 是 | 是 |
| 有向圖（`rivers_bavaria.p`，494 節點 / 490 邊） | 誘導子圖 10 條邊，138→137→…→128 | 3 條邊，336→335→334→333 |
| 無向 skeleton 正／負對 | 10 / 45（指標可定義） | 3 / 3（指標可定義） |

- 來源與授權：CausalRivers README 註明資料採用 dl-de/by-2-0；該 repo 本身沒有 license 檔。MixBench-TS 的匿名審稿 repo 沒有明確授權檔，其資料轉發自 CausalRivers。資料**未提交**進 git（`data/` 已加入 .gitignore），只保存 hash（見 `results/data_manifest.json`）。
- 下載量：MixBench 封存檔 31.5 MB。CausalRivers 的 133 MB zip **沒有整包下載**：以 HTTP byte-range 只讀取圖檔與 metadata（共約 45 KB），再串流讀取 Bavaria 時序成員（壓縮 60.3 MB）。串流時做 CRC32 驗證，只保留需要的 15 欄，用於逐值比對。
- **詮釋限制**：兩個子集都是**同一主河道上的單一路徑**。因此所有負對都是**間接上下游連接**（Donau 負對的 hop 距離為 2–10）。它們也共用降雨驅動。這個標籤只能測「直接相鄰 vs. 沿河道較遠」，**不能**當作「無關聯」的負樣本，也不是預測依賴的 Ground Truth。

## 2. G0.1：設定（依 Issue，凍結於 `config.json`）

- L = 96（24 小時），使用不重疊窗口：Donau 325 窗、Iller 619 窗。每個分數只使用該窗口內的資料。
- M0 的標準化與 DUET（norm=true）及 MixBench 相同：以前 70% 列擬合逐通道 StandardScaler。M1 與 M2 對逐通道仿射轉換不變，所以 scaler 只影響 M0。
- 方法：
  - M0：`1/(‖|rFFT xᵢ|−|rFFT xⱼ|‖²+1e-10)`。
  - M1：Welch MSC，nperseg=24、noverlap=12、Hann 窗，K=7 段，12 個非 DC 頻率等權平均。
  - M2：在 lag 1–12 範圍、雙方向取最大 |Pearson r|。
  - M3：隨機分數，seed 20261022。
  - 敏感度：M1_48（nperseg=48，K=3）、M0_noDC。
- 實作驗證（`src/test_measures.py`）：
  - M0 與 DUET `Mahalanobis_mask` 的 einsum 逐行轉寫（A=I）相同。
  - M1 與 `scipy.signal.coherence` 相同。
  - AUROC 與 AUPRC 與 sklearn 相同。
- 常數通道處理：全部方法一律排除，並計數。Donau 只有 1 個 channel-window 是常數，有效對比例 0.999。

## 3. 結果

### Bavaria-Donau（主要；10 正 / 45 負）

| 方法 | 每窗 AUROC 中位數 [IQR] | 中位數 95% block-bootstrap | AUPRC 中位數 | row hit@1 | 相鄰窗分數 Spearman |
|---|---|---|---|---|---|
| M0 振幅 proxy | 0.702 [0.616, 0.762] | [0.660, 0.722] | 0.396 | 0.455 | 0.687 |
| M1 Welch MSC (24/12) | 0.593 [0.518, 0.673] | [0.571, 0.602] | 0.307 | 0.273 | **0.034** |
| M2 lagged xcorr | 0.667 [0.611, 0.727] | [0.658, 0.680] | 0.457 | 0.455 | 0.189 |
| M3 隨機 | 0.504 [0.440, 0.573] | [0.496, 0.518] | 0.225 | 0.182 | −0.001 |
| M1_48（敏感度） | 0.584 [0.504, 0.664] | [0.569, 0.593] | 0.302 | 0.273 | 0.042 |
| M0_noDC（敏感度） | 0.593 [0.551, 0.664] | [0.580, 0.611] | 0.324 | 0.364 | 0.512 |

| 配對比較（每窗） | 中位數 ΔAUROC | 95% block-bootstrap | 勝率 | 四個時間區塊的中位數 Δ | 中位數 ΔAUPRC |
|---|---|---|---|---|---|
| M1 − M0 | **−0.096** | [−0.128, −0.076] | 0.23 | −0.122, −0.087, −0.078, −0.111 | −0.080 |
| M1 − M2 | **−0.080** | [−0.096, −0.062] | 0.26 | −0.077, −0.078, −0.060, −0.098 | −0.144 |
| M1 − M3 | +0.096 | [+0.078, +0.107] | 0.72 | 全部 > 0 | +0.074 |
| M1_48 − M0 | −0.107 | [−0.129, −0.084] | 0.19 | 全部 < 0 | −0.101 |
| M1_48 − M2 | −0.078 | [−0.109, −0.064] | 0.24 | 全部 < 0 | −0.151 |

- 只看 held-out 區段（後 30%）時方向相同：M1−M0 −0.096，M1−M2 −0.096。
- SIGNAL_ONLY 的 10 個條件全部不成立，因此判定為 `G0_NO_COMPELLING_SIGNAL`。

### Bavaria-Iller（補充；3 正 / 3 負，僅描述）

- 每窗只有 9 種可能的 AUROC 值。所有方法的中位數都是 0.444–0.556，與隨機（M3 0.444）分不開。
- 所有配對 Δ 的中位數都是 0.000。這個資料集無法提供區辨資訊，也不宣稱任何顯著性。

## 4. 量測穩定性（不改判準，僅呈現）

- 預先設定的 UNSTABLE 條件**都沒有觸發**：
  - 有效比例 0.999（門檻 ≥ 0.80）；
  - M1 每窗 AUROC 中位數 0.593（門檻 ≥ 0.55）；
  - 每窗內 M1 跨通道對的標準差中位數 0.050（門檻 ≥ 0.02）。
- 不過有兩個徵兆指出 L=96 下的 MSC 估計雜訊很大：
  1. 每窗 MSC 平均值的中位數為 0.153，幾乎等於 K=7 的零假設偏差 1/K ≈ 0.143；正對 0.168、負對 0.150，只差約 0.02。
  2. 相鄰兩窗的配對分數排序幾乎無關（Spearman 0.034）；M0 為 0.687，M2 為 0.189。
- **事後探索（未預先登錄，不參與判定）**，見 `src/posthoc_averaging.py` 與 `results/posthoc_averaging.csv`：把連續 k 個 24 小時窗口的分數矩陣平均後，M1 的 AUROC 中位數隨 k 上升（0.593 → 0.867 @ k=64）。
  - k=8 時超過 M0（0.723 vs 0.694）。
  - k=32 時才超過 M2（0.829 vs 0.783；k=16 時仍是 0.767 vs 0.773）。
  - 這表示 MSC 確實帶有和實體連接有關的訊號，但要數週資料才估得穩。**這與 DUET 每個輸入窗口各自產生遮罩、L=96 的設定不相容**。依 Issue 規定，這不能用來加長 L，也不能當作支持 R2-1 的證據。

## 5. 判讀與限制

1. 在 L=96 的真實河川資料上，每窗 Welch MSC 對直接實體邊的排序，穩定地**比** DUET-style 振幅 proxy 和 lagged cross-correlation **差**：四個時間區塊全部同向，換 nperseg=48 也一樣。R2-1 的直接替換版本（每窗用 MSC 取代 CCM 距離）在 G0 沒有獲得支持。
2. M0 在這裡表現較好的原因，可能大多是**水位或流量水準相近**（全域 z-score 後的 DC 項），不一定是「耦合」。拿掉 DC 後 AUROC 從 0.702 降到 0.593。同一主河道上相鄰站的標準化水準本來就接近。因此 M0 的 AUROC 不能解讀成 DUET 選對了預測來源。
3. 標籤是單一路徑的直接相鄰關係。負對都是間接連接，又共用降雨，指標只是 proxy 診斷。325 個窗口來自**同一張圖**；bootstrap 區間只描述時間上的變異，不是不同圖的獨立樣本。
4. 本結果**沒有**否定所有可能的 DUET CCM 改良（例如可學習的頻帶權重、多窗口記憶式估計）。這些都屬於新的方法設計，需要另行授權，而且也要面對 CM-TFD、Crisp 等相近研究的新穎性問題。G0 不負責查重。
5. 只測了兩個 Bavaria 子集。MixBench 中其他沒有實體圖的資料集（CzeLan、ZafNoo 等）沒有測，因為沒有外部參考圖。

## 6. 重現方式與資源

```bash
cd experiments/r2_duet_g0
python src/fetch_data.py      # G0.0：下載與核對（已有 data/ 時會沿用）
python src/test_measures.py   # 實作核對
python src/run_g0.py          # G0.1/G0.2：寫出 results/*
python src/posthoc_averaging.py   # 事後探索（不參與判定）
```

- 執行環境：macOS arm64，Python 3.11.16，numpy 2.4.6，scipy 1.17.1，pandas 2.3.3，networkx 3.6.1。
- `run_g0.py` 資源用量：wall 2.53 s、CPU 2.51 s、峰值 RSS 192.8 MB，無 GPU。
- 輸出檔案：
  - `results/g00_checks.json`、`results/data_manifest.json`：G0.0 核對與資料 hash。
  - `results/per_window_metrics.csv`：每窗 × 方法的指標。
  - `results/window_diagnostics.csv`：有效比例、常數或近常數計數、MSC 統計。
  - `results/summary.json`、`results/summary_tables.md`、`results/decision.json`：彙總與判定。
  - `results/run_resources.json`：資源用量。
  - `results/posthoc_averaging.csv`、`results/g0_donau_auroc.png`：事後探索與圖。
- 失敗紀錄：
  - CausalRivers zip 不支援 suffix range，改用明確的 byte range。
  - 匿名 repo 的子目錄 API 需要使用 `files/?path=` 格式。
  - 以上都不影響資料內容，已經以 CRC 和逐值比對核實。
