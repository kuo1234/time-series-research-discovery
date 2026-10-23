# IGAD G0 結果：`G0_STANDARD_SURROGATE_SUFFICIENT`

執行日：2026-10-22。依 [Issue #8](https://github.com/kuo1234/time-series-research-discovery/issues/8) 完成 CPU-only 機制檢驗。規格在第一次正式執行前寫入 [protocol.json](protocol.json)，參考原文與程式語義見 [source_audit.md](source_audit.md)。本結果不涉及異常偵測模型、訓練、偵測準確率或方法新穎性認證。

## 先看唯一 gate

在 coupling=0.8 時，M2 的 coherence 與 lag-vector 綜合距離相對 M0、M1，於 3 seeds × 2 mechanisms 的 **6/6** 組均降低至少 10%；兩個分量方向也一致。這說明在本合成設定下，跨通道 covariance 有可辨識的*取樣器機制*。

但標準的 M3 shared-phase surrogate 在這 6 組的關係統計距離均低於 M2。現有資料沒有展示 M2 在 IGAD 的 idempotent/tightness 目標下有 M3 不能提供的優勢。故依 #8 停止新方法主張，判為 **`G0_STANDARD_SURROGATE_SUFFICIENT`**。這是 G0 的保守停止決策；M3 與 M2 不是嚴格等能量、等取樣分布的公平性能比較，不能據此宣稱 M3 是更好的異常偵測器，也不能宣稱 M2 完全沒有研究價值。

## 數據與界線

每個 seed × mechanism × coupling 使用 256 個訓練 windows、128 個獨立診斷 windows；M0/M1/M2 使用相同 64-window mini-batches，每個 batch 產生 32 個樣本。共 192 個結果列，含全部 0.3/0.8 coupling 的四種 sampler。主要結果在 [results.csv](results/results.csv)，成本與只供展示的關係異常診斷在 [diagnostics.json](results/diagnostics.json)。

| coupling 0.8，六組平均 | M0 independent | M1 Re/Im block | M2 cross-channel | M3 shared-phase |
|---|---:|---:|---:|---:|
| coherence 距離 | 約 0.92 | 約 0.93 | 約 0.40 | 約 0.31 |
| lag-vector 距離 | 約 0.98 | 約 0.98 | 約 0.23 | 約 0.14 |
| 相對 held-out 能量 | 約 0.53 | 約 0.54 | 約 0.54 | 約 1.01 |
| 邊際 PSD 距離 | 約 0.50 | 約 0.50 | 約 0.49 | 約 0.24 |

full-FFT `ifft(...).real` 路徑使 M0/M1/M2 的能量約減半；這是*所有三者共享*的有效實數投影效應，並非 M2 特有。M3 保留選定來源樣本的完整頻率幅度，所以能量較高。若將 M3 乘全域比例調成與 M2 相同的能量，normalized coherence 與 Pearson lag correlation 在數學上不變；但 PSD/絕對 cross-spectrum 會改變，而且該分析尚未作為本輪新實驗 arm 執行。因此 M3 的較低 normalized relation 距離只支持「既有方法已覆蓋依賴保留的機制」，不支持任何 detector 排名。

低 coupling=0.3 時，M2 的平均 coherence 距離約 2.86，反而高於 M0 約 1.93；lag-vector 距離約 0.97，低於 M0 約 1.24。可見弱關係下兩項診斷並不同向，不應泛化強耦合結果。

對獨立診斷 split，將第 2 通道完整 windows 作循環重排，邊際 PSD 變化為 0，但 cross-spectrum 相對變化約 0.82–1.07；這只驗證展示樣本有「邊際保持、聯合關係破壞」的性質，未做異常偵測或使用標籤調參。

## 數值與成本

- 數值欄位均有限；直接以 sampled `Z` 計算的有效頻譜投影殘差最大 `2.56e-14`；DC 與 Nyquist 的 real projection 殘差皆為 0。
- M1/M2 covariance 最小特徵值 `1.17e-05`，沒有未處理的分解失敗；最大 condition number 約 `4.53e6`。DC/Nyquist 的 imaginary 坐標退化會使條件數偏高，ridge 只保證本設定可計算，不證明高維穩定。
- 最終重跑 wall time 約 5.25 秒，process peak RSS 約 49,172 KiB；M0/M1/M2/M3 **純 sampler** 累積時間約 0.19/2.37/1.00/0.30 秒，含 IFFT 與診斷則約 0.46/2.63/1.26/0.56 秒。本數字與 Windows/Python/NumPy 版本相關，見結構化輸出。
- `python -m pytest tests/test_g0.py -q`：5 項通過。測試涵蓋 full-FFT 投影、M1 樣本非重複、shared-phase cross-spectrum、合成邊際變異及可重現性。

## 尚未證明與下一步

官方 IGAD repository 只有 README integration snippet，不能重現原文主表。本 G0 對照是獨立的 sampler 機制測試。M3 以單一來源 window 作條件化，M0–M2 則使用 mini-batch Gaussian 統計；兩者多樣性、能量、流形覆蓋不同。若未來重新考慮 G1，需另案設計能量與多樣性匹配、對同一小 AE 的 idempotent/tightness 比較，並與 shared-phase、matched-energy 及簡單 lagged residual detector 對照；本 issue 未授權 G1。

本次沒有 GPU、神經網路訓練、真實 benchmark、付費 API 或大型資料下載。
