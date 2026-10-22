# IGAD G0: CPU 頻域取樣機制檢驗

範圍依 [Issue #8](https://github.com/kuo1234/time-series-research-discovery/issues/8)：只檢查取樣器的有效實數頻譜與數值性質，不訓練模型、不計算 anomaly detection 成效。

執行前固定 [protocol.json](protocol.json) 的兩種合成機制、3 seeds、通道數、batch 大小、共變異 shrinkage 與 gate 規則。同步機制使用同一單位變異 AR(1) 潛在訊號；lagged 機制使通道依序延遲 4 點，採 burn-in/crop 避免循環邊界。兩者均混入獨立、單位變異 AR(1) 噪聲，coupling 為 0.3 或 0.8。train 和診斷 split 由同一機制獨立產生，僅 train mini-batch 擬合各 sampler 的統計；診斷 split 用來檢查頻譜關係。關係異常診斷只展示，不作取樣器選參或偵測分數。

- M0：官方 README 的 mini-batch FFT 每個 real/imag 係數獨立 Gaussian 取樣，`ifft(...).real`。
- M1：同一頻率內，每通道 real/imag 形成 2 維 block covariance，通道間仍分離。
- M2：同一頻率內，所有通道 real/imag 形成 2C 維聯合 covariance。
- M3：既有 shared-phase surrogate；每個樣本的所有通道在同一頻率乘相同隨機相位。

M0/M1/M2 必須對完整正負 FFT bins 獨立取樣，使用相同 batch 的統計，再 `ifft(...).real`；M1/M2 使用固定 shrinkage 0.2 及相同數值 ridge 規則。比較以 `rfft` 取得有效頻譜，並檢查 DC、Nyquist、covariance rank/PSD/condition、能量與兩個生成樣本間的 RMS 多樣性。M3 選取單一真實樣本，在各正頻率對所有通道乘相同隨機相位，負頻率取共軛，保留該樣本跨通道 phase 差；M3 的條件化單位與前三者不同，結果分開解讀。

原版 `ifft(...).real` 的有效複數頻譜為 `Y[k] = (Z[k] + conj(Z[-k]))/2`；DC 與 Nyquist 是 real projection。直接改成 rFFT sampling 會同時改變分布，不能將其效益歸因於跨通道 covariance。

在安裝 NumPy 的 Python 環境執行：

```powershell
python experiments/igad_g0/run_g0.py --protocol experiments/igad_g0/protocol.json --output experiments/igad_g0/results
python -m pytest tests/test_g0.py -q
```

CSV 每列對應一個 seed、機制、耦合強度、mini-batch 與 sampler；`diagnostics.json` 記錄 wall time、process peak RSS 及僅供展示的關係破壞樣本摘要。判定與限制見 [g0_report.md](g0_report.md)。

最終 verdict 只能在 `G0_IMPLEMENTATION_BLOCKED`、`G0_NO_DISTINCT_MECHANISM`、`G0_STANDARD_SURROGATE_SUFFICIENT`、`G0_MECHANISM_ONLY`、`G0_DATA_OR_NUMERIC_UNSTABLE` 中擇一。即使 `G0_MECHANISM_ONLY`，也只代表值得另案審查 G1。
