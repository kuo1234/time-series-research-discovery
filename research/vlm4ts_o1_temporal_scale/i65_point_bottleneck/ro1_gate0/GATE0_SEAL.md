# RO-1 v2 Gate 0 — 封存宣告（執行前）

> **授權：** owner 於 2026-11-07 在對話中授權「(1) Gate 0 的本地 CPU 合成執行」。這是 owner 決定；Reviewer 尚未核對 RO-1 v2（6702468004 為 `NO_RO1_EXECUTION_AUTHORIZED`）。本授權**只**涵蓋 Gate 0。
> **不包括：** kuo、token cache、真實資料、標籤、CLIP、GPU。Gate 1／2 仍未授權。
> 本檔與 `gate0_run.py` 的 sha256 在執行前推送（`SHA256SUMS_SEAL`）。

## 照 RO1_PROTOCOL_v2 §6 執行，以下為事前固定的操作化（協定未寫明之處）

1. **Oracle 設定：** 完全重用 P0-C Addendum 1／2：
   - 同一 `strokes()`（seed 20261107、24 條、K = 10、h = 3、間距 ≥ 130）；
   - 同一 patch 雜訊 draw（`default_rng([20261107, 13, k, w, int(s·1000)])`）；
   - b = a = 0.1；w = 240、step = 60；FIXED harmonic。
2. **G0-a parity：** FIXED 的 FUSED_OR、FUSED_MEAN、P_ONLY 在 s ∈ {0, 0.01, 0.03} 的逐序列 VUS，必須與已提交的 `p0c/out_add2/a3_vus.csv` 相同（max |Δ| ≤ 1e−9）。
   - 另加兩個自檢：自寫的 mean-stitch 必須等於上游 `stitch_anomaly_maps`（max |Δ| ≤ 1e−12）；nearest 上採樣必須等於 `np.kron(F, ones(16,16))`（完全相同）。
   - 任一不過 → `GATE0_TECH_FAIL`。
3. **G0-b 窄化：** FWHM 的定義與 Addendum 1 `a1_psf.csv` 相同（s = 0、每個事件 ±64 點視窗、扣除序列中位數後取半高寬）。FUSED_OR 與 FUSED_MEAN **兩個 pooling 邊界各自**都要滿足 median FWHM(GIR) ≤ 0.70 × median FWHM(FIXED)。
4. **G0-c VUS：** s = 0.01，24 條平均。FUSED_OR 與 FUSED_MEAN **兩個邊界各自**都要滿足 VUS(GIR) − VUS(FIXED) ≥ +0.03。
5. **判定：** G0-a 通過，且 G0-b、G0-c 在兩個邊界都通過 → `GATE0_PASS`（RO-PURE 可被檢驗）。G0-a 通過但 G0-b 或 G0-c 有任一不過 → `RO_PURE_NOT_IDENTIFIABLE`，依協定不進入真實資料。
6. **描述性（不影響判定）：**
   - 讀出臂：NN_MEAN（nearest＋平均 stitch）、BIL_MIN（bilinear＋min stitch）、P_ONLY 的 GIR 版本；
   - 指標：零容忍逐點 AP；s ∈ {0, 0.03} 的 VUS；
   - **常數圖檢查：** 輸入常數 patch 圖時，GIR 與 FIXED 的輸出必須相同。這是協定 §3 宣稱的性質，失敗時記錄為性質不成立，**不改判定**。

**min-stitch 的定義：** 每個窗口先以上游 `aggregate_anomaly_map(·, 0.25)` 得到 240 維 column 向量。時間點 t 的值 = 覆蓋 t 的所有窗口的 column 值取最小（覆蓋數少於 4 的端點，取現有窗口）。之後照常 `align_anomaly_vector`。

**不調參：** 不改 nearest 或 min 的定義，不嘗試其他 operator。不通過就照實報告。
