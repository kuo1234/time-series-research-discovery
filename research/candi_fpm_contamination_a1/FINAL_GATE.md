# FINAL_GATE — Issue #5（A1）

**Final verdict：`CONTAMINATION_BUT_NO_MATERIAL_HARM` → STOP**

依據：凍結規則（freeze `fd03cc4`、amendment 1 `da717a0`，只改 backend）以及 `results/gate.json`。

- Validity：V1–V4 全部 PASS（V2/V3/V4 都是逐位相等）。V5 顯示 GPU OFFICIAL 逐位重現舊專案 C3 的 GB10 數值。
- 污染存在：OFFICIAL 在 12/12 個 run 都把真異常寫入 SANA 更新，weighted exposure 4.7–7.7%；held-out 的 SMD_3-2 α1，hard 佇列 100% 是異常。
- harm 不存在：4 個條件的 seed-mean `dAUPRC_oracle` 是 −0.0036、−0.0139、+0.0024、−0.0055，沒有任何一個達到 +0.02；`dAUPRC_placebo` 都在 ±0.0003 以內，所以 oracle 與 official 的差距屬於 buffer 大小效應，不能歸因於污染。
- 描述指標（event recall、首次污染更新後的 alarm rate、paired flips、old-normal FPR）也沒有顯示 anomaly masking 或污染造成的 retention 退化。

## 下一步提案

- **沒有必要開 Stage 3**。本設定中沒有可被最小改良修正的 contamination harm。在這種情況下做 FPM 濾除或延遲確認，只能修一個不存在的缺口；RTTAD 類方法的 novelty threat 也因此無關。
- 若 Reviewer 仍想追這條線，唯一合理的範圍外問題是「更高污染率或更長串流下是否出現 harm」。那需要另開 issue，並重新 freeze。本 issue 不擴張。
- 不 merge，不關閉 issue，不宣稱 CANDI 一般地 robust，也不宣稱 FPM 是安全的。
