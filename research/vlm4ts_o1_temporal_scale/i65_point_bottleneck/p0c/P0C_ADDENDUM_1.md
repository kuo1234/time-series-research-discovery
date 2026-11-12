# P0-C Addendum 1（事後、執行前宣告；描述性）

> 寫於看到 C1／C2 主結果之後、執行 `p0c_addendum1.py` 之前。**不改變** P0C_DECLARATION 的任何判定。CPU、純合成、0 模型、0 真實資料。

## 動機

C2 顯示讀出 operator 的時間響應寬度是固定在**像素**上的（FUSED 約 27–30 px）。在 w240 這是 27–30 點；在 w28（約 8.6 px／點）同樣的像素寬度只有約 3 點。G1 confirm（sealed `f1cb20a`）的主指標 M1 是**零容忍**的逐點 AUPRC：A（w240）0.0650、B（w28）0.3101。若讀出 operator 本身在零容忍指標上設下天花板，G1 的增益有一部分（或大部分）可以不靠「CLIP 看得更清楚」就出現。這是 G1 曾想用 G1-C 拆、但因幾何失效而沒拆開的問題之一。

## 要算的東西

1. **PH-A1**：C2 的 PSF 在 w ∈ {240, 60, 28}（step = w/4）下以「點」為單位的 FWHM；臂 = P_ONLY、FUSED_OR、FUSED_MEAN，以及未修正上游 harmonic（`isin(idx+1)`，即 G1 實際用的 ORIG）的 FUSED_ORIG_OR／FUSED_ORIG_MEAN。
2. **PH-A2**：理想 patch 偵測器在零容忍逐點 AP 上的天花板。T = 1680、K = 10 個孤立 1 點事件（彼此相距 ≥ 100 點，A3 每序列事件數中位 9.5），h = 3。每個 patch 的分數 = b + a·[含事件 stroke] + ε，ε ~ N(0, s²)，s ∈ {0, 0.01, 0.03}（a = 0.1，所以 s/a = 0、0.1、0.3）。每格 24 條序列（seed 20261107 起）。AP = `sklearn.metrics.average_precision_score`（逐點標籤 = 事件點）。

## 事前寫下的預測與讀法（只描述，不作新判定標籤）

- 若 FUSED_ORIG 在 w240 的 AP 天花板（s = 0.01）≤ 0.15，而在 w28 ≥ 0.25，則**單靠讀出幾何就能產生與 G1 同量級的 M1 增益**；G1 的 +0.245 不能再當作「解析度讓 CLIP 看見尖峰」的證據，最多只能說「時間尺度改變了讀出在時間軸上的寬度」。
- 若兩者的天花板都高（≥ 0.5），讀出幾何不足以解釋 G1，G1 的增益需要 token／memory 層的解釋。
- 本附錄不讀 G1 的任何分數或標籤，只引用 G1_CONFIRM_RESULT.md 已提交的數字。
