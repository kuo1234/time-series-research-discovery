# MM-2 預測封存：真實資料探索性 pilot（owner 2026-10-31「進入真實資料」；在任何 MM-2 分數產生前寫定）

## 資料（全部是已讀資料，探索性，沒有 holdout）
- A3（100）、NABDEV（Art 6 + AdEx 5）：Phase R／E-ALIGN 的 DEV。
- A4（100）、NABU（AWS 17 + Traffic 7 + Tweets 10）：E-CONFIRM 已用過的 confirm 集，這裡只做描述性探索，不構成新的 confirm。
- 這次之後，這 11 個資料集都不再能當 holdout；任何 confirm 需要另一份未讀資料（例如 Yahoo A1/A2、NASA MSL/SMAP、TSB-AD），並另外授權。

## 固定設定（與 MM-1 相同，程式不改）
- 使用 MM-1 已封存的 `mm_score.py`（sha256 33f37bf6…）；在既有的 w240 line images 上各 encode 一次，15 個 arm 共用 cache。
- 技術閘門：**每一條**序列的 M0 都必須等於已存的 FIXED 向量（max|d| ≤ 1e-6），否則 TECH_FAIL，不看任何指標。
- 分數先存檔並寫入 sha256 manifest，之後 metrics 才讀標籤。
- 主要指標：M2 = AP(point labels, causal EWMA)；次要：M1 = AP(raw)、VUS-PR、Orion unweighted pooled F1（α = 0.1／0.01／0.001 與 max）、α = 0.01 的 FP、事件 peak offset 中位數。
- 配對差都是「arm − M0（= FIXED）」，以序列為單位 bootstrap（2,000 次，seed 20261031）。

## 預測
- R1（主判定）：若 PH_med − M0 的 dM2 在 ≥ 2/4 組的 CI 下界 > 0，而且沒有任何一組的 CI 上界 < −0.01，判 MEMORY_PH_CANDIDATE；否則判 PH_NO_REAL_INCREMENT。我的先驗是 PH_NO_REAL_INCREMENT 的機率較高：A3/A4 每個窗口約 10 個週期，MM-1 的類比情境 P40 只有 +0.02。
- R2：A3 的 PH_med − M0 dM2 平均落在 [−0.01, +0.03]。
- R3：AP_k1_ovl − M0 的 dM2 在 A3 與 A4 < 0（密集、重複的點異常造成 masking），在 NABDEV 與 NABU ≥ 0。
- R4：四組都有 AP_k1_self < AP_k1_ovl（M2 macro，自我匹配洩漏）。
- R5：四組都有 |M1 − M0| 的 dM2 < 0.01。
- R6：NABDEV 與 NABU 的 AP_med_self − M0 dM2 > 0（方向與論文 Table 5 一致）。
- R7：A3 與 A4 上，最佳原始數值基線的 M1 比最佳 memory arm 的 M1 高 > 0.20（memory 改動補不了點異常的差距）。

## 不做的事
- 不調 k、tol、門檻、週期估計參數；不改 renderer／context／focus；不新增 arm。事後的分析一律標成 post hoc。
