# E-CONFIRM 結果：baseline 修復在 A4 上勉強通過確認；ViT4TS 只在 NAB 類資料上有競爭力

- 協定：[E_CONFIRM_PROTOCOL.md](E_CONFIRM_PROTOCOL.md)，在執行前 commit 並 push（3c1903d、1876173）。
- 執行：kuo job `e6e621fd`，一次完成，wall 898 s。腳本 SHA-256 與冒煙測試版本相同（`SHA256SUMS`）。
- 結果檔：`results/`（彙總、逐序列指標、parity 與 manifest）。原始資料與逐點分數只存放在 kuo。

![summary](results/e_confirm_summary.png)

## 1. 技術 gate：全數通過

| 項目 | 結果 |
|---|---|
| 資料 | A4：100 條、835 個事件 ✓；NABU：AWS 17 條／30 個事件、Traffic 7／14、Tweets 10／33 ✓ |
| Parity | ORIG 對 Phase R 的 max\|Δ\| = 8.4e-8、4.9e-8 ✓；model_utils blob 與 checkpoint SHA 正確 ✓ |
| Encode 次數 | A4 2,500 次、NABU 3,917 次，低於 12,000 上限 ✓ |
| 基線 | 4 個 CPU 基線與 CHRONOS 在 4 個集合上都沒有失敗 ✓ |
| 無標籤序列 | NABU 有 1 條（`ec2_cpu_utilization_c6585a`，Orion 沒有事件），依協定從 AP 與 VUS 中排除，因此 n = 33 |

## 2. 預登記判定

| ID | 估計量 | 結果 | 判定 |
|---|---|---|---|
| **P** | A4 ΔM1(FIXED−ORIG) | **+0.0210**，CI [0.0110, 0.0313]；80 條正、19 條負 | **`REPAIR_CONFIRMED`**（剛好超過 0.02 門檻） |
| S1 | NABU ΔM1(FIXED−ORIG) | −0.0009，CI [−0.0077, 0.0067] | `NAB_NONINFERIOR` |
| S2 | A4 FIXED：M2_ZP − M2_LC | +0.0257，CI [0.0129, 0.0385] | `NONTIMING_COMPONENT`（預測 `TIMING_SUFFICIENT` **不成立**） |
| S2 附帶預測 | A4 FIXED：M2_LC − M2_causal > 0 | +0.0143，CI [0.0069, 0.0234] | 成立 |
| S3 | 最佳基線 VUS-PR − FIXED raw VUS-PR | A4：+0.471（CHRONOS）；NABU：+0.024（POLY），CI [−0.048, 0.102] | `UTILITY_MIXED` |

## 3. 主要數字（macro）

| 方法（raw 分數） | A4 AP | A4 VUS-PR | NABU AP | NABU VUS-PR |
|---|---|---|---|---|
| ViT4TS ORIG | 0.0475 | 0.234 | 0.371 | 0.394 |
| ViT4TS FIXED | 0.0685 | 0.268 | 0.370 | 0.393 |
| ViT4TS PONLY（描述） | 0.0885 | 0.341 | 0.316 | 0.343 |
| \|diff\| | 0.490 | 0.689 | 0.134 | 0.151 |
| Matrix Profile | 0.081 | 0.458 | 0.132 | 0.149 |
| Sub-PCA | 0.015 | 0.098 | 0.311 | 0.341 |
| POLY | 0.020 | 0.168 | 0.387 | 0.418 |
| Chronos-Bolt 殘差 | **0.496** | **0.739** | 0.146 | 0.164 |

平滑路徑（M2，A4／NABU）：

| arm | causal | LC | ZP |
|---|---|---|---|
| ORIG | 0.0535／0.411 | 0.0385／0.433 | 0.0362／0.464 |
| FIXED | 0.0335／0.406 | 0.0478／0.432 | 0.0735／0.463 |

α=0.01 的 Orion unweighted F1（描述）：

| 集合 | FIXED causal | FIXED ZP | ORIG causal | CHRONOS | MP | POLY |
|---|---|---|---|---|---|---|
| A4 | 0.291 | 0.303 | 0.288 | **0.564** | 0.524 | 0.014 |
| NABU | 0.442 | 0.475 | 0.444 | 0.351 | 0.130 | **0.518** |

## 4. 解讀

1. **主張 (A) 成立，但效應小於 dev**。
   - A4 的增益是 +0.021，約為 A3（+0.050）的 42%，CI 下界 0.011，剛好跨過預登記門檻 0.02。
   - NAB 上中性。
   - D1 是真實的 baseline 缺陷，修正它在未讀的點異常資料上可以複製，但幅度小。這不是新方法。
2. **機制：交互作用有一部分是時間補償，但不是全部**（回應審查第 4 點）。
   - 支持時間補償：LC 的效果在 ORIG 與 FIXED 上**符號相反**。在 A4 上，ORIG 的 LC−causal 為 −0.015，FIXED 為 +0.014；A3 上分別為 −0.038 與 +0.020。這正是「ORIG 的峰偏早、causal 延遲把它推回去」的預測：LC 把延遲移掉之後，ORIG 變差，FIXED 變好。
   - 不支持「只有時間」：FIXED 上 ZP 仍然比 LC 高 0.026（CI 不含 0）。雙向平滑另有非時間的好處，例如對稱的峰形與較低的雜訊。
   - 因此「兩個錯誤互相抵銷」確實是過度簡化。審查的質疑在 confirm 資料上得到支持。
3. **效用：在點異常上，視覺管線沒有競爭力**。
   - 在 A4 上，一行式 \|diff\|（VUS-PR 0.689）與 Chronos-Bolt 殘差（0.739）比任何 ViT4TS 變體（≤0.341）高出 0.35–0.51。α=0.01 的 Orion F1，CHRONOS 為 0.56，FIXED／ORIG 為 0.29–0.30。
   - 這是同 split、同評估器的結果，確認了文獻量級的判斷。
4. **在 NAB 類（較長、情境型）異常上，ViT4TS 與最佳簡單基線打平**。
   - FIXED raw 的 VUS-PR 為 0.393，POLY 為 0.418，差距 CI 含 0。FIXED 在 16/33 條序列上高於所有基線。
   - ViT4TS 明顯高於 Chronos（0.164）、MP（0.149）與 \|diff\|（0.151）。
   - FIXED＋ZP（0.469）雖然高於 POLY raw，但基線沒有做平滑，不是對等比較，**不能宣稱勝出**。
5. **PONLY 的取捨在 confirm 上複製**（描述）：A4 +0.041，NABU −0.054，方向與 dev 相同。L/M 分支對長事件有幫助、對點異常有害，這個結論在未讀資料上依然成立。

## 5. 對研究方向的影響（我的判斷）

- **方法路線 (B) 中，以 ViT4TS 單獨作為點異常偵測器的方向應該停止**。0.4 以上的 VUS-PR 差距不是任何 R2–R5 模組合理能補上的。
- 唯一有資料支持的方法方向是 **R6 混合**：原始值專家（\|diff\|／Chronos）負責點與振幅型異常，視覺管線負責情境型異常。理由是兩類方法在 A4 與 NABU 上的強弱**正好互補**：A4 上 Chronos 0.739 對 FIXED 0.268；NABU 上 FIXED 0.393 對 Chronos 0.164。
  - 但這需要在**另一個未讀集合**上預登記，因為 A4 與 NABU 自此視為已讀。
  - 也必須和「只用原始值專家」以及兩個簡單基線的 max 融合比較，才能證明視覺分支有增量。
- R5（寬幅畫布）的優先序下降：它主要解決點異常的解析度問題，而點異常已經由一行式基線解決。
- 分析型論文（proposal §5 框架 1）現在有完整的 confirm 證據鏈：
  - baseline 缺陷修正在未讀資料上複製；
  - 平滑交互作用部分為時間補償；
  - 同 split 的效用地圖：點異常輸、情境型平手。

## 6. 已宣告的限制

- CHRONOS 是依 TSB-AD wrapper 規格的替代實作（Bolt-base，context 50），不是原 wrapper；TimesFM 未執行。
- S3 的最佳基線是事後取最大值，偏向基線。
- NABU 只有 33 條有標籤的序列，事件數少（77），CI 較寬。
- 所有基線都使用 TSB-AD 預設超參數，沒有逐資料集調參。
- 只評估 w240；w28 不在本實驗範圍。
