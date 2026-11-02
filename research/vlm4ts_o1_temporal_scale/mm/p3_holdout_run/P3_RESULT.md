# P3 結果：UCR／WSD sequence-disjoint 驗證（2026-11-02 執行，一次性）

> 協定：[`P2_PROTOCOL.md`](P2_PROTOCOL.md)（封存 `9bf7cd7`，在 P1 執行與任何 UCR/WSD 標籤讀取之前）。P1 結果（`fc617e8`）在 P3 執行前提交。封存檔案一律未修改。
> 定位：`SEQUENCE_DISJOINT_WITHIN_FAMILY_VALIDATION`。UCR 與 WSD 的 Eva 部分都讀過，所以這**不是**全新 family 的 holdout。
> 依 P2 §3 與 P1 H1a = `SUPPORTED`，**C\* = AP_k3_ovl（OEWK）**。

## 0. 摘要
| | **UCR**（82 條） | **WSD**（79 條） |
|---|---|---|
| **主要：VUS(OEWK) − VUS(M0)** | **+0.2901**，97.5% CI [+0.2177, +0.3650]，73 好／6 差 → **`MEMORY_GAIN_CONFIRMED`** | +0.0203，97.5% CI [−0.0323, +0.0757]，36／39 → `MEMORY_GAIN_INCONCLUSIVE` |
| S1 排除重疊窗口：OEWK − AP_k3_self | +0.0016 [−0.0087, +0.0124] → `NOT_DISTINGUISHABLE` | **+0.0443 [+0.0270, +0.0643]** → `SUPPORTED` |
| S3 對最強數值對照 | 對 MP：+0.0875 [+0.0041, +0.1724] → `BEATS`（97.5% CI 含 0） | 對 POLY：+0.2612 [+0.1685, +0.3533] → `BEATS`（但 M0 − POLY 已有 +0.241） |
| S2 OEWK − AP_k1_ovl | **−0.0328 [−0.0470, −0.0206]**（10／60），k1 較好 | **+0.0457 [+0.0273, +0.0670]**（51／17），k3 較好 |
| macro VUS（前幾名） | AP_k1_ovl 0.515、OEWK 0.483、AP_k3_self 0.481、AP_k1_self 0.437、**MP 0.395**、AP_med 0.316、**M0 0.192** | AP_med_self 0.663、AP_med_ovl 0.662、**OEWK 0.646**、**M0 0.626**、AP_k3_self 0.602、AP_k1_ovl 0.601、POLY 0.385 |
| 固定 α=0.01 Orion F1（TP/FP/FN） | AP_k1_ovl 0.313（62/252/20）、OEWK 0.293（60/268/22）、MP 0.226（64/421/18）、M0 0.128（37/461/45） | OEWK 0.602（225/120/178）、AP_k1_ovl 0.575、DIFF 0.481、POLY 0.412、M0 0.395（142/174/261） |

## 1. 執行紀錄
| 項目 | 值 |
|---|---|
| kuo job | `897c643c-e6a4-4bd5-aeb3-d19bf1a105e6`（owner 2026-11-02「都跑 上kuo」） |
| 範圍 | UCR 82 條 + WSD 79 條 = 161 條；**82,297 次 encode**（上限 82,297）；成本政策排除 1 條 UCR（`76dee32c07a9`，14,958 個窗口）；0 API |
| 閘門 | 私有對照表 SHA 前綴 ✓；161/161 條 `Data` sha256 = P0 ✓；沒有 `anomalies.csv` ✓；渲染窗口數 82,297 = 預期 ✓；M0 vs FIXED：TS2 5.6e−8、TS4 8.6e−8 ✓；數值對照 0 失敗 |
| 標籤讀取 | 第一次讀取在 `p3_metrics.py`，發生在 `scores_manifest.json` 與 `baselines.json` 建立之後 |
| 成本 | encode 合計 467 s（約 176 窗口/s）；memory arm 合計 4,871 s（Python 的 ostat 迴圈占主要時間）；GPU 記憶體峰值 29.2 GB（最長序列 3,330 個窗口）；scorer wall 5,345 s |
| 封存檔 SHA-256 | job 內 `mm_score.py`、`mmx_score.py`、`p3_*.py`、`P2_PROTOCOL.md`、`p0_frozen_list.csv`、`p1_summary.json` 見 [`out/SHA256SUMS`](out/SHA256SUMS) |

## 2. 解讀
1. **UCR：kNN patch memory 大幅優於論文的 median memory，而且在 sequence-disjoint 的序列上確認。**
   - +0.29 VUS，82 條中 73 條改善；三個 domain 都正向（Facility 21/21、HumanActivity 7/7、Medical 45/54）。
   - 這是本研究線第一個通過封存 confirm 規則、且不在已讀資料上的正向結果。
2. **但 UCR 上的機制不是 RXF 所說的「排除重疊窗口」。**
   - 對 k3，排除重疊窗口沒有可辨識的效果（S1 +0.0016）。增益幾乎全部來自「median → kNN」這個改變（AP_k3_self 0.481 vs M0 0.192）。
   - 對 k1，排除重疊窗口仍有效果（AP_k1_ovl 0.515 vs AP_k1_self 0.437，描述性）。
   - 可能原因：UCR 每條序列只有一個短異常、窗口數多（中位數約 500），k3 的第 3 近鄰很少落在重疊窗口裡。這是事後解釋。
3. **UCR 上 k1 優於 k3（−0.033，60/10）。** 這與 P1 的 H1c 交叉一致：R=1（每條只有一個異常）時 k1 稍好。UCR 的設計正是單一異常，所以在 UCR 上 C\* 依規則選 k3 其實是次佳。這不能事後改選，只作為紀錄；k 應依「預期的重複異常程度」決定。
4. **UCR 對 MP（S3）：** 95% CI 下界 +0.004 > 0，所以依封存規則標為 `BEATS`。但 97.5% CI 含 0，44 好／37 差，屬於**勉強勝出**。UCR archive 本來就是以 discord（Matrix Profile）為核心設計的；OEWK 與 MP 在概念上都是「最近鄰距離」，差別在 patch 視覺特徵與重疊排除。
5. **WSD：主要判定不確定，最佳方法是 median 類。**
   - OEWK 相對 M0 只有 +0.020（36 好／39 差）；AP_med_self／AP_med_ovl（0.66）略高於 OEWK（0.65）。
   - 重疊排除對 k3（S1 +0.044）與 k1 都有效。k3 優於 k1（+0.046），與 P1「有重複型態時 k3 較好」一致：WSD 的 KPI 週期性強，異常也常重複。
   - 但在固定 α=0.01 的 alert 路徑上，OEWK 的 F1 0.602 明顯高於 M0 的 0.395（TP 225 vs 142，FP 120 vs 174）。這是次要指標，不改主要判定。
6. **對論文主張的含義：**
   - 可以主張：「把 ViT4TS 的 median 參考換成 kNN patch matching，在 UCR 的 sequence-disjoint 序列上確認大幅提升，並勉強勝過 TSB-AD MP」。
   - 不能主張：
     - 「排除重疊窗口是普遍的主要機制」：UCR 不支持，WSD 支持。
     - 「k=3 普遍較好」：UCR 上 k1 較好，WSD 上 k3 較好。
     - 「OEWK 在 WSD 上改善 ViT4TS」：主要判定不確定。
   - 先行研究限制仍在：kNN／exclusion zone 是 Matrix Profile 的既有概念，論文原本也比較過 all-pairs（AP_med_self）。**AP_med_self 在 UCR 上只有 0.316**，所以真正的關鍵是 order statistic（min／k-th，而不是 median），這一點需要在論文裡清楚寫出。
7. **限制：**
   - UCR 的獨立性是以內容群集估計，同源不同片段的序列抓不到。
   - WSD 全是 WebService 一個 domain。
   - 成本政策排除了最長的 1 條 UCR。
   - 這是 family 內的驗證，不是全新 family。

## 3. 檔案
- `out/`：
  - [`p3_summary.json`](out/p3_summary.json)：所有判定、CI、domain 分層與固定 α 計數。
  - [`p3_per_series_arm.csv`](out/p3_per_series_arm.csv)：每條序列只列 oid、VUS、TP/FP/FN、事件數與 T，沒有事件邊界。
  - [`prepare.json`](out/prepare.json)、[`scope.json`](out/scope.json)、[`gate.json`](out/gate.json)、[`info.json`](out/info.json)、[`baselines.json`](out/baselines.json)、[`scores_manifest.json`](out/scores_manifest.json)，以及 log。
- 分數 npz 與數值對照留在 kuo `$RUN/p3_holdout/`；`oid → 檔名` 對照表只在 kuo，不提交。
