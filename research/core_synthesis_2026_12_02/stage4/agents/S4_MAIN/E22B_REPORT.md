# E22B：E22 事件長度相關的描述性分解

## 範圍與估計量

本分析回應 R5 審查 B1、B2。E22 原始 P2 對角比較是 `(SELF, PCWs)` 對 `(PREF, PCWp)`，同時改變參考來源及 PCW 統計量估計來源。本分解不重新 encode、不重跑模型、不改 E22 判決；只讀取已存在的 E22 rows 與 grids，於遠端 `kuo` 使用 CPU 計算。

相關分析限 E22 合格的 MULTI 序列，DEV-A、DEV-B 分開。先對同一來源組內的序列平均 `event_len_median` 和各臂 VUS-PR，再計算組級 `Spearman(event_len_median, VUS-PR(x30) − VUS-PR(k3))`。rho 差以同一組級 bootstrap 抽樣同時重算兩個 rho；報 10,000 次 percentile 95% CI，seed `202712090101`。所有比較均有 10,000 個有效重抽樣。

資料與程式：

- 原始結果：遠端 `~/core2612/S4_MAIN/lab_remote/code/e22_out/{rows,grids}/`；row code SHA `b2af845e18d5dd85`。
- 分析程式：[`e22b_out/e22b_analyze.py`](e22b_out/e22b_analyze.py)。
- 逐序列 12 臂匯出：[`e22b_out/e22_per_series_12_arm_rows.csv`](e22b_out/e22_per_series_12_arm_rows.csv)，523 條；分析納入 519 條 `status=ok`。
- 完整數值及雜湊：[`e22b_out/e22b_rho_results.csv`](e22b_out/e22b_rho_results.csv)、[`e22b_out/e22b_provenance.json`](e22b_out/e22b_provenance.json)。

## 固定統計量來源：SELF 與 PREF

下表每格列出 `rho(SELF) → rho(PREF)` 及配對差 `rho(PREF)−rho(SELF)` 的組級 bootstrap 95% CI。

| Split（MULTI 組數） | RAW | PCWs（全序列白化統計） | PCWp（前綴白化統計） |
|---|---|---|---|
| DEV-A（185） | +.211 → −.208；Δ **−.420** [−.607,−.219] | +.517 → −.433；Δ **−.950** [−1.103,−.779] | +.203 → −.512；Δ **−.715** [−.901,−.505] |
| DEV-B（136） | +.313 → −.309；Δ **−.622** [−.836,−.390] | +.445 → −.306；Δ **−.752** [−.950,−.535] | +.260 → −.382；Δ **−.643** [−.865,−.399] |

在三種固定統計量來源下，SELF 換成 PREF 的 rho 差皆為負，兩個 split 的 95% CI 均低於 0。故 P2 的方向不只出現在原始對角比較；它也出現在固定 RAW、PCWs 或 PCWp 的比較中。這是描述性組級關聯，不表示參考改變單獨造成反轉。

## 固定參考來源：PCWs 與 PCWp

此處比較 `rho(PCWp)−rho(PCWs)`；參考來源固定，只更換白化統計量估計來源。

| Split | SELF 下 Δrho（PCWp−PCWs）[95% CI] | PREF 下 Δrho（PCWp−PCWs）[95% CI] |
|---|---:|---:|
| DEV-A | −.314 [−.467,−.157] | −.079 [−.220,+.061] |
| DEV-B | −.185 [−.372,+.002] | −.076 [−.241,+.092] |

固定參考時，改用前綴估計 PCW 的 rho 點估計皆較低；但 PREF 下兩個 split 的區間均跨 0，DEV-B 的 SELF 區間亦略跨 0。因此統計量來源會改變 rho，卻不像固定統計量的 SELF→PREF 比較一樣呈現一致且區間分離於 0 的差異。這不授權將原始對角比較解讀為「只換 reference」。

## 短前綴的合法參考數與 x30 鄰居數

按 E22 次要診斷的定義，限合格 MULTI 序列且 `n_pre < 10`。使用既有 grid 的 query-level `SELF_c`、`PREF_c`。`c` 是排除重疊後合法參考數；只在 `c≥1` 的 query 上計算 `ceil(0.30c)`。完整 query rows 與離散頻數見 `e22b_out/e22b_short_prefix_query_reference_counts.csv`、`e22b_out/e22b_short_prefix_frequencies.csv`。

| Split／reference | 序列／組 | Query 數 | 無合法參考 | `c`：中位數（範圍） | x30 實際近鄰數：平均（中位數；範圍） |
|---|---:|---:|---:|---|---|
| DEV-A PREF | 126／121 | 8,419 | 0 | 5（2–7） | 2.006（2；1–3） |
| DEV-A SELF | 126／121 | 8,419 | 0 | 295（7–397） | 68.742（89；3–120） |
| DEV-B PREF | 95／94 | 6,714 | 0 | 5（2–5） | 1.972（2；1–2） |
| DEV-B SELF | 95／94 | 6,714 | 0 | 295（6–397） | 72.102（89；2–120） |

PREF 的 `c=5` 時，x30 取 `ceil(.30×5)=2` 個距離的平均；這不是相對 k3 增加近鄰數，而是以兩個近鄰平均對比第三小距離。PREF query 正好 `c=5` 的比例為 DEV-A 91.9%（7,740/8,419）、DEV-B 95.8%（6,429/6,714）。這讓「x30 代表使用更多近鄰」在短前綴下不成立。SELF 在同一批短前綴序列的參考數則大得多；兩種參考臂也同時改變參考數、可用時間範圍與正常型態覆蓋。

## 解讀

原始對角相關重現為 DEV-A `+.517 → −.512`、DEV-B `+.445 → −.382`，但它是 reference 與白化統計來源的雙因子比較。固定統計量來源後，三個 SELF→PREF 比較仍一致向下；固定 reference 後，PCWs→PCWp 的差較小且區間多數跨 0。這補強 P2 的描述性方向，不識別「異常副本」因果機制；前綴短、合法參考數少、x30 實際只平均約兩個近鄰，以及全序列 detrend/min-max 仍在等限制均保留。

E22 其餘 P1／P3 預測及排序結果見 [`STAGE4_REPORT.md`](../../STAGE4_REPORT.md) §8.9。E22B 是事後描述性分解；沒有新增成功門檻，也不改變 E22 排序主要判決 `NEGATIVE`。
