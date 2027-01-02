# PR #123 二次審查修訂版｜多感知融合能多找到哪些事件？

[PR #123](https://github.com/kuo1234/time-series-research-discovery/pull/123) · [初審紀錄](https://github.com/kuo1234/time-series-research-discovery/blob/4db59b9a93ce7a7fa68d587fefc46ce04e16a242/research/core_synthesis_2026_12_02/stage12/reviews/CODEX_STAGE12_REVIEW.md) · [本輪差異](https://github.com/kuo1234/time-series-research-discovery/compare/4db59b9a93ce7a7fa68d587fefc46ce04e16a242...1ed6d33de89e90cdd03fab10138ace46a48b5450) · [探索計畫 §7](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_EXPLORE_PLAN.md#L67-L77) · [融合複核](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7772939303)

**建議保留 B0，現在就進入多感知融合與消融實驗，PR 維持 Draft。** 每個分支可以有盲區。是否保留它，取決於在相同總告警額度下，加入後整個系統多找到哪些事件、失去哪些既有命中，以及誤報、延遲與計算成本的變化。單一分支漏掉某件事，不能單獨構成淘汰理由。

這次修訂把「分支能否單獨取代 B0」和「分支能否補足 B0」分開。前一版對失敗個案的討論容易讓人誤以為要先消除每個分支的漏報。**實際融合已有初步互補證據，足以繼續研究。** 目前的 11 條資料依 B0 表現挑選，只有 9 個來源組，仍不足以決定最終架構或推估整體效能。

## 最能說明互補的例子

序列 `#189` 在共同候選格只有 25 個告警名額。下表是 [B0](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_X/A/a_events.csv)、[單一分支](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_X/B/b_events.csv)和[實際融合](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_X/B/fusion.csv)經抑制後，第一個和事件相交的窗排第幾名。分數先各自用前綴中位數與四分位距校準，再逐點平均或取最大值，最後一起排序。

| 感知組合 | 單用 B0 | 單用第二支 | 兩支平均 | 兩支取最大 |
|---|---:|---:|---:|---:|
| B0 ＋ C15 L12 OM-FIX | 131 | 34 | **13，命中** | 34 |
| B0 ＋ C15 L6 OM-FIX | 131 | 57 | **13，命中** | 57 |

兩支單用都漏，平均後進入前 25 名，連兩份單支告警清單的聯集也找不到這件。**融合方式在這裡會改變結果。** 這個現象限於上述 OM-FIX 配對。若換成 ORD-FIX，L12 與 L6 單支已排第 11、22，兩者本來就能命中。不能把四組結果當成四份獨立證據，也不能從中斷定需要固定欄或特定層別。

全體 11 件在同一套規則下合計只選 81 個窗。B0 原本中 3 件。C15 搭配 L12 或 L6、各用 OM-FIX 或 ORD-FIX 的四種平均融合都中 **6/11**，保留原三件，新增 `#387`、`#048`、`#189`。其中 OM-FIX 單支本來就能找到前兩件。兩層的 OM-FIX 平均融合也都保留了單用第二支可能漏掉的 `#419`。四種融合改用最大值則各中 4 件，命中集合有差別。以 L6 OM-FIX 平均為例，正常點超過前綴 p99 的比例由 2.422% 升到 3.580%。這是值得驗證的離線檢索增量，尚未證實能以相同誤報負擔上線。

## 如何回答「比原始 ViT4TS 更好嗎？」

| 比較 | 已有證據 | 能下的結論 |
|---|---|---|
| [Stage 4 的 FIXED_LMP → B0（PCW_x30）](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage4/agents/S4_BENCH/S4_BENCH_DEV_TABLE.md#L34-L43) | Eva 350 的全序列 VUS-PR .5453 → .6508，AUC-PR .4690 → .5609。該表操作點的正常點誤報率 4.00% → 5.77%。 | B0 相對保留原始記憶讀出的修正版，在這批資料的排序較好，也有誤報代價。[該次比較未跑未修正的 ORIG](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage4/agents/S4_BENCH/S4_BENCH_REPORT.md#L97)。 |
| [Stage 12 的 B0 → B0 ＋ C15 L6 OM-FIX 平均](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_X/B/REPORT.md#L9-L26) | 11 條已曝光樣本上，命中 3 → 6，AP .2508 → .2838，VUS-PR .3866 → .4661。 | 同一告警數下有互補案例。樣本、評分區間與 Stage 4 不同，兩段改善不能串接，也尚未證明新融合普遍優於上游原碼。 |

本次檢視至 `1ed6d33`，含 A/B、C v2、fixture v2、P4 補查及 MIDDLE 修訂。本文補算僅使用專案已發布的 DEV 表格及分數，未重新編碼、跑模型或執行專案測試。

## 1. 複審結論與待辦

| 狀態 | 項目 | 判讀 |
|---|---|---|
| 優先研究 | 多感知互補 | 固定總額度，直接比較 B0、第二支單用、實際融合與移除該支後的結果。先保留不同能力，再看有無重複。 |
| 待核對 | PREFIX 校準與完整結果 | 遮罩已修。空白目錄的流程缺少產生四份校準檔的步驟。可與融合研究並行。 |
| 已處理 | P4 觀測覆蓋 | 29 件原本整件無分數的事件均已取得分數。仍須計入密集取窗成本。 |
| 已處理 | MIDDLE 解讀 | 保留預登記分類，已將時間結構事件解讀為可能改善的範圍，並收窄對敏感度分析的主張。 |
| 已處理 | 正常抖動、C v2、A/B 對照 | 已有獨立校準、單一非法轉移與發布時間。固定欄對良性變化敏感，應在融合時量其代價。 |
| 已核對 | PERIOD 統計與 A/B 逐件資料 | 144 格統計均可重建，A/B 核對 2,883 列。B 的 60 組 PH10 直方圖均與五個配平對照相同。 |

### 1.1 PREFIX 的程式修正與重現流程

[校準修正](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_PREFIX/calib_fix.py#L29-L70)會逐窗檢查合法參考數，依原始時間位置累加，分母只計有效窗。這解決了四條序列內部無合法參考窗混入零分的問題。**缺口在執行流程。**

1. [METHOD 的重現段落](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_PREFIX/METHOD.md#L16)及 [run.sh 第 17–21 行](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_PREFIX/run.sh#L17-L21)從 `prefix.py` 直接進入 `metrics.py score 10`。[主程式](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_PREFIX/prefix.py#L137-L145)仍按舊方式儲存從第一個合法窗起的連續校準分數。
2. [metrics.py](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_PREFIX/metrics.py#L112-L149) 遇到內部空洞就要求 `calib_fix/<key>.npz` 存在。[另行執行的程式](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_PREFIX/calib_fix.py#L106-L127)才會產生這些檔案。若未預先產生，第一條受影響序列會觸發 `missing masked calibration`，因此無法照文件完成主流程。這是對乾淨目錄的程式判讀，現有 lab 任務可能已手動補檔。
3. 即使檔案存在，[重算差值](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_PREFIX/metrics.py#L146-L149)只會寫入紀錄。[目前通過條件](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_PREFIX/metrics.py#L205-L227)核對 fff 及 ppp，未檢查這四條的 F1 重算差值或校準來源。現有 PR 未附完整校準後的 F1＋L 表。

**建議修法**　在 `prefix.py` 後、`metrics.py score` 前明確呼叫 `"$py" calib_fix.py`，或在主流程直接使用遮罩版。若保留獨立步驟，讓 [F2-PREF 等待條件](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_PREFIX/run_f2pref.sh#L11-L24)涵蓋這段 GPU 工作。核對 005、013、026、147 的 ID、切點、合法數、覆蓋位置、版本及 F1 最大差，差值容許範圍事前定義。列出舊新校準分布、F1＋L 指標與告警變化，另確認非目標序列未改。舊新校準點數有可能相同，因相鄰合法窗仍會覆蓋中間位置。

### 1.2 P4 觀測覆蓋與 MIDDLE 解讀已處理

[覆蓋補查](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_PROBES/coverage/REPORT.md#L5-L26)及[逐件資料](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_PROBES/coverage/copies.csv)顯示，三臂同步採用 S=min(60, P₀) 後，1,632 件注入事件每件都有分數。V0-PER 原先缺分的 24 件 SPIKE、4 件 SHAPE 及 1 件 PER×0.5 已補齊。**取得分數和被偵測到要分開計算。** 51 條短週期序列的 SPIKE 命中率由 7.89% 升至 45.50%，每千點編碼由 16.67 增至 34.41 次。密集取窗也改變重疊平均和參考庫密度，增益無法全部歸給覆蓋。

[分類報告新增的更正](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_TAXONOMY/full/REPORT.md#L10-L16)已說明，CYCLE＋LONG 在漏報中占 26.8%，在命中中占 30.4%。改用同長度正常區塊校準，分別為 44.3%、49.4%。後者屬敏感度分析。依原規則保留 MIDDLE，這些數字可以協助找候選事件，卻不足以把時間結構列為 B0 特別弱的類別。各感知是否值得保留，回到實際融合增量判讀。

## 2. 既有大樣本補算｜把觀測窗與告警窗拆開

**最重要的判讀是，已知或估出一圈有幾點，只回答了輸入要看多長。最後一張告警能覆蓋幾點、如何排除鄰近告警，也能改變召回。**

[原本的 PERIOD 評估](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_PERIOD/evaluate.py#L35-L60)讓 W 同時控制圖的寬度、候選平均窗和 NMS 距離。原始規格有記錄此設計。它回答整套設定一起改會發生什麼。為了單看表示改變後的效果，我把 [Release 逐點分數](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-period-scores-3c9007a)與 [559 條的事件及 B0 告警](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_X/pooling/alerts.jsonl)按 ID 配對，重新排列候選。

- 保持 PERIOD 的完整測試段 `[train_end,T)`。先核對 559 條 B0 的全部入選起點及順序，另核對五個方法合計 2,212 筆有效原生事件召回，全部一致。
- 共同規則為從測試起點每 60 點取完整 240 點候選，取窗均值、同分早窗先，貪婪排除相距小於 120 點的窗，取 ⌈0.01 × 候選數⌉。事件與任一入選窗相交即中，每件只計一次。
- 下表同一列使用相同序列、相同來源組。先算每條序列的召回差，再組內平均及組間等權。區間用相同的 10,000 次組抽樣及種子 202712161000。單位皆為**百分點**，區間為描述性的 95% 配對 bootstrap 區間。PREF 的對照是 FIX240-PREF。

| 比較 | 配對序列／組 | 原生規則 Δ | 共同 240/60 Δ [區間] | 共同規則救回／新增漏報 | 告警數／每臂 |
|---|---:|---:|---:|---:|---:|
| PER1 − FIX240 | 284／96 | −0.356 | −0.745 [−4.684, +3.490] | 108／102 | 3,013 |
| PERk − FIX240 | 459／172 | +1.582 | +0.036 [−2.045, +2.278] | 78／75 | 3,834 |
| PERk-PREF − FIX240-PREF | 410／131 | +1.768 | +0.439 [−0.424, +1.270] | 44／36 | 3,782 |

**再做一個對照，保留固定窗的逐點分數，只改最後的告警規則。** 每列均以固定窗分數搭配 240/60、NMS 120 為原點。第二欄改用對應的週期候選窗及其 NMS、額度。第三欄固定第二欄的候選規則，才換成週期窗分數。兩步相加即上表的原生差。由於二者有交互影響，改動順序很重要。

| 比較 | 先改告警規則 Δ [區間] | 再改逐點分數 Δ [區間] |
|---|---:|---:|
| PER1 | −1.225 [−2.810, +0.032] | +0.869 [−2.130, +4.157] |
| PERk | +0.772 [+0.247, +1.399] | +0.810 [−0.923, +2.910] |
| PERk-PREF | +1.580 [+0.725, +2.700] | +0.189 [−1.144, +1.514] |

前綴版尤其值得注意。**即使完全不換逐點分數，只改告警窗就有 +1.580 個百分點**，已接近原生的 +1.768。建議保留原表，旁邊加上上面兩項拆解。不要將原生差全數歸給 CLIP 在一圈或多圈圖片上學得較好的表示。

**對「一開始就知道週期」問題的限制。** PER1 是單圈，PERk 是接近 240 點的整數圈數。兩者都來自前綴估計的 P₀，編碼步距仍是 60。ACF 和 Welch 一致的 PER1 子集有 197 條／60 組，固定格差為 −1.850 [−7.123, +3.522]。這仍無法替代真實週期及相位已知的實驗。在 UCR 169 條／35 組中，單圈救回 1 件、新漏 7 件，組等權差 −7.297。另在多事件層救回 105 件、新漏 94 件。總命中件數和組等權的方向可以不同，細分層屬事後觀察。

**與新 A/B 之間的界線。** 新結果用相對步距，尾端也截在 `floor(T/60)×60`。若將舊分數截至同一終點，並只留事件完整保留的配對，PER1、PERk、PERk-PREF 分別為 280、428、391 條，組等權差 −1.768、+0.053、+0.588 個百分點。分母有變動。這些補算沒有評估新 C15_Srel、SOFT、L6 或融合在大樣本上的成績。原報告的 +0.0039 是 VUS-PR，配對 459 條，並非 559 條的事件召回差。

## 3. A/B 逐件核對｜同樣 6/11，救到的事件不同

用 [A 的事件座標](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_X/A/series.csv)、[A 逐件表](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_X/A/a_events.csv)、[B 逐件表](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_X/B/b_events.csv)及[融合表](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_X/B/fusion.csv)重建每個入選窗是否重疊事件，核對候選數、預算、起點間距、命中及完全正常窗數。A 排除無法計分者和單獨重放的 PER1。含診斷樣本的 351＋2,340＋192 列均一致。這檢查的是已列出的選窗與事件關係。PR 未附 A/B 全部逐點分數，無法從頭獨立核對所有候選的排序、AP 或 VUS-PR，下列點指標按 CSV 彙整。

主表排除 `#134`，保留 B0 挑出的 8 漏、3 中，共 11 條、9 個來源組。`#387` 與 `#496` 同組，`#081` 與 `#189` 同組。各臂 81 個入選窗，其中 50 個分配給 `#081`、`#189`。B0 原中 `#001`、`#419`、`#780`，下表所有列都保留三件。AP、VUS-PR、p99 正常點率均按序列等權。最後一欄另計 445,519 個正常點中超標的總點數。

| 方法 | 命中 | 相對 B0 新中 | AP | VUS-PR | 完全正常窗／81 | p99 正常點率 | p99 超標點數 |
|---|---:|---|---:|---:|---:|---:|---:|
| 原始 B0 | 3 | — | .2508 | .3866 | 74 | 2.422% | 3,513 |
| W240_Srel | 4 | 806 | .3258 | .3886 | 73 | 3.611% | 3,553 |
| 一圈 C15_Srel | 5 | 387、806 | .2981 | .4521 | 73 | 1.798% | 3,073 |
| 兩圈 C7.5_Srel | 6 | 387、797、806 | .3238 | .4141 | 71 | 2.006% | 3,363 |
| C15 SOFT .25 | 6 | 189、387、806 | .3532 | .5226 | 73 | 3.633% | 25,241 |
| C15 OM-SHIFT | 6 | 048、387、806 | .3229 | .4529 | 72 | 2.429% | 4,042 |
| 原始 B0 ＋ C15 L12 固定欄平均 | 6 | 048、189、387 | .2868 | .4431 | 73 | 5.574% | 25,421 |
| 原始 B0 ＋ C15 L6 固定欄平均 | 6 | 048、189、387 | .2838 | .4661 | 71 | 3.580% | 13,032 |
| C15 L6 OM-PERM | 6 | 387、496、806 | .3500 | .5066 | 71 | 2.105% | 3,582 |
| W240 L6 OM-PERM | 7 | 048、387、797、806 | .2579 | .3675 | 69 | 2.851% | 3,543 |
| W240 L6 SOFT .25 | 7 | 189、387、797、806 | .1875 | .2448 | 71 | 2.117% | 10,383 |
| C15 L6 OM-DTW | 7 | 048、081、189、387 | .2467 | .3640 | 72 | 7.138% | 72,516 |
| C15 L6 ORD-DTW | 7 | 048、081、189、387 | .1929 | .3117 | 72 | 6.980% | 73,500 |

p99 為各方法、各序列前綴分數的第 99 百分位。[計分實作](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_X/A/evalx.py#L71-L87)計算測試正常點嚴格超過此值的比例。此處仍用全段趨勢、PCW、參考庫和排序。**超標點數、完全正常的入選窗、線上誤報次數是三種不同單位**。總點數對長序列更敏感，應和序列平均並列。

### 3.1 「最高」及候選篩選

[A/B 結果留言](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7772299977)建議改成「B 的單分支中，C15 SOFT λ=.25 的平均 AP 與 VUS-PR 最高，1% 預算命中 6/11。另有四個設定命中 7/11，VUS-PR 均低於原始 B0。」可直接對照 [W240-L6](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_X/B/burden.md#L100-L125)及 [C15-L6](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_X/B/burden.md#L140-L150)。

B 排除名稱含加號的融合後有 165 個設定，含對照、不同精度與重複的 λ=0。合併 A、B、融合的完整 11 條組合共有 229 個名稱，其中 41 個命中 6 件、4 個命中 7 件。這些設定共享輸入且部分等價，不能當成 229 個獨立實驗。用同一批資料篩出最佳指標，有高估外推效果的風險。

### 3.2 分支的互補性與代價

- **先分開步距與窗寬。** [A 的配對](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_X/A/REPORT.md#L7-L11)方向正確。只把原始 W240 改成相對步距就能救 `#806`。同一步距下再改一圈只新增 `#387`，兩圈新增 `#387`、`#797`。兩圈相對 W240_Srel 按序列等權的 ΔAP −.0020、ΔVUS +.0255，組等權後為 −.0192、+.0033。`#496` 的 VUS 提升 .4968 仍漏，`#419` 下降 .4861 仍中。11 條 A0 與一圈的取窗數分別為 10,006、14,783，P₀=24 的 `#387`、`#496` 各從 133 增為 1,361。取窗量不等於實際 GPU 時間。
- **SOFT .25 的增量集中在三個不同地方。** 直接對同一 C15 的 λ=0，1% 唯一新增 `#189`，首個重疊窗排名 120→17，預算 25，但事件點本身未超過前綴 p99。VUS 的大幅增量來自 `#797`，.1910→.9702，排名仍是 2，預算 1。拿掉 `#797` 做敏感度檢查，兩者平均 VUS 為 .47816 和 .47781，差值由 +.07052 變成 −.00034，AP 仍提高約 .0415。另一方面，`#081` 一條的 p99 正常超標點從 939 增至 20,875。先分清檢索、點排序與門檻負擔，三項改善不一定落在同一件上。
- **L6 的融合並未增加事件數。** [固定原始 B0 的兩支融合](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_X/B/fusion.py#L10-L23)使用 L6 或 L12 都救回相同三件。由 L12 換成 L6，平均 VUS .4431→.4661，拿掉 `#797` 後則為 .4843→.4167。兩者在 `#797` 都漏報。L6 在這個比較的 p99 負擔較低，仍高於 B0。C15 目前欠缺與 W240-L12h 對應的同精度基準。這組證據支持保留分支比較，尚無法認定 L6 的定位普遍更好。
- **C15 L6 OM-PERM 值得納入融合對照。** AP .3500、VUS .5066 接近 SOFT .25，p99 超標點 3,582，且救到 `#496`。它同時救了同源的 `#387` 與 `#496`，不能算成兩個獨立來源的支持。B 使用 [Sinkhorn 近似排列](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_X/B/b_run.py#L96-L105)，fixture 用 [Hungarian 最佳指派](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_X/fixture/v2/gpu.py#L164-L172)。兩種排列對照的結果僅能用來挑選下輪值得驗證的方向。
- **`#234` 可留作系統漏報的診斷案例。** A/B 共同格下所有已列設定皆未命中。以 C15 L6 OM-PERM 為例，事件點已越 p99，AP .2500、VUS .6046，第一個重疊窗卻在第 72 名，預算 14。可先追蹤高分點如何在 240 點平均時被稀釋，再判斷是否需要調整讀出。不要用 `#234` 單件結果調整全域池化，[全樣本池化表](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_X/pooling/REPORT.md#L1-L12)已顯示其他事件的代價。

### 3.3 實作與可重現性

- [B 的 RANDM、SHUF](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_X/B/b_run.py#L188-L214)現在保留每個查詢欄、每個參考窗的合法欄數，另列未配平的 UNM。60 組均為 B-v2，五個配平控制的直方圖與 PH10 一致。Sinkhorn 的溫度也改為逐矩陣計算。這部分可結案。
- [SOFT 定義](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_X/B/ARMS.md#L12-L18)描述 m₀ 取該表示 B0 的 patch 中位數。[程式](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_X/B/b_run.py#L335-L360)對 L6、L12h 也使用 A 的 L12 grid 中位數，並有記錄來源。請將文件補成「同一窗政策共用 L12 尺度」，或另列各層自定尺度的敏感度。這項差別不影響 C15 L12 的 .25 主數字。
- [續跑檢查](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_X/B/b_run.py#L311-L323)比對版本、設定、token SHA、ID、層別與 P₀。舊結果存在時會提前返回，沒有重新核對該次實際使用的 starts、refs 或 m₀ 來源。若同一份 token 快取改用另一個起點子集，或只換了 L12 的 m₀，可能沿用舊結果。建議將三項輸入納入結果指紋，保留精簡逐點分數或候選窗均值及其雜湊。本輪沒有發現已混用的證據。

## 4. C v2｜看得到異常，來不來得及發出告警？

[單一非法轉移對照](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_X/C/v2/REPORT.md#L7-L24)已回答前次疑點。ACA 的 C1s、C2s、L3 都中 8/8，L3 峰有 6 次落在替換圈、2 次晚一圈。原 ABB 有兩條非法入邊，不能繼續把它的結果解讀為長圖必然慢一圈。ACA 亦改變合法狀態集合，仍不能把差異全歸給邊數。

核對 [176 列離線決策](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_X/C/v2/decisions.csv)的選窗及重疊關係，以及 [22 列線上資料](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_X/C/v2/online.csv)中的有效門檻、發布序列和不重疊告警。1% 離線時，保留 B0 的 F-max、F-sum 在兩個錨點都從 3/11 到 4/11，穩定新增 `#048`。這一筆需要完整序列才能決定排序，不能當作及時救回。C 使用兩錨點共同有效區間，與 A/B 的右界不同，兩表的 AP、VUS 和候選數應各自對基準。

### 補算最早可能發布的時間

依 [eval2.py](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_X/C/v2/eval2.py#L29-L38) 及[原始週期邊界](https://github.com/kuo1234/time-series-research-discovery/tree/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_X/C/v2/artifacts)，取所有與事件相交的完整 240 點候選。每個候選要等到最後一點所屬週期結束才能評分。所有相交窗中最早的時刻，就是在不計硬體時間、不考慮門檻與抑制時的樂觀下限。以下均為相對事件起點的延遲，長度為 L 的事件要在 L−1 點內發出。

| ID | 長度 | 原錨點最早 | 偏移最早 | 觀察 |
|---|---:|---:|---:|---|
| 001 | 620 | +40 | +92 | 兩者均有機會。實際 +249 與 +719，偏移後事件內可發布的重疊窗均未越線。 |
| 048 | 97 | +87 | +111 | 原錨點及時。偏移後即使第一窗就報也已遲到。 |
| 387 | 48 | +42 | +48 | 原錨點及時。偏移後最早也晚 1 點，實際 +96。 |
| 419 | 44 | +124 | +178 | 兩者都來不及。 |
| 081、189 | 各 1 | +139 | +257 | 兩者都來不及，且兩條同源。 |
| 234 | 1 | +124 | +38 | 兩者都來不及。 |
| 496 | 1 | +32 | +14 | 兩者都來不及。 |

- `#780`、`#797`、`#806` 前綴缺少合法校準窗，另列不可評。可校準的 8 條 × 2 錨點中，共 4/16 在時間上有機會，實際 3/16。原錨點上限 3/8，實際 3/8。偏移上限 1/8，實際 0/8。保留原文按錨點平均的 **1.5/8** 作主數字。3/4 僅用來排查漏報原因，不能作為新的整體召回。
- 兩個錨點各有 835 次、845 次與事件不相交的告警。合計 1,680 次中，1,574 次來自 `#081` 和 `#189`，約 93.7%。兩條也特別長，總數反映負擔集中，風險比較還要看每千正常候選的比率。
- 若追求即時告警，調門檻只可能再補一個組合。應保留嚴格事件內指標，另依應用事前選定可接受延遲，分解候選窗備齊時間、等一圈的時間和越線等待。優先檢查短尾窗或可因果更新的分數，並與同樣可即時取得、正常負擔相當的基準比較。

## 5. Fixture v2｜良性旋轉是否也會觸發？

[生成與校準](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_X/fixture/v2/frozen.py#L16-L33)已將參考庫、校準與評估種子分開。用六份 [fixed 分數檔](https://github.com/kuo1234/time-series-research-discovery/tree/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_X/fixture/v2/fixed)核對雜湊、各方法門檻、1,920 列超標點數，以及 720 筆交換 top1 與事件內越線。固定欄定位改善與正常抖動負擔都可重建。

原文的交換標記為半圈，良性旋轉評估整圈。為控制「區域愈長就愈容易至少超標一次」，本次對每個交換樣本找同噪音、週期、相位、種子及事件位置的旋轉與穩定對照。**三者都只讀交換標籤的同一個半圈**，門檻沿用獨立正常校準。以下每個計數的分母均為 72 組配對，同源位置重用，不能當 72 個獨立來源。

| 讀出 | 交換 top1 | 交換過門檻 | 旋轉同段過門檻 | 穩定同段過門檻 | 交換過且旋轉未過 | 交換峰高於旋轉峰 | 抖動超標點率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| L12 patch B0 | 51 | 49 | 27 | 8 | 22 | 64 | 30.19% |
| L12 欄 NN | 66 | 70 | 44 | 5 | 27 | 61 | 51.25% |
| L12 固定 | 69 | 72 | 61 | 7 | 11 | 36 | 62.67% |
| L12 任意排列 | 67 | 71 | 49 | 6 | 22 | 63 | 52.27% |
| L6 欄 NN | 70 | 72 | 45 | 7 | 27 | 72 | 47.96% |
| L6 固定 | 71 | 71 | 64 | 6 | 7 | 36 | 66.59% |
| L6 任意排列 | 71 | 72 | 46 | 7 | 26 | 72 | 50.19% |

**固定欄能把改動排到前面，對良性改動也很敏感。** L6 固定和任意排列都中 71/72，但交換超標且配對旋轉未超標僅 7 對與 26 對。L6 欄 NN、任意排列的交換峰 72 對都高於旋轉峰，現有門檻仍會對 45、46 個旋轉區間超標。每對峰值有次序不代表存在一個共用門檻。值得以獨立抖動、良性旋轉資料校準，再用留出種子檢查同負擔下的檢出，勿拿這 72 對挑門檻。

**實作備註**　[Stage 7 官方 x30](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage7/agents/S7_P1/s7_p1.py#L241-L257)刻意保留 FP32 取整行為。P120 的參考窗數為 100，[fixture 的 B0](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_X/fixture/v2/gpu.py#L130-L148)最多選 30 個，FP32 上取整分母卻是 31。欄方法使用 30 個並除以 30。前者相當於固定倍率，各自校準或看排名時不應把這點直接當作排名變化的解釋。真實 `#419` 的 W240 有 147/150 個測試查詢合法數為 190，C15 有 163/168 個為 210，FP32 取整各為 58、64，精確整數取整則為 57、63。建議記清楚這是沿用 S7 的規格，保留原始基準一致性。

## 6. 下一輪如何判定哪些感知值得保留

**先驗證互補，再選組合。** 下面是後續建議，尚未執行。可與 PREFIX 流程修正同步進行。

1. **先做兩支配對。** 固定 B0、候選格、校準、評分區間、總額度及 NMS。用相同 C15 token，分別比較不限位置、OM-IND、OM-PERM、OM-FIX 加到 B0 後的效果。平均作主要融合，最大值作對照。W240_Srel 用來拆分步距效果，W240 L6 OM-PERM 可檢查不改週期窗時能否得到相似收益。C1s 可另列跨週期候選，與其基準使用相同有效區間。
2. **逐件區分四種結果。** 保留原命中、補回 B0 漏報、失去原命中、仍漏。新增中再標記第二支單用已中或兩支單用皆漏。兩份單支清單的聯集只用來描述差異，系統成績以融合後實際入選的 K 個窗為準。記錄 `#189` 這類融合才中的案例，也保留 `#234` 作未命中原因追蹤。個別分支無須解出所有案例。
3. **做逐支消融。** 對完整組合 F，每次只拿掉一支 i，在相同總額度下重新計分、排序及抑制。比較 F 與 F 去掉 i 之後的救回、流失與組等權召回差。事前固定其餘權重如何重新正規化，避免為每次消融重新挑最佳設定。若兩支高度重疊，再做成對移除，區分功能重複與獨有貢獻。
4. **同時衡量代價。** 列出 AP、VUS-PR、正常窗、正常超標點率、誤報段數與持續時間、每千點編碼成本。另在相同正常告警負擔下比較實際發布延遲與及時召回。固定欄在抖動上的弱點，應檢查加入融合後是否仍造成不可接受的干擾。
5. **按來源組驗證。** 這 11 條及其同源變體用於發現問題。先固定候選、融合、門檻與不可用時的回退規則，再以未參與選法的來源組驗證。通過與否取決於整體效益和代價。若一支單用表現較弱，移除後卻穩定損失其他分支補不到的事件，就有保留價值。

## 附錄　如何核對本文補算

配套檔案為 [pr123_rereview.py](pr123_rereview.py)。輸入 [PR 快照的 stage12 目錄](https://github.com/kuo1234/time-series-research-discovery/tree/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12)，使用 Python 3、NumPy、pandas。第二個參數用於第 2 節的重排，需有 zstd 及 [s12_period_point_scores.tar.zst](https://github.com/kuo1234/time-series-research-discovery/releases/download/s12-period-scores-3c9007a/s12_period_point_scores.tar.zst)，SHA-256 為 `497a577105b91cb3eaceb43eba05e2f354629e118b930553fac8cdb07af7cca8`。程式僅讀取既有檔案，從壓縮檔串流載入分數，不匯入研究專案的程式碼。

```bash
stage12=research/core_synthesis_2026_12_02/stage12
python3 "$stage12/reviews/pr123_rereview.py" "$stage12" s12_period_point_scores.tar.zst
```

已以此快照核對 [PERIOD 144 格](https://github.com/kuo1234/time-series-research-discovery/blob/1ed6d33de89e90cdd03fab10138ace46a48b5450/research/core_synthesis_2026_12_02/stage12/S12_PERIOD/reproduce_tables.py#L70-L117)的估計、區間上下界、序列數及組數。未提供 A/B 完整逐點檔及 PREFIX 修正後全表的部分，結論限於現有紀錄與程式檢視。
