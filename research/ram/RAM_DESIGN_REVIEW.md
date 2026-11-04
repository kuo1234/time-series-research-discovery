# RAM-0 v1 — Label-free Aggregation Selection（LFAS）設計審查（RAM 研究線）

> **狀態：docs-only 設計修訂（v1）。未授權、未執行。** 0 GPU、0 encode、0 下載、0 新標籤讀取、0 調參；本輪也**沒有讀任何 P1 或 P3 的分數檔**來決定設計（只讀了 P1 的設計文件、arm 程式的契約，以及已在 v0 用過的 P3 逐序列 VUS 表做同政策的比較值更正）。
> 回應：Issue #60 Reviewer comment 6625849780（`RAM_RESEARCH_DIRECTION_CONDITIONALLY_GO / RAM_B_DESIGN_REVISION_REQUIRED / RAM_1_EXECUTION_NOT_AUTHORIZED`，gate `RAM_0_REVISE_BEFORE_SEAL / NO_NEW_DRAFT_PR / NO_EXECUTION`）。
> v0 原文逐字保留在 [`RAM_DESIGN_REVIEW_v0.md`](RAM_DESIGN_REVIEW_v0.md)（sha256 3f584c58…）。逐項對照見 §9 Change Log，事實錯誤見 §10 勘誤，自審見 §11。
> 基準：`main` **7647869**（含 #55、#57、#59）；P3 結果 **ba37afc**；P1 設計 `mm/p1_masking_design/P1_DESIGN.md`；arm 程式 `mm/mm1/mm_score.py`。分支 `research/ram-design-review`，只用本分支＋Issue #60 審查，不開 Draft PR。論文寫作不等待本研究。

## 0. 定位（P0-1 修正）

- **RAM** 保留為研究線名稱（Reliability-aware Memory）。
- 本設計要檢定的方法改名為 **LFAS（Label-free Aggregation Selection）**：每條序列用一個不看標籤的統計量，在**已算好的兩個聚合 arm**（k1、k3）之間二選一。**它是 aggregation router，不是 reference-reliability estimation**：它不判斷任何個別參考窗口是否含異常，也不給參考窗口權重。
- 「記憶被重複異常污染」只是 LFAS 為何可能有效的**未確認解釋假說**。稀有正常模式、多 regime、渲染／相位差、分數尺度都可能造成同樣的 k1／k3 分歧。
- 若日後要主張「reliability-aware memory」，需要另一個直接機制或歸因實驗（例如 RAM-A 的參考窗口過濾，或檢查異常 query 的最近參考是否正是另一次異常）。這些都不在本 v1 範圍內。

## 1. 動機（P0-2、P0-6 修正：描述，不是因果證據）

| 證據 | 數字 | 狀態 |
|---|---|---|
| UCR：k1 優於預封存的 k3 | AP_k1_ovl 0.5153 vs AP_k3_ovl 0.4826；S2 k3−k1 −0.0328 [−0.0470, −0.0206] | P3 封存結果（已讀） |
| WSD：k3 優於 k1，median 型更好 | AP_k3_ovl 0.6464 vs AP_k1_ovl 0.6007；AP_med_ovl 0.6618 | P3 封存結果（已讀） |
| P1 合成：R ∈ {2,3} 時 k3 較抗 masking；R = 1 時 k1 較好 | H1a +0.0685 [0.036, 0.105]；R=1 k3−k1 −0.015 | 合成、已封存；**P1 也是選 k3 與啟發 RAM 的資料** |
| P1 合成：kNN 對稀有正常模式誤報較多 | 前 q 名落在稀有正常段：kNN ≈ 0.60 vs median ≈ 0.45 | 合成描述 |

**同一 eligible-reference 政策的比較值（全部用 `_ovl`，|i−j| > 3；由 `p3_per_series_arm.csv`@ba37afc 重算，描述用）：**

| family | AP_k1_ovl | AP_k3_ovl（OEWK） | AP_med_ovl | oracle {k1, k3} | oracle {k1, k3, med} |
|---|---|---|---|---|---|
| UCR（82） | 0.515309 | 0.482558 | 0.315784 | 0.517153 | 0.517673 |
| WSD（79） | 0.600705 | 0.646389 | 0.661786 | 0.652832 | 0.743066 |

- oracle 是依標籤逐序列選 arm，不可部署，且含選擇偏差。
- **對本設計的直接含意：** LFAS 只在 k1／k3 之間選，它在 P3 上的上限是 oracle {k1, k3}：UCR 比 OEWK 多 +0.0346，WSD 只多 +0.0064。WSD 的大部分空間來自 median，而 k1／k3 的分歧統計量**沒有理由**能指出何時該用 median。所以 v1 **不**把 median 納入路由，只把它當描述性對照；若要做三選一，需要另一個獨立論證的統計量，屬於另一份設計。
- v0 的「WSD 依事件數分層」表保留在 v0 檔案中，但**不再作為動機證據**：分層同時改變事件密度、正常 regime 與難度（M0 本身從 0.340 升到 0.773），而且標註事件數 R 不等於每個 query 合法可用的相似異常參考窗口數（OEWK 還排除重疊窗口）。

## 2. LFAS 的唯一主要統計量（P0-3）

**S1′ = 1 − Jaccard(Top_q(k1), Top_q(k3))**，q = 10%。S1′ 越高表示 k1 與 k3 的高分點越不一致；在污染假說下應路由到 k3。方向因此與 H-B0 一致（v0 的方向矛盾見 §10 E2）。

| 細節 | 固定規則 |
|---|---|
| 輸入 | 兩個 arm 已對齊到原始時間軸的逐點 raw 分數（與 VUS 的輸入相同，長度 T），不平滑 |
| 有效遮罩 | V = 兩個 arm 都為有限值的點。若 \|V\| < 0.99·T → `NOT_EVALUABLE`，路由到預設 arm k3（現任 OEWK），並計數報告 |
| Top 集合 | n_top = ⌈0.10·\|V\|⌉；若 n_top < 10 → `NOT_EVALUABLE`。各 arm 依（分數由高到低、時間索引由小到大）做 stable 排序，取前 n_top 點 |
| 平手 | 以時間索引決定（可重現但任意）；逐序列報告邊界平手數（分數等於第 n_top 名的點數），超過 n_top 的 50% 時標記 |
| 定義 | S1′ = 1 − \|T1 ∩ T3\| / \|T1 ∪ T3\| ∈ [0, 1] |
| 其他統計量 | S2（1 − Spearman ρ）只作描述；S3 刪除。兩者都不得用來挽救 S1′ 的失敗 |

**q = 10% 的理由（事前，不看分數或標籤）：** P1 的設計事件佔比 R·L/T 為 0.5%（R1, L30）到 20%（R5, L240）。q = 10% ≥ 事件佔比的格子有 10/12（只有 R3·L240 = 12% 與 R5·L240 = 20% 超過），因此 top-10% 在多數格子裡能容納全部事件點。這是工程上的固定值，不是最佳化的結果。**唯一的替代值 q = 5%**（事件佔比 ≤ 5% 的格子 7/12）只作敏感度報告，不得取代主結果。

## 3. 路由規則與校準（P0-5：一次封存，不做多 arm × 多 q × 多閾值搜尋）

- **規則：** S1′ ≥ t → k3；否則 → k1。只有一個閾值 t，只有兩個 arm。
- **校準與評估切分：** 以 P1 的背景生成器（TT／RG／OU）做 **leave-one-background-out cross-fitting**：在兩個背景上校準 t，在第三個背景上評估；每條序列只在其 held-out fold 被評估一次。
- **t 的候選格（固定）：** 校準 fold 的 S1′ 十分位數 {10%, …, 90%}，加上兩個極端值（t = −∞ 即永遠 k3，t = +∞ 即永遠 k1），共 11 個。
- **校準準則：** 在校準 fold 的 H1 序列上，使平均 VUS 最大的 t；平手時選路由到 k1 比例較小者（偏向現任 k3）。
- **用到標籤的地方只有校準 fold 的 VUS**；held-out fold 的路由只用 S1′ 與已凍結的 t。
- **範圍限制：** P1 曾用來選 k3 並啟發 RAM，所以即使做 cross-fitting，結果也只能稱為「**既有合成設計內的 exploratory falsification**」，不是新的確認。

## 4. 假說與判定（P0-2、P0-4、P0-5）

P1 的資料結構（`P1_DESIGN.md` §3）：T = 6000（97 窗口）；3 背景 × 5 seed = **15 個 cluster**；H1 masking 360 條（R ∈ {1,2,3,5} × L ∈ {30,120,240} × 2 形狀 × 3 背景 × 5 seed；每個 R 剛好 90 條）；H2 長事件 30；**RARE（H4）30**：R=1、L=120，外加一段未標記、只出現一次的 240 點正常 regime；**CLEAN 15**。

在 P1 中，每次重複異常的波形完全相同，且彼此相距 > 3 個窗口，所以 **R − 1 正好是合法（未被 OEWK 排除）的相同異常來源數**。這是 P1 可以拿 R 當污染代理的理由，**WSD 沒有這個性質**。

| 代號 | 內容 | 判定（事前固定） |
|---|---|---|
| **H-B0a 方向**（STOP gate） | 在 H1 的 360 條上，S1′ 與 R 的 Spearman ρ | ρ > 0 且 cluster bootstrap 95% CI 下界 > 0 → 通過；否則 **STOP LFAS** |
| **H-B0b 稀有正常誤升級**（STOP gate） | FE = P(路由到 k3 \| RARE) − P(路由到 k3 \| 配對對照)。配對對照 = 同背景、seed、形狀的 H1 R=1、L=120 序列（恰好 30 條，與 RARE 一一配對） | FE ≤ +0.10（點估計）→ 通過；否則 **STOP LFAS**。完整報告 cluster CI 與 n = 30 的樣本限制；**不以「無顯著差異」推論兩組等價** |
| **H-B0c 實際稀有正常誤報**（guard） | RN-FP = 前 q 高分點落在稀有正常段的比例（P1 H4 的定義，q = 標記事件點數）。比較 LFAS 與 always-k3 在 30 條 RARE 上的配對差 | 配對差 ≤ +0.05（點估計）→ 通過；否則標 `RARE_NORMAL_FP_GUARD_FAIL`，H-B1 的增益不得單獨宣稱 |
| **H-B1 主要效益** | Δ = mean VUS(LFAS) − mean VUS(always-k3)，H1 的 360 條，全部 out-of-fold | 僅當 H-B0a、H-B0b 通過時評估。Δ 的 CI 下界 > 0 且 H-B0c 通過 → `LFAS_SYNTH_GAIN`；否則 `LFAS_SYNTH_NO_GAIN` |
| **H-B2 真實資料描述** | P3 UCR／WSD，閾值 t_final = 用三個背景全部 P1 資料、同一準則校準後凍結 | **只有 H-B0 與 H-B1 都通過才執行**；只報描述值與 CI，標 `EXPLORATORY`；不得在 UCR／WSD 上再調 t 或 q |
| **H-B3 確認** | 新的、來源可追溯的 family | `CONFIRM_BLOCKED`（需要 owner 決定資料來源） |

**統計：** 配對差以 (背景, seed) 的 15 個 cluster 做 bootstrap，2,000 次重抽，percentile 95% CI，seed 固定為 20261104。cross-fitting 的閾值在 bootstrap 中視為固定（不重新校準），這會讓 CI 偏窄，必須在結果中註明。

**必須完整公開的 tradeoff 表**（不論判定為何）：依 R、依 L、H2 長事件、RARE、CLEAN 分開列出。比較對象：
- M0；
- always-k1、always-k3（現任，P2 選定）、always-med（描述）；
- **random routing**：每條序列的期望 VUS = π·VUS(k1) + (1 − π)·VUS(k3)，π 是 LFAS 在該 fold 路由到 k1 的比例。用解析期望值，避免抽樣種子；
- oracle {k1, k3}（只作上限）；
- MP_k3、DIFF（P1 已有的原始數值對照，描述）；
- CLEAN 沒有標註事件，只報路由比例與 S1′ 分布。

「大贏小輸」依 owner 政策是允許的：H-B1 只要求合計的主要效益，不要求每個 R 格都不輸；各格的損失照實列在 tradeoff 表。

## 5. Arm 契約與 0-encode 範圍（P0-6）

- **第一個 CPU screen 只用已快取的 `AP_k1_ovl`、`AP_k3_ovl`（路由）與 `AP_med_ovl`（描述）。** IA30 不在 P1／P3 的快取裡，也沒有可重建它的逐 query–reference 距離 `d_ij`；任何 IA30 arm 都需要另外的 token／距離快取與運算授權，**不屬於本 v1**。
- Arm 定義沿用 `mm/mm1/mm_score.py`（sha256 與 MM-D／RXF／P1 相同）：`AP_kq_ovl` 是 j ∈ V_i = {j : |i − j| > 3} 上 d_ij 的第 q 小（`k = min(q, |V_i|)`）；`AP_med_ovl` 是下中位數；fusion 前 `nan_to_num`。
- **n_eligible ≥ k：** P1 每條 97 窗口，|V_i| ≥ 90；P3 依 P2 政策 `n_windows ≥ 10`（最短 108），|V_i| ≥ 3。k3 永遠有效，不需要 fallback。
- **成本：** LFAS 不需要額外 encode；k1 與 k3 來自同一個 d_ij 張量，只差一個 order statistic，部署時相對 OEWK 的額外成本可忽略。但 arm scoring／memory matching 本身不是零成本（P1 42,195 次 encode、P3 82,297 次，都是已發生成本）。router 自身的 CPU 時間會另外報告。

## 6. 資料帳

| 資料 | 狀態 | 本設計的用途 |
|---|---|---|
| P1 合成 435 條（kuo `p1_masking/scores`；arm 逐點分數已快取） | 已讀、已知真值；曾用於選 k3 | H-B0、H-B1（0 encode） |
| P3 UCR 82／WSD 79（kuo `p3_holdout/scores`） | 已讀，且已啟發本設計 | H-B2 描述（條件性） |
| SMD 720 條保留 channel | 同 family；≤ 5 台 machine-disjoint；已依 label-presence 預篩 | 不使用 |
| 新的獨立 family | 尚未取得 | H-B3，需要 owner 決定 |

## 7. 分階段計畫（全部待授權）

| 階段 | 內容 | 計算 | 前置條件 |
|---|---|---|---|
| RAM-0 v1（本文件） | 設計修訂 | 0 | — |
| LFAS-1a | 封存協定＋腳本（SHA256）；在 P1 快取上算 S1′、cross-fit t、檢定 H-B0、H-B1 | CPU、0 encode | Reviewer 允許有界 CPU-only exploratory preflight；owner 授權 |
| LFAS-1b | H-B2 描述（P3） | CPU、0 encode | H-B0 與 H-B1 都通過 |
| 後續 | IA30、三選一路由、RAM-A／RAM-C、新 family 確認 | 視情況 | 各自另提設計 |

## 8. 我仍認為最可能失敗的地方

1. **S1′ 可能把稀有正常模式當成污染**（H-B0b／H-B0c 直接檢查；失敗就停）。
2. **上限本來就小：** 在 P3 上，k1／k3 二選一的 oracle 只比 OEWK 多 +0.0346（UCR）／+0.0064（WSD）；P1 上 R=1 時 k1 只好 0.015。即使 LFAS 完美，合成上的主要效益也可能是小數字。
3. **router 的歷史紀錄不好**（E-HYB、S2）；S1′ 由遮蔽機制推出，但這仍可能不夠。
4. **cross-fitting 只有 3 個 fold**；閾值的變異沒有被 bootstrap 捕捉。

## 9. Change Log（Reviewer 6625849780 → v1）

| Reviewer 項目 | v1 處置 | 位置 |
|---|---|---|
| P0-1 RAM-B 是 router，不是 reliability estimation | 改名 LFAS；明寫不評估個別參考窗口；污染只是未確認的解釋假說；reliability 主張需另做機制／歸因實驗 | §0 |
| P0-2 WSD 事件數梯度不是因果驗證 | 移出動機證據，並寫明混淆因素；H-B0 改在 P1 上做，並說明為何 P1 的 R 才是合法相同異常來源數；新增 RARE 配對對照與 CLEAN，報告 S1′ 分布與路由誤差 | §1、§4 |
| P0-3 唯一主要 proxy、q、方向、技術細節 | S1′ = 1 − Jaccard、q = 10%；方向修正；點數不足、平手、有效遮罩、時間對齊、不平滑、非有限值的規則；q 理由用 P1 設計參數；唯一替代 q = 5% 只作敏感度；S2 描述、S3 刪除 | §2 |
| P0-4 RARE 不能用無顯著差異當等價 | FE ≤ +10pp（點估計）作 screening＋完整 cluster CI；加上實際 RN-FP 的 guard；明寫不推論等價 | §4 H-B0b、H-B0c |
| P0-5 H-B1 不可用「每格不輸事後最佳 arm」 | 改為單一主要效益（LFAS − always-k3，現任 arm）＋稀有正常 guard；完整 tradeoff 表；random routing、always-k1／k3／med、M0；leave-one-background-out 切分校準與評估；單一路由策略；H-B0 失敗即 STOP，不送 UCR／WSD | §3、§4 |
| P0-6 0-encode 範圍與 arm 契約 | 第一個 screen 只用 cached k1_ovl／k3_ovl（＋med_ovl 描述）；IA30 移出 v1；所有比較值改為同一 `_ovl` 政策；n_eligible ≥ k 已核對 | §1、§5 |
| Q1 RAM-B 為 conditional design GO | 接受；RAM-A 保留為有先例的後續候選 | §0、§7 |
| Q2 主 proxy 與 RARE 界限 | 照 Reviewer 決定實作 | §2、§4 |
| Q3 只有合成＋已讀資料時的論文定位 | 接受：最多是標 `EXPLORATORY` 的方法假說／負面分析小節；若只有 S1′ 與 R 相關、沒有穩定增益或稀有正常安全性，列 future work；不取代 MM-3 OEWK | §4、§8 |
| Q4 只用 branch＋Issue | 接受；v0 逐字保留為獨立檔，本檔加 Change Log／勘誤／自審 | 本檔頁首 |
| 成本 | router-only 成本另報；arm scoring 成本不寫成零 | §5 |

### 我與 Reviewer 的不同看法（不影響本版設計）

1. **三選一路由。** Reviewer 的 P0-6 把 med_ovl 列在 0-encode screen 的 arm 內。我同意它能算，但 S1′ 只量 k1／k3 的分歧，沒有理由指出何時該用 median。所以 v1 只把 median 當描述性對照，不放進路由。
2. **主要效益的比較對象。** Reviewer 建議比較「最佳事前選定的固定 arm」。v1 用 always-k3，因為 k3 是 P2 在任何 UCR／WSD 結果之前選定的現任 arm；always-k1 與 always-med 也完整列出，但不作主要判定。

## 10. 勘誤（v0 的事實錯誤；v0 原文不改）

| # | v0 位置 | 錯誤 | 更正 |
|---|---|---|---|
| E1 | §1 oracle 表 | WSD「最佳固定 arm」寫 AP_med_self 0.6625，與 `_ovl` 的 oracle 混用不同 eligible-reference 政策 | 同政策：AP_med_ovl 0.661786；oracle {k1, k3, med}_ovl 0.743066（§1） |
| E2 | §2.1、§3 | S1／S2 定義為「重疊／相關越低 → 污染越高」，但 H-B0 要求 Spearman(S, R) > 0，未做反向轉換，方向自相矛盾 | S1′ = 1 − Jaccard，越高越污染（§2） |
| E3 | §2 變體表 | 寫「P1／P3 已有快取 → 0 encode」並在同處提 IA30，暗示 IA30 也是 0 encode | IA30 不在快取，需要另外授權（§5） |
| E4 | §3 H-B1 | 「每個 R 格不比事後最佳 arm 差超過 0.01」等於用 conditional oracle 當門檻，也違反大贏小輸政策 | 改為單一主要效益＋guard（§4） |
| E5 | §1、§2 | 把 WSD 事件數梯度寫成「同一 family 重現污染梯度」 | 只是描述，有混淆（§1） |

## 11. 自審清單

- [x] LFAS 定位為 aggregation router；全文沒有把它寫成參考窗口可靠度估計。
- [x] 單一主要統計量、單一 q、單一閾值、兩個 arm；替代 q 與 S2 只作敏感度／描述。
- [x] q 的理由只用 P1 設計參數（R、L、T），沒有讀 P1 分數或任何標籤。
- [x] S1′ 的方向與 H-B0a 一致。
- [x] 校準與評估以背景生成器切分；明寫 P1 只能支持 exploratory falsification。
- [x] RARE 的 FE 與 RN-FP 都有事前界限，且不以 p > 0.05 推論等價。
- [x] H-B0 失敗即 STOP，不碰 UCR／WSD。
- [x] 比較值全部改為同一 `_ovl` 政策；IA30 移出 0-encode 範圍。
- [x] v0 逐字保留；勘誤列出 5 項；沒有開 Draft PR；沒有任何計算或授權。
