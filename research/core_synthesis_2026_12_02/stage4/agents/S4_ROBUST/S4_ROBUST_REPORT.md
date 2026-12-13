# S4_ROBUST — PCW 白化統計量是否受異常污染？

## 摘要

- 【事實】此實驗只用 DEV-A 與 frozen layer-12 token；全清單 289/289 條均已評分。Owner 另授權只為 `e20_local_only_series.csv` 白名單補 cache：39 條、17,120/18,000 forwards，另 2 條原已 cache；清單外零 encode。39 條均以指定 purpose 留有 ledger 記錄。
- 【事實】主要預登記對比為 MULTI 組級 `T-PCW_k3(q=10) − PCW_k3`；UCR 非劣性安全性界限為 −0.02。完整規則見 [`PREREG_S4_ROBUST.md`](PREREG_S4_ROBUST.md)。
- 【事實】方法分開估計統計量去污染（T-PCW/IR-PCW）與參考庫去污染（SP-REF），以 2×2 消融隔離兩者。
- 【事實】完整清單組級 paired bootstrap 顯示，MULTI `T-PCW_k3(q10)−PCW_k3 = −.132 [−.167,−.098]`；Σ 去污沒有挽回 PCW 傷害，反而顯著惡化。
- 【推論／判定】依預登記可識別的介入，**H_R（可由此 label-free trimming 修復的 Σ 污染）未獲支持；相對證據較支持參考庫／近鄰數機制 H_K**。但資料沒有直接證明 k3 的鄰居是重複異常副本。
- 【預登記假說】若只去污染 Σ 就能在 MULTI 挽回 k3、而只清理參考庫沒有同量級改善，較支持 H_R；若改善主要由參考庫／近鄰數操作帶來，較支持 H_K。結果與判定見下文；兩者仍可能同時存在。
- 【事實】20 條 pilot 已完成；正式 runner 於 2026-12-07 18:36 UTC 完成，289 條／222 組全數計分，0 skipped。
- 【最佳已測 robust 變體】MULTI k3 VUS-PR 的 SP-REF(q20) = .773；較 PCW-k3 高 +.095 [.065,.126]（185 組）。但 UCR 同一變體下降 −.158 [−.257,−.069]，因此不是可無條件替換的全域主模型。

## 研究問題與先驗脈絡

本研究區分兩個可共存的機制：

- **H_R（白化統計量污染）**：異常視窗參與每位置平均與 pooled covariance 估計；重複／長異常若推高某些方向變異，ZCA 可能相對壓低這些方向的異常差異。
- **H_K（近鄰自我解釋）**：PCW 後重複異常副本互為近鄰，k3 把異常當成「正常」參考；比例式 x30 需累積較多參考而可減少這個效應。

【事實】主模型 E15 的 DEV-A 多事件集（194 條／185 組）為 raw-k3 .763、raw-x30 .793、PCW-k3 .678、PCW-x30 .769；PCW-k3 − raw-k3 = −.085 [−.108,−.063]，PCW-x30 − PCW-k3 = +.091。`e20_sc0.csv` 已補齊此前被覆寫漏掉的 7 條；重算後 E20 等近鄰數對照涵蓋 289 條／222 組（MULTI 194／185、UCR 75／18、NONUCR 20／20），符合全清單，不是標籤排除。

【事實】在完整 289 條 E20 輸出中，MULTI 的 PCW `o30−k3`（同為 order statistic、只增近鄰數）為 +.063 [.030,.099]；`x30−o30`（近鄰數固定約 30%、只改 order→mean）為 +.028 [.008,.048]；`m3−k3`（固定 3 個鄰居、只改 order→mean）為 −.022 [−.032,−.013]。因此 `x30−k3` +.091 [.067,.116] 的較大部分與增加參考數相連。這支持 H_K 的近鄰數／遮蔽解釋，但不能直接證明近鄰就是異常副本。

## 相關文獻及與本實驗的關係

1. **SoftPatch: Unsupervised Anomaly Detection with Noisy Data**（Jiang et al., NeurIPS 2022，DOI: [10.52202/068431-1123](https://doi.org/10.52202/068431-1123)）。【事實】它從訓練影像 patch 算 outlier score，在 coreset 建置前移除疑似噪聲 patch，並將分數存在 memory bank 以軟化決策邊界。**對應**：SP-REF 是相近的「去噪記憶庫」介入；差異是本實驗移除整個時間窗、用既有 raw-x30 排序、只測 reference-set 影響，不改白化 Σ，也不採用 SoftPatch 的 noise discriminator 或 coreset。
2. **Inter-Realization Channels (InReaCh)**（McIntosh & Albu, ICCV 2023, pp. 6285–6295）。【事實】InReaCh 在不同影像 realization 間關聯 patch，將高 span、低 spread 的 channel 當高信度 nominal patch，再建正常模型；論文報告訓練資料最高 40% 含異常時影響有限。**對應**：同樣在自監督／無標籤設定下，從多個 realization 中篩出可信正常 exemplar；差異是此處沒有跨影像對齊通道，而是用時間窗排序去污 Σ 或參考庫。
3. **Online-InReaCh**（McIntosh & Albu, ECCV 2024, paper 07868，DOI: [10.1007/978-3-031-73030-6_24](https://doi.org/10.1007/978-3-031-73030-6_24)）。【事實】線上維護跨 realization 常見 patch 的 nominal model，納入新 nominal 結構並淘汰 stale patch，應對非平穩影像序列；作者在含 23.8% 異常影像的 online MVTec 設定報告 image/pixel AUROC .936/.961，且異常比例提高到 33.5% 時未見性能相關。**對應**：提供了動態參考記憶庫的先例；SP-REF 是離線靜態篩選，非線上適應，也不能據此宣稱具漂移魯棒性。
4. **Minimum Covariance Determinant and Extensions**（Hubert, Debruyne & Rousseeuw, WIREs Computational Statistics, 2017；[arXiv:1709.07045](https://arxiv.org/abs/1709.07045)）。【事實】MCD 以行列式最小的 h 個樣本估 robust location/scatter，具高 breakdown；常見流程以 raw MCD 的 robust Mahalanobis 距離重加權，再估計 covariance 以提升效率。高維情況需快速或正則化延伸。**對應**：T-PCW 是依 label-free anomaly score 做 trimming，IR-PCW 以更新後分數迭代兩次，概念上接近 trim/reweight；但它們不是 MCD、不是最小行列式估計，亦不享有 MCD 的 breakdown 保證。此處 token 為 896 維且滑窗重疊、樣本依賴；採 pooled covariance 加 λ=.1 shrinkage，故不能直接套用獨立樣本 MCD 理論。
5. **Robust Learning of Deep Time Series Anomaly Detection Models with Contaminated Training Data**（Li et al., arXiv:2208.01841, 2022）。【事實】該文指出深度 TSAD 對乾淨訓練資料的依賴，量測污染對偵測的損害，並提出 model-agnostic robustness 方法。**對應**：共同問題是未標註訓練／參考資料可能混有異常；不同在於本研究凍結視覺 backbone、0 訓練，直接測試「自參考窗污染估計統計量 vs 污染記憶庫」兩條路徑。**補充先例**：MemStream（Bhatia et al., WWW 2022；[arXiv:2106.03837](https://arxiv.org/abs/2106.03837)）專門討論 streaming memory poisoning，支持參考庫污染值得獨立檢驗，但其可更新 memory 與本實驗離線 self-reference 契約不同。

## 方法與評估契約

【事實】方法細節、排序分數、q、bootstrap 單位與種子事前固定於 `PREREG_S4_ROBUST.md`。主要選項：

- T-PCW：raw-x30 分數最高 q∈{5,10,20}% 窗不估計 per-position mean/Σ；全部 query 仍白化和檢索。
- IR-PCW：全窗 PCW 初始化，依前輪 PCW-x30 分數去除 q%，重估兩輪。
- SP-REF：Σ 不變，只從 reference candidate pool 移除 raw-x30 離群窗。
- 2×2：PCW/去污染 Σ × 全參考/SP-REF；都報 k3 和 x30。

每窗 raw-x30 排序分數為 patch grid 上 x30 距離的跨位置平均；tie 以 window index 穩定排序。參考視窗最多 400 均勻取樣，距離以時間重疊窗排除。統計指標沿用 mini-lab VUS-PR (sw=100) 與 AUC-PR；不是 Stage 4 官方 harness 契約。組內先平均，再以 group 等權 paired bootstrap 10,000 次。逐窗 grid 與 stitched point scores 存遠端。

## 結果

### Pilot（20 條；只作可行性診斷）

【事實】在全清單前，依窗口數（不讀標籤）選最短 20 條：MULTI 7、UCR 7、NONUCR 6；UCR 7 條僅 4 組。MULTI 包含 4 條 Yahoo Synthetic、2 條 Yahoo WebService 與 1 條 NEK，不能代表完整 MULTI 母群。為符合 VUS 計算規則，先前串行計分的前 12 條 checkpoint 保留，後 8 條以 4 個單執行緒 CPU worker 接續；方法與分數算法未變。預登記排序與統計均未因結果調整。

| Pilot 組級 k3 VUS-PR 對比 | Δ [95% CI] | 組數 | 解讀 |
|---|---:|---:|---|
| MULTI：T-PCW(q10)−PCW | −.179 [−.312,−.076] | 7 | 7/7 組為負；只限短 pilot |
| UCR：T-PCW(q10)−PCW | −.009 [−.027,+.008] | 4 | CI 跨 0；非劣性 −.02 判準未通過 |
| NONUCR：T-PCW(q10)−PCW | −.530 [−.791,−.262] | 6 | 6/6 組為負；短序列估計易不穩 |
| MULTI：SP-REF(q10)−PCW | +.007 [−.003,+.015] | 7 | 未見清楚參考去污增益 |
| MULTI：(T-PCW+SP-REF)(q10)−PCW | −.287 [−.438,−.174] | 7 | 聯合介入在此 pilot 明顯較差 |

【推論】Pilot **沒有支持 H_R 的方向性訊號**：只去污染 Σ 的 T-PCW 未挽回 PCW-k3；清參考庫的 SP-REF 近乎不變。這不是 H_R 的否證，因清單是最短 20 條、MULTI 僅 7 組且集中於 Yahoo/NEK；只把它當成「不要把 trimming 當成必然穩健」的風險提示。Pilot 含 20/20 可用 cache、0 forward。其 raw/PCW 四臂與 E20 parity：VUS 最大絕對差 3.63×10⁻⁵，AUC 最大差 1.51×10⁻⁵；詳 [`robust_pilot_e20_parity.csv`](robust_pilot_e20_parity.csv)。

### 預登記對比與 2×2

正式完成資料：289 條（MULTI 194／185 組；UCR 75／18 組；NONUCR 20／20 組），無缺值、0 skipped。下表為組內先平均、組等權 10,000 次 paired bootstrap；正差代表左側較好。

| 預登記對比（VUS-PR） | 左側均值 | 右側均值 | Δ [95% CI] | 組數／判讀 |
|---|---:|---:|---:|---|
| MULTI：T-PCW-k3(q10) − PCW-k3（主要） | .546 | .678 | −.132 [−.167,−.098] | 185；顯著變差，與 H_R 的預測方向相反 |
| UCR：T-PCW-k3(q10) − PCW-k3（安全性） | .651 | .661 | −.010 [−.049,+.023] | 18；CI 跨 0，但下界未高於 −.02，故預登記非劣性界限未通過；未達「顯著變差」判準 |
| MULTI：SP-REF-k3(q10) − PCW-k3 | .760 | .678 | +.082 [+.058,+.107] | 185；顯著改善 |
| MULTI：(T-PCW+SP-REF)-k3(q10) − PCW-k3 | .696 | .678 | +.018 [−.013,+.049] | 185；未顯著高於基準 |
| MULTI：T-PCW-x30(q10) − PCW-x30 | .627 | .769 | −.142 [−.185,−.100] | 185；顯著變差 |
| MULTI：PCW-k3 − raw-k3（基準對照） | .678 | .763 | −.085 [−.107,−.062] | 185；重現 PCW-k3 落差 |
| MULTI：PCW-x30 − raw-x30（基準對照） | .769 | .793 | −.024 [−.040,−.008] | 185；x30 明顯縮小但未消除差距 |

UCR 安全性按預登記判準是**不確定**：既不能排除超過 .02 的實質惡化，也不能宣稱統計上顯著變差（CI 上界未低於 0）。完整所有層級／指標見 [`robust_full_contrasts.csv`](robust_full_contrasts.csv)。

#### q 劑量與迭代（MULTI，k3 VUS-PR；相對 PCW）

| 變體 | Δ [95% CI] | 判讀 |
|---|---:|---|
| T-PCW(q5) | −.086 [−.116,−.057] | 顯著變差 |
| T-PCW(q10) | −.132 [−.167,−.098] | 預登記主要結果 |
| T-PCW(q20) | −.197 [−.237,−.159] | 劑量增加、惡化更大 |
| IR2-PCW(q5) | −.071 [−.098,−.045] | 顯著變差 |
| IR2-PCW(q10) | −.068 [−.096,−.042] | 顯著變差 |
| IR2-PCW(q20) | −.092 [−.122,−.064] | 顯著變差 |
| SP-REF(q5) | +.062 [+.044,+.081] | 顯著改善 |
| SP-REF(q10) | +.082 [+.058,+.107] | 顯著改善 |
| SP-REF(q20) | **+.095 [+.065,+.126]** | 三個 q 中最高；最佳已測 robust-k3 變體 |

最佳 robust-k3 變體 SP-REF(q20) 在 UCR 為 −.158 [−.257,−.069]（18 組），而 NONUCR 為 +.076 [−.028,+.209]（20 組）。因此 MULTI 的提升伴隨明確 UCR trade-off；此 q20 最佳值是同一資料上挑出的最高點，沒有做多重比較校正，視為探索性選型，不是無偏的確認性估計。AUC-PR 敏感度分析方向相符：MULTI SP-REF(q20)-PCW k3 +.091 [+.063,+.120]；T-PCW(q10)-PCW k3 −.096 [−.122,−.072]。

SP-REF 的 x30 最佳均值是 q10：.7775 vs PCW-x30 .7690，Δ +.0084 [−.0009,+.0175]，CI 跨 0；故參考清理的明確優勢集中在 MULTI 的 k3 結果，不能宣稱普遍提升所有統計量。

#### q10 的 2×2：Σ 去污 × 參考去污

格子為組等權 VUS-PR 均值；`Σ trim` 是 T-PCW(q10)，`ref clean` 是 SP-REF(q10)。因子主效應是兩個條件簡單效應的平均；交互作用是「Σ trim 條件下的參考去污效果」減去「完整 Σ 條件下的參考去污效果」。CI 以同組成對的 10,000 次 group bootstrap 計算，seed `202712070401`；逐層完整數值見 [`robust_full_factorial_contrasts.csv`](robust_full_factorial_contrasts.csv)。

| MULTI 指標 | PCW：full Σ/full ref | T-PCW：trim Σ/full ref | SP-REF：full Σ/clean ref | 聯合：trim Σ/clean ref | Σ 主效應 [95% CI] | ref 主效應 [95% CI] | 交互作用 [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|
| k3 VUS-PR | .678 | .546 | .760 | .696 | −.098 [−.123,−.073] | +.116 [+.084,+.149] | +.068 [+.039,+.099] |
| x30 VUS-PR | .769 | .627 | .777 | .758 | −.081 [−.107,−.055] | +.069 [+.047,+.093] | +.122 [+.083,+.162] |

【解讀】在 MULTI，兩個指標的 Σ 去污平均主效應皆為負、參考去污主效應為正。k3 下只清參考已 +.082，而再加 Σ trimming 使聯合格比 SP-REF(q10) 低 .064 [−.087,−.041]；故不應將聯合介入描述為最佳。交互作用為正表示 reference trimming 對 T-PCW 幾何下的增益更大，不表示 trimming Σ 本身有益。

### H_R 對 H_K 的相對證據

【事實】完整 289 條 E20 輸出的 MULTI `o30−k3` +.063 [.030,.099]（只增加近鄰數）大於 `x30−o30` +.028 [.008,.048]；固定 3 鄰居的 `m3−k3` 為 −.022 [−.032,−.013]。這使 H_K 的近鄰數效應比單純改 order→mean 更受支持；但不能證明近鄰是重複異常副本。此對照來自 S4_MAIN 的 E20 執行，不是 S4_ROBUST runner 產物。

【判定，依預登記主要對比】MULTI 上 T-PCW(q10) 並未挽回 PCW-k3；其差值顯著為負，且 q5/q10/q20 均惡化、q 越高越差。故**H_R 的可操作預測（label-free trimming Σ 應改善 MULTI k3）被此結果反駁；不支持把白化統計量污染當成目前 PCW-k3 落差的主要可修復原因**。這不等於證明協方差在數學上完全未受污染：排名可能刪掉正常罕見變化，IR-PCW 亦可能逐輪放大誤分類。

相對而言，SP-REF(q5→q20) 對 MULTI k3 的增益逐步增加，並且獨立 E20 等近鄰數分解亦顯示「增加 order-statistic 鄰居數」比「固定鄰居數只改 order→mean」更有幫助。這組結果**較支持 H_K 所屬的近鄰數／參考庫路徑**，而非 Σ trimming 路徑；但 SP-REF 的結果也可能來自排除高分且合法的不同態，E20 不能辨認這些近鄰是否重複異常。因此結論是「相對支持 reference/neighbor-count 機制」，不是對 H_K 重複副本因果故事的直接證明。

主模型另報 E22：乾淨訓練前綴參考下，多事件 PCW 傷害仍存在、前綴估計白化不穩定，而單換參考來源會反轉長度依存。這是不同參考構造的獨立結果，與本預登記介入不能合併估計；它提醒我們不要把此處 SP-REF 成效泛化成「所有乾淨參考皆能修復 PCW」，也不改寫本實驗的主要判決。兩組結果共同顯示 reference source 與 whitening stability 均需繼續拆解。

**模型決策**：不採用 T-PCW/IR-PCW 作為全域修補。SP-REF(q20)-k3 是本 ablation 中 MULTI VUS-PR 最佳，但 UCR 顯著下降且選擇未校正；不直接納入主模型。若未來考慮，須以外部／未曝光資料重新預先指定 q 與分層規則後確認。

E20 分解（組級 VUS-PR；正值代表對比左側較好）：

| 分層 | PCW m3−k3（固定 3 鄰居，只改 mean/order） | PCW o30−k3（固定 order，改鄰居數） | PCW x30−o30（固定 30% 鄰居，只改 mean/order） | PCW x30−k3 |
|---|---:|---:|---:|---:|
| MULTI | −.022 [−.032,−.013] | +.063 [.030,.099] | +.028 [.008,.048] | +.091 [.067,.116] |
| UCR | +.008 [.002,.014] | −.336 [−.475,−.209] | +.251 [.141,.374] | −.086 [−.149,−.036] |
| NONUCR | −.045 [−.109,−.002] | +.022 [−.076,.140] | +.021 [−.066,.095] | +.043 [−.007,.107] |

## 限制與交付檔案

- 【事實】正式 runner manifest 記錄 289 requested/scored、0 skipped、seed `202712070401`、10,000 bootstrap、4 個 metric worker、GPU 4,556.326 秒；逐序列 CSV SHA-256 為 `fa151944…6f3c2de9`。完整 runner 與 cache-fill manifest 已同步本地。
- 【事實】raw/PCW anchor 對 E20 parity 覆蓋 289 條；最大 VUS 差為 PCW-k3 單一序列 `714_YAHOO_id_164_WebService_tr_500_1st_1` 的 1.724×10⁻⁴，其餘 PCW-k3 差均 ≤1×10⁻⁴；其他 VUS/AUC anchor 最大差 ≤8.25×10⁻⁵。整體重算與原 E20 anchor 一致。
- 【事實】所有資料都已曝光於 DEV-A，僅作機制診斷；不能算外部確認。
- 【事實】窗口彼此重疊，token patch 亦非獨立樣本；組級 bootstrap 只處理來源群聚，不能消除所有序列內依賴。
- 【推論】score-based trimming 同時是異常偵測器與統計量估計器；如果 raw-x30 把正常轉換或低頻型態排在前面，T-PCW 會把正常變異刪掉。它不等同 robust covariance 的一致性保證。
- 【事實】執行所用模型為 frozen OpenCLIP ViT-B-16-plus-240 layer 12，無 backbone 訓練或變更。指標 runner 只讀 token cache；唯一新增 forward 為 owner 明確授權的 39 條白名單 cache fill，配額上限 18,000。
- 【事實】曾有一次 checkpoint 啟動漏帶 `--pilot`，短暫進入全清單路徑；日誌在遠端 `robust_pilot.log_wrong_full_invocation.log`，前五個序列均因 cache miss 跳過，第六條開始時即停止，沒有新增完整序列 CSV/逐窗結果；沒有 encode。之後以正確 `--pilot` 完成 pilot，再啟動正式兩個全清單 shard。
- 【事實】DEV-A 全清單為 289 條且均有正標籤。39 條本機 MPS shard token 不在遠端 cache；依明確授權，僅補這 39 條（白名單共 41 條，另 2 條已在遠端 cache），不 encode 其他序列。正式結果目標為 289 條。
- 【稽核註記】S4_MAIN/E20 ledger（2026-12-07 05:32–06:40 UTC）有 247 筆 `device=cuda, purpose=E20` 記錄，合計 `n_forward=45,412`、1,627.205 GPU 秒。Owner 已確認這些是主模型另行授權的遠端 E20 cache 建置工作，不需本 agent 處理；它們與 S4_ROBUST 的執行期白名單增補分開記錄。S4_ROBUST 每次新增 forward 會由 `lab.tokens()` 以指定 agent/purpose 寫 ledger。

檔案：`PREREG_S4_ROBUST.md`、`robust_runner.py`、`analyze_results.py`、`analyze_factorial.py`、`fill_local_only_cache.py`、`run_cache_fill_gpu.sh`、`resume_after_cache_fill.sh`、白名單 `e20_local_only_series.csv`、補算結果 `e20_sc0.csv`、E20 組級對比 `e20_equal_count_contrasts.csv`、`robust_full.csv`、`robust_full_contrasts.csv`、`robust_full_factorial_contrasts.csv`、parity、manifest 與 [`S4_ROBUST_ARTIFACTS.sha256`](S4_ROBUST_ARTIFACTS.sha256)。逐窗大型陣列與 token cache 僅保留遠端 `~/core2612/S4_ROBUST/`；本地只保留逐序列指標、聚合結果與程式。
