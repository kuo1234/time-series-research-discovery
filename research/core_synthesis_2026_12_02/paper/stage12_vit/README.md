# 論文工作區｜Stage 12 ViT

**2026-12-29｜[整合 Markdown v3.9](MANUSCRIPT.md) 是維護版本。** 預計 2027 年 1 月底整合初稿，4～5 月交件。實驗可持續至交件當天，寫作進度不鎖定架構與結果。

- [第 II 節相關研究](RELATED_WORK.md) 附全文 48 筆書目，含十筆指定版本的軟體與官方網頁。另見[文獻核對與定稿清單](LITERATURE_NOTES.md)及 [BibTeX](references.bib)。
- [第 III 節問題定義](PROBLEM_FORMULATION.md)與[第 V 節實驗設計與評估指標](EVALUATION_METRICS.md) 共 15 節、25 個編號公式。§V-I 以單一警報涵蓋兩件事件解釋計分，§V-J 說明各組基線可以回答的問題。
- [§VI-C 分組結果](SUBGROUP_RESULTS.md)比較 Old129、REST150 與 U279 的排名、固定警報及精確定位。[第 VII 節討論與限制](DISCUSSION.md)說明來源依賴、推論範圍與有效性威脅。
- [圖表與驗收規劃](FIGURE_PLAN.md)含六張主文圖及[附錄 C 逐來源圖](SOURCE_ATLAS.md)三張。§IV 最終方法流程圖待架構確定。
- [ViT4TS 與 N0 實作對照](BASELINE_PROVENANCE.md)說明原文、作者兩版軟體及本地重播的關係。[八項修訂與再審條件](REVISION_v3.4.md)標示仍缺哪些證據。
- [v3.2 審查報告與 v3.3 處置](REVIEW_v3.2.md)按主張、章節與證據列出已修正事項及投稿前的必要檢查。
- [附錄 A　輸入清理、樣本篩選與計分母體](DATA_AND_SPLITS.md) 說明輸入重複、子集關係、合成對照與分母。表 A.1 列出各組的單點、短事件與長事件構成。
- [附錄 B　重現條件與計算成本](REPRODUCIBILITY.md) 區分報表核對、匿名資料彙總及逐點重播。表 B.1 僅統計第二批共用快取的實測成本。
- [主張與證據索引](EVIDENCE.md) 記錄數字來源及核對指令。[計分核稿筆記](METRIC_NOTES.md) 記錄原生程式版本、差值方向與跨批差異。

**Word 快照**　[整合 v3](ViT_Stage12_20261226_v3.docx)、[第 2 章](Related_Work_20261226.docx)、[第 3、5 章合冊](Problem_and_Metrics_20261226.docx)、[v1](ViT_Stage12_20261226.docx) 與 [v2](ViT_Stage12_20261226_v2.docx) 保留原狀。v3 未包含後續的文獻補查、方法與結果修訂、分組圖表與附錄 A 至 D。Word 公式可編輯，純文字預覽可能只顯示公式編號。

## 接手說明（2026-12-29）

**全量核稿**　先讀 [870 檔結果及來源區間](benchmark_20261229/README.md)與[單檔自參照原則](ROADMAP_v3.9.md)。保留既有凍結 CLIP，不新增預訓練、微調、標記或已知正常前綴。

**v3.9 維護方向**　以凍結 ViT 獨立成稿。[投稿路線及 VLM 停止條件](ROADMAP_v3.9.md) · [TSB-AD-U 榜單查核](benchmark_20261229/README.md) · [來源差距圖](benchmark_20261229/contributions.svg)。先讀附錄 D.2、§V-J 及 §VII-F。後續 ViT、VLM 工單沿原規約進行，本文不等待生成式覆核。Word 快照維持原版本。

- [E2f](EVIDENCE.md) 由 E2e 封存數字核算固定框交換的兩種次序和容量差。[表格](tables/peak_decomposition.csv)與[檢查](check_peak_decomposition.py)支援 U350 和 U279，沒有增加主檢定。
- 參考文獻 [42]–[48] 分開記錄公開榜頁、入口和實作。外部 12 種方法與本地已曝光結果僅作研究比較，沒有新增官方名次、投稿或新實驗。獨立的公開表重建命令見[查核附記](benchmark_20261229/README.md)。

### 前版與外審紀錄

**前版進度**　v3.8 依 [v3.7 獨立複核](https://github.com/kuo1234/time-series-research-discovery/pull/131#issuecomment-8093254437)及[修訂任務](https://github.com/kuo1234/time-series-research-discovery/pull/131#issuecomment-8093569389)完成下列修訂。只使用 E1–E8，保留全部封存結果、長事件保護失敗與原停止判定。

- [第 V-D 節](EVALUATION_METRICS.md)區分作者程式版全相交 F1、預印本 v2 的命中預測框計數、最大一對一 F1。表 III 與附錄 D.1 沿用原計數。[人工回歸測例](check_metrics.py)僅驗定義。[附錄 D 封存檢查](check_paired_controls.py)另由警報紀錄核對相交對數及來源等權彙總。
- [第 V-F 節](EVALUATION_METRICS.md)與[附錄 D](PAIRED_CONTROLS.md)將 U₁ 限定為固定框、每框任選一個整數點的真值上限。表 IV 與表 D.2 無法隔離增加名額的效果。框界逐點一致性無法由跨批次的相同計數推得。
- [研究貢獻與文獻對照](CONTRIBUTIONS.md)補入全序列 top-K、UCR、視覺單點定位和事件匹配的先例。文獻 [36]–[39] 新增於第 II-H 節，收縮與白化改編為 [40]、[41]。

**前次修訂**　v3.7 以排名、事件覆蓋與精確定位之間的落差為主線。第 II-H 節對照相關文獻，第 V-F 節說明一框一峰上限，第 VI-A 節分解漏失。見[研究貢獻與文獻對照](CONTRIBUTIONS.md)。本輪只重整 E1–E8 的既有證據，沿用原比較順序與停止判定。

**前次修訂**　v3.6 依[全稿再審與逐項處置](REVIEW_v3.6.md)補正主比較、單尺度讀出、長事件保護和分組解讀。[附錄 D](PAIRED_CONTROLS.md)補齊同一批的 F1、框內交換主峰分數及同名額定位對照。只使用 E1 至 E8 與其封存子項。第三批終版登記仍與正文分開。核對新表可在本目錄執行 `python3 -I check_paired_controls.py`，原始 ZIP 指令見[證據索引](EVIDENCE.md)。

**前次修訂**　v3.5 回應 [v3.4 第 6 項](REVISION_v3.4.md)。新增 [INK01 事後讀出對照](tables/ink01_ablation.csv)與[核對程式](check_ink01.py)，見 §IV-C、表 IV 後、§VII-C 與附錄 B。三種筆畫讀出逐檔命中相同事件，但座標並非全部一致。保留原架構、表 IV、圖 4 及長事件保護不通過的判定。數據來源見 [E6f](EVIDENCE.md)。

**v3.5 獨立複核**　依[分工留言](https://github.com/kuo1234/time-series-research-discovery/pull/131#issuecomment-8091658270)整理以下材料。原稿、表 IV、原判定與快照保留。

- [#2 基準逐層核對表](BASELINE_CHECKLIST.md)列出兩版作者實作、N0、M2 的已查來源與待驗輸出。
- [#7 來源敏感度摘要](SOURCE_SENSITIVITY.md)附[逐一刪來源表](tables/u279_leave_one_source_out.csv)。U279 去掉 IOPS 後密集雙中淨差為零。據原機補查，C 新增 4 對、失去 4 對。公開表只能核對雙中邊際。REST150 去掉 IOPS 後沒有可評事件對。
- [#6 INK01 獨立核對](INK01_AUDIT.md)區分事件集合、採納位置和合成長事件保護。[匿名投稿與授權清單](SUBMISSION_CHECKLIST.md)只供交件前檢查。

**正文之外的證據登記**　[E9 第三批終版](E9_EVIDENCE.md)與外審已登記，主檢定未通過，維持 M2-P0。可在本目錄離線核對單點得失、三列邊際與 E9 門檻。

```bash
python3 -I check_event_overlap.py
python3 -I check_e9.py
```

**前版**　v3.4 已依 IEEE 的編號慣例整理章節、公式、表題及文獻，重寫摘要與緒論，新增結論。§IV-D 區分本地 N0 與原作者程式。§V-A 與附錄 A.2 分開說明輸入重複、歷史資料旗標和調校曝光。既有成績、區間和停止判定均沿用封存版本。論文工作獨立於 ViT、VLM 實驗分支。

**v3.8 待補狀態**　[CAPACITY02 審查與 §7 清單](CAPACITY02_REVIEW.md)及[獨立核對程式](check_capacity02.py)已登記。E6 同保上限、B 的四件回退與 READOUT01.1 勘誤已完成公開複核。完整座標重播留在原機。平手解範圍與未見資料仍待驗。WHITE01 僅供合成開發診斷。維持 v3.8。

**BDT01 已審查**　[原計畫](BDT01_BLIND_PLAN.md) · [完整審查及 §7 補查](BDT01_REVIEW.md) · [公開核對程式](check_bdt01.py)。P 保住 D 的全部既有短、長命中，找回 B 獨有 0/4，指定新增 0/12。維持 D。R-POS、R-ALT 的不可置換層數已依 BDT01.1 勘誤。只留 LOOSE 回 B 動作的推導待原機重播，不升入主稿。

**MIX10 平行研究**　[真實 30 檔 CPU 重播與跨框定位](mix10/real_cpu/README.md) · [真實資料交接清單與打包指令](mix10/REAL_CPU_HANDOFF.md) · [附記與原機移植規則](mix10/README.md) · [完整數表](mix10/TABLES.md) · [容量計算](mix10/portable.py)。原機實測與雲端人工代理分列。代理支持整組長件保護及跨框補洞，主比較仍有舊短件損失。僅供開發，維持 D 與 v3.8。

**保留待定的部分**

1. 本稿仍限 E1 至 E8 與其封存子項。後續批次先按[證據索引](EVIDENCE.md)核對版本、對照與判定，完成論文用的證據登記後才能改寫主表。
2. 本輪採 ViT 主文。若日後改為聯合稿，須另有同題、等額、具獨立增量的確認。架構確定後重核摘要、緒論及方法，再繪主方法流程圖。
3. 附錄已列可核對的清理步驟與成本。若要主張完整逐點重現或方法間速度差異，還需延伸資料的原始列對照及同環境的端到端計時。
4. Word 尚未逐頁檢查排版。先同步 Markdown 章節與合稿，交件版本確定後再更新快照。版本庫沒有附轉檔程式。

**接續核稿**　先讀[整合稿](MANUSCRIPT.md)摘要、§V-J 的表 I 及 §VI 的表 II 至 V，再查[證據索引](EVIDENCE.md)、[配對摘要](tables/paired.csv)與[固定候選數的定位結果](tables/localization.csv)。用 Python 3.10 以上在本目錄執行以下檢查，無須原始序列或模型。

```bash
python3 -I check_manuscript.py
python3 -IB check_peak_decomposition.py
python3 -IB benchmark_20261229/contribution_chart.py
python3 -I check_ink01.py
python3 -I check_source_deletions.py
python3 -I test_source_deletions.py
python3 -I check_metrics.py
python3 -I check_paired_controls.py
python3 -I check_paper_figures.py
```

[整合稿檢查](check_manuscript.py)核對章節同步、書目順序、引用、公式與證據編號。另有[章節與附錄檢查](check_appendices.py)。核對附錄數值另需 M2 CPU 及第一、二批的 ZIP。[主表摘錄檢查](check_tables.py) 需第一、二批的 ZIP。[分組及圖稿核對](check_subgroups.py)只需第二批 ZIP。[主文與附錄圖核對](check_paper_figures.py)可直接用隨稿 CSV，追溯至封存則需指定歷史摘要及對應 ZIP。[N0 與資料重疊核對](check_provenance.py)另讀 E1 開發、U 預測、T01 與 CPU 四包。所有下載連結與完整指令見[證據索引](EVIDENCE.md)。

## 建議論述

主問題是「排名改善後，哪些事件仍在框外、哪些受逐框名額限制、哪些還有選點空間？」表 II 區分原主比較 B0 與同圖數 TTA。表 III 及 D.2 以 N0 與 M2 做警報及主峰交換對照；表 IV 及 D.3 固定逐框名額，比較選峰與位移。各比較不可拼接為同一臂的成績。

|寫作位置|本次已有的材料|定稿前要補|
|---|---|---|
|摘要、緒論|研究問題、同圖片數比較、定位代價|依 ViT 獨立稿核對最終上游與定位版本，另列下游覆核邊界|
|相關工作|[第 II 節](RELATED_WORK.md)及指定引用位置的核對筆記；[舊稿文獻方向](https://github.com/kuo1234/time-series-research-discovery/blob/dfbbcfea71eba19f9c9da9cde0cb7df4da7ae694/research/core_synthesis_2026_12_02/paper/draft/00_OUTLINE.md)只供回溯|交件前補查新作、出版版本及勘誤，最後再依架構核對差異，不預設首創|
|問題與計分|第 III、V 節已整合，含計分算例與同協議基線比較|依投稿版核對評分程式、所有操作點及實驗版本；保留不同批次的定義差異|
|方法|尺度、匹配、融合、警報、選峰與 LOCK2|依最終實作核對同分處理、模型版本及示意圖|
|實驗|比較設計表、四張主文結果表、九張圖、六張附錄表與隨稿 CSV|若加入新基線，先核對名冊、可用資訊、操作點與原生計分|
|討論與附錄|失敗案例、資料篩選、重現環境、共用成本與匿名化界線|待新一批正式驗收後加入判定與偏離，保留無效結果|

## 舊稿怎麼用

[2026-12-11 大綱](https://github.com/kuo1234/time-series-research-discovery/blob/dfbbcfea71eba19f9c9da9cde0cb7df4da7ae694/research/core_synthesis_2026_12_02/paper/draft/00_OUTLINE.md) 與[歷史主張帳本](https://github.com/kuo1234/time-series-research-discovery/blob/dfbbcfea71eba19f9c9da9cde0cb7df4da7ae694/research/core_synthesis_2026_12_02/paper/CLAIMS_LEDGER.md)保留原狀。可沿用自參照失真、參考污染的研究動機，但機制證據須沿用原來的限制。舊稿 DEV 巢狀估計、外部數值專家、監督式閘控、Eva 343 和 EDB 的占位欄都不由 U350 補填。早期 B0 名稱也要連同實作版本核對。

## 寫作與交件節點（2027 年）

- **1 月底｜整合初稿。** v3.4 已補版本對照、研究範圍、分組分析、效度限制與不依賴最終方法的圖稿，接續依研究進展核對主張。方法和結果保留批次與版本，沒有新驗收的項目不填入主表。
- **2～3 月｜持續核稿。** 隨實驗更新同協議對照與限制，保留每版數字的證據，另查同期相關工作。區分已曝光與未接觸的資料，避免將重複開發當成獨立確認。
- **4～5 月｜預估交件。** 依確定日期及格式更新文獻，重驗該次交件快照的分母、統計、摘要與圖表。最後一天仍可實驗；趕不及完成驗收的發現只記入研究紀錄，不替換已核對的結論。

## 後續更新規則

保留每批的原主候選與停止判定。每次納入新數字，新增一筆 E 編號、版本、資料範圍、對照、指標、分母、限制及可核對位置。先更新證據與機器可讀表，再改正文，最後改摘要。公開前重新檢查盲審要求；內部的 GitHub 連結不能直接帶入雙盲稿。
