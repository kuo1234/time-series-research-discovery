# 可整合文獻與選擇依據

查核日期：2026-10-25。目標：提出更有效的新方法；不把失敗分析作為論文主線。本表為本輪定向搜尋，不宣稱已窮盡先行研究。論文效果是作者報告，不是本repo重現結果。

| 論文／狀態 | 已查核的主要技術 | 可以借用的優點 | 本設計如何使用／不使用 |
|---|---|---|---|
| [NCAD, IJCAI 2022](https://ijcai.org/proceedings/2022/394)；[arXiv](https://arxiv.org/abs/2107.07702) | context與suspect子窗表示、注入合成異常訓練判別 | 讓異常性相對於周圍正常行為定義，兼容單／多變量 | 借用context/suspect分離；模擬改成明確的中心外檢索，不複製其神經分類器 |
| [TFAD, CIKM 2022](https://arxiv.org/abs/2210.09693)；[全文](https://arxiv.org/html/2210.09693v1) | context拆窗、時域／頻域雙分支、分解與augmentation | 對數值尖峰與季節／形狀異常提供不同證據 | 使用時域＋FFT band描述子代理；未重現其TCN、HP分解或訓練，且NCAD＋time-frequency本身已被TFAD覆蓋 |
| [Contextual Matrix Profile, EAAI 2020](https://doi.org/10.1016/j.engappai.2020.103487)；[作者存檔](https://biblio.ugent.be/publication/8660952) | 保留時間區域間的subsequence匹配距離，避免只剩一個全域匹配 | 比單一最近鄰保留更多時間關係 | 檢索多個context對應參考；不是CMP完整距離矩陣重現，也不是自動語意regime辨識 |
| [G-CMP, BMVC 2022](https://arxiv.org/html/2211.16122) | CMP距離建立時間星狀圖，以圖表示比較脈絡 | 整合跨感測／跨時間關係 | 作關係建模對照。第一版不加入GNN，避免未證必要的訓練成本 |
| [PatchCore, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.html) | 正常patch memory、中層特徵、代表性coreset與近鄰比對 | 用正常參考而非假設異常形狀，控制記憶量 | 借用正常bank設計原則；模擬用固定stride bank，沒有實作coreset，不能宣稱其效率收益 |
| [Conformal k-NN, PMLR 2017](https://proceedings.mlr.press/v60/ishimtsev17a.html) | 數值近鄰與conformal異常分數，含Yahoo/NAB實驗 | 正常參考與異常分數校準的可行基線 | 模擬只作獨立正常calibration右尾排名；不是該演算法的完整重現 |
| [SPCI, ICML 2023](https://proceedings.mlr.press/v202/xu23r.html) | 依序列相依性預測下一個nonconformity score之條件分位數 | 時序校準不宜直接套任意exchangeability保證 | 正式串流版候選；目前offline經驗tail不宣稱SPCI或finite-sample FPR保證 |
| [DCdetector, KDD 2023](https://arxiv.org/abs/2306.10347) | 多尺度dual attention、對比式表示 | 避免只靠重建誤差，跨尺度表示 | 作未來encoder替換／比較，不與第一輪所有元件同時堆疊 |
| [CATCH, ICLR 2025](https://arxiv.org/abs/2410.12261)；[正式論文](https://proceedings.iclr.cc/paper_files/paper/2025/file/2b25c39788e5cf11d3541de433ebf4c0-Paper-Conference.pdf) | 頻率band patch、patch-wise channel mask與channel fusion | 頻率細節、抑制不相關通道 | 第一版單變量只借用頻帶動機；不能把FFT band統計稱為CATCH實作。多變量擴充才考慮channel mask |
| [Anlu, 2026-10-05 preprint](https://arxiv.org/abs/2610.06180)；[PDF](https://arxiv.org/pdf/2610.06180) | 同query配不同正常reference／不同標籤的counterfactual supervision；frozen TSFM加resampler與零初始化adapter | 強迫模型利用reference，而不靠query捷徑 | 直接先行技術。設計中的reference交換測試受其啟發，不宣稱首創；未下載模型或重現其分數 |
| [TimeRCD](https://arxiv.org/abs/2509.21190) | synthetic預訓練、相對context discrepancy | 表示從周圍推定正常性的重要先例 | arXiv目前明列withdrawn（查核v5頁面），保留為技術歷史／重疊提示，不作已接受成果或主要效果依據 |

## 搜尋後的整合選擇

**主候選 A：中心外脈絡檢索＋多尺度時頻中心差異＋獨立局部證據＋正常校準。** 每個元件都有用途：context決定應比較誰；時頻描述子衡量比對差異；局部支線保留單點定位；calibration處理不同尺度分數與誤報比較。第一輪不用額外神經網路，先檢查整合有無效益。

**候選 B：頻率patch／channel mask＋局部時間分支。** 較適合多變量，對本輪單變量問題先不增加通道模組。正式比較應含TFAD，不能只比舊CLIP。

**候選 C：學習式reference-conditioned encoder＋counterfactual訓練。** Anlu與NCAD／TFAD有很強重疊。只有在A的檢索訊號存在但描述子不足時，才值得以小型TCN做受控升級，而非直接採用大模型。

## 對論文貢獻的要求

允許借用並整合既有技術；但「結合A＋B」本身還不是已證實的新穎性。可研究的貢獻需要具體化為：以固定reference成本同時改善點與區段異常，並展示context選擇、時頻證據與融合各自帶來可重現收益。必須與NCAD、TFAD、global kNN／CMP和簡單融合比較；若只是TFAD的小幅重寫，應承認重疊，另找可量測的差異。

Anlu以正常reference決定異常語意；我們的候選以query中心外的脈絡自動選正常reference子集，並保留獨立數值定位。這是可比較的工程差異，尚未證明是文獻缺口或有效改進。新的干淨正常reference假設也必須與原ViT4TS自參考設定分開報告。

## 補充檢索：正常記憶與漂移

- [MEMTO, NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/b4c898eb1fb556b8d871fbe9ead92256-Abstract.html)：gated memory、K-means初始化的兩階段訓練，並以輸入／latent雙空間偏差評分。可借用「不同表示的異常證據不能只看重建誤差」與受控memory；本輪沒有重現或加入此訓練流程。
- [SAND, PVLDB 2021](https://www.vldb.org/pvldb/vol14/p1717-boniol.pdf)：以正常subsequence模型計算距離，依出現頻率與時間更新pattern、適應漂移。未見狀態／漂移若在模擬造成高誤報，正式方案要與SAND比較，而非只增加threshold；本輪bank凍結，沒有實作SAND更新。

## 校準與頻域代理的精度限制

經驗tail是非嚴格單調映射，有有限樣本量化與ties，因此可能改變AP；它不能憑空新增可分辨資訊，不能將AP差全部解讀成表示改善。三個粗FFT band也不保證解析週期32／64的差異。模擬只測這個固定代理，不把失敗或成功外推成所有頻域encoder的結論。


## 第三輪審查補充（2026-10-25，primary sources）

- [NPSR官方repo](https://github.com/andrewlai61616/NPSR)與[作者論文](https://arxiv.org/abs/2310.15416)：NeurIPS2023，point-based與sequence-based重建配合nominality-conditioned scoring。已核對官方README；本repo沒有下載、訓練或重現其效能。
- [CGAD官方IEEE記錄](https://ieeexplore.ieee.org/abstract/document/11660348/)，IEEE Transactions on Big Data Early Access，publication2026-08-19，DOI10.1109/TBDATA.2026.3725866。摘要描述window-level contrastive、point-level reconstruction、TCE壓縮／展開、global reference center／quadruplet loss及Huber-NLL；直接網頁受限，資訊由官方IEEE search metadata/abstract核對，非全文或程式審計。
- 因此「point/sequence雙分支」或「條件融合」不是本候選可排他宣稱的貢獻。範圍只限待驗證的fixed expert＋zero-training local-prominence score fusion＋matched total alarm budget之必要性／成本收益；需要和同資訊簡單替代及上述先例區分。沒有新穎性或效能已成立的宣稱。
