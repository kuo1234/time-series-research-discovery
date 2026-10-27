# Time-Series Research Discovery — 持續研究總覽

> **更新：2026-10-27 · ACTIVE RESEARCH**。本 Repository 不是已結束的論文題目歸檔；已整合 O1–GX 的重現、實驗程式、負結果及後續可驗證假說。**特定方案的 STOP／REFRAME 不等於整個時序異常偵測或影像異常偵測研究方向終止**。保存歷史證據是為了讓下一個假說更可信，而不是限制進一步研究。
>
> **Issue #20：ViT4TS／VLM4TS 持續研究主線** → [O1 研究 README](research/vlm4ts_o1_temporal_scale/README.md) ／ [完整研究技術手冊](research/vlm4ts_o1_temporal_scale/O1_TECHNICAL_REVIEW_2026-10-26.md) ／ [Issue #20](https://github.com/kuo1234/time-series-research-discovery/issues/20)。已將相依 PR **#21（Phase R/G1–G2/H3–H5）、#28（S1）、#29（S2）、#36（GX）** 全數合併至 `main`。GX 技術與資料索引：[GX 幾何研究目錄](research/vlm4ts_o1_temporal_scale/gx_geometry/README.md) ／ [3×3 Query×Memory 真實結果](research/vlm4ts_o1_temporal_scale/gx_geometry/GX_P2_MATCHED_MEMORY_SUMMARY.md)。
>
> **目前最明確的研究問題**：frozen vision anomaly scoring 的正常參考庫（Normal Memory）及輸入幾何不一致時，分數／排序不穩定；跨資料集的固定時間窗口效益差異；能否設計比普通 matched preprocessing／normal coreset／transform augmentation 更有效的新機制。**Image Anomaly Detection 轉移是開放研究假說，尚無工業影像資料上的改善結果**。
>
> **已完成不等於已成功的具體例子**：G1 A3 的 w28 AUPRC +0.2451、NAB Art −0.0984／AdEx −0.1633；H5 特定重查政策 `H5_NO_INCREMENT (PRELABEL)`；GX 198 真實 image forwards、144 scorer pairs、source parity0，僅支持 rendering/reference score sensitivity，**未使用 GT 判斷 AP/F1**。所有原試驗的 SHA、程式、claim 和決策仍保持可追溯。
>
> 其他研究軸與更早版本請見 [研究狀態索引](research/RESEARCH_STATUS_2026-10-24.md) 與下方各輪歷史提案；它們不限制之後改善單一既有方法、選擇不同 Backbone 或轉向原生圖像 AD 的可能性。

---

## 先前研究輪次（歷史快照）

> **目前狀態（2026-10-24）：研究探索紀錄已整合至 main。** 下方「第一輪」與 Round 2/3 的候選排名及「沒有執行實驗」敘述僅代表當時的歷史快照，**已非整個 Repository 的現況**。已完成多項 CPU/GPU 小型驗證，亦保留不成立、協定無效、執行阻擋與 STOP 的完整紀錄；Merge **不是研究通過**。詳見 [最新研究狀態與 PR/Issue 歸檔索引](research/RESEARCH_STATUS_2026-10-24.md)。
>
> **最新研究方案：** [Umbrella #15](https://github.com/kuo1234/time-series-research-discovery/issues/15)；[#16 時間對齊評分](https://github.com/kuo1234/time-series-research-discovery/issues/16)、[#17 自適應編碼](https://github.com/kuo1234/time-series-research-discovery/issues/17)、[#18 可訓練 Adapter／LoRA](https://github.com/kuo1234/time-series-research-discovery/issues/18)。**Frozen 不是必要限制**。詳見[研究方案自審與競品比較](research/next_direction/2026-10-24-research-options.md)。原 Joint P2 結果仍為 `P2_RECOVERY_STOP_UNPROMISING`，不重跑舊實驗。

---


> 本 Repository 是「Research Discovery」階段的研究文件。
> 本輪只做文獻、程式碼與資料集查核，以及最小實驗的**設計**。
> **沒有執行任何實驗、沒有訓練模型、沒有下載大型資料。** 文件中所有「預期改善」都是待驗證的假說，不是實驗結果。

- 查核日期：2026-10-21（文獻涵蓋至 arXiv 2610.xxxxx，即 2026 年 10 月中旬）
- 目標：挑選一個有公開實作的既有方法，找出一個值得改善的機制，提出**單一**改良，並能用公開資料公平驗證。
- 新穎性審查、反向質疑與最終方向決策交由 Reviewer。本文件只提供有來源依據的候選與初步構想。

## 一、結論摘要

先調查 8 個研究方向，列出 13 個候選（見 [research/candidates.md](research/candidates.md)）。
最後保留 2 個主推候選與 1 個附條件備選。**本輪沒有判定 `NO_GO`。**

| 排序 | 原始方法 | 要改的單一機制 | 問題證據等級 | 主要資料 | 近期重疊風險 |
|---|---|---|---|---|---|
| **1** | Chronos-2（2025，zero-shot 多變量預測模型） | 輸入表示：可用性故障（stuck sensor、資料中斷）被 forward-fill 成平線後，模型把它當成真實觀測。改為以「重複值連續段」偵測，轉成缺值，交給模型原生的 missing mask | 失效現象 `DOCUMENTED`；成因 `PLAUSIBLE`；改良效果 `SPECULATIVE` | SensorFault-Bench 的 ETTh1、Traffic（失效最明顯），延伸至 Beijing Air、Penmanshiel WT08 | 中（最接近：GITCO） |
| **2** | SPOT / DSPOT（KDD 2017，串流 EVT 門檻） | 門檻更新規則：peak set 收進所有超越點，序列相依的分數會成串進入。改為只收「叢集最大值」（declustered peak update） | 原論文承諾與自身例子 `DOCUMENTED`；成因 `PLAUSIBLE`；改良效果 `SPECULATIVE` | TSB-AD-U / TSB-AD-M（含 SMD） | 低至中（EVT 統計的標準技巧，尚未找到 TSAD 中的直接套用） |
| 3（備選） | TSFM 預測殘差式異常偵測（TSB-AD 內建 Chronos / TimesFM detector；Uray et al. 2026 的設定） | context 管理：持續型異常進入 context 後被模型「學會」而分數下降。改為依分數把可疑點以缺值遮罩 | 失效現象 `DOCUMENTED`；改良效果 `SPECULATIVE` | TSB-AD-M、SWaT | **高**（GITCO、NCL、Anlu、TimeRCD 等） |

推薦順序是 1 > 2 > 3。三者的共同點是：**不改模型架構、不需要重新預訓練**，只改既有方法中一個設計不佳的流程，因此計算成本低。

## 二、各題要回答的實務問題

1. **候選 1**：工業或 CPS 資料管線常用 hold-last-value 處理中斷，感測器卡住時也會輸出重複值。若 zero-shot 預測模型把這類平線當成真實動態，預測就會在沒有任何警示的情況下變差。本題要確認，能否只在推論前做一個零訓練成本的轉換，就讓模型使用它原本就有的缺值處理能力。
2. **候選 2**：維運人員需要的是「每週誤報幾次」這類告警預算，而不是每點的超越機率。SPOT 宣稱只靠 risk `q` 就能控制誤報數量。但異常分數高度自相關時，這個承諾可能不成立，門檻也可能在異常事件後被抬高。
3. **候選 3**：zero-shot TSFM 已被拿來做監控，但持續型異常會讓預測誤差變低，也就是偵測器「自己適應了故障」。

## 三、檔案索引

| 檔案 | 內容 |
|---|---|
| [research/landscape.md](research/landscape.md) | 8 個方向的研究版圖、擁擠程度與判斷 |
| [research/candidates.md](research/candidates.md) | 13 個候選與保留或淘汰的理由 |
| [research/literature.md](research/literature.md) | 各候選的原始論文、問題證據與最直接的研究重疊 |
| [research/datasets.md](research/datasets.md) | 可用資料、官方來源、授權，以及資料能否真正驗證問題 |
| [research/shortlist.md](research/shortlist.md) | 3 個候選的 A–E 項（原始方法、具體問題、改良、資源、重疊） |
| [research/experiment_proposals.md](research/experiment_proposals.md) | 各候選的最小可行實驗、對照組、停止規則與計算估計 |
| [references/bibliography.md](references/bibliography.md) | 可核實的來源清單，並標註核對深度 |

## 四、標記慣例

- `DOCUMENTED`：原論文、官方程式或官方公開 artifact 有直接證據。
- `PLAUSIBLE`：有間接證據或理論支持，但未被直接驗證。
- `SPECULATIVE`：我們提出的假說，目前沒有直接證據。
- 文獻核對深度（見 bibliography）：`[FT]` 全文以關鍵段落閱讀；`[ABS]` 只讀摘要或索引摘要；`[CODE]` 已檢查官方程式碼或 artifact；`[META]` 只核對書目資料。

## 五、目前尚未證實的關鍵事項

1. 候選 1：Chronos-2 的退化主要來自尺度統計被平線污染，還是來自 group attention 把故障通道傳到其他通道，尚未區分。缺值遮罩是否優於簡單內插，也尚未驗證。
2. 候選 1：真實現場的 stuck sensor 不一定輸出「完全相同」的值，例如有量化噪聲，或 historian 會重新取樣。重複值偵測的適用範圍待確認。
3. 候選 2：SPOT 門檻被叢集抬高的幅度有多大、是否大到影響偵測，完全未量測。「凍結門檻」這種更簡單的作法可能已經足夠。
4. 候選 3：最接近的 2026 年工作（NCL、Anlu、GITCO）只讀到摘要層級，重疊程度未定。
5. 本輪沒有深入掃描 compression、representation learning、classification 等方向，見 landscape 的「未涵蓋」一節。

## Round 2 更新（2026-10-22）

Reviewer 對第一輪的決定：C1 不作主線（偏前處理）；C2 有條件保留；C3 暫緩。
Round 2 改為從近期方法論文出發，文件都放在 `research/round2/`，第一輪文件維持原樣。

| 排序 | 原始方法 | 只改的機制 | 狀態 |
|---|---|---|---|
| 1 | DUET（KDD 2025） | Channel Clustering Module 的通道關係度量：從振幅頻譜距離改為頻譜 coherence | 推薦 |
| 2 | MS-FLOW（ICML 2026） | 路由容量：從資料集固定 Top-K 改為狀態自適應入度（平均預算相同） | 附條件 |
| — | TSAD 方向 | — | `NEEDS_MORE_SEARCH` |

檔案：
- [research/round2/recent_papers.md](research/round2/recent_papers.md)
- [research/round2/method_analysis.md](research/round2/method_analysis.md)
- [research/round2/improvement_candidates.md](research/round2/improvement_candidates.md)
- [research/round2/dataset_feasibility.md](research/round2/dataset_feasibility.md)
- [research/round2/shortlist.md](research/round2/shortlist.md)
- [research/round2/experiment_design.md](research/round2/experiment_design.md)

## 六、本輪授權範圍

本輪只做公開論文、GitHub 與公開資料集的查核，以及文件撰寫。沒有使用付費 API、GPU、大型下載或模型訓練，也沒有修改其他研究 Repo。
