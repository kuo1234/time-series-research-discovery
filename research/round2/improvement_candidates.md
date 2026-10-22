# Round 2：全部改良想法與淘汰理由

本輪多了一個判斷欄位「**D. 是否只是普通工程修改**」：如果審查者說這只是前處理或調參，我們能否清楚說明方法貢獻。
狀態分三種：`SHORTLIST`、`BACKUP`、`ELIMINATED`。改良效果目前一律是 `SPECULATIVE`，表格中的證據等級只指「限制本身」。

| ID | 原始方法 → 要改的單一機制 | 限制證據 | 可能收益 | 代價 | D. 是否只是工程修改 | 狀態 |
|---|---|---|---|---|---|---|
| **R2-1** | DUET → CCM 的通道關係度量：把「振幅頻譜的 Mahalanobis 距離」換成「可學習頻率權重的 magnitude-squared coherence（以 Welch 法在回看窗內估計）」 | 度量只看振幅、對稱：`DOCUMENTED`。「形狀相似 ≠ 耦合」：`PLAUSIBLE`（數學推論，並有 MixBench 與 2609.32187 的間接支持） | 在真正耦合的資料上選對來源通道；遮罩與真實因果圖的一致性提高 | 回看窗短時 coherence 估計變異大（單段估計恆等於 1，必須分段平均）；只抓線性耦合；仍無方向性 | **不是**。改的是核心模組的關係定義，從「相似」改為「可預測性」。依 Wiener 理論，coherence 等於另一通道在該頻率能線性解釋的變異比例，有明確的理論語意。參數量不增加 | **SHORTLIST #1** |
| **R2-2** | MS-FLOW → 路由容量：把「全資料集固定的 Top-K」換成「每個樣本、每個變量自適應的入度」（稀疏正規化加一個 null / 自身選項，並以正則項讓**平均**預算等於 K） | K 由資料集層級啟發式設定：`DOCUMENTED`（作者 Limitations G.3） | 免去逐資料集調 K；沒有耦合的變量少接收訊息，有耦合的多接收 | 多一個預算正則係數；訓練可能較不穩定；Top-K 本來就可能選到自己，所以「強迫接收」的效應可能不大（`PLAUSIBLE` 偏弱） | **有風險**。容易被說成「把超參數 K 改成學出來」。必須在實驗中證明它優於**逐資料集調到最好的固定 K**（含很小的 K），否則就只是調參替代品 | **SHORTLIST #2**（附條件） |
| R2-3 | MS-FLOW → 路由分數改為 lead-aware：以「來源過去 patch × 目標近期 patch」的最大滯後匹配分數取代平均狀態相似度 | `PLAUSIBLE`（time mixing 已部分帶入歷史，效應可能有限） | 在滯後耦合資料上選對來源 | 計算量乘上滯後候選數 | 不是工程修改，但與 LIFT、MillGNN、VCformer、TimeFilter 的 lead-lag / 時空邊概念高度重疊，容易被視為拼接 | ELIMINATED（與 R2-1 同主題，且重疊更高） |
| R2-4 | AxonAD → 預測器的歷史輸入：以「異常分數門控的遮罩 token」取代可疑時間步的嵌入，降低持續型異常被吸收 | 「只用 query 分支時 PA-F1 高、AUC-PR 低」：`DOCUMENTED`；吸收解釋：`PLAUSIBLE` | 持續段內的 query 分數不衰減 | 以自身分數門控，有循環風險；遇到良性 regime 變化會持續誤報 | 不是工程修改，但概念上與第一輪被暫緩的 C3（context masking）相同 | BACKUP（Reviewer 已暫緩 C3，不主推） |
| R2-5 | AxonAD → 分數融合：從等權 robust-z 相加改為逐 head 校準或聯合密度融合 | 相加只在 8/20 條優於最佳單一分數：`DOCUMENTED` | 減少某一分支主導融合結果 | 幾乎沒有 | **是**，屬後處理 | ELIMINATED |
| R2-6 | TimeSqueeze → 把固定閾值的 patch 邊界改為端到端學習的邊界 | `DOCUMENTED`（作者自承並建議此方向） | 可能有更好的壓縮與準確度取捨 | 需要約 50B 時間步預訓練；沒有官方程式碼 | 不是，但作者已點名此方向，很可能被搶先 | ELIMINATED（資源與可重現性不足） |
| R2-7 | iTransformer 類 → 依 horizon 決定來源通道 | 2609.32187 的神經模型結果只贏 11/20、平均 0.208%：`DOCUMENTED` | 小 | — | — | ELIMINATED（已有負面證據） |
| R2-8 | Matrix-profile 類 TSAD（MMPAD）→ 參考集或 k-NN discord 以處理重複異常 | `DOCUMENTED`（作者分析） | 改善多異常子集 | — | 有成熟解法（top-k discord、AB-join），新穎性低 | ELIMINATED |
| R2-9 | CPiRi（ICLR 2026）→ 空間模組 | 未深入 | — | — | — | ELIMINATED（未找到官方程式碼，本輪不投入） |

## 補充說明

1. R2-1 與 R2-3 都處理「選到的通道是否真的有用」，但改法不同：
   - R2-1 改的是**關係度量本身**，從相似度換成可預測性，對時間延遲天然穩健；
   - R2-3 則是另外加入顯式的滯後搜尋。
   - R2-3 與 lead-lag 文獻重疊較多，所以只保留 R2-1。
2. R2-2 與 R2-1 不同：R2-2 改的是「**要接收多少**訊息」，R2-1 改的是「**跟誰**連接」。兩者可分別成題，Reviewer 可擇一。
3. 本輪 TSAD 方向沒有找到通過「非工程修改」與「低重疊」兩個條件的候選，所以 TSAD 標記為 `NEEDS_MORE_SEARCH`。AxonAD 的分析（target query 只是單步投影）仍值得記錄，見 [method_analysis.md](method_analysis.md)。
