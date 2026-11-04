# D4 — THESIS_OUTLINE_AND_POSITIONING（Paper-P0，Issue #58）

> 基準：main d75623c；PR #55 head 0997d52；PR #57 head 75afb72。Issue #58 的 owner 政策：可接受「目標特定的大贏小輸」；可採用已知方法的改造與組合，但須清楚標出來源；允許有界訓練；科學有效性問題仍會阻擋主張。
> 兩條敘事都只主張 **Stage 1（ViT4TS）**，Stage 2 只作限制與附錄（D2 G-g）。

## 敘事 A（預設推薦）：OEWK 記憶聚合作為範圍明確的方法改進，加上泛化與失敗分析

**題目**
- 中：〈以順序統計量記憶聚合改進視覺式時間序列異常偵測：ViT4TS 的範圍內確認與失敗分析〉
- EN: *Order-Statistic Memory Aggregation for Vision-Based Time-Series Anomaly Detection: A Scoped Confirmation and Failure Analysis of ViT4TS*

**一句話貢獻：** 在 ViT4TS 中，把跨窗口的 median-reference 聚合換成「排除時間重疊的 k-th 近鄰」（OEWK）。在預先封存、與開發資料序列不重疊的 UCR 上，VUS-PR +0.290；本研究同時系統化地呈現這個改動在哪些 family 沒有增益（WSD、A3／A4），以及原因候選。

**研究問題**
- RQ1：在含異常、無標註的自建記憶中，ViT4TS 的 median 聚合是否是瓶頸？換成 order statistic 是否改善偵測？→ UCR 確認（C）；NAB（E）
- RQ2：沿固定路徑的算術拆解中，各部件（原型形式＋self-matching set／距離聚合／時間排除／k）各佔多少？是否跨 family 一致？（拆解不是隔離的因果比例）→ P51 軸分解、RXF、S1／S2（E／A）
- RQ3：在哪裡失敗？失敗是否可由事件重複數等性質預期？→ WSD、A3／A4 的 F1、合成 P1／MM-1 的重複異常邊界（E）
- RQ4（範圍界定）：其他看似合理的內部改動（mid-layer token、融合）是否帶來改進？→ E-LAYER Stage B `HARM`、E-HYB `NO_NONINFERIOR_CANDIDATE`（負面結果）

**章節與現有證據**

| 章 | 內容 | 現有證據（D1 列號） | 狀態 |
|---|---|---|---|
| 1 緒論 | 視覺式 TSAD、VLM4TS、研究問題 | — | — |
| 2 文獻 | VLM4TS、WinCLIP、MuSc、PatchCore、MP／DAMP、TSB-AD、MSAD | `appendix/prior_art_positioning.md` | 需補讀 MuSc §3 |
| 3 基準重現與評估 | Phase R、計數規則、FIXED idx 修正、VUS-PR 協定 | D1 #1、#2、§2.1 | C／REPRODUCTION |
| 4 方法：OEWK | median → k-th NN、重疊排除、k=3 事前固定、成本 | D1 #3–#5 | 設計已封存（P2 9bf7cd7） |
| 5 確認實驗 | P0 資格稽核 → P2 封存 → P3 UCR／WSD；**主表並列 k1**（UCR k1 0.5153 > k3 0.4826；主判定仍為預封存 k3） | D1 #5、#6 | UCR C；WSD INCONCLUSIVE |
| 6 機制與失敗分析 | 軸分解、RXF、k1／k3 反轉、合成邊界、指標不一致 | D1 #4、#7；MM-09 | E／A |
| 7 範圍外的改動（負面結果） | E-CTX-0（context 效應存在但無害）、E-LAYER B6 HARM、E-HYB 無非劣候選 | D1 #8–#12 | C（合成）／HARM／E／NOT_RUN |
| 8 討論與限制 | source-disjoint 缺口、SMD 標籤、Stage 2、成本、基準缺陷 | D2 全部 | — |
| 附錄 | Stage 2 小型複核（i38–i48）、完整證據表 | D1 #13、#14 | E |

**最小缺口（沒有新實驗也能寫，但必須在文中承認）：** G-a（UCR 來源）、G-f（k 反轉）、G-e（成本）、G-g（Stage 2）。
**最有價值的補強：** 在來源可追溯、從未讀過的**新 family** 上做一次 OEWK 封存確認。D5 §3.2 的 SMD 方案已降級為未成熟候選（≤ 5 台 machine-disjoint、同一 family、任務未定義），**目前不封存**；寫作不需等待它（R2 更正；原句指向 D5 §3.2 作為此補強的設計）。

## 敘事 B（備選）：視覺 vs 數值偵測器的適用性研究

**題目**
- 中：〈視覺式時間序列異常偵測何時有效？ViT4TS 與數值偵測器在多資料族上的對照與失效分析〉
- EN: *When Does Seeing Help? A Cross-Family Applicability Study of Vision-Based versus Numeric Time-Series Anomaly Detectors*

**研究問題**
- RQ1：在同一評估器下，ViT4TS 與簡單數值基線（DIFF、MP、POLY、SubPCA、Chronos、TimesFM）的排序如何隨 family 改變？
- RQ2：CLIP 預訓練特徵的貢獻有多大？→ E-ENC：CLIP − PIX +0.140（C）
- RQ3：能否不看標籤，逐序列決定用視覺或數值？→ E-HYB：否（已讀資料）；只有 dataset-identity router 能做到

**章節與證據：** 3 重現與評估器（Phase R、計數）；4 同 split 對照（E-CONFIRM、baseline audit、E-EXPAND、E-LAYER Stage B 描述）；5 編碼器對照（E-ENC、SYN-1、EA1）；6 label-free 選擇與融合（E-HYB）；7 Stage 2；8 限制。

**主要弱點：**
1. 核心結論「排序依 family 而變」是描述，因果無法識別（G-d）。
2. RQ3 的答案是負面的，且 Stage B 沒有執行（G-c）。
3. 與 MSAD／TSB-AutoAD／TSB-AD 的「簡單方法常勝」結論高度重疊，新意偏低。
4. 沒有一個封存的正向主張可以當主軸（E-ENC 是「CLIP 勝過自己的弱替代」，不是勝過數值基線）。

## 比較與建議

| 面向 | A（OEWK） | B（適用性） |
|---|---|---|
| 封存的正向主結果 | 有：UCR +0.2901（97.5% CI 下界 +0.2177） | 弱：E-ENC +0.140 只對 PIX |
| 符合「大贏小輸」政策 | 是（UCR／NAB 大贏；A3／A4 F1 小輸；沒有 VUS 顯著損失） | 不適用 |
| 新穎性風險 | 中：組件都有先例，貢獻在改造＋系統化驗證＋失敗分析 | 高：與 MSAD／TSB-AD 結論重疊 |
| 因果風險 | 中：機制依 family 不同 | 高：跨 family 歸因無法識別 |
| 可吸收負面結果 | 可（第 7 章） | 可（核心） |
| 不做新實驗能否完成 | 能，但外部效度只到「UCR 家族內」 | 能，但結論多為描述 |

**建議：A 為主軸**，把 B 的跨 family 對照放入 A 的第 8 章，作為「什麼時候該用視覺」的討論。

## 風險表

| # | 風險 | 影響 | 可能性 | 緩解 |
|---|---|---|---|---|
| R1 | 口試委員質疑「只是把 median 換成 k-NN」（新穎性） | 高 | 高 | 明確引用 MP／DAMP／MuSc／PatchCore／VLM4TS all-pairs；主張是「範圍內確認＋部件分解＋失敗邊界」，不主張新算子 |
| R2 | UCR 只有 sequence-disjoint（G-a） | 高 | 確定 | 標題與摘要寫「within-family」；補做一個 source-traceable 確認（D5 §3.2） |
| R3 | k 的選擇被質疑（UCR k1 更好） | 中 | 高 | 主結果固定 k=3（事前）；k1 當敏感度；列為開放問題 |
| R4 | 只有 Stage 1，題目卻是 VLM4TS | 中 | 中 | 題目寫 ViT4TS／視覺篩選；Stage 2 放附錄與限制 |
| R5 | 指標不一致（A3／A4 F1 小輸、WSD F1 大贏但 VUS 不確定） | 中 | 確定 | 同時報 VUS-PR 與固定 α F1；不挑指標 |
| R6 | 成本：all-pairs 為 O(n²)，峰值 29,187.7 MiB | 中 | 中 | 成本表；說明 M0 是論文為省記憶體而選的版本 |
| R7 | 資料集缺陷（Yahoo／NAB triviality） | 中 | 中 | 主確認在 UCR／WSD；限制章引用 Wu & Keogh |
| R8 | 多次 owner 授權而非 Reviewer PASS | 低–中 | 確定 | 方法章揭露所有 seal／amendment／授權時序 |
