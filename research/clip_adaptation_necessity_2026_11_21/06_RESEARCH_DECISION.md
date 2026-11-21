# 06 — RESEARCH_DECISION：是否需要訓練 CLIP？

日期：2026-11-21。依據：01（證據與瓶頸）、02（文獻）、03（訓練目標）、04（pilot）、05（對抗審查）、`tn1/TN1_RESULT.md`。

## 0. 判定

| 層次 | 判定 |
|---|---|
| **Training Necessity Decision** | 事前（TN-1）：**`INSUFFICIENT_EVIDENCE`**。依任務書 Gate 1 規則（找不到改權重才能解除的限制）→ **`TRAINING_NOT_JUSTIFIED`**。事後描述最接近 `SCORING_OR_GEOMETRY_BOTTLENECK`，短事件上另受雜訊／token 時間支持限制 |
| **Experimental Decision** | **`RECOMMEND_PIVOT`**。層內 adapter／LoRA 機制 `PRIOR_ART_SUBSUMED`（02）；三個訓練目標 `SIMPLE_BASELINE_SUBSUMED`／`TRAINING_OBJECTIVE_INVALID`／`PRIOR_ART_SUBSUMED`（03）；不執行 pilot（04） |

## 1. 八個問題

**1. 是否應該繼續 Frozen CLIP？**
只在它有獨立價值的地方繼續：長事件、情境異常、NAB／NASA／SMD 類資料。在 1–4 點事件上不應再優化凍結 CLIP：數值 16 點 kNN 對所有 CLIP 層級都不輸（TN-1），E-CAUSE 中 14 類有 13 類被數值方法勝過或打平。

**2. 是否有必要訓練 CLIP？**
沒有。conv1 是單射，訓練 patch projection 不會增加資訊；16 點的 token 時間支持由架構固定，訓練不能改；晚層損失可由凍結 B6 讀出取回；計分缺口只需凍結特徵之上的讀出。

**3. 如果需要，應調整哪個 block 或哪種表示？**
不需要。若 Owner 仍要做，唯一合理的位置是 B6 之後的單一殘差 adapter（04 的 A3），並且必須同時跑同容量的凍結 B6 讀出（A2）；預期 A2 ≥ A3。

**4. 最適合的訓練目標是什麼？**
三個候選都不成立（03）。時間局部性受 token 支持限制且凍結 B6 已提供；渲染一致性與短事件敏感度衝突；局部–情境相容只剩 G1A／G2／CLP-1 已否決的契約。

**5. 是否需要 Adapter 或 LoRA？**
不需要。文獻（AF-CLIP）顯示外接 adapter 不輸層內 LoRA；AA-CLIP 顯示層內 adapter 對設計敏感（非殘差版會崩潰）；VisionTS 顯示在時序影像上調 attention／MLP 會退步。

**6. 是否有方法層級的新穎性？**
沒有。層內適配強化局部性已有 AA-CLIP、MoECLIP、ACD-CLIP、AnomalyVFM；時序影像上的視覺端適配已有 VisionTS、TiViT、VETime、VisAnomReasoner；normal-only 的 patch 表徵學習已有 PaAno、ReConPatch。
完整的合取（凍結 CLIP 折線圖 token＋normal-only 層內適配＋OEWK＋短事件分層）未見單篇，但屬 (ii)＋(iii) 的組合移植。

**7. 什麼結果會使你停止 ViT4TS 主線？**
一個零 CLIP、低成本、事前封存的比較：在 ViT4TS 目前被認為有優勢的族群（E-READ DEV 的 NAB×5、MSL、SMAP），以**相同的 transductive 記憶契約**（同序列窗口、排除重疊、k = 3）把 OEWK 的 token 換成**數值子序列**（m ∈ {16, 60, 240}，原值與 z 正規化），量 VUS-PR 與 point AP。
**停止條件：** 若最佳數值臂在這些族群上與 OEWK 打平或更好（CI 下界 ≥ −0.01），ViT4TS 就沒有任何族群上的獨立價值，應停止 ViT4TS 主線。
**繼續條件：** 若 OEWK 在這些族群上 CI 下界 > +0.02 勝出，ViT4TS 的價值被限定為「長事件／情境」，論文主張就以此為範圍。
這個比較只做過一部分：
* **TELCO（Owner 提供的外部資料，12 條）：** 同一個排除重疊的 window-kNN 契約下，ViT token 勝過原始值 240 點窗口（`RAW_APk3_ovl`）+0.204 VUS（11/1；`ppm/telco/PPM_TELCO_RESULT.md`）。這是 ViT4TS 目前最強的「表示本身有價值」證據。
* **paper-11 的 11 組 benchmark：** 同一比較曾以 Q-B 提出（`PAPER11_THREE_TRACKS_SYNTHESIS.md` §5，固定比較臂 `RAW_APk3_ovl`），**未獲授權、未執行**。
* **合成資料：** E-CAUSE 比過子序列長度與事件長度匹配的數值 kNN（R_LONG：NK60R 0.705 > OEWK 0.649）。
* 尚未做過的是：在 paper-11 族群上，以**多個子序列長度**（m ∈ {16, 60, 240}）、同一 transductive 契約與 OEWK 比較。這就是第 7 題的停止檢驗，可視為 Q-B 的延伸。

**8. 若不訓練 CLIP，下一個最值得研究的替代方向是什麼？**
**「渲染時序的凍結視覺表徵何時勝過數值子序列方法」的界定研究**，以第 7 題的比較為第一步：
* 可否證：每個族群與事件長度都有明確的勝負預測；
* 成本低：0 次 CLIP 前向（重用 E-READ 已存的 OEWK 向量），只需 CPU 數值 kNN；
* 能形成論文貢獻：它把 E-READ（資訊在哪流失）、E-CAUSE（token 時間支持）、CLP-0／CLP-1（可解碼 ≠ 可分）、TN-1（瓶頸不在權重）與一個真實資料上的「交叉點」結合成一個完整、可檢驗的分析主張；
* 新穎性定位：分析型，不是方法型；這與 PR #77 以來 Reviewer 對論文標準的問題一致，仍需 Owner 決定是否接受。

## 2. 最終排序（研究價值由高到低）

| 排名 | 方向 | 判定 |
|---|---|---|
| 1 | ViT4TS vs 數值子序列 kNN 的同契約比較（第 7、8 題；Q-B 的延伸） | 建議下一步（需 Owner 授權；0 CLIP、CPU） |
| 2 | 分析章：E-READ＋E-CAUSE＋CLP＋TN-1 的瓶頸帳目 | 可直接撰寫 |
| 3 | 凍結 B6 讀出（`B6\|OEWK\|P`）作為長／短事件的範圍限定變體 | 已有證據，不需新實驗 |
| 4 | 凍結特徵之上的 normal-only 讀出（A2 型） | 只在第 1 項顯示 ViT4TS 有獨立價值後才考慮 |
| 5 | 層內 adapter／LoRA（A3 型） | `TRAINING_NOT_JUSTIFIED`、`PRIOR_ART_SUBSUMED`，不建議 |

## 3. 需要 Owner 決定的事

1. 是否接受 `TRAINING_NOT_JUSTIFIED`／`RECOMMEND_PIVOT`，不開 CLIP 訓練的 Issue。
2. 是否授權第 7 題的同契約數值比較（E-READ DEV 半部、0 CLIP、CPU；HOLD 不開）。
3. 論文是否以分析型貢獻為主軸。

## 4. 本次做了／沒做

* 做了：Gate 0 證據表；兩位子代理核實 2024–2026 文獻（約 55 篇，含官方程式靜態閱讀）；TN-1 資訊階梯（封存、一次 TECH_STOP 與修正、一次執行、一次事後附錄）。
* 沒做：任何 CLIP 訓練、GPU 使用、真實資料標籤讀取、新確認來源、修改封存結果、合併 PR。
* 偏離：TN-1 主分析負例設計缺陷（Addendum A 修正，POST-HOC）；E-CAUSE 生成器邊界錯誤（Amendment 1）；AWAD／TunCLIP／AULoRA 只讀到摘要；「SPIRAL」未能核實。
