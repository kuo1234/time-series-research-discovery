# B. 問題與機會探索（從未解問題出發）

> 依據：證據地圖（A）、獨立探索備忘（`appendix/discovery_memo.md`）、2024–2026 先例盤點（`appendix/prior_art_memo.md`、`prior_art_matrix.csv` 86 列、`external_anchors.csv`）與 EVAL-ART-0。先例盤點非窮盡（alphaXiv 2 次、Exa 約 9 次查詢，另有 arXiv／OpenAlex／web；19 列只以元資料驗證、約 20 篇 2026 預印本只讀摘要），凡「未找到先例」皆指有界檢索。

## 1. 從失效情境出發

| 情境 | 現況 | 是否值得投入 |
|---|---|---|
| F1 點／極短異常（Yahoo 型） | 預測殘差型 TSFM 主導（TSB-AD-U YAHOO：TimesFM 0.813、Chronos 0.795；VETime 報告 ViT4TS 31.63）；視覺缺陷的機制在合成 fixture 上已歸因到 token 時間跨度（M2）；修補（tiling、事件長度匹配）有先例且 E-CAUSE 已判 `NOVELTY_INSUFFICIENT`，長度匹配的數值 kNN 在 14 類中 13 類勝或不輸 | **否**（已理解、無新穎空間） |
| F2 長／脈絡異常（NAB／NASA／SMD 型） | 視覺管線被認為有價值的地方；但 NAB 部分是寬標註窗產物（A2–A4）；NASA、SMD、E-EXPAND X 仍有描述性正訊號，卻從未對最強的記憶式數值打分器比較 | 是，但以輕量控制處理：這是唯一還有「表徵是否有獨立價值」實質不確定性的地方 → **C1-min**（降級，見 §3） |
| F3 評估有效性 | 標註慣例、指標家族、平手規則、匯總權重都曾決定正負號（A2–A9）；搜尋範圍內沒有論文以同序列做「指標家族 × 標註寬度」拆解（先例判定 PARTIAL 偏 OPEN） | **是**：論文章節，大部分證據已在手 → **C2** |
| F4 部署（因果／線上） | 所有勝利都是離線轉導（整序列正規化、未來窗口當記憶）；與因果的 DIFF／Chronos 並列時資訊資格不對等 | 作為 C1 的必要控制軸；單獨成題價值低（數值上 DAMP 已是 past-only 先例） |
| F5 無標籤 regime 路由 | E-HYB 只有 dataset-identity router 處處獲勝；H-DIL 被來源混淆；#79 D6 低於隨機；TS-Router（arXiv 2610.00978）已把框架做成方法 | **否（NO-GO）** |
| F6 原生數值方法主線 | MMPAD、TimeRep、THEMIS、CHARM_ZS、Syntropic、Time-RCD 已佔位；repo 沒有原生專屬機制 | **否作為方法；是作為基線套件** |

## 2. 候選研究問題與先例碰撞

| 候選 | 問題 | 最近先例 | 碰撞 | 本輪判斷 |
|---|---|---|---|---|
| A 記憶協定（敘事 A） | OEWK 相對 ViT4TS 的有出處改進：在哪些族群、哪些標註慣例下成立？ | MuSc、MP 排除區、MMPAD | 作為方法 COLLIDES；作為「對 ViT4TS 的有出處適配＋範圍化主張」符合 Issue #52 標準 | **論文主軸之一**（證據大致在手） |
| C2 評估條件分解 | 本專案的正負號有多少由標註慣例（NAB 專屬）、事件長度≡來源、指標家族、平手規則與匯總權重決定？ | NAB 構造（1510.03336）、Wu & Keogh（2009.13807）、TSB-AD、PATE／VUS、VisualTimeAnomaly | PARTIAL 偏 OPEN（同序列雙向拆解未見） | **論文主軸之二**（EVAL-ART-0 已完成 NAB 部分；「標註慣例」只寫成 NAB 專屬發現） |
| C1-min 配對簡單替代 | 在已存向量上，候選池匹配的局部原始值 kNN（225 位置）、窗口統計 kNN、固定 running-max 後處理，能否追上 FP／INC？ | MMPAD、Syntropic 的 WSK 成分（使用乾淨前綴；此處只借概念，不用其名）、PAI | 數值臂本身是先例；價值在排除替代解釋 | **輕量控制**（Issue #52 要求的 matched simple alternatives） |
| ~~C1 完整表徵歸因（含 TSFM 編碼器、past-only 軸、新指標家族）~~ | — | TimeRep、THEMIS、CHARM_ZS | COLLIDES | **撤回**：門檻不可達、灰區無動作、兩個可達結果都收斂到同一篇論文（反方審查 FATAL #1） |
| C3 OEWK 的 past-only 版本 | 因果資訊資格下 OEWK 是否存活？ | DAMP（左 MP） | 數值 COLLIDES；token 記憶庫 PARTIAL | 折入 C1 作為控制軸 |
| C4 #73 跨尺度一致性殘差 | L/M/P 尺度間的條件關係違反是否攜帶異常訊號？ | CrossAD／CSCAD（Issue #73 留言） | 未查證 | 不列入：SCALE-P0 顯示單尺度與融合權重都沒有槓桿，跨尺度關係的先驗弱，且仍是 ViT4TS 內部改造 |
| C5 #75 抗污染線上記憶 | 漂移適應 vs 重複異常拒收 | SoftPatch、TimeRep 測試時自適應 | PARTIAL | 不列入：需要因果記憶基礎設施與漂移標註，且 repo 沒有支持的前置證據；若 C1 證明表徵無獨立價值，這題應在數值記憶上做 |
| C6 振幅盲區 | cosine 記憶對振幅不敏感（PAI），繪圖的 min-max 正規化是否讓 CLIP 同樣盲？ | PAI（2606.08935） | PARTIAL | 折入 C1：窗口統計臂與「cosine vs 歐氏」是 C1 的一個對照 |

## 3. 排序的理由（反方審查後修訂）

1. **論文真正承重的主張是 OEWK 對 ViT4TS 的範圍化改進（敘事 A）**，在 Issue #52 的 owner 標準下（相對 ViT4TS 的可量測、可重現改進；新穎算子非前提；需對照 matched simple alternatives）已大致足夠：UCR 封存 +0.2901、TELCO 外部 12/12 +0.2874、paper-11 NASA +0.10；須揭露 WSD 不確定、Yahoo 無增益、NAB 增益對標註慣例敏感、UCR 上對 MP 不穩。`main` 的 `research/paper/REVIEW_DECISION.md` §3 也已判 `GO_WITH_SCOPED_CLAIMS`。
2. **C2 是本輪最接近實質貢獻的部分**：NAB 寬窗是可由原始碼驗證的構造事實，且 EVAL-ART-0 已證明它能改變本專案的結論方向；搜尋範圍內沒有同序列的雙向拆解先例。
3. **C1-min 只為了排除一個替代解釋**（「視覺增量只是候選池或窗口統計」），全部 CPU、分鐘級、已存向量、標 EXPL；結論以估計式報告，事前寫明灰區動作。
4. **原 C1 被撤回**：反方指出門檻（−0.01／+0.02、多臂 × 多家族 × 多族群連言）比可達 CI 半寬（約 0.06–0.07）窄 3–7 倍，最可能落入灰區；而 TSFM 臂與 TimeRep／THEMIS 碰撞、有預訓練污染、成本最高。這個批評成立。

## 4. 為什麼不押注其他方向

- 方法型 ViT4TS 改造：停止的理由是**資料瓶頸（無乾淨未讀來源）＋先例碰撞＋已封存的負結果**，不是「每個假說都已被否證」。仍未被否證、但本輪不建議追的：淺層局部資訊的可部署利用、soft context-conditioned retrieval（#72）、跨尺度一致性殘差（#73）、時間粒度×事件長度的真實資料因果（#74）、因果／抗污染線上記憶（#75）。
- 原生新方法：先例密集，repo 沒有能區分先例的機制；即使 C1-min 顯示數值臂追平，論文仍是分析型，而不是改做一個新的數值偵測器。
- 新資料來源：唯一的候選只有 9 個 domain 群集。**不用於 CLIP−數值的比較**；若 owner 決定使用，只用於論文承重的 OEWK−M0 單一預命名確認，且先做 9 群集的功效算術，功效不足就保留不用（採納反方審查 FATAL #2；也與探索備忘 §6「不要先花在 INC vs A240_RAW」一致）。
