# VLM 是否應加入 ViT4TS++：文獻、方法機會與轉向決策報告

**日期：2026-12-11（Asia/Taipei）**  
**專案快照：PR #104，b0522a0a6abee41103e9c46beebf2e28abf4c72f**  
**研究範圍：時間序列異常偵測為核心，另檢查預測、理解、語義、多變量、工具、蒸餾與線上部署的相鄰方向。**

本報告回答三個不同層次的問題：

1. VLM 是否可能改善現在的方法？
2. 改善是否真的需要 VLM，以及是否值得支付其成本？
3. 這種改善是否足以構成一篇有清楚創新的方法論文？

**證據標記。**「已核對」指提交文件、原始論文或作者程式可支持的內容；「本次驗證」指本次實際執行的小型程式檢查；「研究判斷／提案」指尚未執行、可被實驗否定的建議。文獻的效能數字均為作者報告，本次沒有重跑其模型。這是一份以決策為目的的範疇式文獻調查，涵蓋主要方法分支及直接競品，不宣稱窮盡所有論文或已完成新穎性保證。

---

## 0. 決策摘要

### 0.1 我的建議

**值得加入 VLM 做一個小型、可停止的方法分支；目前不建議把整個研究直接改成泛稱的「VLM4TS 優化」。**

最值得先測的研究問題是：

> **在凍結候選偵測器後，能否利用合適的補充證據降低自然資料的誤報，同時限制錯刪真事件與推論成本？在這個條件下，VLM 相對數值驗證器、文字 LLM 及既有工具方法，到底提供了多少增量？**

這個方向與你希望做「方法論文」相容。它不要求先把現有工作改成理論論文，也不需要等所有 token 機制問題都被修好；但是需要先證明自然任務的改善，再擴大模型與方法設計。

| 決策 | 建議 | 理由 |
|---|---|---|
| 是否研究 VLM？ | **是，進入有限 pilot** | 原專案的早期 G0 不是 VLM 第二階段的有效測試；仍有值得直接驗證的問題 |
| 是否立刻全面轉題？ | **否，先取得同資訊、同成本的增量證據** | 文獻已很擁擠；目前沒有本專案上的 VLM 自然任務收益 |
| 是否必須超越「刪誤報」才有價值？ | **不必** | 降低警報負擔本身有價值，前提是召回損失、絕對改善與成本可接受 |
| 是否只做一個 VLM 後處理就能成為主創新？ | **通常不足** | VLM4TS、Refining、Vista、RAAS 等已有直接先例 |
| 最適合現在的主候選 | **以事件召回為約束的證據選擇與警報驗證** | 可接現有候選與機制分析，且直接以自然錯誤為目標 |
| 哪個方向最可能增加新的判斷資訊？ | **真實作業語義／其他通道／未被觀察的歷史或原始訊號** | 能補足原局部表示沒有提供的內容，但必須有可用資料 |
| 何時做 LoRA、RL、蒸餾？ | **成本優先地先測 frozen 配置；有訊號再擴大** | 若失敗來自可修補的任務對齊，可另設小型適配試驗；蒸餾則先確認 teacher 有用 |
| VLM 沒有勝出時怎麼辦？ | **保留有效的取證、渲染或數值方法，撤回 VLM 專屬主張** | 方法價值不必綁在某個模型種類上 |

以上是研究判斷，並非已證實的方法效果。文獻依據見 §3；專案依據見 §1。

### 0.2 最重要的三個修正

**第一，原 VLM4TS 並非只能刪誤報。** 論文與公開 prompt 都允許新增漏報區間及細化邊界；你的觀察應修正成「原方法的主要定位與不少收益在於誤報驗證」，而非「它被定義成只能刪除」。[L01] [C01]

**第二，原專案的 G0 不能當成 VLM 已經失敗。** 所讀的 G0 報告只執行官方 ViT 第一階段，沒有第二階段 VLM；實驗本身又被判為協定無效。這個判定既不是 VLM 的正結果，也不是 VLM 的負結果。[P03]

**第三，近年的研究已經涵蓋多視圖、工具、代理、合成監督、蒸餾與主動查詢。** 因此本案應先鎖定一種具體自然錯誤與一個可檢驗的機制。把許多既有元件串在一起，不會自動形成新的研究貢獻。[L03] [L05] [L06] [L10] [L11] [L12] [L17] [L18] [L32]

---

## 1. 與目前專案的關係：哪些證據可以沿用？

### 1.1 以最新提交為準，保留方法論文目標

本次讀取 PR 最新資訊後固定在 b0522a0。Stage 6、Stage 7 日誌已記錄 Owner 不接受轉成理論型論文，主線維持 ViT4TS++ 的自然任務效能，並規劃 Phase 3 創新讀出。本報告據此評估方法方向，不把上一輪審查提出的論文定位當成不可變更的前提。[P01] [P02]

目前關鍵訊號是：

| 已提交工作 | 可使用的結論 | 不能據此推出 |
|---|---|---|
| GEO | 主要 x30 自然任務比較沒有建立改善；單路徑有傷害，另有指標與資料族差異 | 所有幾何修正都無效；VLM 必然能解決 |
| W2-Q | 人工探針的正常 ΔQ 明顯下降，但兩個自然 halo 主比較未通過；相對普通 head 的次要 point AP 有小幅改善 | 已經修復自然 halo；或所有自然任務完全沒有訊號 |
| P5 | 一整套訓練式讀出有開發增益，但 RR 特異增量未建立，停止判定保留 | 增益已被乾淨歸因於監督；或簡單換更大模型一定有效 |
| W3 | 所測預訓練視覺管線比 random/raw 更好；CLIP 對 DINO 的結論依指標而異 | 語言對齊是唯一來源；CLIP 的結果可以直接外推到聊天式 VLM |
| HEADROOM、W2-R、ALIGN、Stage 7 | 本次快照仍有待完成／待正式判定項目 | 可以自行補上正負結果來決定轉向 |

來源：Stage 6、Stage 7 日誌與 P5 報告。[P01] [P02] [P06] 本次沒有重新執行這些模型，也沒有把舊 R12 的數字重算當作本輪新實驗。

對研究策略的含義是：**現在值得換的是「直接優化哪種自然錯誤」的問題設定，而非先決定一定要換成哪種大模型。**

### 1.2 過去的 VLM 分支實際做到哪裡？

所讀的 experiments/vlm4ts_g0 資料顯示：

- G0 使用逐通道官方 ViT 分數，加上自訂候選 pooling／ranking。
- 分數的有效支援域、重疊視窗與事件邊界沒有完全隔離；局部單通道線索亦未排除。
- 唯一 gate 為 G0_PROTOCOL_INVALID。
- 沒有 VLM 第二階段推論。
- 後續 P0 已提出同候選、同證據的 numeric template／text LLM／multichannel VLM 比較，以及可核對解釋與拒答設計；它仍是設計，沒有因此變成已驗證成果。[P03] [P04] [P05]

因此，本次不是首次想到「多通道 VLM 解釋」或「證據檢查器」。新的價值應是：**結合 Stage 6 顯示的自然效用瓶頸與更新後文獻，重排這條未驗證分支的優先順序，先測偵測增量。**

### 1.3 現有資產可以怎樣沿用？

可沿用的不是「halo 必然是主要問題」這個假設，而是既有候選、跨來源分組、點分數、配對控制、參考污染診斷與錯誤追蹤能力。

- Q 路徑可以產生「局部看起來正常，但周圍強事件把分數拖高」的待驗證候選。
- R 路徑可以提示「相似不等於正常」的參考可靠度問題。
- x30／其他讀出不一致可以作便宜路由特徵，但它是否預測 VLM 的收益要重新驗證。
- source-group split、凍結與巢狀評估可以直接沿用。
- EDB 保留原用途與選擇契約；不能因新 VLM 想法就提前讀取標籤或把它當 prompt 開發集。[P01] [P02] [P07]

這些資產讓小型方法分支有合理起點；它們尚未證明 VLM 能利用這些線索。

---

## 2. 先釐清原 VLM4TS：收益、能力與實作限制

### 2.1 論文結果支持有條件增益

VLM4TS 以 ViT 候選搭配全序列圖交給 VLM 做驗證與細化。原論文主表的平均 contextual F1-max 為 0.612 → 0.659；Yahoo A3、A4 則分別由 0.614 → 0.497、0.565 → 0.474。這表示收益並不一致。主表的「相對其他最佳基線提升 24.6%」也不是「加入 VLM 相對 ViT 提升 24.6%」。該指標經門檻選取，不能當成固定部署點的精準定位效能。[L01]

這些結果值得用來提出假說，不能直接預測本專案在 TSB-AD、UCR 或 EDB 上的增量。

### 2.2 本次核對公開程式的四個發現

官方版本固定在 8ab8c16414eb2c1a861dfc3e76f458180035a879：

| 問題 | 所讀公開程式的行為 | 對新實驗的影響 |
|---|---|---|
| 是否只能保留／刪除原候選？ | prompt 允許新增；回傳區間沒有與原候選取交集 | 要分開「純驗證」與「自由新增／定位」契約 |
| 第一階段沒有候選會怎樣？ | detect 與 verify_intervals 都直接返回 | 完全漏掉的序列不會觸發 VLM；要另外測觸發政策 |
| 低信心區間是否刪除？ | confidence 寫入 severity；模型程式與 runner 未套用 confidence=1 排除 | 論文指定行為與 release 行為應分別記錄 |
| API 或解析失敗？ | 指定失敗路徑退回原 ViT 候選 | 必須記錄失敗與 fallback，不可當正常 VLM 判斷 |

這些是對固定公開程式的查核，不代表已取得原作者產生論文表格時的全部執行工件。[C01] [C02] 論文的低信心排除敘述見 [L01]。

### 2.3 本次驗證：評估器會受到重複區間影響

公開 evaluation/evaluate.py 將 TP 算成「預測區間與真實區間的重疊配對數」，不是唯一被命中的真事件數。[C03]

我抽取其原函式執行下列反例，沒有改動函式邏輯：

| 真實事件固定為 [10,20]、[50,60] | 函式回報 TP／FN | 函式回報 recall／F1 | 唯一真事件命中率 |
|---|---:|---:|---:|
| 只預測一次 [10,20] | 1／1 | 0.500／0.667 | 0.500 |
| 將同一個 [10,20] 重複十次 | 10／1 | 0.909／0.952 | 0.500 |
| 只預測一個過寬的 [0,100] | 2／0 | 1.000／1.000 | 1.000，但正常時間亦被大量標記 |

**本次驗證的含義**是：這個評估器不足以單獨支撐事件召回與邊界改善主張。它**不證明**原論文實驗實際出現這些反例，也不能據此宣稱其全部結果失效。

新研究應統一處理重複區間、事件配對、警報合併與定位；原版 metric 可保留作復現附表，主結果使用預先凍結的乾淨評估。

---

## 3. 文獻地圖：哪些方向已有直接競爭？

### 3.1 VLM、ViT 與 TS-LLM 必須分開

| 類型 | 典型做法 | 能支持的論點 |
|---|---|---|
| 視覺編碼器 | CLIP image encoder、DINO、visual MAE | 視覺表示可遷移；不代表推論時使用語言 |
| 數值＋圖像的訓練式融合 | MLLM4TS、VETime 類方法 | 多種表示或時間對齊可能有用；不一定在生成語言理由 |
| 看圖並回答的 VLM | VLM4TS、TAMA、VisAnomReasoner | 可驗證、定位、分類或說明；要測量判斷可靠度 |
| 時序編碼器＋LLM | ChatTS 等 | 語言模型讀取時序 modality；不是必然依賴圖像 |
| 工具／代理系統 | TimeART、TSAD-Agents、TimeRLM | 可能從數值工具與查詢策略得到收益；圖像分支需另作消融 |

這個區分避免把「預訓練視覺表示有效」誤寫成「VLM 語言推理已有效」。例如 MLLM4TS 的 TSAD 是數值與視覺分支的重建式任務；其 AD 消融中 CLIP 與 ResNet 為 0.349／0.348 VUS-PR，完整語言骨幹與單 attention 替代為 0.349／0.340。整套管線的收益不能只歸因於語言推理。[L08] VisionTS 則沒有語言模型，屬 forecasting 的視覺 MAE 方法。[L30]

### 3.2 直接相關的偵測、驗證與診斷研究

下表的「限制」指本案在使用其證據時需要注意的範圍，不是對整篇論文的否定。

| 工作 | 已有的核心內容 | 對本案的新穎性／證據限制 | 來源 |
|---|---|---|---|
| VLM4TS，AAAI 2026 | ViT 篩選、全圖驗證、新增與細化 | 純粹接 VLM、補漏或生成簡述都已有 | [L01] |
| Refining Time Series Anomaly Detectors using LLMs，2025 | 候選＋正常／預測參考圖的嚴格 filter | 正常參考與 FP filtering 不是新構想；小實驗有 GT-informed 設定 | [L02] |
| TAMA，2024 起 | 視覺化、正常 few-shot 參考、自我反思、分類／說明 | 一般 prompt、ICL、輔助線已有；主表 PA 與 raw 指標要分開 | [L03] |
| VisualTimeAnomaly／TSAD-Agents，WWW 2026 | 多粒度異常、模態與工具協作 | 主要受控／注入資料，不等於完整自然警報流 | [L04] |
| VisAnomReasoner，2026 | 解釋增廣資料、小 VLM LoRA、定位與說明 | 蒸餾／小模型微調已有；位置容差需另看 | [L05] |
| AnomSeer，ICML 2026 | 統計與頻域證據、時間序列 grounded RL | 「工具讓理由更可靠」已有直接訓練式先例 | [L06] |
| ViTs，2025 起 | 合成圖文資料、SFT＋RL、異常分類定位 | 大量合成監督與圖像長度適配不是空白方向 | [L07] |
| MLLM4TS，2025 起 | 數值／圖像時間對齊與通用任務學習 | 需對照普通融合、非語言視覺骨幹與小 head | [L08] |
| VETime，2026 | 可逆影像轉換、時間對齊、動態融合 | 「修復圖像與時間對齊」亦已有直接 TSAD 工作 | [L09] |
| Vista，2026-12-08 預印本 | 統計候選、結構化 claim、局部／跨通道驗證、batching | 泛 detect-then-verify 與低成本驗證高度重疊 | [L10] |
| TRACE，2026-12-07 預印本 | 聯合多變量圖、正常參考、VLM 責任變量排名 | 跨通道解釋不是空白；責任排名不等於因果發現 | [L11] |
| TimeRLM，作者實作 | 外部原始訊號、遞迴數值／圖像查詢、預算 | 主動 zoom、工具與成本約束已有；headline 是文字 RLM | [L12] |
| SAGE，2026 | 多種專家分析、數值／圖像證據整合、診斷 | 多代理不是新意，須比較同證據與同成本 | [L17] |
| RAAS，2026-11 預印本 | 結構化證據、機制假說、小 LLM reranking、分數融合 | 「推理重排＋證據 ID＋校準」也有直接近鄰 | [L32] |

其中 Vista、TRACE、RAAS 是很新的預印本；本報告依可讀的一手內容定位其方法，沒有把預印本自述當作已獨立確認的效果。

### 3.3 三個最接近本次提案的競品

**Vista 已把低成本候選與局部證據驗證做得很完整。** 它包含統計 detector bank、typed claims、數值與跨通道摘要、圖像版、邊界修正與批次呼叫。因此「用便宜 detector 找候選，再請 VLM 看附近圖」不足以區分本案。其局部上下文採固定 padding；本案若研究自選證據，仍須證明選擇比固定規則有用。[L10]

**TimeRLM 已直接處理主動觀察。** 作者實作把完整訊號放在程式環境，文字 RLM 可數值查詢，圖像 RLM 可呼叫 look；已有 turn／token 成本設計。重現文件明示 headline 配置是文字 RLM。因此「加 zoom／工具／budget」不是新意，也不能把它的主要收益全算成 VLM 收益。[L12] [L12b]

**RAAS 已把可解釋的數值證據接上語言重排。** 它建立異常機制假說，讓小 LLM 評估證據一致性，再融合回 anomaly score。因此 evidence ID、結構化理由與 detector-agnostic 校正也不是本案首創。此處的 recalibration 主要是分數重塑與融合，與對「原本命中的真事件被 verifier 完全刪掉」做統計風險校準，是不同主張。[L32]

**校準與參考污染本身也有既有研究。** W1-ACAS 研究 TS foundation model 的自適應 conformal 異常閾值；latent-feature conformal thresholding 處理相鄰問題；Robust Conformal Outlier Detection 研究污染參考集與有限標註清理，CAPS 則包含參考污染壓力測試。本案可研究的是候選級動作如何影響事件級錯刪風險，以及相應適用條件，不能僅因加入 conformal 或污染實驗就宣稱新穎。[L34] [L35] [L36] [L37]

剩餘可研究的差異是**特定任務下的聯合問題**：候選選擇造成的條件分布、錯刪原本可偵測事件的風險、參考污染／正常模式轉移，以及在固定成本下如何選證據。這只是有理由測試的候選差異；仍需強基線與實證，不能因沒在某篇看到就宣稱首次。

### 3.4 廣義 VLM4TS 的其他方向

| 分支 | 代表來源 | 可借用什麼 | 不應外推什麼 |
|---|---|---|---|
| 多模態 forecasting | Time-VLM | retrieval、視覺與文字表示融合 | 預測 MSE 改善不等於異常偵測改善；自生文字不是外部資訊 |
| 真正文字背景 | Context is Key、TimesX | 作業背景、事件、限制與資料可得時間 | 合成語義任務的排名不保證真實領域有效 |
| 跨模態理解 | MADI | patch 對齊、共享／特有資訊分解 | 「對齊與互補」本身已非新意 |
| 時序與語言對齊 | ChatTS、TimeART | numeric modality、工具訓練與 reasoning benchmark | QA 成功不能代替完整序列偵測 |
| 時序描述 | BEDTime、CaTS-Bench | 數值 grounding、描述穩定性與錯誤分類 | 說得流暢不等於警報正確 |
| 符號／程式表示 | T2SP | 低成本、可檢查的 trend／period／event 表示 | 應當強非視覺對照，不先假設圖像必要 |
| 多代理通用分析 | MAS4TS | 不同任務的工具執行與協作 | TSAD 的 PA 結果不能直接當實際警報收益 |

來源依序為 [L14] [L19] [L20] [L15] [L22] [L23] [L24] [L25] [L21] [L18]。

TSRBench 還提供重要提醒：文字與圖像可能各自解對不同樣本，但直接合用未必兌現互補；其解析度效果非單調，工具收益亦依任務而異。這支持做「何時用哪種證據」的實驗，但不代表 selector 已經容易學會。[L13]

---

## 4. VLM 可能在哪裡帶來優勢？

以下是從任務結構推導的研究假說，尚不是本專案結果。

### 4.1 較長的上下文可以改變局部異常的意義

局部尖峰可能是正常週期、開機、切換或一段較長事件的邊緣。第二階段若看到長期模式，可能修正第一階段的誤報。

但這可能只是「多看了上下文」的收益。必須讓季節性殘差、變點、正常模式匹配等數值驗證器看相同範圍。如果便宜數值模型已完成修正，就不能把全部收益歸給 VLM。

### 4.2 重新取得原始訊號，可能突破當前渲染的限制

若一張長圖把短異常壓成不到一個有效像素，或全域縮放把小幅事件壓平，VLM 可能根本看不到足夠線索。從原始數值重新渲染局部高解析圖、保留物理尺度或提供工具計算值，才可能補回資訊。

**將同一張已壓縮圖片放大，不等於取回原始細節。** 有效動作應由原始訊號重新產生觀測；每個動作要記錄時間範圍、尺度、解析度與座標映射。

### 4.3 外部語義可能讓同一波形有不同標籤

例如同樣的流量上升，在預先公布的活動期間與無任何操作事件時，其判斷可能不同；同樣的壓力變化，在啟動模式與穩態運轉的意義也可能不同。

這是最有機會帶來「原本沒有的資訊」的方向。但要滿足：

- 標註任務真的依賴該背景，而非研究者事後改寫異常定義。
- 日誌、模式與規格在決策當下已可取得。
- 不能把事故發生後的根因報告送進 prompt。
- 與能讀相同背景的文字 LLM、規則與數值模型比較。
- 在沒有、錯誤及過期背景時測試，不只給正確背景。

Context is Key 與 TimesX 支持把語義背景視為獨立輸入的研究方式，但它們是 forecasting 證據，不能代替 TSAD 驗證。[L19] [L20]

### 4.4 多通道依賴可以補足逐通道觀測

單通道都正常、但通道間的 lag、共變或相依關係改變，是合理的研究類型。VLM 可能整合圖像、變量名稱與數值關係，幫助判斷與歸因。

然而「逐通道模型看不到聯合依賴」只說明輸入不夠，不能證明需要 VLM。VAR／lagged residual／Mahalanobis／關係模型必須同行；PGRF-Net 已提供多種數值診斷證據，TRACE、Vista 也已處理相鄰問題。[L31] [L11] [L10]

沒有干預、可靠故障標註或機理知識時，應稱「相關變量／責任排名／證據歸因」，不直接稱已證明因果根因。

### 4.5 少標註與跨領域可能比最高平均分數更適合 VLM

若 frozen VLM 在新設備上只需少量正常例或任務描述就能判斷，而數值 head 需要大量新標註，這本身可能是方法優勢。比較時應畫標註量與效能曲線、報每個新領域的校準需求。

反之，若 VLM 需要大量 prompt 試錯、專家描述與人工篩選，它未必真的節省標註。人工設計與 teacher 產生資料的成本要一併計入。

### 4.6 解釋與人工判讀是獨立的價值軸

即使最終 detector F1 沒有上升，若有證據的說明讓分析員更快、且更準確地處理警報，仍可形成應用價值。但需要盲評或使用者研究，量測處理時間、正確決策、信任校準與未支持主張，不能用文字流暢度代替。[L16] [L24] [L25]

你目前的方法論文目標偏向自然偵測效能，因此這一軸較適合先作次要分析；若要升格主題，需要另立明確任務與資料。

---

## 5. 「主要刪誤報」到底有沒有研究價值？

### 5.1 有價值，而且可以是主要目標

一個系統若每天產生很多假警報，即使沒有找到更多異常，可靠地減少警報也可能改善使用價值。問題是它是否同時刪掉真正重要的事件，以及相同效果能否用更簡單的方法達成。

以下為**示意計算，不是實驗結果**：

| 狀態 | TP | FP | FN | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| 原偵測器 | 80 | 80 | 20 | 0.80 | 0.615 |
| verifier 刪掉 60 個 FP，也刪掉 5 個 TP | 75 | 20 | 25 | 0.75 | 0.769 |

F1 大幅上升，但召回下降 5 個百分點。這可能符合某些任務，也可能完全不能接受。只報 F1 會把這個取捨藏起來。

因此，主要成功條件應是**事前允許的召回損失下，誤報有實質下降，而且新增推論成本與延遲在可接受預算內**；或反過來，在固定誤報與成本下提高召回。若要主張「總作業成本下降」，須另外估計節省的人工作業與後續處置成本；純粹在相同第一階段後加 VLM，通常會增加推論成本。

### 5.2 純 filter 的上限要說精確

設候選覆蓋的時間集合是 C，最後輸出是 A。

若 A ⊆ C，則：

- 點召回不能增加。
- 以「真事件是否至少被接觸一次」定義的事件命中率不能增加。
- 若一開始沒有接觸某事件，純刪除無法讓它被接觸。

但若成功要求 IoU 超過門檻，縮短過寬區間可能提高 IoU，進而提高「定位合格的事件召回」。這與找到全新事件是不同收益。

原 VLM4TS 允許新增並看全圖，因此不能直接把候選 @1% 召回當成它的最終理論上限；空候選跳過才是其明確的觸發限制。[C01]

### 5.3 更大模型也無法保證恢復被刪掉的樣本資訊

若兩條不同原始訊號經渲染後得到完全相同圖片，而任務要求不同答案，只看到該圖與相同 prompt 的模型無法可靠區分兩者。

這不否定 VLM 的預訓練先驗與低標註優勢；它只告訴我們應先辨認三種情況：

1. **資訊沒有被保留**：改 renderer、尺度或原始數值存取。
2. **資訊存在，但沒有被提供**：加上下文、參考、其他通道或真實語義。
3. **資訊已提供，模型仍不會用**：再考慮模型、訓練或決策器。

由同一 X 自動生成的描述可以改善表達或計算分工，但不能被當成獨立的新觀測。Time-VLM 的自生多模態就是需要這樣解讀的例子。[L14]

---

## 6. 主要可行方向與優先序

以下為本報告的研究判斷。優先度同時考慮目前資料、既有資產、競品與驗證成本，不等於對每一方向的成功機率預測。

| 方向 | 可能優勢 | 最低必要比較／關鍵失敗方式 | 本案優先度 |
|---|---|---|---|
| 1. 固定候選的誤報驗證 | 直接降低警報負擔，容易接現有系統 | 同上下文 numeric verifier；控制錯刪 TP；單純 filter 新意弱 | **立即 pilot** |
| 2. 有限次的證據選擇 | 困難候選才取得 crop、長歷史或工具值 | 固定／隨機選動作、TimeRLM、相同總成本；不能只靠多看資料 | **第一方法候選** |
| 3. 渲染與時間定位 | 保留短事件、絕對尺度與精確座標 | raw numeric、固定多尺度、VETime 類對照；不能把放大舊圖當補資訊 | **第一候選的一部分** |
| 4. 保守否決與拒答 | 降低 confident false rejection | 同特徵校準的便宜 head；獨立 calibration；自評信心不是保證 | **第一候選的一部分** |
| 5. 候選外探索與空候選救援 | 補回完全沒被觸發的事件 | 同成本 numeric scout／全域掃描；分報 new TP／new FP | **G1 有訊號後** |
| 6. 邊界細化與事件分割 | 降低過長警報、改善起訖 | 變點／局部殘差修邊；嚴格定位與超長警報負擔 | **可做小副題** |
| 7. 正常參考檢索 | 少樣本適應、區分罕見正常模式 | 同 reference 的 numeric／text LLM；污染、模式錯配與近重複控制 | **有條件** |
| 8. 真實日誌、規格、模式語義 | 增加原波形沒有的判斷條件 | 正確／缺失／打亂／過期背景；可得時間；強文字基線 | **有資料時高價值** |
| 9. 多通道關係偵測 | 識別局部正常但聯合失常 | VAR、關係模型、TRACE／Vista；不能讓單通道線索洩漏 | **第二階段** |
| 10. 有證據的解釋／人工 triage | 提高處理速度與判斷正確率 | 數值模板、文字 LLM、盲評；不把流暢度當忠實度 | **次要或另立題目** |
| 11. VLM teacher 蒸餾 | 降低推論成本、保留專家先驗 | teacher 先有增量；同標註普通 head、數值 teacher；算總成本 | **teacher 通過後** |
| 12. LoRA／SFT／RL | 適配精確輸出、形態與任務規則 | VisAnomReasoner、AnomSeer；同資料訓練較小模型 | **暫不先投入** |
| 13. 合成難例與反事實監督 | 覆蓋難正常、尺度、背景錯配 | 規則生成器、保留真實外測；模型不可兼任唯一標註者 | **作診斷工具** |
| 14. 自適應路由不同偵測器 | 依事件型態分配候選或 verifier | gate-only、固定融合、標籤置換；避免重演 P4 轉移問題 | **先查便宜可行性** |
| 15. 串流、漂移與 edge | 真正線上效用與成本控制 | prefix-only 公平比較、累進延遲、漂移後 calibration | **獨立擴充** |
| 16. 改做 forecasting／classification | 可借既有多模態成熟方法 | 換任務、資料與競爭面；不能用 TSAD 累積直接背書 | **不建議現在全面轉** |
| 17. 因果根因與可行動建議 | 比異常標記更貼近實務 | 干預、機理、故障標註；相關圖不足 | **資料門檻高，延後** |
| 18. 新 benchmark／機制邊界 | 釐清何時可見、何時需要語義 | 真實錯誤連結、多模型與強數值基線 | **支援方法，不先取代主線** |

### 6.1 哪三條最值得繼續？

**第一：以事件召回為約束的證據選擇驗證。** 適配現在資產、能直接量自然效用，也能以失敗結果快速停止。不要同時把多變量、RL、線上化全部加上。

**第二：真正有作業背景的語義異常。** 資訊增量最明確，但先確認資料可得性。現有純數值 benchmark 若沒有相關背景，不能靠生成描述假裝補出語義。

**第三：有效 teacher 的離線轉移。** 如果第一條證明 VLM 在某類難正常與異常上確有增量，再將決策或緊湊證據蒸餾到小 head。先從普通監督與簡單 distillation 對照開始，不需要先做大規模 RL。

上述順序是成本優先的研究決策，並非「frozen 模型失敗就證明適配不可能」。若診斷明確指向可修補的時間索引、輸入表示或任務標準對齊，可另提固定成本上限的小型適配試驗；仍不應直接升級為全面微調或 RL。

### 6.2 哪些不值得當作獨立主創新？

- 換更大的 VLM 或更長的 prompt。
- 單純加 CoT、自我反思、多代理或 RAG。
- 單純給全圖＋局部圖＋FFT／STL。
- 沒有誤刪控制的 FP filter。
- 只改圖表顏色、線寬或軸標籤，卻沒有可泛化的表示機制。
- 在同一已曝光測試集反覆試 prompt 後挑最好的版本。
- 只產生更像專家寫的文字，沒有可核對事實或決策收益。

這些可作工程元件或消融，不等於一篇方法論文的充分貢獻。[L01] [L03] [L05] [L06] [L10] [L12] [L17] [L18] [L32]

---

## 7. 建議主方法：以事件召回為約束的證據選擇驗證

### 7.1 方法要解決的具體問題

第一階段能提出候選，但不同候選需要不同證據：

- 有些需看局部原始細節。
- 有些需看更長的正常週期。
- 有些需看參考是否被污染。
- 有些只需一個可精算的數值檢查。
- 少數需外部模式或跨通道資訊。
- 有些在可用資訊下根本不能可靠判斷。

**提案的核心是有限動作的選擇與保守決策，不是要求 VLM 自由寫一段長推理。** 第一版允許至多一次額外取證，避免先建大型 agent 系統。

```mermaid
flowchart TD
    A["凍結偵測器提出候選"] --> B["便宜特徵與現有證據"]
    B --> C{"是否值得取得新證據"}
    C -->|"否"| D["沿用已校準的基線決策"]
    C -->|"是"| E["選一項動作：局部圖、長歷史或數值"]
    E --> F["驗證器判斷並引用證據"]
    F --> G{"是否符合否決條件"}
    G -->|"是"| H["拒絕候選並記錄理由"]
    G -->|"否或不足"| I["保留候選或交由人工處理"]
```

### 7.2 具體實作契約

**候選層。** 先固定一個目前可信的 incumbent；可以用既有 PCW-x30 或完成凍結後的 Stage 7 選定系統。若 Stage 7 尚未定稿，pilot 不必等待，可先用明確版本；之後換 detector 屬新條件，不能混報。

**動作層。** 第一版只保留三項：從原始訊號重畫局部圖、取得固定上限的較長歷史、查詢一組事前定義的數值證據。多通道／日誌在有資料時另開變體。每項動作有固定費用與觀測範圍。

**選擇層。** 先以可檢查的規則或小 head 選動作，不讓整個研究一開始就依賴昂貴 RL。輸入可以是候選長度、分數差異、尺度可見度、週期性與參考不一致；不能使用測試標籤、真實異常邊界或 oracle normal flag。

**決策層。** 保留、拒絕、證據不足三種狀態。證據不足時，對自動偵測而言預設沿用候選；若轉人工，應明報人工負擔。schema 失敗、逾時及工具失敗也走預先規定路徑。

**定位層。** 精確 index、幅度、lag、correlation 由數值工具提供。VLM 可決定應檢查什麼、選擇哪個合理區間或事件型態；不得把它從圖上猜出的數字當作已量測事實。

**輸出層。** 每一裁決只需決策、事件區間、引用的 evidence ID、少量可核對主張與不足原因。這比自由生成長文更容易評估，也更容易保留模型版本、成本及錯誤軌跡。

### 7.3 此方法真正需要超過哪些基線？

| 要主張的貢獻 | 必須勝過／分離的替代解釋 |
|---|---|
| VLM 有用 | 同資料存取範圍的數值 verifier、小 head、文字 LLM；另列各自可見的 raw samples／摘要／圖片 |
| 證據選擇有用 | 相同總預算的固定動作、隨機動作、依簡單 uncertainty 選動作 |
| 主動圖像查詢有用 | TimeRLM 文字／圖像查詢或其可重現等價設定 |
| 候選 cascade 有效 | Vista、原 VLM4TS，及用相同工具的便宜 detector union |
| 證據重排有效 | RAAS 類文字證據 reranking 與相同數值特徵的非語言融合 |
| 保守否決有效 | 所有 verifier 都使用相同 calibration／abstention 規則的公平對照 |
| 可轉移 | 未參與 prompt、動作與閾值選擇的新來源，包含全正常區段 |
| 不是多拿標註或更多資訊 | 明列並對齊訓練資料、normal reference、可見歷史與推論預算 |

沒有必要一開始重跑所有競品。G1 先做最便宜且能否定想法的幾臂；若通過，再為主要主張加入最直接的強競品。

TimeRLM、Vista 等若被限制成固定候選、一次取證或純 keep/reject，應明標「受限改寫版」；原生端到端方法另報。不能為對齊作用範圍而削弱競品後，仍把結果當作擊敗原生方法。

### 7.4 這能否被稱為創新？

**目前只能稱為「有明確驗證方式的創新候選」。** 單一零件多已有先例；有機會形成貢獻的是：

1. 具體定義並建模「候選條件下的錯刪事件風險」。
2. 以可得訊號選擇必要證據，驗證選擇的反事實效用。
3. 在真實警報比例、參考污染及來源轉移下，保留固定召回／成本的優勢。
4. 證明改善超過同證據、同校準、同預算的數值與語言方法。

如果最後只得到更完整的比較而沒有新方法增量，應如實定位；不能僅靠這套問題敘述承諾方法論文已成立。

---

## 8. 三條替代方法路線

### 8.1 有真實語義資料時：以作業規則為條件的異常判斷

候選是固定的，輸入新增操作模式、變量定義、物理單位、當時可見日誌與允許的正常行為。模型需要回答「此模式下是否異常」，並指出支持或反對的證據。

主要因素設計為：正確背景／缺失背景／打亂背景／合理但矛盾背景。正確背景應改善真正依賴背景的事件；無關背景不應任意翻轉答案。若只要一句含答案的描述就能提升，屬洩漏，不是語義理解。

這條線可能比單純圖像後處理更有增量，但資料與標註成本高。在原 EDB／UCR 標註並不提供作業語義時，不能直接改用它們宣稱解決了語義異常。

### 8.2 有可靠 teacher 時：把增量蒸餾到低成本讀出

流程是先確認 teacher 在新來源上確實改善，再產生訓練折內的候選判斷或結構化 evidence targets，訓練小模型。測試時移除 VLM。

至少要比較：同資料的普通 BCE／排序 head、數值 teacher、僅最終標籤 distillation、加入證據 targets 的 distillation。若普通監督已拿到全部增益，不應把效果歸給 rationale。

總成本應包含 teacher 呼叫、訓練、校準與部署。對高頻部署，離線 teacher 可能值得；對小量一次性分析，訓練成本未必能攤平。VisAnomReasoner、AnomSeer 已占據一般微調與理由監督構想，因此本案需對準自然難例、候選選擇偏差或可靠的錯誤控制。[L05] [L06]

### 8.3 VLM 無增量時：保留有效的觀測與決策方法

如果收益來自重畫局部圖、原始數值查詢、較好的 reference 或小型候選排序器，可以讓它成為 ViT4TS++ 的新元件。

這仍符合方法目標。研究應回答「哪種機制提供可重現改善」，不應先把名稱定成 VLM4TS++ 再反向尋找支持。

---

## 9. 最小實驗路線：先做兩關，再決定轉向

所有步驟是**新提案，尚未執行，也不是回溯修改既有 prereg**。本次只做研究、程式查核與報告。

### G0：自然錯誤與可修補空間，零 VLM 呼叫

使用凍結候選與已曝光 DEV 資料，建立事件級錯誤台帳：

- 原本命中的事件、漏掉的事件及完全沒有候選的序列。
- 誤報是否靠近真事件、屬罕見正常模式、受參考污染或邊界過寬影響。
- 傳給 verifier 的實際圖片是否包含足夠解析度與上下文。
- 正常參考與 metadata 是否實際可得。
- 同上下文的便宜數值驗證器已能修正多少。

同時算三種**診斷量**：

1. 固定候選、真值知情的理想 filter 最多能移除多少 FP；它只能保留／刪除整個既定候選，不可使用 GT 修邊或逐點刪除。這不是可部署方法；修邊 oracle 應另列。
2. 候選之外還有多少真事件，以及哪些事件處於會被查看的圖像時間範圍。
3. 便宜數值方案之後仍留下多少實際錯誤。

「存在於圖像時間範圍」不等於「視覺上可辨識」；後者需另做解析度／可見度檢查。人工挑出的清楚案例只作診斷，不可當最終效能樣本。

**G0 停止條件：** 沒有實質誤報空間、主要困難來自不可得資訊，或便宜方法已取得全部有用改善。此時優先改候選、renderer 或資料契約，不擴大 VLM。

### G1：凍結候選的增量可行性試驗

先從約 30–50 個相對獨立來源／設備群建立小型 feasibility pool。這只是成本起點，不是功效保證。開發與 calibration 分開；任何病例–對照式取樣須標明，不能由平衡案例 precision 推估自然警報 precision。

**觀測契約。** 第一輪採 offline 完整序列設定，所有方法有相同的時間範圍、未來資料與 reference 存取權限。這一輪不主張線上能力；線上擴充必須另做所有方法都只能看當時 prefix 的比較，重算延遲與成本。

**評估單位。** 一個 packet 是一條凍結序列，或事前固定、含範圍內全部候選的完整片段；不能以 GT 選 crop。片段邊界與跨界事件處理須事前固定。保留全部候選的聯合決策，才有可能判斷某真事件是否被完整刪掉。若因成本改成單候選 packet，這一輪只能報候選條件下的 feasibility，完整事件召回與 FP／時間留待 G2。

**第一輪只做純驗證契約。** 三個模型臂都使用 keep/reject 固定輸出，不能新增或移動區間。V0 是 VLM4TS-style restricted verifier，不是原生完整 VLM4TS。原生方法允許新增／調整的比較移至 G2，另列呼叫預算；不能把 free-discovery 輸出事後裁掉，就當成實際執行過純驗證 prompt。

第一批最小核心臂及輸入清單：

| 臂 | 實際可見內容 | 比較用途 |
|---|---|---|
| B0：凍結基線 | 原偵測器合法輸入，沒有額外驗證 | 原本召回與誤報 |
| B1：數值 verifier | 與其他臂相同時間／reference 範圍的完整 raw samples、數值摘要 | 排除便宜統計已能解決 |
| B2：文字模式 | 候選表、預先定義的數值 evidence 摘要；使用與 V1 相同的多模態 backend，關閉圖片 | 測這份文字 evidence 已能完成多少 |
| V0：受限全圖 verifier | 候選表、相同範圍全圖；同 backend、固定 renderer | VLM4TS-style 全圖輸入對照 |
| V1：固定證據 VLM | B2 的相同文字 evidence，另加固定局部圖與全域視野；同 backend | 測加入圖片與輸入設計的增量 |

B2 與 V1 的差值是「在相同文字 evidence 上加入圖片表示的增量」；若圖片顯示摘要未包含的 raw 細節，就不能稱完全相同資訊下的純視覺推理優勢。B1 可使用相同 raw 範圍，作更強的資料存取對照。V1−V0 同時改變圖片組合與數值 evidence，僅代表整套輸入設計的增量；若要分離各部分，G2 另做單因素消融。觀測權限公平、實際資訊內容與 token／計算成本各自記錄，不假定三者自動一致。

先不訓練 adaptive policy。若固定更好證據都沒有用，通常沒有理由先投資複雜路由。

**呼叫預算示例，非價格承諾：** 64 個 packet × 3 個模型臂（B2、V0、V1）= 至多 192 次；另對預先選定的 8 個 packet 各重跑一次、三臂至多 24 次，總計至多 216 次。每次同時判斷該 packet 的所有候選；空候選 packet 在本輪沿用空輸出，不呼叫模型但仍保留評估。這不包含 prompt 開發、未登記 retry、原生自由新增臂或額外動作；它們若需要執行，須另列預算。失敗依固定 fallback 計分，不悄悄超出。

64 packets 不是 64 個獨立來源；repeat 也不增加獨立樣本數。這一關只判斷是否值得更大驗證，不聲稱小樣本已證明低風險。

**G1 停止條件：** VLM 只在挑出的易例上有效；相對 B1／B2 沒有實質的效能、標註效率或成本取捨優勢；或大量錯刪真事件。若結果很不精確，結論是「尚不足判斷」，不得把 CI 包含 0 寫成等價。

未通過只否決目前的 frozen 模型、證據與決策配置，不證明所有 VLM 適配無效。若錯誤分析支持可修補的對齊問題，可依 §6.1 另設一個有成本上限、與小模型同資料比較的適配試驗。

### G2：只在有增量時測方法與困難情境

從 G1 留下的一個主要問題出發，測一次受限證據選擇 policy。比較固定最佳動作、隨機動作、簡單 uncertainty rule、同預算 TimeRLM 或等價查詢臂，以及 proposed selector。固定最佳動作指在 policy-development 資料選出並凍結的一項動作；不得逐測試案例看結果挑選。若計算逐案例最佳動作，只能標為 oracle headroom。

此階段加入原生 VLM4TS／Vista 的自由新增與邊界細化臂，按其原生作用範圍分報；另與受限版本比較。方法、路由、renderer、reference 規則、模型版本、動作預算與 fallback 全部凍結後，再使用獨立 calibration。修改這些環節後，不能直接沿用 G1 的風險校準。

完整序列測試必須包含：

- 全正常時段及原本候選為空的序列。
- 短事件、長事件、高異常密度、正常 mode switch。
- 參考污染、尺度變更、缺失、候選標記造成的 anchoring。
- 沒有正確補充資訊或資訊互相衝突的案例。

若加入 discovery，從事前固定或 label-free 的 scout 規則出發。把漏報 GT 中心裁成一張好圖可以測「給了機會後會不會判斷」，但不能報成端到端找到了漏報。

**G2 停止條件：** 自選不勝固定策略；改進只因更多 tokens／pixels；候選外新增 FP 抵銷收益；或 routing 讓某類事件永久不被查看。

### G3：外部確認與轉向

只選一個已凍結方法／選擇程序進入新來源評估。保留來源、病患、設備與相近記錄的隔離。

既有 EDB 的評分、選擇與保管契約應照原案執行。新方法若要使用 EDB，需在可行且未污染既有確認的條件下另立事前契約；若已被用作設計回饋，就只能稱 transfer／exploratory，不能再當全新確認。[P02] [P07]

**升級為主線的條件：**

1. G1 建立 VLM 或其關鍵模態的實際增量。
2. G2 的方法超過固定／便宜策略，而非只是組合變大。
3. G3 保留預定效能與成本優勢。
4. 對最近先例的差異可以用實驗與消融清楚說明。

只有第一點通過，可將 VLM 放成有效系統元件；還不足以自動把整篇論文改成 VLM 方法主張。

---

## 10. 評估、統計與成本：如何避免再次得到「看起來有用」？

### 10.1 主要成功條件

驗證型方法建議使用共同成功條件：

- 事件召回下降不超過事前設定的可接受差 δR。
- 誤報事件率有實質下降。
- 總推論成本與延遲在事前預算內。

例如「相對誤報減少至少 20%、事件召回容許損失 1 個百分點」可以是某個應用的提案，但**不是本報告建議通用套用的標準**。應先依基線負擔、錯誤代價及樣本精度選定；同時報絕對少掉幾個誤報，避免極小分母的百分比誤導。

若目標改為補漏，主要終點可改成固定誤報與成本下的召回增量。兩種目標不得看完結果後互換。

### 10.2 必須同時保存的指標

| 面向 | 建議指標／記錄 | 主要注意事項 |
|---|---|---|
| 偵測 | unique-event recall、precision、FP／觀測時間 | 重複候選不增加 TP；含全正常序列 |
| 邊界 | IoU、onset／offset error、警報總長度 | 超長警報不能只靠接觸事件得高分 |
| 原本能力是否被破壞 | 原 TP 被刪事件、錯刪率、各事件型態保留率 | 要以事件去重；不能只看 overall F1 |
| 額外發現 | new TP、new FP、無候選序列被救回數 | 與對既有候選的 refinement 分開 |
| 排名 | point AP、既有 VUS-PR | 離散 1–3 confidence 不能假裝高解析度密集分數 |
| 取證 | 每動作收益、動作選擇率、觀測範圍 | 對照同成本固定／隨機 policy |
| 拒答 | abstention、人工負擔、拒答後效能 | 全拒答可讓部分 precision 好看 |
| 解釋 | supported claim precision、claim coverage、evidence 定位 | VLM 自評不作唯一 GT |
| 成本 | renderer、數值工具、模型、重試、GPU／CPU、tokens | 少呼叫不必然低端到端延遲 |
| 轉移 | 各來源／設備／病患的配對效果 | 全體平均不能掩蓋核心領域傷害 |

有可信 sampling interval 才能報 FP／day 或秒級 delay；否則使用每萬點／每序列並保留採樣率。不同採樣率的每萬點不能直接視為同等使用負擔。

### 10.3 不同論文的 headline 不能直接排序

TAMA、MAS4TS 的部分主要評估使用 point adjustment；VisAnomReasoner 的指定圖像評估會先向兩側擴張預測區間；原 VLM4TS 使用 contextual F1-max。這些與本專案的 VUS-PR、嚴格事件配對與原始邊界並非同一量。[L03] [L18] [L05] [L01]

VisAnomReasoner v3 Appendix C 明列 VisAnomBench 每側 100 steps、TSB-U-AD 每側 30 steps 的擴張。新研究應保存 raw prediction，容差版本另表，不把它當原始定位精度。[L05]

PA 可能嚴重高估能力已有專門研究；事件型指標也有可被反例利用的情形。因此應以一組互補終點描述定位、召回與負擔，而不是尋找一個會替所有問題背書的分數。[L27] [L28] [L29]

### 10.4 統計單位、選擇與功效

配對比較以相同序列與事件建立，但不確定性應以真正相對獨立的來源、設備或病患群為單位。重疊視窗、多張 crop、同一事件的反事實、同模型重複抽樣，都不增加來源樣本數。

報 source-macro 配對差、各領域差與曝光量加權的操作率。有效來源很少時，cluster bootstrap 也不能補出不存在的資訊。

**功效示例，非本案估計：** 假設獨立群的配對差標準差為 0.10，欲以雙尾 α=.05、power=.80 偵測均差 .03，常態近似需要：

n ≈ (1.96 + 0.84)² × (0.10 / 0.03)² ≈ 88 個獨立群。

實際需求應由 pilot 的端點、群聚與分布重算。64 packet、8 案例或少數 API 無錯，不能證明 1% 等級的錯刪風險。

多模型／多 prompt 的選擇使用巢狀流程；G0／G1 是探索，G3 才是凍結確認。若同時檢驗多個主方向，需事前定義階層或多重比較方式。

### 10.5 校準不是模型說「我很有信心」

VLM 的口頭 confidence 是待校準的輸出。只有獨立 calibration、明確 loss 與適用假設，才可能談風險控制。Conformal Risk Control 可作理論工具候選，但並不對高度相關視窗、適應性候選選擇及任意分布漂移提供無條件保證。[L26]

本案需要明確指定風險單位：原本可被偵測的真事件，在加入 verifier 後是否整個漏掉。若一個事件有多個候選，只刪一個不必然造成事件漏失；反之，同時刪掉所有候選才可能破壞事件召回。

令 g 為真事件；C_B(g)、C_V(g) 分別表示基線與加入驗證後是否捕獲它，捕獲標準事前固定。對純驗證主要關心：

\[
R_{\mathrm{del}}=P\bigl(C_V(g)=0\mid C_B(g)=1,\ g\text{ 為真事件}\bigr).
\]

這是「基線原本抓到的真事件，後來被完全錯刪」的條件風險；與候選錯刪率、正常時段誤報率、全體真事件召回下降不是同一個量。應明定事件權重與來源群聚，並同時報全體召回的絕對變化。

**只有正常資料的校準可以用來估計／控制正常時段的誤報，不能單靠它識別上述真事件錯刪風險。** 要校準 R_del，需要基線曾命中的真事件標籤，或另提足以識別風險的明確假設。若使用這些標籤，應如實記錄 supervision budget；模型權重凍結，不等於整條管線仍是 zero-shot 或完全無監督。

必須先凍結 detector、模型 snapshot、renderer、reference、選動作與路由政策、預算及失敗 fallback，再校準否決閾值。若 calibration 同時用來挑政策或反覆改 prompt，原本的風險解釋不再直接成立。W1-ACAS 的非交換性處理仍有特定修正與假設，不能挪用成任意漂移下的保證；污染參考資料的 robust conformal 工作也不直接等於事件錯刪控制。[L34] [L35] [L37]

「不確定就保留」是實用 fallback，仍不能稱已保證召回，因為 confident 的錯誤否決依然存在。若在候選中估計正確率，再直接外推到全序列，需要處理 selection-induced distribution shift。

### 10.6 成本與標註都要算

總成本至少包含：

Ctotal = Cscreen + Crender + Ctools + CVLM + Cretry + Camortized-training。

不填未核實的 API 美元價格；先記 calls、input／output／image tokens、CPU／GPU 時間、cache hit、吞吐與延遲分位數，再用執行時的實際單價計算。

若不同方法使用不同標註或參考資料，應比較效能對標註量／總成本的曲線。方法論文可以主張同效能更少標註或同成本更好轉移；不必同時在所有指標、所有預算上支配所有模型。

---

## 11. 一組可直接寫進下一份 prereg 的診斷問題

以下只在開發／診斷資料使用 oracle 或反事實標籤；測試推論不能取得它們。

| 診斷 | 固定什麼、改變什麼 | 能回答什麼 |
|---|---|---|
| 同局部、不同長期背景 | 局部波形不變，改可信長期模式 | 是否真的使用與任務有關的上下文 |
| 渲染碰撞／尺度丟失 | 原數值不同但粗圖不可分，再提供 raw crop | 失敗來自觀測還是決策器 |
| 無關背景干預 | 保持真實事件與尺度，只改無關圖表裝飾 | 是否依賴 style shortcut |
| 候選提示偏誤 | 固定訊號，對比中性候選、無候選標記、decoy | 是否盲從第一階段提示 |
| 參考污染 | 正常參考與相似異常副本、模式錯配分開 | 是否把相似當成正常 |
| 高異常密度 | 保留異常形態，改重複／占比 | 是否仍依賴「稀有才異常」 |
| 空候選序列 | 沒有候選但有合法全域觀測 | 觸發政策是否形成不可救的盲區 |
| 數值／圖像衝突 | 記錄可核對真值，刻意製造不一致 | 是否能指出不足並避免亂下結論 |
| 語義背景交換 | 波形固定，換有時間證據的模式資訊 | 是否對真正改變任務的背景敏感 |
| 通道交換／缺失 | 同步交換圖與數值中的 channel 身分 | 關係歸因是否一致；缺證據時是否拒答 |
| 超長／重複預測 | 固定事件，增加無用範圍或複製區間 | evaluator 是否錯把輸出格式當能力 |
| 順序與 lag | 保留邊際形態但改聯合時序，另設 splice sham | 是否真測到關係，而非局部邊界線索 |

若 absolute level 定義異常，任意縮放不是 label-preserving 干預。若生成接縫留下局部線索，也不能宣稱純 context／純 relation 識別。這點正是既有 G0、W1b 系列經驗值得保留的地方。[P01] [P03] [P04]

反事實 explanation 測試可檢查決策與理由是否一起合理改變，但不能單憑理由文字就宣稱已識別模型內部的因果推理過程。

---

## 12. 如何依 HEADROOM 與新 pilot 結果決定？

既有 HEADROOM 針對特定 Q／R oracle 操作，其小收益不能直接當成所有 VLM 可能收益的上限；新增語義、跨通道、重新觀測原始訊號，是不同作用範圍。HEADROOM 仍可幫助決定是否繼續追同一類錯誤。[P07]

| 觀察結果 | 建議 |
|---|---|
| Q／R oracle 空間小，但自然誤報多且需不同背景 | 不再把 VLM 包裝成 Q／R 修復器；另測直接驗證 |
| oracle 有空間，便宜數值 verifier 已取回 | 優先保留便宜方法；不擴大 VLM 專屬主張 |
| VLM 在清楚對齊資料權限並列明輸入後更好，僅 DEV 有效 | 保留探索分支，先做來源轉移；不宣布改題成功 |
| VLM 有用，但自選證據不勝固定方案 | 用簡單固定方案；主動策略主張停止 |
| VLM 主要改善解釋，偵測沒有變好 | 另立 triage／解釋任務，或保留次要結果 |
| VLM 錯刪太多 TP，數值校準能改善 | 測共同校準後是否仍有 VLM 增量；不把 calibration 收益全算 VLM |
| 同成本、同標註下具外部收益，且方法勝直接競品 | 才考慮將論文主線升格為 VLM 方法 |
| 效果完全由更多資訊或更多呼叫解釋 | 可主張有效資訊設計，不能主張 VLM 推理優勢 |
| 所有方案只在 PA／padding／test-max-F1 有提升 | 不成立主要實務偵測增量，停止擴張 |

### 建議的近期工作順序

1. 完成既定 Stage 7／HEADROOM 等已承諾工作，保留凍結與待判定狀態。
2. 以已保存的自然候選跑 G0，不需新 VLM 訓練。
3. 凍結一個有限的 G1，先回答有沒有可用增量。
4. 只對 G1 最有支持的一種錯誤設計 G2。
5. 方法成立後再擴展多通道、真語義、蒸餾或線上化。

這個順序把「要不要加入 VLM」變成可迅速否定或保留的實證問題，同時保護你要完成方法論文的主要目標。

---

## 13. 最後判斷

**VLM 有機會帶來優勢，最可信的來源是更合適的證據、預訓練先驗與少標註適應；目前沒有足夠證據相信，單純換成 VLM 就能解決現有自然任務卡關。**

我會把現在的選擇寫成：

- **研究層面：加入一個有限 VLM 分支。**
- **工程層面：先確認同資訊、同成本下是否改善警報品質。**
- **論文層面：暫不全面改題；以固定召回與成本的證據選擇／驗證作主要候選。**
- **擴張層面：先取得增量或可修補失敗的證據，再考慮有限適配；大規模 RL、teacher distillation 與更大代理系統留待理由充分時。**

「移除誤報」並不卑微，也不必為了追求更大敘事硬加漏報發現或因果根因。真正要避免的是：只得到更保守的模型、更寬鬆的指標或更漂亮的理由，卻沒有更好的偵測決策。

---

## 附錄 A. 原始來源、版本與閱讀深度

### A1. 專案與程式

| 編號 | 來源 | 本次使用範圍 |
|---|---|---|
| P01 | [Stage 6 日誌][P01] | 最新 Owner 決策、GEO／W2-Q／W3、待完成項目與勘誤 |
| P02 | [Stage 7 日誌][P02] | 方法定位、Phase 3 規劃、EDB 選擇與門禁狀態 |
| P03 | [官方 G0 補測報告][P03] | 僅第一階段、協定無效與不可歸因範圍 |
| P04 | [G0 多通道雙階段重構設計][P04] | 已有候選／解釋分流、normal reference 與關係有效性限制 |
| P05 | [P0 文獻與評估審查][P05] | 已有同證據基線、24 calls 設計及停止條件 |
| P06 | [P5 報告][P06] | 開發結果與停止狀態；配合已讀 R12 報告解讀 |
| P07 | [HEADROOM 預登記][P07] | 指定 oracle 操作與其效用範圍 |
| C01 | [官方 VLM4TS 模型程式][C01] | 完整讀取；prompt、空候選、輸出、confidence、fallback |
| C02 | [官方 runner][C02] | 完整讀取；模型結果如何進入 evaluator |
| C03 | [官方 evaluator][C03] | 完整讀取；本次抽取原函式執行三個反例 |

另讀取已保存的 R11、R12 審查報告以核對歷史；它們不是本輪文獻的新證據。主要專案判斷以本次固定 HEAD 的來源為準。

### A2. 文獻

「全文選讀」表示方法、相關結果與限制段落已讀，不表示重跑實驗或逐式驗證整篇。僅摘要來源不作詳細數字主張。

| 編號 | 原始文獻／作者來源 | 版本／閱讀深度 |
|---|---|---|
| L01 | He, Alnegheimish, Reimherr. [Harnessing Vision-Language Models for Time Series Anomaly Detection][L01] | arXiv v2；方法、評估、主表、附錄；AAAI 2026 工作 |
| L02 | Yang et al. [Refining Time Series Anomaly Detectors using Large Language Models][L02] | 2025 v1；全文選讀 |
| L03 | Zhuang et al. [See it, Think it, Sorted: Large Multimodal Models are Few-shot Time Series Anomaly Analyzers][L03] | TAMA，2024 v1；方法、metrics、消融 |
| L04 | Xu et al. [Can Multimodal LLMs Perform Time Series Anomaly Detection?][L04] | 2026 v2／WWW；方法、生成設定、TSAD-Agents |
| L05 | Zhou et al. [Tiny but Trusted: Efficient Vision-Language Reasoning for Time-Series Anomaly Detection][L05] | 2026 v3；方法、SFT、Appendix C／F；arXiv 標示 NeurIPS accepted |
| L06 | Zhang et al. [AnomSeer: Reinforcing Multimodal LLMs to Reason for Time-Series Anomaly Detection][L06] | ICML 2026 正式頁；另讀 arXiv 2602.08868v1 方法與設定 |
| L07 | Wang et al. [ViTs: Teaching Machines to See Time Series Anomalies Like Human Experts][L07] | 2025 v1；方法、合成資料、SFT／RL |
| L08 | Liu et al. [MLLM4TS: Leveraging Vision and Multimodal Language Models for General Time-Series Analysis][L08] | 2025 v1；方法、TSAD、表 3／4／15 |
| L09 | Yang et al. [VETime: Vision Enhanced Zero-Shot Time Series Anomaly Detection][L09] | 2026 v1；摘要、架構與時間對齊 |
| L10 | Wang et al. [Vista: A Detect-then-Verify Framework for Zero-Shot Multivariate Time Series Anomaly Detection][L10] | 2026-12-08 v1；全文方法、實驗、限制 |
| L11 | Mishra et al. [TRACE: Training-Free Visual Anomaly Detection and Root-Cause Explanation for Multivariate Time Series][L11] | 2026-12-07 v1；方法、歸因設定、限制 |
| L12 | OpenTSLM. [TimeRLM 作者程式庫][L12]；[重現文件][L12b] | 作者 README／REPRODUCE 與設定；未取得可完整核讀的論文全文，不引用其 headline 數字 |
| L13 | Yu et al. [TSRBench: A Comprehensive Multi-task Multi-modal Time Series Reasoning Benchmark for Generalist Models][L13] | 2026 v1；模態、工具、解析度與能力分析 |
| L14 | Zhong et al. [Time-VLM: Exploring Multimodal Vision-Language Models for Augmented Time Series Forecasting][L14] | 2025 v2；方法、融合、外部資訊與限制 |
| L15 | Ni et al. [From Consistency to Complementarity: Aligned and Disentangled Multi-modal Learning for Time Series Understanding and Reasoning][L15] | MADI，EMNLP 2026；正式摘要 |
| L16 | Yang et al. [Time-RA: Towards Time Series Reasoning for Anomaly Diagnosis with LLM Feedback][L16] | ACL Findings 2026；正式摘要，RATs40K 定位 |
| L17 | Kang et al. [Detecting Time Series Anomalies Like an Expert: A Multi-Agent LLM Framework with Specialized Analyzers][L17] | SAGE，2026 v2；方法、消融、成本限制 |
| L18 | Ruan, Liang. [Visual Reasoning over Time Series via Multi-Agent System(s)][L18] | MAS4TS，2026 v1；方法與 PA 評估設定 |
| L19 | Williams et al. [Context is Key: A Benchmark for Forecasting with Essential Textual Information][L19] | ICML 2025；正式摘要與作者資料說明 |
| L20 | Liu et al. [Rethinking Multimodal Time-Series Forecasting Evaluation][L20] | TimesX，ICML 2026；正式摘要及 arXiv 2607.06973v1 選讀 |
| L21 | Kim et al. [Representing Time Series as Structured Programs for LLM Reasoning][L21] | T2SP，2026；官方摘要 |
| L22 | Xie et al. [ChatTS: Aligning Time Series with LLMs via Synthetic Data for Enhanced Understanding and Reasoning][L22] | 官方摘要；時序 modality 與合成對齊 |
| L23 | Wu et al. [TimeART: Towards Agentic Time Series Reasoning via Tool-Augmentation][L23] | 2026 v1；方法與工具訓練 |
| L24 | Sen et al. [BEDTime: A Unified Benchmark for Automatically Describing Time Series][L24] | 2025 v2；任務、描述與穩定性 |
| L25 | Zhou et al. [CaTS-Bench: Can Language Models Describe Time Series?][L25] | ACL Findings 2026 正式摘要；不混用舊版樣本數 |
| L26 | Angelopoulos et al. [Conformal Risk Control][L26] | arXiv v4；官方摘要，僅作方法適用範圍入口 |
| L27 | Liu, Paparrizos. [The Elephant in the Room: Towards A Reliable Time-Series Anomaly Detection Benchmark][L27] | NeurIPS 2024 正式摘要；TSB-AD、評估與強基線 |
| L28 | Kim et al. [Towards a Rigorous Evaluation of Time-Series Anomaly Detection][L28] | AAAI 2022 官方 PDF；PA 定義與反例論點 |
| L29 | Huet, Navarro, Rossi. [Local Evaluation of Time Series Anomaly Detection Algorithms][L29] | KDD 2022；官方摘要，affiliation 定位 |
| L30 | Chen et al. [VisionTS: Visual Masked Autoencoders Are Free-Lunch Zero-Shot Time Series Forecasters][L30] | 官方摘要；視覺 MAE／forecasting |
| L31 | Jeong, Yoon. [PGRF-Net: A Prototype-Guided Relational Fusion Network for Diagnostic Multivariate Time-Series Anomaly Detection][L31] | ICLR 2026 正式摘要；數值診斷證據 |
| L32 | Mishra et al. [Recalibration with Reasoning Priors is all you need for reliable Time-Series Anomaly Detection][L32] | RAAS，2026-11 v1；方法與校正／融合定位 |
| L33 | Zhou, Yu. [Can LLMs Understand Time Series Anomalies?][L33] | ICLR 2025 正式摘要；看圖與 reasoning 的能力邊界 |
| L34 | Martinez Gil et al. [Adaptive Conformal Anomaly Detection with Time Series Foundation Models for Signal Monitoring][L34] | W1-ACAS，ICLR 2026 官方全文；校準、非交換性修正與適用範圍選讀 |
| L35 | Bashari, Sesia, Romano. [Robust Conformal Outlier Detection under Contaminated Reference Data][L35] | ICML 2025 正式摘要；污染參考與有限標註清理 |
| L36 | [Supervision Recovery for Time Series Anomaly Detection via Context-Anchored Pairing][L36] | CAPS，2026 v1；方法與 Appendix D.1.5 參考污染壓力測試 |
| L37 | Xu, Boström. [Conformalized Time Series Anomaly Thresholding with Latent Space Features][L37] | COPA 2026 正式摘要；僅作相鄰校準方法定位 |

### A3. 本次確實做了什麼、還沒有做什麼

完成：固定專案與作者程式版本、讀取現況與歷史審查、核對直接及相鄰原始文獻、檢查 paper／code 差異、執行 evaluator 小型反例、提出方向與可停止實驗。

未執行：新 VLM/API 推論、GPU 編碼、模型訓練、真實資料端到端重跑、EDB 評分或解封。沒有修改專案或發布 GitHub 留言。

---

[P01]: https://github.com/kuo1234/time-series-research-discovery/blob/b0522a0a6abee41103e9c46beebf2e28abf4c72f/research/core_synthesis_2026_12_02/stage6/STAGE6_LOG.md
[P02]: https://github.com/kuo1234/time-series-research-discovery/blob/b0522a0a6abee41103e9c46beebf2e28abf4c72f/research/core_synthesis_2026_12_02/stage7/STAGE7_LOG.md
[P03]: https://github.com/kuo1234/time-series-research-discovery/blob/b0522a0a6abee41103e9c46beebf2e28abf4c72f/experiments/vlm4ts_g0/official_g0_report.md
[P04]: https://github.com/kuo1234/time-series-research-discovery/blob/b0522a0a6abee41103e9c46beebf2e28abf4c72f/experiments/vlm4ts_g0/G0_multivariate_dual_stage_reframe.md
[P05]: https://github.com/kuo1234/time-series-research-discovery/blob/b0522a0a6abee41103e9c46beebf2e28abf4c72f/experiments/vlm4ts_g0/P0_dual_stage_literature_eval_review.md
[P06]: https://github.com/kuo1234/time-series-research-discovery/blob/b0522a0a6abee41103e9c46beebf2e28abf4c72f/research/core_synthesis_2026_12_02/stage5/agents/S5_P5/S5_P5_REPORT.md
[P07]: https://github.com/kuo1234/time-series-research-discovery/blob/b0522a0a6abee41103e9c46beebf2e28abf4c72f/research/core_synthesis_2026_12_02/stage6/PREREG_HEADROOM.md
[C01]: https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models/vlm4ts.py
[C02]: https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/run_experiment.py
[C03]: https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/evaluation/evaluate.py
[L01]: https://arxiv.org/html/2506.06836v2
[L02]: https://arxiv.org/html/2503.21833v1
[L03]: https://arxiv.org/html/2411.02465v1
[L04]: https://arxiv.org/html/2502.17812v2
[L05]: https://arxiv.org/html/2605.30344v3
[L06]: https://proceedings.mlr.press/v306/zhang26aw.html
[L07]: https://arxiv.org/html/2510.04710v1
[L08]: https://arxiv.org/html/2510.07513v1
[L09]: https://arxiv.org/html/2602.16681v1
[L10]: https://arxiv.org/html/2612.12423v1
[L11]: https://arxiv.org/html/2612.10987v1
[L12]: https://github.com/OpenTSLM/TimeRLM
[L12b]: https://github.com/OpenTSLM/TimeRLM/blob/main/docs/REPRODUCE.md
[L13]: https://arxiv.org/html/2601.18744v1
[L14]: https://arxiv.org/html/2502.04395v2
[L15]: https://aclanthology.org/2026.emnlp-main.713/
[L16]: https://aclanthology.org/2026.findings-acl.562/
[L17]: https://arxiv.org/html/2605.05725v2
[L18]: https://arxiv.org/html/2602.03026v1
[L19]: https://proceedings.mlr.press/v267/williams25a.html
[L20]: https://proceedings.mlr.press/v306/liu26go.html
[L21]: https://arxiv.org/abs/2606.12481
[L22]: https://arxiv.org/abs/2412.03104
[L23]: https://arxiv.org/html/2601.13653v1
[L24]: https://arxiv.org/html/2509.05215v2
[L25]: https://aclanthology.org/2026.findings-acl.1722/
[L26]: https://arxiv.org/abs/2208.02814
[L27]: https://proceedings.neurips.cc/paper_files/paper/2024/hash/c3f3c690b7a99fba16d0efd35cb83b2c-Abstract-Datasets_and_Benchmarks_Track.html
[L28]: https://cdn.aaai.org/ojs/20680/20680-13-24693-1-2-20220628.pdf
[L29]: https://arxiv.org/abs/2206.13167
[L30]: https://arxiv.org/abs/2408.17253
[L31]: https://proceedings.iclr.cc/paper_files/paper/2026/hash/c204d12afa0175285e5aac65188808b4-Abstract-Conference.html
[L32]: https://arxiv.org/html/2611.35009v1
[L33]: https://proceedings.iclr.cc/paper_files/paper/2025/hash/05774fb74e863308c4b460c9f49f6918-Abstract-Conference.html
[L34]: https://proceedings.iclr.cc/paper_files/paper/2026/file/f54c9fc57aa6e1c72400cc127917fcf8-Paper-Conference.pdf
[L35]: https://proceedings.mlr.press/v267/bashari25a.html
[L36]: https://arxiv.org/html/2609.33610v1
[L37]: https://proceedings.mlr.press/v329/xu26a.html

