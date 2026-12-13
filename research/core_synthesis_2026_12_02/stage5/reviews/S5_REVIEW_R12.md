# PR #104｜R12 獨立增量審查：由機制診斷轉向可驗證的自然任務效用

**審查版本：[`7ec6d3473939491b8972909c9cfc0023467bc973`](https://github.com/kuo1234/time-series-research-discovery/tree/7ec6d3473939491b8972909c9cfc0023467bc973)**  
**比較基準：R11，`b65a589`；審查日期：2026-12-11（Asia/Taipei）**  
**請求：[PR #104 留言 7610270316](https://github.com/kuo1234/time-series-research-discovery/pull/104#issuecomment-7610270316)**

## 總判決

**【中】【推論】建議收斂論文，不全面轉向新模型。** GEO 與 W2-Q 的主要負結果成立，但不等於機制在自然資料不重要。A12 的幾何交互與接縫控制已形成更扎實的診斷貢獻。完成既定 HEADROOM、W2-R、ALIGN 及 Stage 7；只在自然錯誤與可改善空間均獲支持時，另開一次小型、以實際錯誤為目標的監督實驗。EDB 可接線，尚不可評分或解封；Phase 2 的外測資格亦須先與正式契約統一。不要以更多探針正結果延長已停止的方法線。

## 範圍、證據與限制

- 以下只審 `b65a589` 之後的新增與修正，不重新翻案 P5 或 R11 的既有判決。所有 repo 相對路徑均以 `research/core_synthesis_2026_12_02/` 為根，行號對應本次指定 commit，而非未來更新的 HEAD。舊 R11 報告亦讀取本次附檔作為比較基準。
- 【事實】指可由提交文件、程式片段、CSV／JSON 或本次重算核對的內容；執行日誌自述會明確標成「作者／代理報告」。【推論】指識別判斷、解讀與未驗證的建議。嚴重度表示對結論或門禁的重要性，不表示已發生標籤洩漏或研究不端。
- 本次實際重算 GEO 的逐序列組級對比、W2-Q 的 511 條序列自然指標及人工探針組值、A12 的已存分解估計與接縫交叉逐組對比。完整表與方法見末節。原 CI 若未獨立重抽，皆保留為作者提交的 CI；沒有把 CI 轉錄稱為獨立重算。
- 靜態核對 S7_A4、Phase 2、ALIGN 的實作報告與重要程式片段；EDB 以修正案、工具接線狀態及 Sonnet 三輪審查為依據，未重跑 63 項測試或取得實際保管區證據。HEADROOM、W2-R、ALIGN、Stage 7 候選及 EDB 在本次 commit 尚未有可判定的正式結果。未取得正在執行的遠端機器、未跑 GPU／模型、未讀 EDB 實際標籤，未寫入 GitHub。HEADROOM 執行中的實際程式、W2-R 序號事故的遠端影響收據等未能由本次已核對提交完整重現，因此不能為其背書。本文不是全面逐檔稽核，也不是新一輪獨立文獻搜尋；新意邊界沿用 R11 已核對的相鄰工作與本次 prereg 的引用。

---

## 1. 戰略：先收斂什麼，何時才值得轉向？

### 1.1 【中】【事實】現在的卡關是機制導向修正未建立自然任務的主要增量，不是所有方法都沒有訊號

依已提交結果：

| 路線 | 實際成功的部分 | 未成立的部分 | 證據用途 |
|---|---|---|---|
| P5 RR | EGR-RR 相對 PCW-x30 在開發池約 +.100 VUS-PR | RR 特異增量及完整選擇條件未通過，STOP | 監督式讀出有開發增益，不證明 RR 有效 |
| GEO | E1 歸因契約中的弱目標 ΔR 接近零 | 主要 G1、G3 相對 G0 均未達標 | 表示／幾何改變的人工探針效應不能保證自然排序增益 |
| W2-Q | W1a 正常 ΔQ 對兩個對照均下降 | 兩個自然 halo 主對比未達標，弱 C 守衛未過 | 對指定生成介入的穩健性改善，不等於自然 halo 修復 |
| W3 | 所測預訓練視覺管線相對 random/raw 有較大優勢 | 尚未識別 CLIP 特有語言監督的優勢 | 選擇合理表示的動機，不是新方法 |

來源：`stage6/STAGE6_LOG.md:135–137,156–173,184–205`；`stage6/PREREG_GEO.md:73–81`；`stage6/PREREG_W2.md:201–228`；`stage7/PREREG_S7_P2.md:5–12`。P5 的決策保留 R11 結論。

### 1.2 【嚴重】【推論】「真正的大幅增益只來自監督與預訓練」不能作為已識別的因果結論

P5 的 +.100 是一整套訓練式讀出對免訓練 anchor 的差值，改變了表徵利用、模型容量、監督資料、混合讀出與分數建構。它不是只改「有無標籤」的因素實驗。RR−shuffle +.004 與選擇失敗，說的是沒有建立該 RR 增量，不是已證明 RR 的真效果為零。Stage 7 Phase 2 不用 RR 是合理的資源決策，但其 prereg 第 11 行「P5 證明它沒有增量」應改成「P5 未建立預登記的 RR 增量」。W3 中 pretrained/random/raw 比較也不完全同架構、容量、訓練資料與可用資訊，不能歸結為單一預訓練機制。

更重要的是，監督式 P1–P5 已有 UCR、INCART 退化史。開發集增益雖真實可重算，但沒有兌換成普遍轉移能力。不能因平均 +.100 就轉向規模更大的 supervised head，重啟同一問題。

來源：`stage7/PREREG_S7_P2.md:7–12,19–29`；`stage6/PREREG_W2.md:203–225`；`paper/draft/results_mechanism_draft.md:35–39`。

### 1.3 【中】【推論】值得收斂成的論文，不是「兩種機制都沒用」

建議主軸：**視覺時間序列自參照偵測中的證據傳遞、表示與距離幾何交互，以及受控機制改善的自然任務轉移邊界。** 可用英文工作標題 *When Local Evidence Is Not Local: Mechanism Diagnostics and Transfer Limits in Visual Time-Series Anomaly Detection*。

核心三層貢獻：

1. 在固定 renderer、query／reference 操作下，證明非局部分數膨脹與相似副本遮蔽可被介入；Q、R 不必是同一注意力機制。
2. 對 residual、位置均值、covariance、參考窗與實際 patch 追蹤的分解，顯示同一表徵改動因後處理幾何而得到相反效果；這是方法可解釋性與公平消融的重要發現。
3. 在既定自然任務、固定候選預算與強 anchor 下，展示人工探針改善的不足性；區分真正負效果、未確立增量及仍有小幅次要效益的結果，並以 HEADROOM 實測「錯誤還有多少可由指定 oracle 操作修補」。

這比再造一個 gate 更有辨識度。但論文仍須有一個真正對自然錯誤的橋接分析，否則容易被認為是在合成素材上製造機制，再於不同任務展示負結果。

來源：`stage6/agents/S6_E1/S6_E1_REPORT.md:420–506,508–563`；`stage6/PREREG_HEADROOM.md:5–11,18–51`；`paper/draft/results_mechanism_draft.md:5–33`。

### 1.4 【中】【推論】唯一推薦的條件式轉向：自然錯誤分解後，以候選排序的直接監督為最小檢驗

不是直接轉向另一個 backbone 或新的 residual gate，而是先回答：**自然資料中被漏掉的事件，究竟是沒有局部可分訊號、被同窗強事件遮蔽、被參考匹配壓低，還是分數／候選預算分配失敗？**

可用現有凍結的點／view score 和標籤先做低成本事後診斷：

- 以事件為索引，固定 1% 候選預算和 NMS，記錄首個命中 rank、漏失事件、事件內覆蓋率（真正點級覆蓋）、重複候選所消耗的唯一時間點預算；標註與邊界容差事前固定。
- 對 false-positive normal 點區分有無與事件共窗，以及是否被其他事件污染的參考支援；對 false-negative 事件按相似副本／正常參考匹配、事件長度及有效參考數分層。標籤只進診斷，不進部署特徵。
- 用 H0、H-R、H-Q、H-RQ 的同一序列、同一事件配對，報告真正被救回的事件及新引入的錯誤；不要用整體 VUS 的差值替代錯誤歸因。

若 HEADROOM 有實質增益且上述自然錯誤族能被標籤以外的特徵辨識，再開一輪獨立 pilot。建議同樣 source-group split、相同監督預算、同一候選 head：A＝數值局部／週期特徵，B＝凍結 CLIP 欄 token，C＝兩者同容量融合；若 ALIGN 明確成功，才把正確時間對齊的配對特徵作預先指定的替換或第四臂。配對樣本以真實事件／難正常候選構成，與普通 soft-BCE 同樣取樣與損失預算；測試一個直接服務固定候選預算的 event-vs-hard-normal 排序目標，而不是再加入人工尖峰一致性。容量、分割、normalization、候選預算均對齊，避免把更多標註或模型容量當成方法新意。

一個可採用的事前 go/no-go 範例（**新計畫提案，不是已登記判準**）：相對最佳事先固定的自然監督基準，1% 候選事件召回的組等權差 ≥ +.03 且 CI 下界 > 0；AP 不下降超過 .01、各重要來源層不退化（點守衛，非正式非劣性），並在目標自然錯誤族上有同向的絕對救回數。若目標是 VUS 而非候選篩選，先固定 VUS 為主要終點，不准看結果後互換。沒有未曝光來源時，仍只稱開發探索。只有一次、無結果後調參。若 W2-R/ALIGN 或 Phase 2 已能回答同一問題，就直接使用其既有對照，不重複訓練。

新意可能在「以自然錯誤族與可修補性界定何時需要哪一種證據」及受控驗證，而不是 event-ranking、融合或 attention 元件本身。R11 所列 RegAD、InCTRL、ClearCLIP、CLIP Surgery、DeCLIP 等先例仍適用；不能宣稱 alignment、雙路徑或 residual weighting 是首創。

來源：`stage6/PREREG_HEADROOM.md:29–51`；`stage6/PREREG_ALIGN.md:5–8,15–25`；`stage7/PREREG_S7_P2.md:12,14–29,46–50`；前輪 R11 §8（附檔）。

---

## 2. 「探針有效、自然無效」是否本身足以成為貢獻？

### 2.1 【中】【事實】確實有 probe-to-task 的不一致，但三條方法線不能當成三個獨立、等價的重複實驗

GEO 的機制動機來自 E1 已曝光人工 probe，GEO-A1 又把同主機 W1a 重現延後。W2-Q 的人工 probe 和訓練使用同一類 W1a/W1b′ 生成規則（來源組有外折隔離），而自然 halo、VUS 與弱 probe AP 是不同測量。P5 是距離剖面特異性與模型增量的不同問題。因此三者共同支持「指定機制干預的正結果不能自動轉移」，但不是同一機制修正的三個獨立驗證，也不是已完成自然錯誤的因果歸因。

來源：`stage6/PREREG_GEO.md:5–16,54–57,66–71`；`stage6/PREREG_W2.md:198–228`；`stage6/agents/S6_W2Q/S6_W2Q_REPORT.md:377–421`。

### 2.2 【嚴重】【推論】至少要區分六個競爭解釋；現階段不能選定「機制損失本來就很小」

| 競爭解釋 | 已有支持／保留 | 最小區分方式 |
|---|---|---|
| 機制在自然資料不常發生 | 尚無自然 headroom；W1a 的 spike／固定副本配置是人工條件 | 按事件及 view 報告自然受影響比率，含無可修復支援的部分 |
| 機制存在，但 x30 已緩解 | GEO k3 的改動效果正、x30 負；E20 既有證據與此相容 | H0 同時測 k3/x30；如值得另做，同近鄰數控制聚合規則，不把 count 與 aggregation 混成一個因素 |
| 修正本身破壞表徵區別力 | A12 的 b/d 用 a-PCW 落在窄錐；GEO G2 更差 | 同 anchor 的 normal-vs-event 排序、原始分數及 IQR、rank/angle 診斷與實際匹配座標 |
| 人工與自然分布不匹配 | 人工重複、接縫、強尖峰的統計結構與自然標註異常不同 | 自然共窗／重複事件的重放，負對照、強弱事件及新來源分層 |
| 指標對目標機制不敏感 | 自然 halo 只涵蓋 173 組；VUS、AP、候選召回測不同目標 | 報逐點、事件及候選預算終點，原始分數與局部 paired error，避免只挑有利指標 |
| 修正目標及監督不對 | W2-Q 弱 A AP 下降，context loss 是正常相容性排序，並非自然情境異常真值 | 在同標籤、同容量、同 train/test 來源組下比較真正自然難例監督與普通 head |

不能以 A12 有效 rank 低直接推出自然損失由 rank 塌縮造成；不能以 x30 下表現差直接推出副本遮蔽已不存在；也不能因自然 halo 的 CI 包含零而宣稱人工探針沒有價值。以上皆待分開檢驗。

來源：`stage6/agents/S6_E1/S6_E1_REPORT.md:448–480,508–535`；`stage6/agents/S6_GEO/results/GEO_per_series.csv`；`stage6/agents/S6_W2Q/W2Q_ANALYSIS_RESULT_RETRY7_RESUME7.json:natural_oof.sequence_rows,preregistered_guards.definitions`。

### 2.3 【中】【推論】要把負結果寫成論文貢獻，最值得補的不是更多模型，而是跨測量的共同支援

建議在所有方法使用同一批自然序列，對同一事件同時比較 baseline rank、oracle rank、模型 rank，以及人工 probe 對應的 error family。若人工 probe 有大效應，自然同類錯誤很少，這是發生率差異；若同類錯誤不少但 oracle 提升小，才支持指定干預效用有限；若 oracle 改善而模型失敗，才需要追問修正方式。用 group-macro paired effect、有效組數、分層與 leave-one-group-out 做不確定性描述。

注意不要把「偵測分數發生變化」叫作「修正了錯誤」：一個對所有輸入輸出近似常數的模型也可使 ΔR、ΔQ 很小，卻完全無法偵測。機制 probe 必須同時保護正常與異常可分性；若能在自然候選預算中找到被救回的事件，才有部署價值的直接證據。

論文可在尚未有新方法成功時先完成機制診斷篇；是否具備特定會議／期刊的發表競爭力，仍取決於自然錯誤橋接、基準完整性與外部證據，不能因負結果多就保證可發表。

來源：`stage6/PREREG_HEADROOM.md:18–51`；`stage6/agents/S6_E1/S6_E1_REPORT.md:467–480`；`paper/CLAIMS_LEDGER.md:H30–H32,I09,J06,J07,L01,L02`。

---

## 3. HEADROOM：可執行的 oracle 診斷，但不是數學上的機制上界

### 3.1 【中】【事實】設計的共同 baseline 與標籤 oracle 揭露是正確起點

H0 與 GEO 的 G0 同一 P5 管線；H-R 排除所有與標註異常重疊的參考視窗，少於 3 個時回退；H-Q 只改正常點的 stitch，若無不含異常的覆蓋窗回退；H-RQ 先移參考再改 stitch。以 511 條／381 組 group-macro VUS-PR 比較，另報 AP、1% 召回、長事件相關指標與 k3。這是合理的、容易解釋的標籤知情干預，而且 prereg 在結果前明確限定不可部署。

但截至指定 commit，正式 HEADROOM 數字與執行碼未能由本次檢查取得；以下是對設計的審查，不是宣稱已核對其遠端實作。

來源：`stage6/PREREG_HEADROOM.md:3,13–35,48–56`。

### 3.2 【嚴重】【推論】H-R 不是「完全消除副本遮蔽」；它同時改參考數、參考分布與可用正常支援

- 一個與異常重疊的參考窗大部分可能是正常內容；整窗移除會丟失真正有用的正常重複。A12 的 patch 追蹤正顯示被選中的副本窗大多不是事件形狀本身。
- 原本 PCW／renderer 若使用全序列，異常仍可影響位置均值、covariance、正規化及 query token。保留這些狀態是在測「固定既有幾何下的參考池移除」，不是清除所有污染。若再估 PCW，則同時介入表示幾何，要另報，不能偷偷替換 H-R。
- 移除參考會改變 x30 的有效近鄰數與距離順序統計；即使全為正常參考，隨機刪除等數參考也可能使分數變大。故 H-R−H0 不是純副本因果效應。
- 高異常負荷、短序列、週期／模式不足者最可能觸發少於 3 個參考的 fallback，而這些恰是可能需要修復的資料。fallback 稀釋總體效果，不等同無 headroom。對 x30 來說「至少三個」也不是所有情況下的數學必要條件；它是共同 k3/x30 安全契約，應清楚命名。

最小必要報告：原合法數、移除數、剩餘數、x30 實際聚合數、fallback query 比例、受影響事件與正常點分數、每組相應 n。若作者尚未固定，可另登記為描述性的等量正常參考刪除 sham（相同 query、相同剩餘數與幾何，隨機種子固定）；在可用的配對中區分「只是少了參考」與「特別移除污染參考」。不把新增 sham 的結果改成原主要判定。若已執行，不得改既有臂，只追加受限診斷。

來源：`stage6/PREREG_HEADROOM.md:22,24,46,50–51`；`stage6/agents/S6_E1/S6_E1_REPORT.md:480–506`。

### 3.3 【嚴重】【推論】H-Q 只測 clean-view stitch 的可修補性；既非 oracle 最佳排序，也不保證消除 halo

即使正常點沒有和異常直接共窗，其分數仍可能經 reference 或全序列 PCW 統計受異常影響。反過來，有用 context 也可能只在共窗內，移除 view 可能傷害自然正常點的判斷。此外 H-Q 的正常點改分數、異常點維持原分數，本身使用評估標籤，從可部署角度是特權資訊。這沒有問題（已明示 oracle），但不得把所得增量當作可實現的方法增益。

對固定點而言，乾淨窗的平均分數不必低於原平均；H-Q 不保證分數逐點下降，也未必提高 VUS 或 AP。從窗口移除到 score 排名的非線性，表示 H-Q 既可能低估所有可達修正，也可能高估任何無標籤修正的效用。沒有乾淨覆蓋窗的近事件正常點，尤其是多事件與長事件邊界，全部 fallback；其比例必須和 ΔQ 一起閱讀。

建議實作明定：同一 view 的 interpolation、stitch 權重、有效索引、邊界、最後一個 patch、不同 view 數的正規化與缺失回退。H-RQ 先套用 H-R，若某正常點沒有 clean view，應維持 **H-R 的該點分數**，不是重置 H0；異常點同理維持 H-R，否則交互對比還混入回退政策。需用有重疊的合成 fixture 逐點核對這一點；若現實作選了不同定義，保留原結果、具名說明，不能無聲改值。

可追加一個等 view 數、相近 phase／位置的 label-blind sham，或另算一個明確標為「逐點最有利的特權排序診斷」的數值 envelope；後者須限制可選分數集合，不是自然可部署上限。第一輪不需要為了追求更高 oracle 數字加入更強 label manipulation。

來源：`stage6/PREREG_HEADROOM.md:23–27,46,50,54–56`。

### 3.4 【中】【推論】交互項可算，但不是兩個自然致錯機制的可加因果分解

`(H-RQ−H0)−(H-R−H0)−(H-Q−H0)` 在共同資料與確定的四臂操作下是 VUS-PR 層級的二階差分。VUS/AP、近鄰統計、stitch 與 rank 都非線性；因此交互項可以描述兩種 oracle 操作是否有互補／重疊，不能當成注意力路徑或自然錯誤百分比的分解。H-R 與 H-Q 也可能藉同一個分數路徑產生作用。

現規則第 45 行擬報「已觀察到的方法增益占上限的比例」。W2-Q 的 Q2−Q1 是監督 head 之間的差，H-Q 是 PCW-x30 的特權 stitch 差，基準及分數來源不同，**不能稱為修復率**。GEO 的 G1/G3 可與同一 H0 對照，但改表示和幾何，仍不是單一 R 介入；負的分母、跨零 CI、小分母時也不應計百分比。最多並列絕對差值，若同一 baseline、同一臂、同一 metric 有正且穩定的診斷 gap，可描述比值並明示其非上界性質。W2-Q 若要比較自己的 Q head oracle，另以 Q1 固定 checkpoint/view 分數做同契約診斷，不能偷換 baseline。

來源：`stage6/PREREG_HEADROOM.md:31–46`；`stage6/PREREG_GEO.md:25–35`；`stage6/agents/S6_W2Q/W2Q_ANALYSIS_RESULT_RETRY7_RESUME7.json:natural_oof.paired_contrasts`。

### 3.5 【嚴重】【推論】保留原三個分級，不接受其強因果文字

原規則是全體點估計 < .02、.02–.05、≥ .05。可保留為預先指定的資源配置分級，但三者只是操作化效果門檻，沒有 universal clinical/practical significance 的依據。

- `<.02`：指定 oracle 在本管線與本有效集合上的平均增量小。若 CI 上界仍 ≥ .02、fallback 多或某一族明顯受益，不可說機制不重要。負的 headroom 尤其可能是移除有用資訊的代價，不表示機制的負上限。
- `.02–.05`：具有潛在改善空間，視 CI、適用支援、sham、自然錯誤組成再決定；不是已證明可部署增量。
- `≥.05`：指定特權操作有較大平均增量。不能立即推論先前修正失敗「應歸因於修正方式本身」；label-informed selection、不同 support、指標非線性與分布不匹配仍是替代解釋。

請把原分類照實報出，另以 CI 與資料覆蓋限制解讀，不追看結果再移動 .02/.05 的界線。不必取消已進行的 HEADROOM。建議名稱改為「label-informed intervention headroom」或「標籤知情的可修補性診斷」，不是「oracle upper bound」。

來源：`stage6/PREREG_HEADROOM.md:38–46`。

---

## 4. GEO 與 W2-Q：數字、判決、哪些好結果可保留

### 4.1 【輕】【事實】GEO 主要對比由逐序列 CSV 重算一致，負判決無需翻案

以下是本次依組等權重算的 VUS-PR 差；全體 511 條、381 組，層內另聚合（分層組數不能相加成獨立 n）。

| G 相對同讀出的 G0 | 全體 | UCR | MULTI | NONUCR |
|---|---:|---:|---:|---:|
| G1 x30 | −.046068 | −.150594 | −.048649 | +.048869 |
| G3 x30 | −.010483 | −.103290 | −.011960 | +.066790 |
| G1 k3（描述） | +.031858 | −.130787 | +.040296 | +.081174 |
| G3 k3（描述） | +.020269 | −.071451 | +.024812 | +.050147 |

G1 x30 的提交 CI [−.0616,−.0308]，G3 x30 [−.0220,+.0008]；兩者都沒有通過 +.01、CI 及各層點估計守衛。G3 的 CI 雖跨零，但其上界小於原本的 +.01 目標，足以在這批開發資料與這個固定管線下排除預期大小的平均增益；仍不能說兩方法等效。G1 是整體負方向確立的有害單路徑。G2、G4 分別比 G0 −.351738、−.241892。GEO 的結束規則應保留。

來源：`stage6/agents/S6_GEO/results/GEO_per_series.csv:group_id,stratum,vus_G0_x30,vus_G1_x30,vus_G2_x30,vus_G3_x30,vus_G4_x30,vus_*_k3`；`stage6/PREREG_GEO.md:39–52,73–81`。

### 4.2 【中】【事實】k3 正向訊號是真實的描述性線索，但強 anchor 下增益消失

本次再以相同組、相同資料重算：

- G1 的表示／幾何改動在 x30 的增量減去其 k3 增量＝−.077926（兩個讀出的差分之差；LOO 範圍 [−.079534,−.075030]）。
- G0 x30 約 .606171，G0 k3 約 .540114；兩者差約 +.066058。
- G1 k3 約 .571971；對 G0 x30 仍為 −.034200。G3 k3 約 .560383；對 G0 x30 仍為 −.045789。
- G3 x30 在 NONUCR 的 +.06679（提交 CI 約 [.032,.1042]）是值得揭露的探索性異質性，不宜現在把 NONUCR 定義為新適用域，或重新選擇 k3 當主要臂。UCR 的傷害尤其明顯。

這支持「改動效果依賴近鄰聚合方式」；還不能識別是 x30 本身已消除遮蔽、不同近鄰個數、或兩種因素交互所致。若 HEADROOM 的 k3 / x30 都報出，應與這個讀出交互一起解釋。不要事後調 G3 權重或另開 GEO2。

來源：同上 CSV；`stage6/STAGE6_LOG.md:166–173`。

### 4.3 【中】【事實＋推論】GEO 的 oracle chooser gap 小，不等於所有融合的上限小

`max(VUS(G0),VUS(G1))` 是每序列知道真實效能後，在兩個已固定臂間挑選的 oracle。本次重算全體 macro 增量 +.027873，UCR +.023822、MULTI +.020954、NONUCR +.082493。G1 逐組差值為正 134/381，負 243、相等 4；逐序列勝率與組內勝率的 macro 是不同統計量。作者報告的 32.7% 是逐序列勝率，不要寫成正向組比例。

此 oracle 只界定這兩個全序列選擇動作的最佳結果，不限制 point/column/event 級融合，且 NONUCR 的 gap 並不小。它是合理的停止資源判斷，並不是「兩個分支不存在互補訊號」的證明。

另有 G3−G0 的 point AP +.012679（作者提交 CI [.0017,.0235]），但固定 1% 候選召回點估約 −.0162、UCR −.1964。故不能用 AP 翻案，也不應省略 AP 的正向訊號。這正是「任務終點依賴」的證據。

來源：`stage6/agents/S6_GEO/results/GEO_per_series.csv:vus_*,ap_*,rec_*`；`stage6/agents/S6_GEO/S6_GEO_REPORT.md:60–119`；`stage6/STAGE6_LOG.md:164–173`。

### 4.4 【輕】【推論】GEO-R1 是可接受的結果後名稱補充，但不是原預登記通過判決

GEO-A1 在 147/511 已完成而尚無評估數字時補 POSITIVE_SMALL 與 G0 管線契約；這是執行中修正，必須保留「何時知道哪些輸出」的記錄。結果後 GEO-R1 的確遇到未覆蓋格：G3 CI 跨零，G1 CI 完全負。把它記成 `GEO_NO_GAIN_SINGLE_HARMFUL` 合理，因為沒有改估計量或宣稱成功。建議結果表同時保留原 `NO_LISTED_ROW`（原表不完備）、P1/P2 的原始 false，以及結果後命名，不把新增標籤說成事前規則。

G0 是 P5 的 lab.readout＋官方 evaluate_one，不是 S4_BENCH 全管線的同義詞。兩種管線在抽查序列的 VUS 差可能達 .108；GEO 與同主機 HEADROOM 可配對，不能直接把其 .6062 和 S4 的不同讀出總平均拼接成效能提升。

來源：`stage6/PREREG_GEO.md:60–81`；`stage6/agents/S6_GEO/S6_GEO_REPORT.md:25–56`。

### 4.5 【輕】【事實】W2-Q 12 個自然任務對比已由逐序列獨立彙整，六項守衛結論正確

| 對比 | 主要 halo（百分位點） | 長事件命中 @1% | Point AP | VUS-PR |
|---|---:|---:|---:|---:|
| Q1−Q0 | +2.173906 | +.009389 | +.004575 | +.007448 |
| Q2−Q1 | −.126288 | +.007759 | +.008503 | +.003198 |
| Q2−Q3 | +.815940 | +.008463 | +.003956 | +.001115 |

Q2−Q1 的 halo CI [−1.626560,+1.378463]，Q2−Q3 [−.906678,+2.480756]；兩者均未確立下降。長事件、VUS 與 W1b′ context 點守衛通過，weak-C probe AP 不通過；6 個檢查 3 個 true，正式方法判準未成立。刪 `Ga0a2572901d0` 的已提交事後敏感度仍是 3/6，並非原模型重訓或對照問題已完全消除。

特別要區分：自然 AP/VUS 有 511 條、381 組；自然 halo 只有 296 條、173 組；長事件命中有 181 條、173 組。兩個 173 不能假設就是相同的組。halo 是百分位差的百分點（0–100 尺度），不是 probe 的 IQR z。Q2−Q1 自然 halo LOO [−.301922,+.071152]，拿掉一組即可改符號；Q2−Q3 LOO [+ .611012,+1.141622]。這支持不應宣稱自然抑制 halo。

來源：`stage6/agents/S6_W2Q/W2Q_ANALYSIS_RESULT_RETRY7_RESUME7.json:natural_oof.sequence_rows,natural_oof.paired_contrasts,preregistered_guards,sensitivity_analysis`；`stage6/agents/S6_W2Q/S6_W2Q_REPORT.md:446–460`。

### 4.6 【中】【事實＋推論】point AP +.0085 應當報，不能寫成 W2-Q 完全沒有自然效用

Q2−Q1 的 AP +.0085032355（+0.85 百分點），提交 95% CI [.00269578,.01470542]，212 組為正、142 負、27 tie，LOO [.0075445,.0091366]。此結果在這批已曝光開發資料、此對照下的平均方向相對穩定。但 Q2−Q3 的 AP +.003956、CI [−.002145,.010194]，不能區分指定選擇性目標和一般 benign regularization 的特異增量。AP 是次要、未作涵蓋所有對比的多重校正，非主要通過條件；VUS-PR +.003198 的區間亦含零。

推薦正文：

> 在預先指定的自然 halo 終點上，W2-Q 未建立相對普通 head 或 benign 對照的改善；相較普通 head 的次要逐點 AP 增量為 +.0085（95% CI [.0027,.0147]），但相較 benign 對照未建立 AP 增量，VUS-PR 亦未確立差異。

不要寫「沒有任何自然增益」，也不要寫「選擇性時間證據學習已成功」。不把次要 AP 作為事後選模／外測資格。

來源：同上 JSON `natural_oof.paired_contrasts.Q2-Q1.point_ap`、`Q2-Q3.point_ap`、`preregistered_guards`；`stage6/STAGE6_LOG.md:187–205`。

### 4.7 【中】【事實＋推論】人工 probe 的成功與代價都必須報告

W1a（40 組）Q2 相對 Q1 / Q3 的正常 ΔQ z 分別 −3.597920 / −3.461283，raw 差 −.206214 / −.174998，提交 raw CI 皆低於零。所以效果不只是各臂 IQR 分母造成；它確立的是指定共窗尖峰介入的訓練目標效果。可是 weak-A AP 分別下降 −.047622 [−.091619,−.007777]、−.056999 [−.109275,−.008660]。weak-C AP Q2−Q1 為 −.003981，不能視為無傷害；weak C 的正例同時包含強尖峰與弱事件，不能稱為純弱事件的 AP。自然標籤沒有 weak subtype。

W1b′ 13 組：C_ctx Q2−Q1 +.740370 [−.100364,1.705780]；Q2−Q3 +1.545024 [.089079,3.160575]。其 C_ctx−mask 對比的兩個 CI 都包含零。這顯示可能學到人工正常相容性排序，但不證明學到「保留真正有用 context」。依 W2-I 所有格子本來就是 normal，L_context 要求相容性排序，與自然 contextual anomaly 的真值不同。這個監督契約已揭露，不宜在寫作時把它改叫 contextual anomaly classification。

自然長事件 guard 其實是每序列長度 tertile 內的 1% NMS event recall，不是事件區間中被覆蓋的點比例。「長事件覆蓋」請改成「長事件分層的候選命中率」；若另算真正 coverage，列作另一終點。這不是原指標數字計算錯誤，但會改變結論的語義。

來源：`stage6/agents/S6_W2Q/W2Q_ANALYSIS_RESULT_RETRY7_RESUME7.json:w1_probe_analysis.W1a.ensemble.paired_contrasts,w1_probe_analysis.W1b_prime.ensemble.paired_contrasts,preregistered_guards.definitions`；`stage6/PREREG_W2.md:217–228`；`stage6/agents/S6_W2Q/S6_W2Q_REPORT.md:417–421,446–460`。

### 4.8 【中】【推論】W2-Q 的負結果不應被解讀為「凍結 ViT 不可學習」或「context 沒用」

Q0 515,201 參數，Q1/Q2/Q3 748,161（增加 232,960，約 45.2%）。多層 Q1−Q0 的 halo 變差不是純 layer 因果效應。Q2/Q3 同容量及 Q1 教師已做得較公平；但每折只有 9–12 個 W1b′ 訓練來源組，每個 Q2/Q3 fit 的 context draws 約 192,000–199,680，具極高重複抽樣，同一生成器的外折 probe 不等於新生成器／自然異常的泛化。loss 大小與梯度表應照報，不因人工 probe 大幅下降就改 λ、margin 或新增強監督。自然 halo 的 173 個適用組與長事件命中不足覆蓋整池，也不能從無顯著結果推出自然效應普遍不存在。

依執行報告，W2-Q 分析曾因 sklearn 未裝而中止；vendor 的 VUS 程式與對方 TSB-AD 1.5 SHA 一致，3 條 Q0 分數的 VUS parity 恰相同。這是重要的環境驗證，但不是所有臂／全部 metric 的實測 parity。應保留舊分析未完成的紀錄、overlay 版本與凍結分數 hash，禁止在恢復分析時重訓或更換候選。注意 W2-Q 用固定 sw=100 的 lab metric，GEO 用官方 whole-series harness；不能把二者不同 baseline 的效能差直接當成監督相對 oracle 的比例。

來源：`stage6/agents/S6_W2Q/S6_W2Q_REPORT.md:315–356,358–421`；`stage6/PREREG_W2.md:217–228`；`stage6/PREREG_GEO.md:33–36`。

---

## 5. S6-A12：R11 的識別補充是否解決？

### 5.1 【輕】【事實】A12 是有實質價值的修復，尤其因為原本的簡單 covariance 假說沒有被護航

S6-A12 是看過原 E1 結果後登記的描述性分解（非新確認）。它交叉位置均值與 covariance 來源，追蹤真實 matching patch，交叉近端／接縫與遠端，並加入第二個隨機 ViT 與位置分層控制。提交報告列出全部 24 格與兩種契約；作者另記錄對應主 E1 13 個格子的 raw 估計回歸差為 0，並有 NPZ／JSON 重建與測試。這比再用單一 residual 指標支持故事可信得多。

原先「反轉主要隨 covariance 來源改變」的事前讀法沒有成立，作者在日誌撤回。這應保留為論文的自我否證，而不是刪掉原假說。此處我實際重算的是 JSON 分解估計的代數及下節接縫逐組數字；NPZ 逐 patch、bootstrap 與 GPU 計分的重現是作者在 §11.7 的紀錄，不是本次獨立重跑。

來源：`stage6/STAGE6_PLAN_DRAFT.md:481–499`；`stage6/STAGE6_LOG.md:139–154`；`stage6/agents/S6_E1/S6_E1_REPORT.md:403–418,574–590`。

### 5.2 【中】【事實】重算 b 的均值×covariance 分解，核心結論成立

令 a 為標準表示、b 為移除末層 residual 保留 FFN；μ 與 Σ 來源分別固定 a 或變體 own。raw 弱目標 ΔR：

| 變體／幾何 | ΔR |
|---|---:|
| a(a,a) | −.0279240365 |
| b(a,a) | −.0022139140 |
| b(a,own) | −.0000908221 |
| b(own,a) | −.0239939454 |
| b(own,own) | −.0660123370 |

從上述數字重算：

| 分解量 | 重算 |
|---|---:|
| 固定 a 幾何的表示效應 b(a,a)−a(a,a) | +.0257101225 |
| 固定 a 均值、只換 covariance | +.0021230919 |
| 固定 a covariance、只換均值 | −.0217800314 |
| 均值×covariance 二階差分 | −.0441414835 |
| 兩來源皆 own 的幾何效應 | −.0637984230 |
| 管線總效應 b(own,own)−a(a,a) | −.0380883005 |

分解吻合報告。只有兩種統計量一起改才出現相對 a 的大幅加重。正的表示效應抵銷負幾何效應，故 −.0638 / −.0381 ≈ 1.675；這是有相消的代數比，不是「167.5% 的生理／自然因果責任」。各臂皆 L2 normalize，整體正比例 rescale 不能單獨改 cosine。固定 a-PCW 下 b/d 的共同偏移、低有效 rank 及窄角度分布，支持它不是中性的表示對照；只看 probe ΔR 接近零會高估辨別力。另一方面，自有 PCW 使角度更分散也不保證自然性能（G2 大幅退化），所以 rank 大小不是已證實的媒介。

來源：`stage6/agents/S6_E1/results/S6_E1_a12_decomp_tracking_seamx.json:cell_results.<cell>.w1a.weak_dr.raw.estimate,decomposition.w1a,cell_results.<cell>.geometry`；`S6_E1_REPORT.md:420–480`。

### 5.3 【中】【事實＋推論】「副本窗吸引」與「異常 patch 匹配」的區分，是很值得寫的負例

| 契約 | 最近窗屬副本槽（等權／讀出加權） | 最近 patch 落入副本形狀（等權／讀出加權） |
|---|---|---|
| a 完整 PCW | .688 / .758 | .293 / .426 |
| b 自有 PCW | .978 / .977 | .188 / .177 |
| d 自有 PCW | .992 / .991 | .195 / .176 |

第 3 近窗亦有類似情形。b/d 的 DF（不相似異常）也有約 .73/.80 最近窗吸引，故此前「69→98–99%」不能表述為異常圖形匹配率。copy slot 是 window identity；形狀 footprint 才是操作化局部事件 patch 身分。反過來，形狀外的 patch 在 ViT 中仍可能含事件傳遞的資訊，不能據此認定其匹配是純背景偽影。要說的是**匹配支援落在含事件的整窗，但未必直接落在事件的像素足跡**。實際相似性特異 DF−R1 的正對比仍保留，與整窗吸引同時存在。

建議將表中兩個條件並列，而不再用 99% 作單一圖形因果說明。所有 tracking 比例為已提交工件摘要，未在本輪重新讀 NPZ。

來源：`S6_E1_REPORT.md:482–506,569–570,580`；A12 JSON `cell_results.*.tracking`。

### 5.4 【中】【事實】接縫×遠端的主要 raw 對比已從 13 個逐組 JSON 重算；報告有一個尺度／條件應改清楚

標準 a 的所有 13 個可構造組：

| 對比 | 本次重算 raw |
|---|---:|
| 原始 C_ctx′ | .0301159793 |
| 遠端效應｜近端／接縫相容（wave） | .0229817763 |
| 遠端效應｜近端／接縫不相容（wave） | .0058141397 |
| 近端／接縫效應｜遠端相容 | .0243018396 |
| 近端／接縫效應｜遠端不相容 | .0071342030 |
| 遠端×近端／接縫交互 | −.0171676365 |
| 遠端邊際主效應（wave，平均兩種 near 狀態） | .0143979580 |
| 遠端邊際主效應（fill） | .0006853571 |
| 遠端邊際主效應 wave−fill | .0137126009 |

注意最後 .0137 是**平均兩個近端條件的邊際主效應差**，不是條件遠端效應 .0230 減 .0007。fill 在近端相容的條件效應為 .0013562881，不相容約 .0000144261。若論文比較同條件，可另報 .0229818−.0013563 ≈ .0216255（本次只算點估，不賦予新 CI）。建議日誌與表格將「遠端只換填充值」明寫成邊際量，以免混淆條件效應。7 組 seam-quality 子集：遠端相容條件 +.0132203789，邊際 wave−fill +.0081555925；方向一致。以上逐組 `contrasts_raw` 的聚合與 JSON 摘要一致。

來源：`S6_E1_REPORT.md:508–535`；`S6_E1_a12_decomp_tracking_seamx.json:cell_results["a|full-mean:a-cov:a"].seam_x_remote_per_group,seam_x_remote`。

### 5.5 【中】【推論】W1b′ 的識別更強，但尚未識別遠端「週期語義」或其有用性

原近端 [60,180) 與計分欄 6–8 的像素固定，遠端變化仍改分數；這個結果排除了「只有原近端兩個接縫才會造成 C_ctx′」的充分解釋。但是 `wave` 在新的遠端拼接邊界又引入變化，跳躍分布不同於 fill（報告的門檻比中位數約 .93 對 .55，54% 對 81% 通過）；fill 控制匹配邊界位置與常數填補形式，不匹配跨波形接合的斜率、相位及局部頻率偽影。近端/接縫效應本身也幾乎同樣大、交互為負。7 組品質子集仍非全新獨立來源或完全無接縫。

因此原來 H30 的撤回仍有效。可將新證據稱為「固定原近端與計分像素下的遠端區塊介入效應，含遠端波形與新邊界」，而非已證明模型利用正常週期的語義。若想再加證據，最小實驗是保留同相位／異相位遠端的邊界值、斜率與局部頻譜、共用 renderer 和 reference bank 的平衡配對；在固定近端時比較，只用事前同質的候選並報不適用組。**若 HEADROOM 指向自然錯誤不相關，不必為論文追求完全無瑕疵的生成器而無限追加 probe。**

來源：`S6_E1_REPORT.md:508–536,560–572`；`stage6/STAGE6_LOG.md:148–151`。

### 5.6 【中】【事實＋推論】key-block 的第二個 seed 與位置分層有用；結論仍是刪邊總效應，不是自然傳遞份額

已提交的 query-only 特異縮減（正常／弱）：CLIP .388/.489，DINOv1 .293/.419，random seed13 −.037/−.460，seed14 +.018/+.072。random 的兩個 raw 特異差 CI 均跨零；不是已證明 random 的效應等於零。DINO 遠距層正常約 .119、raw CI [−.0010,+.0040]，遠距控制本身的降低不能忽略。CLIP 在所測位置控制較穩定。8 套控制是同一組內的抽樣，不能把 40 組乘八作獨立 n；分層後也仍可能混有原 attention 質量、波形能量等差異。此處比較只涉及有限的兩個 pretrained checkpoint 和兩個 random initialization，不能證明「預訓練造成特異性」。

用多層 softmax 刪邊再正規化，會改變其他邊權重及下游 token，故主張只能是指定 query-to-spike edge deletion 對計分管線的總效應。不能把 .388、.489 解釋成自然直接因果路徑占比，也不能把剩餘的比例指定為 CLS 或間接 mixing 份額。A12 增加的位置控制提高 robustness，沒有變成完整 matched-attention causal mediation。

來源：`S6_E1_REPORT.md:538–558`；`results/S6_E1_a12_keyblock_pretrained.json:backbones.*.a12_analysis`；`results/S6_E1_a12_keyblock_random.json:backbones.*.a12_analysis`；R11 §3。

### 5.7 【中】【推論】論文可採用的三句最強限定主張

**E1：**「在所測人工介入與凍結表示中，末層 residual 移除對弱目標遮蔽的方向取決於位置置中與 covariance 的聯合來源；固定標準幾何得到的低 ΔR 伴隨表示幾何集中，不能被視為已建立的自然任務修復。」

**W1b′：**「在計分欄像素及原近端波形／接縫固定時，改變遠端波形與其接合仍造成同向分數差；近端／接縫效應相當，且存在非加性交互，因此支持非局部拼接敏感性，不單獨識別遠端週期規則的有用性。」

**Key-block：**「在所測 CLIP 和 DINOv1 checkpoint，特定計分 query 到尖峰 key 的刪邊比所測等欄數控制造成較大的 ΔQ 下降；兩個隨機初始化未確立相應特異下降，且 DINO 的控制效果依位置改變。這是指定介入的總效應。」

來源：`S6_E1_REPORT.md:448–506,508–563`。上述三句刻意不使用「純局部」、「已找到唯一原因」、「預訓練的自然路徑份額」等尚無證據的文字。

---

## 6. 結果前契約：W2-R、ALIGN、Stage 7 Phase 1／2

### 6.1 【輕】【事實】W2-I 的解讀表已處理 R11 主要問題，建議凍結，不再追著結果改

W2-I 在 A/B fit 已完成、但主模型與代理據報未開啟 A/B 外折指標、C 系列未產生結果的時點寫成。它已將 A 定義為固定共同 PCW 下的 query-feature baseline；承認全序列 PCW 是 label-free transductive 表示，非 reference-free pipeline。它也正確區分 R1 自然表現、R2 probe、R3/R4 點守衛及 C-scalar 的向量增量。F5 平均只有 1.31 個副本槽進入 C、C5 3.97，因此不能把 F5 當作八個配對皆含多副本的理想長事件實驗。

W2-A1 在 C 系列無指標前基於資源延後 C-xshuffle/C-scalar，主要 30 fits 保留。合理，但只要這兩個描述性對照未執行，就不可用 `W2R_CONTENT_SUPPORTED` 字面把整組特徵一致性增量解釋為「向量內容必要」。C-shuffle 的 d、Δt 來自 donor block、q−r 仍依當前 q 重算，破壞的是多項配對的一致性，並非純粹打亂 token 而其餘變數全相同。不要把未知的 C-scalar 當作已失敗；只有真正需要證明向量訊息時才補做既定對照。

來源：`stage6/PREREG_W2.md:198–236`。

### 6.2 【中】【推論】W2-R 在完成前要補的重點是輸入等價與全格網 provenance，不是再加 arm

1. 所有 fold×seed 的 A、B、C、C-shuffle fit 與 OOF/探針列完整，無重複、缺失、不同 fp16 store 或序號版本混用；同一組不跨 train/test；訓練 scaler 只用 training fold。
2. C-shuffle 事故的全域 sequence index 應為 seed 的唯一來源，對 fold 子集重取仍保持原值，不能局部重編。重算全池選擇 fingerprint 或抽查多折的跨 fold deterministic selection；確認已完成 A/B/C 的 store、checkpoint SHA 及錯誤前後的 code diff。遠端 `sequence_index_bug_impact_audit.json` 與實際執行 ledger 尚未由本次取得，3 條序列樣本與未進入特定驗證路徑的敘述只支持有限影響核查。
3. C 与 B、C-shuffle 的主對比固定，所有 seeds、共同有效集合與各來源層同時報告。C 勝 shuffle 未勝 B，只能說配對一致性有用；C 勝 B 而無 C-scalar，不能單獨識別向量增量。自然結果與 probe 一正一負仍依 W2-I 分開解讀。
4. P-REF 除各臂 own IQR 再報固定 B 分母、raw 及 absolute normal-repeat 增量；不得靠分母變大取得表面遮蔽改善。報實際被 K=8 去重選中副本個數與可用 support。

若訓練已經完成某些 fold，這些是結果前的驗證／揭露要求，不允許更換實際已訓練配方。若發現需改演算法的缺陷，停止並具名修正、保留舊輸出，不准在看指標後只重跑差的 fold。

來源：`stage6/STAGE6_LOG.md:175–182`；`stage6/PREREG_W2.md:201–215,230–236`；`stage6/agents/S6_W2R/` 已提交檔案清單。

### 6.3 【中】【推論】ALIGN-A1 重用 B/C 是合理的配對比較，不是獨立重現

ALIGN-A1 在 C 系列指標與 ALIGN fit 前更改主機，避免 43.6 GiB token store 在 30GB RAM 主機上造成 I/O 阻塞；改在同一台 kuo，重用 W2-R 的 B 與 C-full，另訓練 30 fits。這有助控制主機、資料、seed、選窗及 store，且節省資源。只有在下列條件成立時才能直接比較：重用的精確 checkpoint/OOF SHA、fold/scaler、fp16 store、selection、mask、有效資料集合、訓練配方與評估器完全一致；如 W2-R 發生任何重跑／資料契約改變，要同步完整綁定，而不是選最好的舊結果。AL1–AL4 的結果不應改 W2-R 判定。

已提交 ALIGN 報告確認 synthetic 四臂各 603,521 參數與 17/17 kuo 測試，實際 GPU smoke 尚被 gate 擋住。這是程式 readiness 證據，不是已完成自然訓練。小勘誤：報告第 13 行寫「30 fit receipts per arm」與 5×3＝15/arm、兩主要臂合計 30 的 prereg 不符；請核對執行 gate 實際期待的數量與欄位，不要因文字歧義造成多跑／重試。沒有結果前可機械修正計數文字／測試，不改配方。

來源：`stage6/PREREG_ALIGN.md:3,10–25,63–70`；`stage6/agents/S6_ALIGN/S6_ALIGN_REPORT.md:3–16,18–41,43–68`。

### 6.4 【中】【事實＋推論】ALIGN 的主要對照不只改 alignment；成功仍有價值，但主張需精確

C-full 是 225 個 patch global argmax；C-align 是 raw normalized cross-correlation coarse lag、同 row、±1 col soft matching；C-misalign 固定 seed、相同有限帶，但中心刻意錯位。因此 AL1（align−full）同時變換局部搜索限制、row 約束與 hard/soft aggregation，不是單因素 alignment 效應。AL2（align−misalign）較乾淨地檢驗在相同有限帶與 soft pooling 下，估計中心是否比錯位中心更有用。

程式已核對：`alignment.py:180–239` 的 lag 估計、normalized channel correlation 與 peak×peak separation confidence；`:287–316` 的錯位 center 選擇；`:397–465` 的 confidence fallback、中心 clipping 及同 row 三欄候選。這意味著邊界 clipping 會使估計 lag 不一定等於實際中心；不同位置的可用錯位中心分布也不完全相同。錯位中心刻意避開 ±1，但兩個 ±1 帶仍可能在中心距離 2 時共享一欄，並非所有 patch 必定互斥；這不破壞「中心錯位」的主定義，但不可把它寫成完全錯誤的對應或嚴格無訊號負對照。

結果前最值得補的報告／單測：同 label permutation 的 selection 不變；信心不足的兩臂都回到同一 frozen C-full patch；各層的有效 lag、fallback、邊界 clipping 比率、實際候選帶重疊、full/align patch 重合；同一原始序列或時序的多週期峰造成不唯一時不任意挑峰；近端／多變量轉換只用原始無標籤訊號。AL4 指定與 C-full 的固定對比，P-REF own 與 B 分母並列。禁止依 C 結果再改 τ=.05、b=1、信心=.05，或增加新的 lag 搜尋範圍。

即使 AL1、AL2、AL3、AL4 全過，最多說「在此凍結配對與監督契約下，估計時間對應比錯位對照更有用」。AL3 只是 C-align−B 點估 ≥0，並非已建立相對 B 的正增量；若期望在論文主張內容配對超越摘要，需區間和預定實質大小，不能把守衛當 superiority。RegAD 與 InCTRL 已是相鄰先例，這裡的新意是自然自參照任務中配對方式的受控證據，而非「先對齊再比對」首創。

來源：`stage6/PREREG_ALIGN.md:5–8,15–25,33–55`；`stage6/agents/S6_ALIGN/alignment.py:180–239,287–316,397–465`。

### 6.5 【輕】【事實】Stage 7 Phase 1 對 R11-5C/5D/5E 有實質工程修正；仍需以真實凍結入口驗收

S7_A4 §10 已報告：使用實際驗過 SHA 的 `s4_metrics.py` 位元組 exec，而非搜尋路徑匯入；所有 evaluator、zero-event、mechanism 與歷史表共用模組；資料收據綁定 589 cohort 以及 Eva-350 歷史表會讀取的 ID、NPZ 與 canonical x/label 陣列 hash；候選計算前逐 ID 重驗，每次載入再核對。解鎖由 5 個 bindings 增至 9 個。這直接處理了 R11 的兩個嚴重缺口，另有 decoy module／改同名 label／改 x 等負例，報告記 118 tests 通過及 mutation 測試。R11 parity 不能套候選 2% mask 的規則也已更正。這些可接受為程式層修復，並非 589 全池在新版本上已執行成功。

x30 legacy 計算仍有 capacity/denominator 不一致，A4 新診斷依幾何計 mismatch 比例；R2 因 token 依賴參考清洗而只能給區間。這是合理的揭露，而非 repaired-x30 排序敏感度。不要因一條 900k 序列差很小，宣稱所有區塊／參考策略穩健。

來源：`stage7/agents/S7_A4/S7_A4_REPORT.md:152–174`；`stage7/STAGE7_LOG.md:44–47`。

### 6.6 【嚴重】【推論】Phase 1 正式候選解鎖前仍需完成版本、資料與執行的端到端閉合

- 最新 P1 凍結樹、store 所有 589 個預期 ID、score 檔、H CPU 續跑及回歸收據須完整。不能混用不同 retry 產出的 partial 與 final。真實資料上全池 B0 parity **589 列全通過**（合法的兩邊同為未定義依原契約），不以 2% 免除；任一 pending 或超容差阻擋。5 條舊版 pilot 不代替最新樹。資料 hash/metric hash 與九個 bindings 在正式入口逐一驗證後才解鎖候選。
- `s4_metrics` 本身被綁定不代表 transitive import 與數值環境被凍結。A4 報告也承認依賴未綁。至少綁定實際 TSB_AD、sklearn、NumPy、window finder、官方 VUS 實作版本與必要檔案 SHA；以實際評估器做合成 fixture parity。資料檔的正規化/標籤生成 provenance 另留收據。不要只在 parity 階段記 package version 而正式候選入口不核對。
- Eva 343 比較共同有效集合；Eva-350 只能歷史表，不能作候選的 paired difference 母體。候選指標的 2% 共同失敗 mask、零事件未定義、H1 eligibility 分別檢查，確認不因結果選擇候選的有效集。凍結實際 nested selection 的 tie-break、內外折輸入與全池最後組合。
- 只提交一次完整正式 run 判定與不可變 fingerprint；排程／controller 在 P1 frozen tree 之外的修改也要列版本與實際執行時間。樹 SHA 不變無法自動保證外部 wrapper、resource pauses、parity 及 resume 邏輯不變。

截至本 commit，S7_P1 報告仍為部分 encode（最近狀態 134/589），沒有候選指標。可繼續完成已啟動的 encode；上述是解鎖前必需的 validation，不是要求重新訓練或重啟全部 589 條。

來源：`stage7/agents/S7_RUN/S7_P1_REPORT.md:95–142`；`stage7/agents/S7_A4/S7_A4_REPORT.md:154–174`；`stage7/STAGE7_LOG.md:38–52`。

### 6.7 【中】【事實＋推論】Phase 2 的巢狀方向合理，重要的是實際不重用跨外折選模後的單一訓練表

P2 prereg 每外折 k 以其他折選出的 P1 組合、B0 和 APP 訓練；A1 明確將原 44 維 context 更正為 38 維（32＋兩固定專家各 mean/std/skew），P1=B0 時保持兩個相同槽以固定架構。這避免隨 fold 改模型形狀，但 gate 的 softmax 初始／有效 prior 因重複槽可能偏向 B0，應報同一專家的合併權重而非把兩槽當獨立證據。

我靜態核對 `p2_pipeline.py:234–278,286–290`：先驗 Phase 1 OOF、逐外折建立 `build_nested_inputs(records, fold=fold, phase1_result, point_score_store, ...)`，再將該外折的輸入傳入 trainer。這比直接把其他外折已選模的 OOF 分數當訓練表正確。實作報告亦記 fold-specific context、同 fold/scaler、synthetic held-out-label isolation。尚需確認實際真資料 P1 arm 的每筆輸入均為**固定排除折 k 所選組合**，包括 train 與 test，而非其他外折自己的最佳組合。後者會重現過去 P3 的依賴問題。外折 k 的標籤置亂後，該折 selection、scaler、訓練輸入與 checkpoint／預測不變，只允許 metric 改變。此測試須從實際 Phase 1 選模至 P2 整段，而非僅驗證 trainer 不讀 test_labels 的 API。

此外：同源 token 由 lab2 產生，kuo 訓練／評估；3 條 cross-host relative L2 約 .000221–.000223 小於 1e−3，是健康檢查，不是全池 bitwise。對 ARM64 render cache 要綁輸入、PNG bytes、decoded image、renderer、encoder weights、fp16 欄 token、每 ID 視窗順序與 P1 starts；所有 589 ID aggregate receipt 完整才允許訓練。Phase 2 encode 可以在 A2 資源例外下進行，不等於可提早使用 Phase 1 尚未鎖定的選模指標或正式訓練。

來源：`stage7/PREREG_S7_P2.md:14–30,56–75`；`stage7/agents/S7_P2/p2_pipeline.py:234–290`；`stage7/agents/S7_P2/S7_P2_IMPLEMENTATION_REPORT.md:7–38,40–84`。

### 6.8 【中】【事實＋推論】Phase 2 判定有優先序／NaN 契約需明文閉合，並且不只比較 P2−P1

`p2_eval.py:134–163` 已實作先判 `READOUT_HARMFUL`：全體 CI 上界 <0 或 UCR CI 上界 <−.05，再判 EFFECTIVE、POSITIVE_SMALL、NO_GAIN。這處理了 prereg 表中整體正向但 UCR 顯著受損可同時落入 HARMFUL/POSITIVE_SMALL 的歧義。建議把目前 harm-first 優先序正式寫入具名結果前契約，補 NaN/Inf、缺 stratum、CI 端點、空組的負例。不要默默把非有限的 stratum 守衛失敗降級為 POSITIVE_SMALL；我核對的 classifier 片段沒有自身完整 finite checks，若上游已強制檢查，請以入口測試證明，不主張一定已發生此錯誤。

P2 的比較對象是同一外折、同一序列的 P1。必報 P2−B0，以及 APP、gate-only。若 P1 本身弱，P2−P1 為正也不表示整系統優於 B0；即使 EFFECTIVE，也未識別是 APP、普通監督還是 gated combination 有貢獻。`P2−APP`、`P2−gate-only` 的大小和不確定性可釐清；但不要結果後將其改成主要判準。UCR 點 ≥−.02 且 CI 下界 >−.05 是雙重守衛，不是正式 −.02 非劣性。INCART transfer 是 P5 已曝光資料，不是新外部驗證。

來源：`stage7/PREREG_S7_P2.md:32–54`；`stage7/agents/S7_P2/p2_eval.py:134–163`。

### 6.9 【嚴重】【事實＋推論】Phase 2 與 EDB 現行資格的衝突是本輪最重要的新門禁問題

P2 prereg §6 規定若 P2 EFFECTIVE，EDB 測「Phase 1 最終組合＋Phase 2 讀出」並另行修正外部契約；否則測 Phase 1。可是 S7-EDB-A2 的正式資格仍要求**第一次完整 Phase 1 DEV 判定至少 POSITIVE_SMALL 且最終組合≠B0**。READY_TO_SCORE 工具審查所驗證的 DEV artifact 也是 `s7-a4-phase1-result-v1`、`outer.summary.decision`、`final.combination`，不是 P2 的輸出。P1 失敗而 P2 正向的情況，不能自動走原 EDB 入口；反之 P1 有增量、P2 EFFECTIVE 也不應先按 P1 評分，再決定是否切換最終模型。

請在 **任何 P2 結果及 EDB 分數之前** 固定決策表（保留現行更嚴格的 EDB 資格，除非另行具名修正）：

| Phase 1 | Phase 2 | 建議 EDB 動作 |
|---|---|---|
| 原 EDB 資格過 | 不 EFFECTIVE | 只測原 P1，B0 為主要 anchor |
| 原 EDB 資格過 | EFFECTIVE，且事前指定的最終整體條件過 | 選擇 P1+P2；修改 scorer/receipt、依賴與外部預登記，凍結後只測一次 |
| 原 EDB 資格不過 | 任意 | 依既有契約 BLOCKED，不因 P2 正結果即自動放行 |
| 任一缺乏可驗證結果／出現非法輸入 | 任意 | 停止，不把缺失當負結果或人工填通過 |

第三列若 Owner 真希望 P2 在 P1 失敗時仍可進 EDB，必須在兩者結果以前改成一套明確的「最終系統 vs B0」外測資格，給出數值與資料母體的理由；不能看 P1/P2 結果後決定。上述表是審查建議，不擅自改凍結的數值判準。若選 P1+P2，還要固定全池最終訓練資料、B0/P1 專家、3 種子最終權重、完整序列 context 及 EDB 45 段的推論契約；MDD 使用**被選擇的 DEV 最終系統相對 B0 的配對 group differences**，而不是機械沿用 P1 vector；同一臂所有 EDB 分數與 receipt 一次凍結。

來源：`stage7/PREREG_S7_P2.md:52–54`；`stage7/PREREG_S7_EDB.md:297–306`；`stage7/agents/S7_AUDIT/S7_EDB_READY_TO_SCORE_REVIEW.md:263–268,299–301,545–551`。

---

## 7. EDB：接線可開始，正式 READY_TO_SCORE 與解封仍須分開判定

### 7.1 【輕】【事實】R11 的 disposition、2% 與 5% 硬閘門主要邏輯已修正

A2 要求分數／訊號涵蓋 89×45＝4,005 段，標籤只覆蓋 INCLUDE，整筆 CONTRACT_EXCLUDED 不補零；2% 為標籤前每臂預檢，5% 為標籤後主要 B0 vs FINAL 在可定義 INCLUDE 混合段的失敗聯集，leave-one-out 臂另取 pairwise mask。這正面回應 R11 的母體與兩個反例；稽核紀錄中 80/81 段的 2% 邊界與 29/30/39/40 有效單位的分類已有測試。計算失敗以 `failed_arms` 表達，非有限陣列在預檢會擋，不可利用後置 5% 代替前置 2%。

審查紀錄還指出修正 push receipt 自我指涉、真實 sanitized chain、實際 Phase 1 artifact 與多種前置 receipt 綁定、ledger 事件、tripwire、聚合順序等。最後增量審查報告 63/63，這些是**作者提供的審查與測試證據**，不是我重跑的測試。A3 converter SHA 更新的實質核心未改，按審查對照 `convert_record`、`segment_mask`、core/codebook 與 audit runner 保持；只增 label bundle 包裝。合理接受 audit PASS 歷史，不必用再看 EDB 標註重做稽核。

來源：`stage7/PREREG_S7_EDB.md:284–330`；`stage7/agents/S7_AUDIT/S7_EDB_READY_TO_SCORE_REVIEW.md:84–101,121–138,289–333,456–487,545–551`。

### 7.2 【嚴重】【事實】READY_TO_SCORE_PENDING_SCORER 不是 READY_TO_SCORE

最終審查結論是 `READY_TO_SCORE_PENDING_SCORER`。目前 EDB 專用 scorer、四種正式收據生產者、實際凍結組合接線及跨程序位元重現仍是後續工作；不可用已有 synthetic orchestrator 測試替代正式 read-only scorer 的驗收。A5 另明定 R2-2（evaluator 缺陷修正的 diff、新 SHA、GitHub 驗證與審查）及 R2-4（guard 用法、根目錄、路徑去識別）一併在接線時完成。現階段我接受開始程式接線與合成／非 EDB 測試，不接受真實 EDB 評分或解封。完成 scorer 後須依預登記的獨立增量審查作正式判定；Owner 加速指示沒有取消這道 gate。

來源：`stage7/PREREG_S7_EDB.md:306,344–354`；`stage7/agents/S7_AUDIT/S7_EDB_READY_TO_SCORE_REVIEW.md:103–113,498–518,545–551`。

### 7.3 【嚴重】【推論】同 Unix 身分的 A4 可以作透明的程序限制接受，不能稱為強制盲態隔離

A4 如實揭露同帳號、canary 可讀，以 `SAME_IDENTITY_DISCLOSED` 取代不實的 VERIFIED；Python hook 防止受保護路徑的 open、留執行期紀錄、檢查三個補償控制。這比手填「補償已核實」正確。**但其能保證的層次是特定 Python 程序的已觀察 open 路徑，不是 OS 級安全邊界**。Native libraries、mmap/已開 fd、subprocess、同一帳號其他進程、import／初始化之前的讀檔都不能僅靠此 hook 排除。沒有觀察到 protected root open 不等於已證明沒有標籤曝露。

若機器允許，優先把建模端放進獨立 uid、只掛載已匯出的 signal-only 與 frozen models 的執行環境，保管目錄根本不可見，保管端另行評估；配合 OS 級檔案存取證據。若 Owner 接受同身分且無法採用更強隔離，至少做到：

1. 以固定 entrypoint 在載入任何輸入與權重之前安裝 hook；全部讀檔結束才停用，單程序或每子程序安裝且合併證據，核對子程序數與時間。避免未受控的原生檔案讀取；若可加 OS-level open log／訊號目錄不含 `.atr` 的實測更好。
2. `signal_root`、`score_root` 必須在 custody root 外，按 canonical resolved path 檢查，涵蓋 symlink/相對路徑；不能只做字串前綴。canary/probe receipt 綁到實際保管根與固定 canary，不能用任意目錄的 probe 代替。
3. 私有 raw 絕對路徑 audit log 由保管人保留與雜湊；正式公開 receipt 使用約定根目錄的相對路徑／角色 token。A5 明文要求改掉絕對路徑，而上一輪 reviewer 見到的 validator 與 guard 仍要求絕對路徑；兩端需同步修改並測試（含 traversal、symlink、漏子程序、原生邊界限制），不能只改 JSON 格式或手工清理。
4. 匯出與計分各自有 runtime evidence，receipt 綁執行程式 SHA、input manifest、真實 log SHA、輸出 hashes；readiness 收據綁已提交審查文檔及實際 code SHA，實測不可用測試 fixture 冒充。明確記錄同身分可讀 canary 是限制，不是隔離通過。

最終報告可說「依所宣告程序進行標籤保管，未記錄受保護標註開檔；保管與建模同身分，隔離為程序內補償控制」。若真的分離 uid 與實測成功才提高主張。這個限制不等於有證據顯示已洩漏，也不能用 R12 為盲態作強保證。

來源：`stage7/PREREG_S7_EDB.md:332–342,350–354`；`stage7/agents/S7_AUDIT/S7_EDB_READY_TO_SCORE_REVIEW.md:458–473,511–518`。

### 7.4 【中】【推論】EDB 的收據、MDD 與一次性原則：幾個剩餘檢查宜與 scorer 一併完成

- **MDD**：稽核 62 群不是最終可分析 n，post-label 有 mixed-segment eligibility 與分數失敗。從凍結的真正 DEV group differences 推導，不手填 σ、group count 或不同臂 vector；orchestrator 應重新 derive 並核對，不只檢查兩個衍生收據互相一致。MDD 是解讀 power 的規劃，不可用觀察到的 EDB σ 事後放寬成功界線。n=62、σ=.10 時，兩側近似 MDD 約 .0356，真差 .02 的功效僅約 35%；再加點估門檻與守衛更嚴格。
- **push/freeze**：遠端位元組驗證、commit/branch ancestry、獨立 push attestation 與 ledger 預約時序均是有用改善。commit 時間可由提交者設定，不能單憑 commit timestamp 證明過往實際 push 時間；保留可核實的遠端收據讀取時間／託管記錄、凍結前後 hash 與實際執行 code/env；別把 hash 當作盲態證明。
- **loader**：tripwire 11/62 與分類計數只保證摘要對齊，未必保證 INCLUDE 區間逐點正確。保留實際 annotation-to-Annotation 轉換的版本和語意，與 audit loader 對相同合成例證；`.atr` 的內容不為補審而重新開啟給建模端。任何 tripwire 不符先阻止 metric，不回頭挑 codebook。
- **一次性**：A4 的明確 label-start 事件、fail-closed 中斷、最多 2 次受控重算比舊版好。A5 要求新 evaluator 的實際 diff 與凍結 git blob 可核對、已 push、經唯讀審查；這不是只提交一段文字稱已修缺陷。相同分數、窗長、持久化標籤、排除紀錄不得變，保留修正前後 output；規則或選模修正不可冒充 I/O 事故。預標籤事故重試仍須同一科學配方，不能因分數表現或機制資訊改算法。

來源：`stage7/PREREG_S7_EDB.md:290–321,332–349`；`stage7/agents/S7_AUDIT/S7_EDB_READY_TO_SCORE_REVIEW.md:299–301,311–321,475–487,493–509,519–539`；`stage7/STAGE7_LOG.md:47`。

### 7.5 【中】【事實＋推論】EDB 的推論對象依然只是跨資料集轉移，不能提升為獨立確認

目前 EDB metadata roster 89 筆／78 群，audit 11/89（12.36%）契約排除，62 個有效受試者群為稽核摘要，非保證最終 metric n；原 P5 codebook `LABEL_CONTRACT_BLOCKED`、文檔曝光與兩次 precheck（第二次是否讀過 `.atr` 不明）仍保留。Stage 7 選擇池含未閉合的 LTSTDB/LTDB 血緣線索，故全流程 `TRANSFER_`。稽核與 loader 摘要的修正不會消除歷史接觸或血緣不確定性。即使結果 `TRANSFER_SUPPORTED`，只能說凍結系統在此一 ECG 轉移契約的表現；不能稱來源獨立確認、未見領域或一般跨領域成功，也不能用「從 ECG 訓練轉移」概括未確認的選擇池組成。

來源：`stage7/STAGE7_LOG.md:11–24,33–36,47`；`stage7/PREREG_S7_EDB.md:307–321`；`paper/CLAIMS_LEDGER.md:G10,H24,K07`。

---

## 8. 流程事件與論文收斂：哪些降低可信度，如何揭露？

### 8.1 【中】【事實＋推論】事故分級應根據影響到的資料與輸出，而不是代理是否獲得事後授權

| 事件 | 本次判斷 | 最低要求 |
|---|---|---|
| W2-R 序號驗證錯誤，先修重啟後影響核查 | 技術修復符合保留全域 index 的意圖；事後影響報告尚待全證據。違反流程已揭露，非已證明結果污染 | 兩版 code/manifest/selection SHA、完成 fits 的 receipt、受影響輸出清單、全域 seed 重建；交代每角色接觸時序 |
| A3 保管代理修改凍結 converter | 依審查核心不變、只增 wrapper；audit 可保留。凍結物被未授權改動是程序偏離 | 舊新 SHA、函式 diff、具名修正案、生效時點、禁止覆蓋舊版與重跑 audit |
| S6-A10 第 6 點由實作代理直接改計畫、事後採用 | 比單純 scheduler 改動更重要，可能影響分析對照及樣本契約；R11 已要求揭露 | 明確誰改、何時、是否接觸中間輸出、舊規格與敏感度；不能事後描述成原始 prereg |
| Phase 2 encoder 觸發 Phase 1 資源停止 | 若無指標接觸、partial 完整且嚴格 resume，主要是資源／重現性風險，不自動降低效能統計 | 記實際被停止的程序、前後 cache/hash、resume ledger、外部 controller 版本；未鎖定 P1 指標前不開始 P2 訓練 |
| 取消 Sonnet／部分開跑前審查 | Owner 可改流程，但不會把原本登記的 gate 變成「非預登記」；增加實作缺陷未被發現的風險 | 說明取消哪些、何時、原因、誰接觸資料；事後讀實際 executed code，只標 post-run audit，不能補簽成事前 ready |
| E1 A12 的 GPU 上限與宣告不一致 | 文件記 .08 對 .05、實用量遠低於兩者；屬資源治理，未有改分數的證據 | 記原值、修正 slot 守衛與影響；不把資源調度事故當結果失敗 |

來源：`stage6/STAGE6_LOG.md:135–137,175–182`；`stage7/PREREG_S7_EDB.md:323–330`；`stage7/PREREG_S7_P2.md:72–75`；`stage7/agents/S7_RUN/S7_P1_REPORT.md:95–142`；`stage6/agents/S6_E1/S6_E1_REPORT.md:411–418`；R11 §7（S6-A10 既有偏離）。

### 8.2 【嚴重】【推論】後續不再以「主模型沒看到數字」替代所有研究角色的資訊隔離

GEO-A1（已計算部分序列）、W2-I（A/B fit 已完成）、W2-A1（資源縮減）、ALIGN-A1、EDB wrapper 修訂與 W2-R 事故均應在共同 ledger 中記錄：研究假說／判準凍結、開始執行、首次產生任一中間 score/metric、誰何時可讀、修改 diff／理由、影響核查、舊與新輸出保留。研究流程已多次利用同一 DEV，這是一條適應性探索鏈；來源組 OOF 只控制當次訓練/選模的 test group 接觸，不消除跨輪方法設計適應性。即使每輪新 prereg 都在當輪結果前，也不能把整篇論文的所有 CI 稱為共同確認性檢驗。

建議採更短而明確的治理：停止條件先於結果，技術修復與方法改動分開，所有結果保留；運算延遲／資源調整可在無指標接觸下機械修復，涉及資料、損失、判準則需 Owner 授權、具名版本、明示資訊狀態。若尚未能證實的時間點，寫 UNKNOWN。只核對真正影響指標的差異，不必繼續每份日誌全面審查。EDB 最終獨立 gate 仍不可取消。

來源：`stage6/PREREG_GEO.md:66–81`；`stage6/PREREG_W2.md:198–199,230–236`；`stage6/PREREG_ALIGN.md:63–70`；`stage7/PREREG_S7_EDB.md:306,338–349`。

### 8.3 【輕】【事實＋推論】主張帳本與草稿需要更新，但不必重寫舊撤回史

我核對當前 `paper/CLAIMS_LEDGER.md` 與 `paper/draft/abstract_zh_tw.md`、`results_mechanism_draft.md`：帳本第 49 行仍把 W2-Q、S6-A12 全部列為無結果，摘要第 7 行仍把 W2-Q、GEO 當占位。這是更新滯後，不是既有數字造假。建議新增版本欄或 appended rows，不刪 R10/R11 的撤回。下表為應優先更新的既有 ID（按主題；新增 row 由作者編號）：

| 既有 ID／位置 | R12 更新內容 |
|---|---|
| A02（第 58 行）、H32（149 行） | 兩 random seeds、距離分層控制；仍為刪邊總效應，不復活 direct/indirect 占比主張 |
| A07、I07、H25、H30、J06（173 行） | 保留舊 W1b 無效性／W1b′ 限定；新增 A12 遠端與近端、wave/fill、負交互與新接縫混淆 |
| H26、H27、H31（148 行）、J07（174 行） | 新增 μ×Σ 分解、fixed geometry 方向反轉、窄錐與 footprint matching；撤回純 residual 或「99% 異常 patch」措辭 |
| I09（161 行） | W2-Q 主判未過；12 個自然對比、probe 真正改善及弱 AP 下降；長事件指標命名更正；次要 AP +.0085，不當方法通過 |
| L01（190 行） | ALIGN 已登記與 A1 重用條件；尚無結果；方法新意僅在配對特異性診斷 |
| L02（191 行） | 幾何分解 A12 完成；GEO 固定 rank-fusion 與單路徑未過，另保留 k3 描述與 NONUCR 異質性；不再以本方向未執行描述 |
| G06、G08、G10、H24、K07（186 行） | 更新事故與 exposure ledger；EDB A2–A5 的工具修復、同身分披露、`READY_TO_SCORE_PENDING_SCORER`、Phase 2 資格接線仍待閉合 |
| 新增 HEADROOM row | 「進行中／無結果」，不預先寫成機制不重要；將標籤 oracle 命名、三分級限制與適用率揭露寫入 |
| 新增 P2 row | 監督式工程增量的待驗證探索，A1/A2 契約與外測資格不混同；非新方法首創 |

摘要與結果章的英文建議句：

> The interventions revealed substantial representation–geometry interactions, but the resulting modifications did not establish their preregistered primary benefits on the natural-series tasks. These failures do not imply that the underlying mechanisms are absent. A small secondary AP improvement and readout-dependent heterogeneity remain informative. Label-informed intervention diagnostics quantify the recoverability of errors under specified operations, rather than universal upper bounds on mechanism-specific losses.

最後一句在 HEADROOM 結果完成前應使用未來式或標明 planned diagnostic，不暗示已得到數字。以機制診斷加受限負結果寫主文，Stage 7/P2/EDB 依實際狀態加在補充或工程實用性章，不需承諾每條路線最後都會有正結果。

來源：`paper/CLAIMS_LEDGER.md:40,47–49,58,147–149,161,173–174,186,190–191`；`paper/draft/abstract_zh_tw.md:3–7`；`paper/draft/results_mechanism_draft.md:19–39`。

---

## 依 HEADROOM 三種可能結果的行動建議（保留既定分類）

以下的行動建議屬本輪【中】【推論】，不是改寫 HEADROOM 的正式判準。H-R、H-Q、H-RQ 各自分類，同時檢查 k3/x30、CI、每組適用率與自然事件終點，不只看全體點估計。

| HEADROOM 點估計 | 需先檢查 | 行動 |
|---|---|---|
| **< .02** | CI 上界是否也 < .02？是否有高 fallback、較弱 k3 或特定來源族的大 headroom？AP、固定候選預算是否仍有實質收益？ | 若適用率足夠且各重要終點均無大的可修補空間，收斂機制方法線，不做 GEO2/W2-Q2 或更大 adapter。論文保留機制存在及其在強讀出下可修補性有限。若 CI 寬或 fallback 多，只稱證據不足；不宣稱機制不重要。 |
| **.02 ≤ Δ < .05** | 哪條路徑、哪一種讀出、哪種自然事件受益？等量／等 support sham 能否解釋？ | 先做事件級錯誤分解與既有 W2-R/ALIGN 結果的同母體橋接。不擴大到通用大模型。只有一個可辨識的自然錯誤族與可行的 label-free feature 時，才做 §1.4 最小比較；若已在相同結果上選方向，另登記並承認探索。 |
| **Δ ≥ .05** | CI、方向、LOO、受益事件數、共同參考／stitch 契約是否可信？是 oracle 使用真值才得到的提升嗎？是否主要由少數來源驅動？ | 若自然錯誤能從實際可用資訊辨識，優先對準真實事件排序或有對照的 reference matching，而不是單純抑制 ΔQ/ΔR。只進行一個新 pilot；固定成功判準、匹配監督、保護條件及停止規則。若 oracle 優勢主要因真值介入而無部署訊號，仍寫機制／識別限制。 |

若 H-R 或 H-Q 各自小但 H-RQ 大，先核實非線性與回退政策，再查同一事件是否需要兩種干預；不能直接把這個情形當成雙路 gate 必然有用。若 x30 小、k3 大，最有價值的結果可能是「強讀出已吸收部分機制負擔」，不值得為弱基準重新開發較差的總方法。若 H-R/Q 為負，說明此 oracle 操作可能移除有效訊息，不把負值解讀為上限為零。保留三種原分類與這些限制文字。

---

## 結果出來前必須補的事項（按工作流）

### W2-R（已在訓練；不更動主要設計）
- [ ] 全域 sequence index bug 的前後 diff、實際完成 fit/store/checkpoint receipt、跨 fold selection 驗證與資訊接觸時點留存。
- [ ] 5 folds × 3 seeds × 已授權主要臂完整，OOF ID／source group／mask／scaler／實際 fp16 store 綁定；共同有效母體。
- [ ] C-xshuffle/C-scalar 標為延後，不從未執行推論內容無用或有用；結果解讀維持 W2-I，列兩尺度 probe 與正常重複的絕對量。

### ALIGN（僅接既定設計）
- [ ] 先核實 W2-R 完成門檻（兩主要臂合計 30 fits），A1 的重用 B/C hashes、折別 scaler、seed、選窗、P-REF 與 evaluator；不選重用的有利版本。
- [ ] Kuo 真實 training-only smoke、同容量、label permutation、fallback 一致性與 clipping／candidate support／位置分布的診斷輸出契約。
- [ ] AL1–AL4 固定，AL2 只檢驗有界配對內中心估計的相對效用；AL3 點守衛不當 superiority。無結果後調參。

### Stage 7（Phase 1 候選指標解鎖、Phase 2 訓練前）
- [ ] 最新 P1 frozen tree/store 589 個 ID 全數完成；B0 parity 全數通過，不能套 2% mask；H CPU 續跑及各 retry 的實際 provenance 完整。
- [ ] 九個 A4 bindings、canonical data receipt、真正執行的 metric 及 transitive dependency/window finder/env、共同有效 Eva 343、候選 2% mask/H1/零事件語義。
- [ ] 第一個完整正式 nested Phase 1 run 不可變；選模與最後 full-pool combination、score/store SHA 與執行記錄保留。
- [ ] Phase 2 38D context／重複 B0 槽、P1 在外折 k 的 train/test 用同一排除 k 的組合，完整 held-out-label isolation、lab2 encoder/ARM64 cache 全部 receipt、同母體 P2/P1/B0/APP/gate-only。正式判定 harm-first 與 NaN/缺層負例。
- [ ] **P1/P2/EDB 選擇與資格衝突** 在任何 P2 結果前明文固定；P2 若進入最終外測需新的完整 scorer／checkpoint／DEV vector／receipt 契約。不得從既有 Phase 1 gate 暗中放行 Phase 2。

### EDB（接線 → 最終 READY_TO_SCORE → 一次凍結／解封）
- [ ] 實作真實 EDB 專用 scorer 及四種前置 receipt 生產者，對固定 89×45 signal-only 段及凍結臂完整接線；選擇組合、B0 legacy、窗長及 dependency hash 實際綁定。
- [ ] 用非 EDB／合成段完成兩個獨立程序的 bitwise replay，檢查實際 B0 parity、score finite/length、arm×segment 完整、原失敗分類。80/81、5% 聯集、排除記錄及單位門檻由 production 入口測試。
- [ ] A4 同身分控制實測：正確保管根／canary、hook 安裝時序與所有子程序、signal/score roots 均在保管根外；公開 receipt 相對路徑及私有 log hash；盡可能改 OS 級隔離。同步驗 guard/receipt schema。
- [ ] sanitized chain、audit/codebook/loader provenance、tripwire 11/62/類別、整筆 disposition 不補零。任何不一致 fail-closed，不再依排除率修 codebook。MDD 由實際被測最終 vs B0 DEV vector 重算並綁 receipt。
- [ ] A5 的新 evaluator defect 路徑須核對已推送 diff、舊新 blob SHA 與新審查收據；ledger 中斷、標籤前／後重試、凍結分數及持久化標籤不變、最多 2 次受控重算。
- [ ] 對真正的 scorer＋orchestrator＋evaluator＋所有 receipt producers 進行最終獨立 `READY_TO_SCORE`，綁實際 SHA、資料使用授權、DEV 第一完整判決及選擇。沒有正式 READY 不做真 EDB 分數。
- [ ] 2% score preflight 通過後，完整分數 receipt 與外測資格等 hashes 推送 GitHub、遠端驗證及 ledger 時序；標籤只在保管端一次性釋放。5% union/最終有效群判定與 `TRANSFER_` 原規則保留，含全部結果與失敗敏感度。

---

## 依優先序的行動建議

### 必須（P0，直接影響接下來的判斷或門禁）
1. HEADROOM 保留原設計與三分級，但先修正「完全消除／上限」和跨 baseline 百分比的解讀；核實 fallback、有效支援、同主機 H0 parity、H-RQ 的回退政策。執行中若不能更改，保留初版數字、補報限制。
2. GEO 結案，W2-Q 主要判未過照報；保留 AP 與 k3/NONUCR 描述，不能再以主結果成功包裝。補 W2-Q 自然 halo 與長事件命中適用集合。
3. W2-R 與 ALIGN 完成已定義的訓練與解讀；不新增依結果設計的權重、loss 或候選。完整修復 W2-R index provenance，ALIGN 重用 receipt 閉合。
4. Phase 1 最新 589 parity 與資料／評估器綁定真正驗收；Phase 2 巢狀 train/test 輸入與有限數值、EDB 資格優先序正式定稿。
5. EDB scorer 與 A5 全部接線、production 路徑測試、最終正式 READY_TO_SCORE；同身分如實揭露，能採更強隔離則優先。尚未通過者停止在相應門禁，不把 BLOCKED 稱為模型失敗。
6. 論文摘要、CLAIMS_LEDGER、歷史偏離與已知負結果同步更新。以實際文件和時間作稽核，不事後補簽事前審查。

### 建議（P1，完成論文核心橋接）
- 用既有 H0/R/Q/RQ、k3/x30 分數與自然標籤，做同事件的錯誤／候選預算對比和適用率；優先於新 encode。若可行以等量刪除／等 view 數 sham 描述性補充，而非再改 HEADROOM 主要門檻。
- 將 A12 的均值×covariance 分解、真實 matching footprint 與自然 GEO 跨讀出取捨放進主文同一機制章，並列標準與 own 幾何；不要挑一種契約當唯一真值。
- W1b′ wave−fill 明確報邊際 vs 條件，保留遠端新接縫混淆；key-block 用 raw difference＋比例而非單一百分比。無需為了乾淨語義反覆新造半合成生成器。
- 若 HEADROOM 實質且自然錯誤可辨識，做一次 §1.4 的 source-held-out 自然難例監督小型比較（或由 W2-R/ALIGN/P2 的既有實驗替代），在新資料上才確認。不因已做很多工而強制新方法成功。

### 延後／停止（P2）
- GEO-R1 之後的權重掃描、依 NONUCR 結果改讀出、更多 residual/FFN gate；停止。
- W2-Q 新 λ、margin、更多訓練合成 context 或大型 TLA；先不做，除非另有自然 headroom 與支持。
- C-xshuffle/C-scalar 依已凍結範圍延後；若未能執行，只限制向量主張，不補造負結果。ALIGN 失敗後不可據其結果新選 τ/b 再跑。
- 更大尺度、全長 EDB／更多 backbone、普遍跨領域泛化論文主張：等有真正未曝光資料及清楚預算再另案。

**最終研究建議：從今天開始即能收斂論文；無需等待一個成功新模型才開始寫。** 完成上述既定證據以填補機制與自然效用的橋接，剩餘方法線只在明確的自然錯誤目標與改善空間下有限度推進。此安排避免把失敗的 detector 堆疊成故事，又保留最有可能建立新意的配對與真實時間歸屬方向。

---

## 本次獨立重算的數字與方法

以下明確區分「直接重算」和「核對作者摘要」。全程使用指定 commit 的提交 CSV／JSON，不使用 PR 留言數字當輸入，不跑模型或重算原始逐點 metric。組內平均之後等權組平均，不能用 511 條等權取代。浮點差異為 JavaScript double 加總與已提交值之間的小數差；CI 除明述者均為作者提交區間，未宣稱本次重跑 10,000 個 bootstrap draws。

### R12-N1：GEO（直接重算自逐序列 CSV）

檔案：[`stage6/agents/S6_GEO/results/GEO_per_series.csv`](https://github.com/kuo1234/time-series-research-discovery/blob/7ec6d34/research/core_synthesis_2026_12_02/stage6/agents/S6_GEO/results/GEO_per_series.csv)。511 條／381 組；UCR 147／29、MULTI 323／313、NONUCR 41／41（組跨層，層內組數合計 383 而非獨立組數）。

對任兩臂 A,B：令 d_i=m_i(A)−m_i(B)，g_i 為 group_id；D_g=mean(d_i:i∈g)，總估計 Δ=mean_g(D_g)。層內先篩序列再取組平均。LOO 為每次移除一組後的總估計最小／最大。互動項先在序列計算 `(G1x30−G0x30)−(G1k3−G0k3)` 再組平均；oracle 每序列取 max 再組平均（不是先取組平均再 max）。

| 量 | 重算值（部分高精度） | 正／負組；LOO（若已重算） |
|---|---:|---|
| G1−G0 x30 | −.046068135586679 | 134/243，4 tie；[−.047960448,−.043764811] |
| G2−G0 x30 | −.351738452460 | 28/352，1 tie |
| G3−G0 x30 | −.010482736594143 | 186/193，2 tie；[−.011495205,−.008307276] |
| G4−G0 x30 | −.241892014612 | — |
| G1−G0 k3 | +.031857838973081 | 178/199，4 tie |
| G3−G0 k3 | +.020268891560330 | — |
| G1 k3 − G0 x30 | −.03419986795 | 128/248，5 tie |
| G1×readout 交互 | −.077925974559760 | 123/252，6 tie；[−.0795340,−.0750305] |
| G3−G0 x30 的 AP | +.012678954573 | 212/167，2 tie |
| per-series chooser oracle − G0 x30 | +.02787339096 | — |

提交 P1/P2 約 −.0105/−.0461 與重算一致至報告四捨五入。UCR/MULTI/NONUCR 的 G3 與 G1、k3 描述見 §4.1；oracle 三層分別 +.023822、+.020954、+.082493。這些是組級彙總重現，沒有用 CSV 反推 score arrays 或宣稱全管線重現。

### R12-N2：W2-Q（直接由 511 個 sequence_rows 重算，而非取 summary）

檔案：[`stage6/agents/S6_W2Q/W2Q_ANALYSIS_RESULT_RETRY7_RESUME7.json`](https://github.com/kuo1234/time-series-research-discovery/blob/7ec6d34/research/core_synthesis_2026_12_02/stage6/agents/S6_W2Q/W2Q_ANALYSIS_RESULT_RETRY7_RESUME7.json)。取 `natural_oof.sequence_rows`，各 row 用 `group`；AP/VUS 取 `metrics[arm].point_ap/vus_pr`；halo 取 `halo[arm].halo`；1% long event recall 取 `candidate[arm].fractions["1%"].event_recall_by_length_tertile.long`。每對比只納入兩臂數值均有限的序列，依上式重算組內平均。比對 `natural_oof.paired_contrasts[contrast][metric].estimate/group_values`。

| 對比 | Point AP | VUS-PR | Primary halo | Long-event recall 1% |
|---|---:|---:|---:|---:|
| Q1−Q0 | .004575113354928 | .007447795810043 | 2.173906236181998 | .009389068449754 |
| Q2−Q1 | .008503235511173 | .003197937315179 | −.126287697903256 | .007759282832291 |
| Q2−Q3 | .003955597818536 | .001114563571970 | .815940321140777 | .008463292987338 |
| n 序列／組 | 511/381 | 511/381 | 296/173 | 181/173 |

12 個總估計最大絕對差 4.45×10⁻¹⁶；各已存逐組差最大 1.17×10⁻¹⁴（halo 百分位尺度）。已提交數字無需更正。CI 未重抽。對比的 group_values 另核算正負組與 LOO（§4.5–4.6）。

人工 probe 的第二層重算不是從圖片重新打分，而是從 `w1_probe_analysis.W1a.ensemble.paired_contrasts`、`W1b_prime.ensemble.paired_contrasts` 各 `group_values` 重算平均。Q2−Q1、Q2−Q3 在 W1a 各五量、W1b′ 各兩量共 14 個估計，最大差約 1.34×10⁻¹⁵：

| 量 | Q2−Q1 | Q2−Q3 |
|---|---:|---:|
| W1a normal ΔQ raw | −.206213814879 | −.174998194902 |
| W1a normal ΔQ z | −3.597919999163 | −3.461283010992 |
| W1a weak A AP | −.047621947208 | −.056999115612 |
| W1a weak C AP | −.003981043598 | +.011980228413 |
| W1a weak ΔQ z | −12.261803821518 | −11.332338159906 |
| W1b′ C_ctx | +.740370227330 | +1.545024486877 |
| W1b′ C_ctx−mask | +.445760055823 | +.408988359590 |

### R12-N3：A12 幾何分解（由提交估計重做代數，不是 raw token 重現）

檔案：[`stage6/agents/S6_E1/results/S6_E1_a12_decomp_tracking_seamx.json`](https://github.com/kuo1234/time-series-research-discovery/blob/7ec6d34/research/core_synthesis_2026_12_02/stage6/agents/S6_E1/results/S6_E1_a12_decomp_tracking_seamx.json)。依 `cell_results` 中 a、b 四格的 `w1a.weak_dr.raw.estimate` 重建差分。令 b00=b(a,a)、b01=b(a,own)、b10=b(own,a)、b11=b(own,own)；交互＝b11−b10−b01+b00；總幾何效應＝b11−b00；總管線＝b11−a。重算表見 §5.2，與報告的四捨五入一致；ratio＝1.6750136433351694。CI、rank/angle/footprint 未由本次從 NPZ 獨立重現。作者 §11.7 自述的逐 patch 重現最大差 2.7e−8 等不能替代這個範圍說明。

### R12-N4：A12 接縫×遠端（直接重算逐組對比）

同 A12 JSON，`cell_results["a|full-mean:a-cov:a"].seam_x_remote_per_group`。以 `seam_x_remote.all_constructible.group_ids`、`seam_quality_subset.group_ids` 篩兩子集，取各組 `contrasts_raw.wave` 與 `.fill` 的 8 個對比。兩子集×兩臂×8 量共 32 個 raw 點估計重算與提交 `seam_x_remote[subset].raw[arm][metric].estimate` 最大差 **0**（在本次 JS 浮點順序下）。全體 13 組的 wave/fill 邊際主效應差 .013712600921；7 組 .008155592454；條件遠端 .022981776277 與 .013220378877（不是邊際主效應）。未重新 bootstrap CIs，也未從所有 wave raw cell / pixels 重跑 scoring。詳見 §5.4。

### R12-N5：EDB MDD、失敗率等算術核對（不是外部效果重算）

- 89×45=4,005，2%×4,005=80.1。整數失敗 80 段可符合 ≤2%，81 段超過；每臂標籤前計算，不是 5% 聯集分母。11/89=12.35955% 契約排除，低於 20% 但仍保留 estimand 限制。
- 正常近似 two-sided α=.05、power=.8：MDD=(1.96+.84)σ/√n。在稽核 n=62 的假設下，σ=.05/.10/.15/.20 得 .01778/.03556/.05334/.07112。不是依真實 EDB 分數取得的 SD；最後 n 還可能下降；平均 superiority 不代表全部點守衛及其他條件均能通過。
- Phase 2 token 對齊的三條 relative L2 約 .000223、.000221、.000222 均小於 .001，為核對實作報告，不是重新 forward。測試 63/63（EDB）及 118（A4）、W2-Q 3 條 VUS parity、A12 作者的 bootstrap／NPZ 重算同理屬提交的審查證據，不冒稱本次重跑。

## 結語

**收斂，不放棄有證據的方向；以自然錯誤可修補性決定是否作一次有限轉向。** R11 的機制／幾何疑問已有重要實質補充；GEO、W2-Q 主要判均不成功，但仍有讀出依賴的次要效益與人工探針結果可誠實保留。HEADROOM 是關鍵下一個診斷，並非能單獨推翻或證成自然因果的 oracle 上界。Stage 7 與 EDB 的關鍵尚在共同母體、完整版本、正式資格及真實接線驗收。這次未讀取未公開結果、未執行 EDB 評分／解封，也未修改任何 GitHub 工件、review 或 PR 狀態。
