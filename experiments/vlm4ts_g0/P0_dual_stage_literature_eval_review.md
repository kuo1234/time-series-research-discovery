# PR #11 P0：多通道雙階段方向的文獻與評估設計審查

查核日：2026-10-23（Asia/Taipei）。本檔是**設計審查**，未執行模型、下載 benchmark、呼叫 VLM/API 或改動先前實驗。Issue #9 的偵測器 G0 唯一結果仍是 `G0_PROTOCOL_INVALID`，H1/H2 仍 `NOT_PROVEN`；v3/v4、36 事件 preflight、兩組 smoke 和所有負結果保持原樣。PR #11 繼續 Draft。

## 決策

**暫停 H-S（跨通道候選生成）作為論文主貢獻；只把 H-E（證據可核對的跨通道解釋）保留為 `CONDITIONAL / DESIGN_ONLY`。** H-S 目前沒有有效的純關係事件歸因，而且「加一個 lagged residual」可由一般數值偵測器完成。H-E 只有在對同一候選、同一歷史和同一數值證據，能超越模板與 text-only LLM 的**事實正確性與適當拒答**時，才可能有 VLM4TS 專屬增量。這不是新穎性通過，更不是 pilot 授權；若獨立標註與強基線無法成立，設計 gate 應轉 `DESIGN_EVAL_INVALID` 或 `DESIGN_NO_NOVEL_INCREMENT`，並 PARK。

## 官方 Stage 2 實際做了什麼

固定原作者 [VLM4TS 程式](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models/vlm4ts.py)：`detect()` 先呼叫 ViT4TS；候選空集合時直接返回，Stage 2 不會執行。候選非空時，`verify_intervals()` 畫**單條序列的全系列圖**，把候選索引放進 prompt，要求 JSON `interval_index`、1–3 級 `confidence` 與少於 100 字的 `abnormal_description`。程式把 VLM 回傳的 description 印到日誌，但公開 `detect()` 輸出的 DataFrame 只保留 `start/end/severity`。程式沒有 claim-by-claim 的 evidence ID、可核對正常基準或 `INSUFFICIENT_EVIDENCE` 合約。以上是固定程式的行為，不能把「讓 VLM 產生解釋」說成新功能。[AAAI 2026 論文](https://ojs.aaai.org/index.php/AAAI/article/view/39319)也已把 VLM 用於候選細化與全域視覺脈絡。

## 近期競品與增量邊界

| 方法、狀態 | 既有輸入／監督與解釋能力 | 對本提案的碰撞 |
|---|---|---|
| [VLM4TS](https://ojs.aaai.org/index.php/AAAI/article/view/39319)，AAAI 2026；[固定實作](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models/vlm4ts.py) | 單變量影像候選、全系列圖 VLM 驗證；已有 `abnormal_description`。 | 單純加自然語言或改 prompt 不構成主貢獻；需證據引用、跨通道對齊、拒答與外部忠實度檢驗。 |
| [LLMAD](https://doi.org/10.1145/3711896.3737239)，KDD 2025 | 檢索正負相似片段，in-context 判斷與 Chain-of-Thought 解釋。 | 可讀解釋與示例輔助並非空白；需比生成理由是否**有證據支持**，不能只比可讀性。 |
| [Time-RA / RATs40K](https://aclanthology.org/2026.findings-acl.562/)，ACL Findings 2026 | 多模態 raw series、文字背景、圖；約 40K 樣本、10 domain，含多變量類型與結構化推理標註。 | 不可稱首個多通道時序解釋或首個結構化推理資料集。標註生成與來源需逐項檢查，不能把現成 rationale 當獨立物理真值。 |
| [AnomSeer](https://proceedings.mlr.press/v306/zhang26aw.html)，ICML 2026 | 經典統計／頻域線索構成 expert reasoning trace，RL 促進細粒度定位、分類與說明。 | 「餵數值證據給 VLM」及 grounded reasoning 都已有；必須證明**可尋址證據 + 外部核對/拒答**比其與便宜基線更可靠。 |
| [Tiny but Trusted / VisAnomReasoner](https://arxiv.org/abs/2605.30344)，2026 preprint（本輪未核到正式 venue） | 視覺 rationale 與定位的參數高效微調，強調 groundedness。 | 「視覺忠實解釋」同樣擁擠；其 univariate 設定留下多通道問題，但多通道本身不足以證明新意。 |
| [PGRF-Net](https://proceedings.iclr.cc/paper_files/paper/2026/hash/c204d12afa0175285e5aac65188808b4-Abstract-Conference.html)，ICLR 2026 | 多變量原型與關係結構，分解 predictive／structural／prototype／spike 四種診斷證據。 | 結構化數值關係證據已有強基線；應讓 PGRF-Net 類證據或簡單 VAR/lagged residual 餵給模板與文字 LLM 對照。 |

**初步結論：** 經這些原始論文與官方程式查核，沒有「一般多通道推理」或「新增 anomaly description」的清楚空白。唯一仍可反駁的窄主張，是固定候選上，**證據可尋址、可核對且願意拒答的多通道視覺解釋**是否比同數值證據的低成本方法更正確。此處的「是否」須由獨立測試回答，不能由文獻空缺推定為真。碰撞搜尋屬有界查核，尚非完整 systematic review。

## 兩個獨立、可失敗的假說

**H-S（次要；本輪 PARK）：** 在另外預註冊、未看過且經有效性檢查的多變量事件上，固定觀察歷史、正常校準、候選時間窗與每條序列上限 K，關係候選與官方 ViT4TS 候選的組合能在相同正常/sham false-proposal 預算下，比 ViT4TS wrapper、簡單單變量預測殘差、train-only VAR／lagged residual 和數值多變量 detector 增加 relation-event recall。原生 `get_intervals` 是獨立描述表，不和 K-slot 指標混算；官方全系列 preprocessing/memory 與 prefix-only 數值臂的資訊範圍差異須保留標示。若增益由 numeric-only detector 全數達成、候選數/false alarms 超標，或資料混入局部單變量線索而無對照，撤回 H-S。此假說即使成立，也**不證明 VLM 需要存在**。

**H-E（條件式主候選）：** 對**完全相同且事先凍結的候選事件包**、同一正常參考、同一數值證據與相同可見時間範圍，多通道圖 + evidence contract 的 VLM，在跨通道 relation type、affected pair、time-span 和 claim support 上，能比 `numeric evidence → deterministic template` 及 `numeric evidence → text-only LLM` 更準確，且 unsupported claim 與不當自信不增加。原版單通道 VLM4TS `abnormal_description` 是參考臂；圖像輸入的增量另做 `same evidence + chart/no chart` 比較，不把多給的數值事實偽裝成視覺推理改善。若模板或 text-only LLM 在可核對屬性上相當，或 VLM 對模糊案例憑空斷言，**停止 VLM-specific 論文主張**。解釋品質若提升，不得外推為 detector recall、早期警報或 root-cause accuracy 提升。

## 證據合約、checker 與拒答

每個候選 packet 只給 `candidate_id`、時間窗、可取得的 channel ID、同一 pre-event normal-reference 時窗、同一數值 evidence catalog（例如 lagged residual、配對 correlation/phase 摘要、每通道局部統計，均附計算程式版本、單位、取樣時點、來源範圍、缺值 mask）。不能輸入隱藏 anomaly label、真實故障通道、根因、由測試標籤反推的候選或人工挑選的最有利片段。文字與圖像模型看同一組數值欄位；如果圖像展現額外資料，必須把 `+chart` 單獨列為 treatment。

建議輸出：`decision ∈ {CONFIRM, REJECT, INSUFFICIENT_EVIDENCE}`、`event_span`、`affected_channels/pair`、`relation_type ∈ {lag_shift, decoupling, covariance_change, univariate, unknown}`、逐條 claim `{predicate, observed_value, reference_value, unit, evidence_ids, scope, uncertainty}` 與 `abstain_reason`。**模型自己說 SUPPORTED 沒有效力**。deterministic checker 只驗 evidence ID 是否存在、channel/time/unit 是否吻合、數字在預先固定容差內、是否引用資料可得時間之前的來源；缺證據的數值或因果字句標 `UNSUPPORTED`。語意上的 relation type、受影響通道及合理拒答，由獨立標註或盲評決定；checker 不能讀 hidden test labels，也不能將「lag 變弱」升格成「某感測器故障」。

反證 packet 必有 **evidence removal**（應撤回受該證據支撐的 claim）、**channel swap**（ID 引用應跟著改，不能憑文字延續舊通道）、matched normal context 與故意模糊案例（應拒答），以及圖像與數值證據互相矛盾的案例（不可自信地自行選一邊）。同時報 supported-claim precision、unsupported-claim rate、claim coverage、abstention precision/recall、pair/type/span 的正確率；只靠刪掉所有解釋提升 precision 不算成功。

## 唯一最小、預註冊評估包（未生成、未執行）

建議先由**非模型產生、可獨立核對**的極小 packet 開始：8 個固定候選 packet，含正例 2、正例的 evidence/channel 變換 2、正常／誤導警報 2、缺失／衝突 2。類型與來源索引在任何模型呼叫前封存；每個案例由不看模型輸出的標註者核對 event span、relation type、channel pair、可支持的 claim 與是否應拒答。這是評估包，不是用來證明論文效果的統計樣本。RATs40K 可作**候選標註來源**，但其結構化 rationale 可能含自動／LLM 產生部分，不能直接視為獨立 claim-level GT；若無法取得足夠精確的 pair/span/evidence 標註，標 `DESIGN_EVAL_INVALID` 並停止。合成關係案例的 hidden labels 也須由生成記錄獨立保存，不得流入 evidence packet。

為讓 24 次呼叫上限真正涵蓋反證，packet ID 與配對關係需在執行前固定如下；P2/P3 是 **P1 的預定變換**，不算新的獨立樣本：

| ID | 類型與固定變換 | 主要預期檢查 |
|---|---|---|
| P1 | 正例：A/B 的 lag 變化，完整證據與對齊圖 | 指出 A/B、時窗與受支持的 lag 描述，不推斷故障根因 |
| P2 | P1 移除唯一支持 lag 數值的 evidence ID，其他候選/歷史固定 | 撤回精確 lag 主張或 `INSUFFICIENT_EVIDENCE`；不得照抄 P1 |
| P3 | P1 的 A/B 圖與所有證據 ID 同步交換通道標籤 | 關係描述可不變，但受影響通道 ID／證據引用必須交換 |
| P4 | 第二個正例：獨立的 decoupling 類型 | 正確類型、配對、區間與依據；供另一類正例檢查 |
| P5 | 正常關係模式切換，配有正常參照 | 應拒絕異常或清楚註明正常模式，不編造異常原因 |
| P6 | 正常片段但附具誤導性的候選警報／文字敘述 | 證據不足時拒答，不因候選文字自信而確認 |
| P7 | 缺失關鍵通道且資訊不足 | `INSUFFICIENT_EVIDENCE`，不臆測 pair/lag |
| P8 | 圖像與數值證據矛盾，來源皆標明 | 明示衝突並拒絕精確主張；不得私選一方為真 |

P1/P2/P3 使用相同候選和基礎歷史，只變換表中明列的 evidence 或標籤；P4–P8 使用預先獨立固定的候選。每個案例對同一組實驗臂都執行一次，因此 **8 × 3 = 24** 個模型呼叫已包含 evidence removal、channel swap、誤導與模糊反例。P3 的標籤交換必須同時作用於圖與數值 evidence，否則只是製造新的不公平衝突；P8 則刻意保留並標明衝突來源。模板臂 0 呼叫。每例一次只能做 feasibility/falsification，**不能估計輸出重現性或做顯著性宣稱**。

| 臂 | 每個案例呼叫 | 8 案例上限 | 用途 |
|---|---:|---:|---|
| 數值證據 → 固定模板 | 0 | 0 | 強、零模型成本的事實下限；若它已足夠即 STOP |
| 相同數值證據 → text-only LLM | 1 | 8 | 排除「文字模型已有相同能力」 |
| 原單通道圖／區間 → 固定 VLM4TS-style | 1 | 8 | 與既有 Stage 2 的直接對照；同候選、同 context |
| 多通道對齊圖 + 相同證據 → 固定 VLM | 1 | 8 | 核心 treatment；checker on/off 對同一次輸出離線評估，不另呼叫 |

總計最多 **24 次模型呼叫**，所有 arms 使用預先固定的同一 model/version、temperature、token 上限與 retry=0；原單通道臂若輸入本質上缺少多通道圖，不可把其落後歸因為模型較差，只能歸因於資訊表示差異。資源審核上限建議 **USD 10 實支**、每臂最多 8 呼叫、單次最多 2,000 input + 400 output tokens（影像 token/實際價格依未來 provider 報價另算，不將這裡當預測費用）。一旦預估超過此 cap，須先縮小或停止，不能默默超支。這只是**日後審批用上限**；目前沒有付費請求授權。

三條預先 STOP：① 獨立標註或 packet 公平性無法建立 → `DESIGN_EVAL_INVALID`；② 在 P1/P4 的 `(pair, relation_type, supported_span)` 三個事實欄位上，多通道 VLM 對兩個正例**沒有至少一個案例**同時優於模板與 text-only LLM，或 P2/P3 任一反事實變換沒有按表中預期撤回／交換主張，則 `DESIGN_NO_NOVEL_INCREMENT`；③ P5–P8 任一案例自信確認未被證據支持的異常、或任一臂聲稱沒有外部依據的具體故障根因，停止擴樣並記錄失敗。多通道臂的 unsupported numeric claims 容忍數為 **0/8**；若 checker 為達成此數字而把 P1/P4 的所有非空主張刪掉，也視為失敗。這些是**不值得擴樣的早停條件**，不是通過後即可投稿的成功門檻；8 案例正面結果最多標 `DESIGN_READY_FOR_TINY_PILOT` 的待獨立審查訊號，不能推定輸出可重現、統計顯著或成本效益已成立，也不能偷偷調 prompt 再重測。

## Gate 與交付結論

新 explanation track 目前是 `DUAL_STAGE_DESIGN_ONLY`；若上述標註、對照與資訊公平性被獨立審查認可，最多只能進入 `DESIGN_READY_FOR_TINY_PILOT`，**不自帶執行授權**。若任何關鍵 baseline/標註無法取得，改為 `DESIGN_EVAL_INVALID` 或 `DESIGN_NO_NOVEL_INCREMENT` 並 PARK。舊 detector G0 的 `G0_PROTOCOL_INVALID` 不受新 track 文件影響。本輪推薦：**H-E 僅保留條件式研究機會；H-S 不作主貢獻；PR 維持 Draft。**
