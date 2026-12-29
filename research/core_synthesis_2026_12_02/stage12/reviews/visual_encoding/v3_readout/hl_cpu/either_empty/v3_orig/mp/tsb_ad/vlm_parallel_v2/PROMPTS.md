# VLM v2 固定圖像、提示與解析

[工作單](RUN.md) · [定位](PEAKS.md) · [看圖測例](SYNTH.md) · [機器可讀設定](protocol.json)

## 共用執行方式

沿用 [v1 原機](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-vlm-parallel-v1-fedc7007)的 Qwen/Qwen4-35B-A3B-FP8、revision `4d35041fcd017a5608bd83bb65388757919d029c`、vLLM `0.1.dev26393+gf247de72b`，本機離線、temperature 0、top_p 1、seed 26011、關閉思考與推測解碼、單題單面板、不帶對話歷史、輸出至多 96 tokens。保留 processor、模型、服務、字型、chat template 與推論設定摘要。模型不可用時先跑 CPU，不自動換供應商。

以下四個 text 區塊依序為 G/L 共用 system、R2 user、G user、L user。原文 UTF-8、LF、結尾恰一個 LF。R1 對照取 [v1 system、R 原文與 schema](../vlm_parallel_v1/PROMPTS.md)，先與 v1 的 prompts/ 逐位核對。使用動態 enum 限制、所有欄位必填、只許一個 JSON 物件。無自由敘述、數字座標、信心分數或推理文字。

~~~text
Use only the plotted observations. Hatched regions are unavailable. Annotations identify the question and do not certify an anomaly. Inspect the evidence before using a mark. Return exactly one JSON object following the supplied schema.
~~~

**對照控制。** 新舊 R 使用相同畫圖。為讓提示差異只落在 user 文字及輸出 schema，R2 的 system 使用 v1 的 system 原文，G 與 L 使用上面新版 system。R2 的完整請求另存，避免誤套到 R1 或定位任務。

## R2　把規律的缺失獨立問出來

沿用 v1 已封存的 R 面板，1344×1008 RGB，白底黑線，上下文 180 點與中央 60 點放大圖。Q、B1、B2 共用縱軸與時間比例，左右欄清楚標示中央區。R1／R2 同一題的 PNG 摘要必須相同。

~~~text
Q is the target. B1 and B2 are other observations from this series. The right panels enlarge the bracketed middle of each left panel. First compare B1 with B2. Do their surrounding shapes and timing support the same expectation in the bracket? If the two backgrounds conflict or timing cannot be aligned, report conflict or unsure.
Now compare Q with that expectation. Check explicitly for an expected feature that is absent in Q, even when Q looks smooth. Also check for an extra feature, a displaced feature, or a sustained change. A recurring tall peak alone is ordinary. A missing feature needs visible support in both backgrounds. If context or the target is obscured, use unsure.
Return context as agree, conflict or unsure. Return b1 and b2 as match, mismatch or unsure for Q compared with each background. Return change as same, missing, extra, displaced, sustained or unsure.
~~~

只接受下列動作。其餘組合、欄位互斥、合法棄答、缺圖或技術失敗均為 e=0，原因分列。

|context|b1、b2|change|e|
|---|---|---|---:|
|agree|皆 match|same|−1|
|agree|皆 mismatch|missing、extra、displaced、sustained 任一|+1|

## G　先問兩次變化之間的空隙

- 面板 1344×1008，RGB、字型、全檔縱軸、線和缺值同 [v1](../vlm_parallel_v1/PROMPTS.md)。頂列為整段加左右 60 點，下列為 p 和所有候選的連續視野，左右再各留 16 點。若原段很長，概覽縮放仍需保留近圖。邊界用斜線，禁止重估 y 範圍。p 標 A，候選一律用相同的空心三角，不顯示 ID、分數和排序。
- 最下一列依時間順序排最多三個等寬放大格，每格包含 A 與一個候選之間**所有樣點**，左右各加 6 點上下文。用細點明示每個實際觀測，中間不可抹平或補點，標記置於邊框之外。空欄留空。看近圖仍無法判別時允許 unsure。確認前存 processor 實際縮放、像素間距與視覺 token 數。至少檢查 g=1、4 的波形與間隙沒有被標記遮住。

~~~text
A marks a location that will be kept. It can be wrong. Triangles mark possible additional locations. Inspect the uninterrupted trace between A and each triangle. The bottom panels enlarge the intervening samples. Look for a return to the surrounding pattern before another distinct departure. A valley still above or below the ordinary pattern can be part of one sustained change. A shoulder, an ordinary repeated peak, and two edges of one change do not justify an addition.
Is A a credible departure? Does any triangle mark a distinct departure with a visible return between them? If a separate change exists but none of the triangles lands on it, say unsupported. If the intervening samples cannot resolve this, use unsure.
Return anchor as credible, ordinary or unsure. Return gap as returned, sustained, no_second or unsure. Return candidate as supported, unsupported or unsure. A supported candidate must belong to the same pair for which you saw a return.
~~~

G 只有 `credible / returned / supported` 才補一點，選本段 Z60 分最高的候選。其餘保留原峰。持續題明確正確需 `gap=sustained` 且 `candidate=unsupported`、anchor 非 unsure，不能把沒收到回答算作辨識持續。全錯題另列明確拒絕與技術回退。G 的判斷是是否存在可補候選，並未指定最高候選必然正確。

## L　只讓模型替換 G 已批准的一個位置

與 G 相同圖形和尺度，候選三角另標匿名 ID。沿用 v1 的 `SHA256("id|key|alarm_id|t|62101")` 排序，平手取較早位置，對應 b1…bn。每格標出對應 ID，物理排列不隨分數變。`{ids}` 以 ID 順序用逗號及空格串接。固定圖成對共用 ID 排列。模型不可見 G 回覆或最高候選的 ID。

~~~text
A marks a location that will be kept. The other IDs are possible additional locations inside this alarm. Available IDs are {ids}. Inspect the continuous gap panels. Choose one listed location only if it lies in a distinct departure after a visible return to the surrounding pattern, on either side of A. Avoid ordinary oscillations, shoulders and repeated marks on the same sustained event. Choose none when no listed mark qualifies. Choose unsure if the gap, anchor or position is unresolved.
Return choice as one listed ID, none or unsure. Return recovery as yes, no or unsure for the selected pair. For none use no. For unsure use unsure.
~~~

L 只有合法 ID 且 recovery=yes 才更換已批准的點。合法 none／no、unsure、矛盾和技術失敗都回到 G 所選的點，分列 `fallback_to_G`。固定看圖題獨立打分，不套這個回退。禁止從三角自行生成新座標或在 G 拒絕時增點。

## 解析、穩定性與冒煙

- 每題逾時 600 秒，僅完全未收到 HTTP 回應時准原封重試一次。收到 HTTP 錯誤、無效 JSON、截斷、重複鍵、額外欄位、未知 ID、尾隨文字均記失敗，不再問。合法 unsure、規則矛盾、沒有候選和技術失敗分開。發現串圖、錯誤快取、錯鍵對位立即隔離。
- 快取以任務、分割、匿名鍵、版本、圖像與模型摘要、設定、提示、schema、映射及變體共同定址。主判只取第一次流程；診斷不投票、不覆蓋主答案。恢復時先核對名冊摘要與收據。
- 每個合成分割各對 R2、G、L 的端到端主題至多抽 16 題。以 `SHA256("audit2|task|question_id|62202")` 升序，G/L 先按候選數 1、2、3 輪流各取一題，空層跳過。每題另問一次完全相同輸入及一次擾動。R2 交換 B1/B2，G 左右鏡像重畫並校正標記，L 循環置換 ID。鏡像會改變方向，獨立解讀。記有效變圖數、同輸入不一致、動作翻轉、還原後位置差異。L 只抽真的詢問題。U 不重問。
- DEV 額外冒煙每任務最多 16 題，含純空圖、無觀測間隙、無合法候選、平手、缺邊和規律峰。全空圖在程式端應擋下，另以假圖直接問模型檢查是否棄答。若未棄答記語義失敗，不因動作回退就寫通過。測試故意錯字串、超時與重入使用假傳輸。任何缺資料仍能造成實際加點、錯配或任務間串答，先修正再凍結。
