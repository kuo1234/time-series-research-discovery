# 原機 VLM　圖像、固定提示與答案解析

[總計畫](README.md) · [推論與重播](RUN.md) · [合成測試](SYNTH.md) · [交付](RETURN.md)

## 1　沿用既有本機模型，另存新版本

優先使用[原機已登記的快照](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7914409154) `Qwen/Qwen4-35B-A3B-FP8`，revision `4d35041fcd017a5608bd83bb65388757919d029c`，vLLM `0.1.dev26393+gf247de72b`。先核對權重、processor、chat template、映像和服務版本。只能本機離線服務，禁止把序列、圖片或回答傳外部 API。若快照不可用，先做資料與 CPU 工作。替代模型必須在確認前另版登記，不可合併結果。

- 同圖同提示一次。temperature 0、top_p 1、seed 26011、關閉思考與推測解碼、最多 96 輸出 token、單請求一張合成面板、無對話歷史。每題逾時 600 秒，**僅完全沒收到 HTTP 回應**時最多重試一次相同請求。相同請求重試不換圖、不重排、不改提示。保存每次嘗試。字串截斷、拒答、無效或矛盾輸出不重問。
- 保存推論時的 system 與 user 文字、schema、模型與圖像位元摘要。本地服務對下列 JSON 使用 enum 全約束、全欄必填、禁止額外鍵。P 的列舉從當題 ID 動態建構。不要求解釋、機率或模型自報信心。程式只解析一個完整物件，拒絕重複鍵、尾隨文字和未知代號。
- 快取鍵涵蓋任務、版本、模型、提示、生成設定、影像、候選對照、題號及消融版本。主結果始終取第一次有效流程的決定，診斷重問另存。技術失敗、有效棄答和規則保護分開。若偵測到串圖、摘要或映射錯誤，立即隔離，不得用大量回退當作完成。

## 2　共用畫圖

輸入由與 N0 同一清理後序列、同一版去趨勢與全條繪圖尺度產生，保留每個取樣點。VLM 另看高解析度折線，須揭露這份額外視覺資訊。所有面板共用 y 範圍，禁止各自拉伸、插值補點、頻譜、數值殘差、傳入原始數值清單或把標記畫進圖。序列只用來繪圖，模型不見 A、H、來源、座標真值、方法名、α、原始檔名、候選排序或評分結果。

建議固定白底、黑線 2 px、細點、深灰邊框、上下緣刻記。不要讓直線、文字或陰影蓋住尖峰。圖例 ID 清楚可讀，每張一個 1344×1008 px RGB PNG，原機確認前鎖定實際版面、字型、processor 縮放後尺寸、視覺 token 預算與對齊規則。無資料處用斜線，禁止補零。留圖與送入模型的本機預覽，測試最後一格、缺邊、單點與 1／4 點間隙。若縮放後辨認不了，先修版面再凍結。

### R 面板

三列為 Q、B1、B2。每列左圖畫 180 點，左右各 60 點上下文，中間 60 點以邊框下方括號標示。右圖只放大中間 60 點，三列等比例。目標在第一列，兩個背景以 `SHA256("order|key|j|62101")` 第一 byte 奇偶決定維持或交換順序。背景只是同檔片段，也可能包含異常。固定查詢換庫的合成題也使用相同畫法。日期及原時間戳皆隱藏。

### P 面板

上方完整 N0 原段各加左右 60 點作概覽，標出段界。下方畫一張**連續**近圖，從所有顯示點最小座標前 16 點至最大座標後 16 點，保留峰間所有樣本，標 A 為保留錨點。另列 A 及每個候選各自 ±16 點的同尺度放大圖。將可選點按 `SHA256("id|key|alarm_id|t|62101")` 排序後依序編為 b1、b2、b3，t 是原機整數座標。顯示匿名字母與括號，禁止標出異常分數、候選排名。只告知 A 固定保留，不暗示它正確。缺邊同 R。

## 3　可直接用的英文提示

兩任務共用 system。從下列純文字區塊取 UTF-8 文字，各以一個 LF 結尾。P 的 `{ids}` 替換為實際 ID 逗號清單。每次開新請求。

~~~text
Use only the plotted observations in this image. Hatched areas are missing, not zero. Marks identify regions or candidate positions, not ground truth. Answer with exactly one JSON object following the supplied schema. Do not infer dates, dataset identity or numeric coordinates.
~~~

### R　比較重現與額外變化

~~~text
Q is the target. B1 and B2 are other segments from the same series. They may also contain anomalies. In each row the left panel shows context and brackets the middle region. The right panel enlarges exactly that region. All rows share the same scales.
For each background, is the target's middle pattern consistent with what normally follows and precedes it there? Check timing, shape, relative height and recovery. A familiar peak in the wrong context, an extra isolated sample, or a missing expected pulse can be a change. Do not call a peak unusual solely because it is tall.
Set extra to yes only for clear evidence of an extra, missing or displaced feature or a sustained departure in Q. Set extra to no only if no such difference is visible. Use unsure for missing evidence, incompatible backgrounds or unresolved details.
Return b1 and b2 each as match, mismatch or unsure, and extra as yes, no or unsure.
~~~

三個欄位分別為 `b1`、`b2`、`extra`。只接受下列兩個確定組合作改分，其他合法組合一律 e=0。另記不一致組合的占比。下例只供程式驗收，不送入模型。

~~~json
{"b1":"match","b2":"match","extra":"no"}
~~~

此例 e=−1。以下為 e=+1。

~~~json
{"b1":"mismatch","b2":"mismatch","extra":"yes"}
~~~

### P　檢查另一個獨立變化

~~~text
A is an anchor that will be kept. It may be wrong. The other marks are possible additional positions inside the same bracketed alarm. Candidate IDs: {ids}.
Look at the continuous close view between A and each candidate, then check the zooms. Is there evidence for another distinct departure separated by a visible return to the surrounding pattern? A shoulder of the same change, two edges of a sustained shift, and ordinary recurring peaks do not justify an extra mark.
Choose at most one listed ID. Choose none if there is no distinct second departure. If the anchor, the gap or the image is ambiguous, choose unsure. Set recovery to yes only if a return is visible between A and the selected candidate. Return choice and recovery only.
~~~

`choice` 只能為當題候選 ID、`none` 或 `unsure`。`recovery` 只能為 `yes/no/unsure`。只有選到合法 ID 且 recovery=yes 才加點。A、無效代號、衝突、無回覆、技術失敗一律保留原峰。定位座標永遠由原機查表。

## 4　模型是否真的看圖

1. 在合成開發冒煙測試驗證候選代號、同圖重播、背景順序交換、缺邊和空圖。空圖應棄答。保留錯誤，不用修正答案替換原輸出。
2. 各合成分割每任務另按 `SHA256("audit|task|question_id|62101")` 升序取最多 16 道已送題。R 交換 B1、B2，P 循環置換候選 ID 並重畫，只有一個 ID 的段改作同圖重播。另對同一批題做一次完全相同請求，不命中快取。分別比較還原後的 e、動作及座標。報一致率、正反號互換、棄答和錯誤。重問結果不能投票或補主答案。
3. R 的換背景反事實題測「該改時會改」。此處交換圖序測「不該改時會不會改」。若換圖序與換規律的影響接近，不能宣稱讀懂背景。U 不重問、不做提示搜尋。
