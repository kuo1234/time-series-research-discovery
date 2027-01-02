# CLIP v1.1 實作、封存與計分核對

[返回研究結論](README.md) · [原計畫](../README.md) · [結果留言](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7934324116) · [公開 ZIP 與校驗檔](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-clip-context-v1-b95205d) · [核對程式](verify.py)

**審查範圍**　接受這批結果用於 [U 的既定判決](../EVALUATION.md)。有兩項需在論文或後續紀錄中明說。確認資料在正式鎖定前有過暫存生成，M 的標準化差距只衡量相對分數分離度。另有幾項原機故障與檢查不足，下文區分已排除的影響及仍待改進的地方。未發現足以改變本輪總判決的分數錯置。

## 1　版本與時序

- [計畫 05350217](https://github.com/kuo1234/time-series-research-discovery/commit/053502173b7e92c0ac4344900319b5627afefac1) 的六份檔案均與 `freeze.json` 相符。保留 [v1 原始門檻](../SYNTH.md)，另依 [v1.1 公開修訂](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7918910388) 與凍結清單判定 M。D 與 U 的驗收條件維持原版。
- [首次存檔 e52e5c56](https://github.com/kuo1234/time-series-research-discovery/commit/e52e5c568941c3c4f8ae45f7dfc36cae992c2ffe) 與 [實作 b95205d](https://github.com/kuo1234/time-series-research-discovery/commit/b95205d095e61c7110784cc9580346a728e1572c) 的凍結清單相同。公開包 `freeze.json` 的 SHA-256 為 `a9bbd07aa4b07f8ed5bedf6256f4332b94f5058adfa658a7d24587becd1f7009`，吻合 `u/release_gate.json` 引用。依 `code/MANIFEST.txt` 還原遮蔽字串 `/[private]/` 為 `/private/` 後，凍結清單中公開的程式與文件摘要吻合。內部簡報 `CONTRACT.md` 未公開。事後加入的組包、重播、稽核等檔按實作版比對，沒有把它們視為事前凍結內容。
- `clip_context_v1.zip` 有 55,499,467 bytes，SHA-256 為 `847af470bd15603a42bc8f587c27878a69827c02a8d255115afb2bd14505968e`，與 GitHub 及附檔一致。96 個不重複成員，`SHA256SUMS` 覆蓋其餘 95 個。摘要可確認版本一致，無法獨立證明私有機器的執行時間或過去的讀取行為。

下表使用 UTC，依公開留言、凍結檔、原機 README 與放行收據整理。

|日期|時間|事件|
|---|---|---|
|12-21|16:23:16|留言登記 v1.1，開發集 C、G 正確率已飽和|
|12-21|16:25:05 → 16:27:19|寫入凍結檔 → 正式確認集生成|
|12-21|16:41:35 → 16:42:23|確認預測封存 → 正式計分首次讀取真值|
|12-21|16:55:45 → 16:59:42|放行 U → 首次保存凍結檔的 Git 提交時間|
|12-21|17:41:39 → 21:02:41|U 預測封存 → 本輪 U 首次讀取真值|
|12-22|02:17:12 → 02:24:51|完成 → PR 結果留言|

**需要更正「尚未生成」的範圍。** `freeze.json.exposed_before_lock` 記錄封存前曾在隔離目錄暫時生成確認集做結構和可重現性測試，沒有推論或計分。[測例](https://github.com/kuo1234/time-series-research-discovery/blob/b95205d095e61c7110784cc9580346a728e1572c/research/core_synthesis_2026_12_02/stage12/clip_context_v1/code/test_synth.py#L441-L462) 先生成兩份，分割檢查還有刪除再生成的呼叫。不能把「兩份」當成生成呼叫總次數。可寫成「在正式確認生成、模型推論與計分前登記修訂，先前做過暫存生成測試」。未見提前看過確認成績的證據。Git 提交時間晚於放行，時序其餘部分仰賴原機紀錄。往後可用獨立測試種子，並在正式生成前公開凍結摘要。

**U 的定位。** 既有 U 研究已公開同批結果，另有 5 條 U 輸入在凍結前做 N0 無標記重播。U350 為 23 來源、U279 按凍結的 71 鍵排除後剩 21 來源。U281 僅加回 `u0044`、`u0047`。三表共用預測。此處能審查預先固定的比較，不能主張獨立盲測。

## 2　背景匹配到底改了哪一段？

依 [實作規格](../IMPLEMENT.md)、[readout.py](https://github.com/kuo1234/time-series-research-discovery/blob/b95205d095e61c7110784cc9580346a728e1572c/research/core_synthesis_2026_12_02/stage12/clip_context_v1/code/readout.py#L40-L172) 與 [predict.py](https://github.com/kuo1234/time-series-research-discovery/blob/b95205d095e61c7110784cc9580346a728e1572c/research/core_synthesis_2026_12_02/stage12/clip_context_v1/code/predict.py#L139-L204) 核對。

1. 每個完整窗 240 點，步長 60。取起點相隔 240 整數倍的其他窗，與查詢窗不重疊。若有超過 16 個，用涵蓋兩端的等距索引向下取整。少於 3 個則回退。U350 原機報告 301,460 窗中 57 窗回退。有效窗的首尾各兩欄亦沿用 N0。
2. 共享同一批 15 × 15 末層 token。各查詢格用 FP32 計算與參考欄各列的餘弦相似度，取最大相似度變為半餘弦距離，再按查詢列平均。每參考窗先選一個欄位，再選三個不同參考窗。成本相同先取小欄、跨窗先取早窗。
3. G 用中央選參考。C 的選擇成本只用 ±1、±2 欄，入選後取相應中央的逐列距離。S 共用 C 選擇，改取 `2 + ((k−2+5) mod 11)`。三者都只把有效 P 的新距離和原值各取一半。沿用 N0 的 M、L、索引、拼接、平滑與切段。此處 M 指多尺度中的中尺度，與合成查詢題 M 分開。
4. 選擇公式排除了中央欄的直接距離，末層 token 仍可攜帶全窗資訊。G 也能利用背景。S 的固定偏移會同時改變位置與匹配難度。[參考檢查](https://github.com/kuo1234/time-series-research-discovery/blob/b95205d095e61c7110784cc9580346a728e1572c/research/core_synthesis_2026_12_02/stage12/clip_context_v1/code/evaluate.py#L900-L923) 的 `S_same_window_as_C=1` 是按設計填入，另有實查錯位映射。S 共用 C 的窗由讀出程式可見，無法只靠這個常數欄獨立驗證。
5. [U 推論入口](https://github.com/kuo1234/time-series-research-discovery/blob/b95205d095e61c7110784cc9580346a728e1572c/research/core_synthesis_2026_12_02/stage12/clip_context_v1/code/predict.py#L421-L435) 按匿名鍵、長度、窗數及輸入摘要處理。未見以資料集、標記或重疊狀態分流的讀出。兩方向都可使用全序列及未來參考。F 只有最後平滑單向。

## 3　合成證據能支持到哪裡？

**M 有改過題目判法。** 開發集三組答對率飽和後，取消 C 正確率必須嚴格贏過 G、S 的要求，每方向仍須 C 正確率 > 0.5 且兩個標準化差均為正。v1 會停在 M，v1.1 可進 D、U。兩個結果都應保留。

- [標準化](https://github.com/kuo1234/time-series-research-discovery/blob/b95205d095e61c7110784cc9580346a728e1572c/research/core_synthesis_2026_12_02/stage12/clip_context_v1/code/evaluate.py#L720-L737) 用同一分割所有題的正常庫距離中位數，跨方向和寬度，每方法各一個尺度。確認集 C 為 0.02884，G 為 0.02613，S 為 0.11936。比較的是混合前新分支的 `(異常庫距離−正常庫距離)／尺度`。正常庫身份只用於 M 事後評量，未見這個尺度進入 D、U 推論。分母差異尤其會影響 C−S 的解讀。
- [統計程式](https://github.com/kuo1234/time-series-research-discovery/blob/b95205d095e61c7110784cc9580346a728e1572c/research/core_synthesis_2026_12_02/stage12/clip_context_v1/code/aggregate.py#L354-L402) 在分割內先算尺度，才依家族內的底圖配對重抽。區間及刪一族差固定使用全分割尺度，未反映重估尺度的不確定性。登記的 M 門檻只看點估計，故不更改判決。若將來要推論跨家族的差距，可先用開發集鎖住尺度，或在每次抽樣和刪族後都重估。
- **D 的局部改動會影響整幅圖。** 修正後的逐窗表記錄確認集 83,328 窗，其中 83,286 窗影像改變，83,246 窗在預計局部欄外亦有變化。原始數值在注入區外相同，但全序列去趨勢和最小最大縮放會傳遞影響。另有 84 件變化落在無完整窗覆蓋的尾端。保留它們在端到端評估裡。不能將 D 的增益全歸於局部背景，也不能用漏掉的尾點單獨證明 C 讀出失效。

## 4　真實資料計分與可重現性

|查核項目|結果及限制|
|---|---|
|基準重播|`u/n0_replay.csv` 與 `u/n0_replay_reviewed.csv` 的 422 組鍵及本輪數值一致。420 列歷史對照可用 [上一輪表](../../u_final/review/evidence/methods.csv) 逐欄核對。另兩列是原機重播收據，350 條一致、最大絕對差 0。這兩列未在此處以私有點分重播。|
|四組公平性|350 × 4 方法 × 2 方向 × 3 門檻的 8,400 個鍵齊全，含空警報。逐檔 token 摘要相同，同方法的未平滑分數 a 跨方向與門檻相同，同方向 H 跨門檻相同。收據的段數與風險表一致。|
|官方分數|[評分差異](https://github.com/kuo1234/time-series-research-discovery/blob/b95205d095e61c7110784cc9580346a728e1572c/research/core_synthesis_2026_12_02/stage12/clip_context_v1/code/tsb_ctx.diff) 更換設定檔名、登記三個方法。八份官方逐檔表的檔序與九項指標均對上 `u/series.csv.gz`。該表 92,400 列中有 1,338 列未定義，限固定門檻的 Affiliation-F、VUS-Precision，各 669 列。兩主指標分母完整。|
|配對重抽|[aggregate.py](https://github.com/kuo1234/time-series-research-discovery/blob/b95205d095e61c7110784cc9580346a728e1572c/research/core_synthesis_2026_12_02/stage12/clip_context_v1/code/aggregate.py#L37-L151) 用 PCG64，種子 4218402，每範圍重設，保留重複抽中的來源。主表各 10,000 次有效。VUS-PR 檔案等權。作者事件 F1 在來源內各門檻先合計 TP、FP、FN，取三檔最高後來源等權。U281 未做重抽。區間未校正多重比較。|
|警報與換峰|[等量與選峰](https://github.com/kuo1234/time-series-research-discovery/blob/b95205d095e61c7110784cc9580346a728e1572c/research/core_synthesis_2026_12_02/stage12/clip_context_v1/code/evaluate.py#L349-L387) 按段內最高 H 排序，平手先取較早段。等量 K 逐檔相同，兩邊各自的計數合計能對上配對表。1,400 個換峰鍵的遮罩與原段相符，TP、FP、FN、覆蓋、outside、一對一 TP 不變。換峰表的得失相對[同段的原峰](https://github.com/kuo1234/time-series-research-discovery/blob/b95205d095e61c7110784cc9580346a728e1572c/research/core_synthesis_2026_12_02/stage12/clip_context_v1/code/evaluate.py#L449-L470)，切勿一律解作相對 N0 段＋N0 峰。|
|短事件|Bi 0.1 共 16,308 對真事件，按匿名鍵與事件 ID 配對 C、N0。逐件核對真寬、分組、覆蓋、精確、新得、失去與失去原因，逐檔及範圍轉移數相符。只能核對封存後旗標的一致性，無法從公開表重建逐點判斷。|

### 讀程式後的三個修正建議

1. [事件檢查](https://github.com/kuo1234/time-series-research-discovery/blob/b95205d095e61c7110784cc9580346a728e1572c/research/core_synthesis_2026_12_02/stage12/clip_context_v1/code/evaluate.py#L301-L317) 已限制 `exact ≤ covered ≤ n`，後面的 `exact ≤ tp11 + repeated + n` 因右側至少是 n，攔不住一對一配對少算。每個相異的精確命中至少要有一個相異的段供配對，建議改驗 `exact ≤ tp11 ≤ min(covered, alerts)`。本次另核對了 U 風險表各列，均通過較強的條件。
2. [統計欄位](https://github.com/kuo1234/time-series-research-discovery/blob/b95205d095e61c7110784cc9580346a728e1572c/research/core_synthesis_2026_12_02/stage12/clip_context_v1/code/aggregate.py#L77-L99) 的 `win` 一律表示差為正。用於 FP、FN、outside 時，正值代表錯誤更多。建議直接命名為正、零、負來源數，另記改善方向。主報告只有「越高越好」的指標使用勝負欄。
3. [判決入口](https://github.com/kuo1234/time-series-research-discovery/blob/b95205d095e61c7110784cc9580346a728e1572c/research/core_synthesis_2026_12_02/stage12/clip_context_v1/code/evaluate_u.py#L425-L457) 按既有彙總值判定，機制警告只查 C−G 或 C−S 的點估計是否非正，配對警告只查作者 F1 上升且一對一下降。`warnings=[]` 不能保證配對區間大於零或所有單元測試成功。建議將歷史表修復收據、必要測試及覆核狀態加入交付檢查。本次另按 [V、F1、R、L 實作](https://github.com/kuo1234/time-series-research-discovery/blob/b95205d095e61c7110784cc9580346a728e1572c/research/core_synthesis_2026_12_02/stage12/clip_context_v1/code/aggregate.py#L457-L505) 核對實際差值和門檻。

## 5　如何處理失敗紀錄

|原機紀錄|影響與建議|
|---|---|
|開發期路徑型別及分組錯誤|`errors.csv` 的前兩列來自同一中止批次，另一次開發彙總缺 `group`。修正重跑均在凍結前。|
|N0 歷史比對 exit 1|2,800 條曲線計分完成後，[歷史讀取](https://github.com/kuo1234/time-series-research-discovery/blob/b95205d095e61c7110784cc9580346a728e1572c/research/core_synthesis_2026_12_02/stage12/clip_context_v1/code/evaluate_u.py#L331-L383) 用 `itertuples()` 讀含連字號欄名，五欄各 12 個歷史值變空白。逐欄核對 VUS-PR、AUC-PR、Standard-F1、R-based-F1、VUS-F 後，修正版與前輪相符，原機報告最大差 3.9 × 10⁻¹⁶。原表及 `checks.json` 的 CHECK 都應保留。下次用欄名直接取值，缺欄即停止。|
|第一次逐窗稽核誤報成功|缺少 dtype 和形狀使輸入摘要無法通過，逐窗表為空，該次已作廢。修訂後開發 256 鍵、確認 1,024 鍵的輸入驗證和封存 token 摘要相符。應同時驗鍵數、非空與預期窗數。|
|原驗包程式重複計數|開發與確認名冊互斥，合併後又乘分割數會誤判。原機另用 [check_release.py](https://github.com/kuo1234/time-series-research-discovery/blob/b95205d095e61c7110784cc9580346a728e1572c/research/core_synthesis_2026_12_02/stage12/clip_context_v1/code/check_release.py) 分別查核。|
|最後一批仍列三筆 FAIL|`renderer_pixel_range_within_prediction` 在近無雜訊時超出幾何估計，保留失敗，影響像素局部性的解釋。`WORK dev split == fresh regeneration` 是移動輸入位置後舊 `generator.json` 中繼資料差異，原機舊目錄 27/28，乾淨目錄 28/28。`RUN_SUMMARY` 是該次彙總。不能將三列視作三個各自造成分數錯誤的缺陷，也不應寫成全數通過。|

## 6　重現這份審查的資料摘錄

在含本次提交和前輪結果的 checkout 內，切到本目錄。用 Python 3.10 以上和**尚不存在**的輸出目錄，標準函式庫即可。

```bash
python3 -B verify.py /path/to/clip_context_v1.zip /path/to/new-dir
diff -ru evidence /path/to/new-dir
```

[verify.py](verify.py) 只讀指定摘要的 ZIP 及 PR 既有表，核對檔案、收據、欄位與已交回件數，再寫入九張小表。`swap.csv` 依封存的逐檔欄位合計，`variants.csv` 依預先指定的合成題型合計，其餘是原表欄列摘錄。[evidence](evidence/) 未附私人序列、影像、標記、權重、逐點分數或完整事件清單。

此核對沒有執行 ZIP 內的程式，沒有重算模型、官方指標、門檻、最佳 α 或重抽區間。原機另報告以 `code/replay_public.py --include-u` 重播公開表成功。本輪研究結論依原機封存結果與上述交叉核對，未將原機重播列為本地獨立重跑。
