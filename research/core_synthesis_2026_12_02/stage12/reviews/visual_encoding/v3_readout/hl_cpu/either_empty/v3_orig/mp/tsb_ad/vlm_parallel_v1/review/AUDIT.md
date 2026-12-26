# VLM v1 封存、實作與交叉核對

[研究結論](README.md) · [凍結公告](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7935355273) · [結果留言](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7939201516) · [公開 ZIP 與摘要](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-vlm-parallel-v1-fedc7007)

**結論可用於合成早停。** 公開資料能核對兩次停止的原因。R 和 P 的技術錯誤率都為零，P 有 2 次合法棄答。仍有語義測例失敗、重問不一致及背景對照的設計限制。即使採取更嚴格的檢查，亦無理由放行 U。[B0 與自動對焦開發](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7938112211) 及 [06:34 UTC 的 M2 封存留言](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7939914567) 屬另一條純 CLIP 實驗。後者更正了精度描述，登記以同引擎 B0 作比較，Eva 結果另交。不能將該線開發分數當作 VLM 相對 N0 的真實成績。

## 1　公開資料與時序

- 規格 [b88c0550](https://github.com/kuo1234/time-series-research-discovery/commit/b88c05505bbe33d4280ebe4d16aefd1e1a9433bf) 六檔與原機鎖定的值逐檔一致。確認根種子 6211102。公開 ZIP 為 6,493,631 bytes，SHA-256 為 `7a3f844361f12adac282427476742086945b7cf6b5314e081b74b05fd804394e`。下載檔、附件和 GitHub 發布摘要一致，82 個不重複成員中 81 個列於 `SHA256SUMS`。另核對 `checks.json` 的 80 筆摘要。
- 公開 `freeze.json` 因可逆字串替換，SHA-256 為 `7f5e26ef2eb1c96231855952df9b562a65fc1e2994076ed4bd56f96d0cc2b2f1`。[還原規則](https://github.com/kuo1234/time-series-research-discovery/blob/fedc70079da8cd5a378d6e7858b2fd6aa1acf839/research/core_synthesis_2026_12_02/stage12/vlm_parallel_v1/code/PACKAGING.md) 將 `~V1~s`、`~V1~d` 分別換回斜線、句點後，原始摘要為 `61e76350be9c2cd7e9361e68e7c3c5021d6a5a04eb3c4faed1180cab80d4b078`，與公告及釋出收據一致。
- [程式存檔 fedc7007](https://github.com/kuo1234/time-series-research-discovery/commit/fedc70079da8cd5a378d6e7858b2fd6aa1acf839) 和 ZIP 的 50 份公開來源、提示與說明比對後，49 份相同，只有 `PACKAGING.md` 追加了打包例外，原前綴未變。說明中的驗包修補只在完整摘要、路徑和索引慣例同時符合時跳過該欄。原驗包程式仍會拒絕該字串，重驗須依 ZIP 補充頁使用副本。未見改動推論、計分或判決。內部 `BRIEF.md` 不公開。
- 時間依 UTC。12 月 22 日 03:09:17 寫入凍結檔，03:10:55 存 Git，03:11:11 公告，03:11:59 生成正式確認集。03:26:06 完成 N0、03:26:10 封存提案，05:42:30 封存預測。05:44:16 開始讀取正式真值，06:00:20 產生停止收據。預測與彙總摘要皆能接上 `receipts.csv`。時間主要來自原機，不能獨立證明未公開的讀取行為。
- [跨分割去重](https://github.com/kuo1234/time-series-research-discovery/blob/fedc70079da8cd5a378d6e7858b2fd6aa1acf839/research/core_synthesis_2026_12_02/stage12/vlm_parallel_v1/code/gen_synth.py#L457-L463) 在 DEV 階段會於記憶體建立另一份分割。原機亦有暫存測試和模擬回覆。這些已列在 `freeze.exposure.confirm`。宜寫「正式確認推論與評分前凍結」，未發現根據提前讀取的確認成績調整參數的證據。

## 2　實作是否回答原問題？

|檢查|判讀|
|---|---|
|基準和可見資訊|[N0](https://github.com/kuo1234/time-series-research-discovery/blob/fedc70079da8cd5a378d6e7858b2fd6aa1acf839/research/core_synthesis_2026_12_02/stage12/vlm_parallel_v1/code/n0.py#L85-L118) 沿用舊版 full A，未見引入這輪 C 或真值選題。R 看目標與兩張參考，P 看原段、連續近圖和各點放大圖。[畫圖](https://github.com/kuo1234/time-series-research-discovery/blob/fedc70079da8cd5a378d6e7858b2fd6aa1acf839/research/core_synthesis_2026_12_02/stage12/vlm_parallel_v1/code/render.py#L217-L268) 以查表提供候選，VLM 沒有自由生成座標的出口。|
|R 改分|[提案](https://github.com/kuo1234/time-series-research-discovery/blob/fedc70079da8cd5a378d6e7858b2fd6aa1acf839/research/core_synthesis_2026_12_02/stage12/vlm_parallel_v1/code/propose.py#L44-L90) 選最高 4 格，剩餘按排名分半各取 2 格，取同檔不重疊的 180 點視圖。4,096 格中 691 加、2,814 降、591 不改。[映射與重算](https://github.com/kuo1234/time-series-research-discovery/blob/fedc70079da8cd5a378d6e7858b2fd6aa1acf839/research/core_synthesis_2026_12_02/stage12/vlm_parallel_v1/code/apply.py#L81-L140) 在平滑後做一次 `H + 0.5 × std(H) × w × e`，格邊有 8 點斜坡。只有雙方重現且無額外變化才降，雙方不符且有明確變化才升。同題供兩方向與三門檻共用。|
|R 對照|[消融實作](https://github.com/kuo1234/time-series-research-discovery/blob/fedc70079da8cd5a378d6e7858b2fd6aa1acf839/research/core_synthesis_2026_12_02/stage12/vlm_parallel_v1/code/apply.py#L245-L295) 保留同題、同檔。R-perm 循環移動證據。遠參考與近參考只改相同抽中格。[彙總](https://github.com/kuo1234/time-series-research-discovery/blob/fedc70079da8cd5a378d6e7858b2fd6aa1acf839/research/core_synthesis_2026_12_02/stage12/vlm_parallel_v1/code/vaggregate.py#L593-L620) 使用 `far_active`，未把其他檔的 N0 複本混入。|
|V 及 P|[整段否決和同點數比較](https://github.com/kuo1234/time-series-research-discovery/blob/fedc70079da8cd5a378d6e7858b2fd6aa1acf839/research/core_synthesis_2026_12_02/stage12/vlm_parallel_v1/code/apply.py#L175-L237) 都從原 N0 Bi 0.1 出發。V 同刪量對照在相同保護下取低分段。P-same 固定同段，P-count 固定同檔補點數。所有 512 檔的 P 原峰命中零損失。|
|P 的上限|[候選](https://github.com/kuo1234/time-series-research-discovery/blob/fedc70079da8cd5a378d6e7858b2fd6aa1acf839/research/core_synthesis_2026_12_02/stage12/vlm_parallel_v1/code/propose.py#L149-L213) 先找段內局部極大值，平臺取最早點，距原峰不超過 96，與原峰或已入選候選至少相隔 2 點，最多 3 個。每檔最多 4 段。[上限](https://github.com/kuo1234/time-series-research-discovery/blob/fedc70079da8cd5a378d6e7858b2fd6aa1acf839/research/core_synthesis_2026_12_02/stage12/vlm_parallel_v1/code/veval.py#L622-L646) 排除原峰已中事件，再限制每段至多補一點、每件只計一次。`P_new` 這欄含原命中，讀新增量應用 `new_distinct_short`。|
|計分與判決|[TSB 差異](https://github.com/kuo1234/time-series-research-discovery/blob/fedc70079da8cd5a378d6e7858b2fd6aa1acf839/research/core_synthesis_2026_12_02/stage12/vlm_parallel_v1/code/tsb_vlm.diff) 只變更設定檔名和固定方法清單。[作者 F1](https://github.com/kuo1234/time-series-research-discovery/blob/fedc70079da8cd5a378d6e7858b2fd6aa1acf839/research/core_synthesis_2026_12_02/stage12/vlm_parallel_v1/code/vaggregate.py#L129-L145) 對每個抽樣重新合計族內計數再取最高。[兩個放行條件](https://github.com/kuo1234/time-series-research-discovery/blob/fedc70079da8cd5a378d6e7858b2fd6aa1acf839/research/core_synthesis_2026_12_02/stage12/vlm_parallel_v1/code/vaggregate.py#L499-L568) 依未取整點估計判定。V 跟隨 R 有無進 U，故 `decision.V=NOT_RUN` 與 `confirm.V=NOT_SAFE` 可以同時成立。|

**有一個設計上的例外要保留。** [提示規格](../PROMPTS.md) 要求空圖棄答。開發階段 `S-P-07` 全缺失圖未棄答，雖沒有加點，仍是語義失敗。程式將結構合法的回答和技術失敗分開，合成閘門沒有把這一項設成額外的硬停止。另一筆舊錯誤是模擬 U 套件整數寫成小數，後續 R、P、雙任務測例均通過。`errors.csv` 的兩筆 `no_later_pass` 保留原名，不宜寫成全數測例通過。

## 3　如何核對最容易誤讀的兩個結果？

### 失準原因

[事件表建構](https://github.com/kuo1234/time-series-research-discovery/blob/fedc70079da8cd5a378d6e7858b2fd6aa1acf839/research/core_synthesis_2026_12_02/stage12/vlm_parallel_v1/code/veval.py#L1011-L1043) 用相同事件序號及寬度對齊各方法。格子只要與真事件相交就算直接交集。核對 [失去的事件](evidence/lost.csv) 時，同列附上加／降格交集、只加／只降的命中、q 漂移、未送區新增點數及舊 q 的短事件總命中。最後幾欄是**逐檔值**，同一檔失去兩件時會出現兩次，不能加總當作獨立檔。`peak_distance` 是最近一個指定峰到真事件的距離，沒有追蹤同一峰的位移。舊 q 只有逐檔結果，不能將相等總數視為逐件完全相同。

### 一對兩中

- [生成器](https://github.com/kuo1234/time-series-research-discovery/blob/fedc70079da8cd5a378d6e7858b2fd6aa1acf839/research/core_synthesis_2026_12_02/stage12/vlm_parallel_v1/code/gen_synth.py#L207-L225) 與 [配對還原](https://github.com/kuo1234/time-series-research-discovery/blob/fedc70079da8cd5a378d6e7858b2fd6aa1acf839/research/core_synthesis_2026_12_02/stage12/vlm_parallel_v1/code/veval.py#L1260-L1280) 讓 T4 的第 0、1 對按時間對應第 9、15 週期。底圖序號偶數為正極性、間隔 1 和 4，奇數為負極性、間隔 12 和 32。用 T5 相同位置的真事件寬度 `10+g` 再核對間隔。固定圖使用另一個間隔排法。
- [逐對記錄](https://github.com/kuo1234/time-series-research-discovery/blob/fedc70079da8cd5a378d6e7858b2fd6aa1acf839/research/core_synthesis_2026_12_02/stage12/vlm_parallel_v1/code/veval.py#L1189-L1211) 在原峰落在兩個真峰之外時，兩個峰都算可補目標。`extra_exact=1` 因此可能只找回第一個命中。用 [按時間排列的真事件](https://github.com/kuo1234/time-series-research-discovery/blob/fedc70079da8cd5a378d6e7858b2fd6aa1acf839/research/core_synthesis_2026_12_02/stage12/vlm_parallel_v1/code/veval.py#L431-L437) 和 [補點後旗標](https://github.com/kuo1234/time-series-research-discovery/blob/fedc70079da8cd5a378d6e7858b2fd6aa1acf839/research/core_synthesis_2026_12_02/stage12/vlm_parallel_v1/code/veval.py#L1150-L1172) 查兩個不同事件的聯合命中，另見 [雙峰表](evidence/double_hits.csv)。每方法的「只中一個＋兩倍同時命中」都能對回逐檔短事件合計。這是事後診斷，未改原門檻。
- [原始格點讀出](https://github.com/kuo1234/time-series-research-discovery/blob/4841f6ead653b90b6573fee5dd7906f076c95838/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/signals.py#L62-L79) 與 [投影及拼接](https://github.com/kuo1234/time-series-research-discovery/blob/4841f6ead653b90b6573fee5dd7906f076c95838/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/multiscale.py#L87-L112) 會先把 15 欄插值至 240 點，再重疊投影。16 點是名義尺度，並非限定峰距。若要分辨格點、投影與候選排序的影響，須保留篩選前的候選記錄。現有包不能唯一歸因。
- T4 與 T5 在峰間改動原始波形，端到端的全檔正規化、警報段和送審候選都可能跟著變。固定圖與端到端表應分別解讀。合成雙峰安排也不代表真實資料中一段數十個異常的情境。

## 4　回答穩定性與成本

確認集 6,076 次圖片請求包含 4,096 個 R、1,468 個 P、384 個固定題、64 個遠參考及 64 個重問或換序題。加上 DEV 的 1,610 次圖片請求，共 7,686 次，無重試。另有 DEV 三次格式測試。原機確認批次耗時合計 7,723.58 秒，另有 261.67 秒啟動時間。R 主批 4,626.08 秒，P 主批 2,568.96 秒。這是批次耗時，無法換算為實測 GPU 忙碌時間。

|確認診斷|回答或加點動作相同|還原後座標相同，含皆不加|注意事項|
|---|---:|---:|---|
|R 相同輸入重問|16／16|不適用|動作指 e|
|R 對調兩參考|12／16|不適用|沒有正負號直接對調|
|P 相同輸入重問|11／16|11／16|即使固定溫度 0，動作仍有變動|
|P 輪換候選 ID|12／16|10／16|5 題影像相同，不能當作 16 次有效換圖|

[一致性程式](https://github.com/kuo1234/time-series-research-discovery/blob/fedc70079da8cd5a378d6e7858b2fd6aa1acf839/research/core_synthesis_2026_12_02/stage12/vlm_parallel_v1/code/audit.py#L96-L124) 將「是否加點」與「選中位置」分開。只有 16 題的稽核足以指出不穩定，無法準確估算全量影響，也不能把所有差異都歸因於 ID。沒有用第二次答案替換正式結果。後續可先按候選數分層做相同輸入重問，再檢查換序的額外影響。

## 5　重現資料核對

在本次提交的這個目錄，使用 Python 3.10 以上的標準函式庫與未建立的新輸出目錄。

```bash
python3 -B verify.py /path/to/vlm_parallel_v1.zip /path/to/new-dir
diff -ru evidence /path/to/new-dir
```

[verify.py](verify.py) 固定 ZIP 摘要，讀取程式摘要、收據與原機表，檢查 18,432 個逐檔設定、1,344 個真事件 ID 的聯合紀錄、R 等量 K、V 損失、P 同點數和上限，以及 128 對 T4 的雙峰命中。輸出 16 份小表，保留原始差與區間。`series.csv.gz` 的未定義項限固定門檻 Affiliation-F 和 VUS-Precision，未影響 VUS-PR 分母。程式不執行 ZIP 的程式碼，也不讀私人座標。

本次核對不含從原始影像、原始回覆、逐點 H 或真值重建預測。原機另報告以公開逐題、逐檔表獨立重播判決。此處只使用現有輸出做一致性與得失核對，沒有在雲端重跑實驗。
