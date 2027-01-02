# tri_v2 封存、程式及個案核對

[審查結論](README.md) · [事前執行規格](../RUN.md) · [交付要求](../RETURN.md) · [表格索引](evidence/README.md)

**審查範圍。** 直接讀取 PR #123 的 [tri_v2 CPU](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7898876899)、[神經融合 CPU](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7899338862) 和 [tri_v2 正式](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7900929044) 三則回報。這份稽核針對 tri_v2。神經融合的等價檢查只援引其留言，沒有在此複驗神經網路。

## 1　能從下載檔直接驗證的部分

- 重新下載 [CPU pre-release](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-tri-v2-cpu-f2f8862) 及[正式 pre-release](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-tri-v2-f2f8862) 的七個 ZIP 和七份同名 `.sha256`。七包外層 SHA-256 和留言一致。逐包開啟、核對成員集合、重名、每一成員的 `SHA256SUMS`。CPU 清單列 160 檔，正式結果 190 檔，各另含清單本身。
- 五批 `local/<key>.npz` 的完整位元組摘要逐檔比對 `seal.json.receipts[].npz_sha256` 及 `verified/<batch>.json.files`，名單及檔案均相符。名冊、seal、receipt 中的 key 和輸入摘要順序一致。核對每批六張壓縮預測表、執行日誌、評分後的 `checks.json.tables` 摘要、驗證收據、all_pass 和開標引用。
- 兩包 `config.json.code` 各 65 項，對照[原機提交](https://github.com/kuo1234/time-series-research-discovery/commit/f2f886257e555685bc51ccd8c4da20952566a168) 一致。公開的檔案另比對 ZIP 內容。未隨包複製的 `cohort.py` 和 `ad_validation/driver/real.py` 依原提交比對摘要。計畫 [75571b78](https://github.com/kuo1234/time-series-research-discovery/commit/75571b782863501b2086c51d63b6a76417d7c054) 的參數對照 CPU 及正式包，校準另對照執行版的 `calibration/calibration.csv`。
- 五批封存所記權重、作者評估器摘要符合計畫。原機記錄為 FP32、batch 16、TF32 關閉、240 點窗、步長 60，三個 GPU 程序。`isolation.json` 報告 9,297 個不同 key、9,293 個不同輸入摘要，碰撞清單為空。隔離清單含舊批及已記錄的例外，不是 9,297 條新測試資料。
- 未載入點分陣列計算分數，未在審查端執行包內程式。每陣列檢查、整批位元重播、作者評估器、配對抽樣及測例狀態屬原機證據。下載驗證能確認流通中的這份檔案與其摘要一致，無法獨立證明歷史上首次看到標籤的時間。

|2026-12-21，UTC|seed|NPZ 件數|登記清單摘要前綴|執行後 CSV 摘要前綴|seal 前綴|驗證完成|開始開標|
|---|---:|---:|---|---|---|---|---|
|S7|2026122301|576|7b86f441|588269af|f4fb2494|03:23:59.758902|03:24:03.371834|
|S8|2026122302|576|06eb9740|5893f021|bcce4757|03:23:56.832878|03:24:12.846800|
|S9|2026122303|576|a42f2faf|e5e3682c|5aaa0ff8|03:23:56.931579|03:24:22.364257|
|CLOSE2|2026122304|672|d5a06724|9942193e|03fe6ed6|03:23:59.248520|03:24:31.684410|
|Q3|2026122305|544|8c937e7f|e6900cf6|178d4163|03:23:57.419996|03:24:44.828584|

兩種清單摘要有不同用途。[scores.py 第 30–33 行](https://github.com/kuo1234/time-series-research-discovery/blob/f2f886257e555685bc51ccd8c4da20952566a168/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/tri_v2/driver/scores.py#L30-L33) 登記時排除 `status` 欄，保留順序與 LF。封存時另取整個 CSV 的摘要。以各自格式驗證後五批均相符。完整摘要保留在原回報及 ZIP。

|項目|SHA-256|
|---|---|
|protocol.json|`8505fceaaf09c5e986ffadbb1789a24c79be5aac618f18db7cf861f8899c5739`|
|calibration.csv|`d68e37578257bca43d1cb7ea0f7e4bbc9cb37e489b057ad7dd8a9fb1fa4cec7b`|
|registration.json|`6d4f14436c77fbe344722fd55768b59a643de9e2b5d2ce0460426e925640446d`|
|verified/all_pass.json|`934c5a35ae11136fdc6f3b0da08b54b134bd500cf8f3bf84aec4b4a95dcc8698`|

## 2　實作與資格問題，按對結論的影響排序

### 高優先　區分原機全批通過與外部可查的事前封存

原機登記時間為 01:51:16.529454，S7 啟動為 01:56:43.332980。全批紀錄符合 `03:23:59.758902 ≤ 03:24:01.275153 ≤ 03:24:03.371834`。五個返回碼均為零，每批開標引用同一個 all_pass。這解決了上輪「先驗完一批就先開一批」的紀錄問題。[gate.py](https://github.com/kuo1234/time-series-research-discovery/blob/f2f886257e555685bc51ccd8c4da20952566a168/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/tri_v2/driver/gate.py#L145-L175) 重新查所有收據和已封存檔，[evaluate.py](https://github.com/kuo1234/time-series-research-discovery/blob/f2f886257e555685bc51ccd8c4da20952566a168/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/tri_v2/driver/evaluate.py#L583-L612) 先驗通行檔，建立該批開標紀錄後才呼叫 `truth`。

執行者已在回報與 `config.deviation` 明列授權偏離。未跑 SMOKE2，GPU 共用總上限放寬至 1.5，登記與 seal 未在開標前公開。CPU 留言早已公布執行版本及校準，當時尚無全部正式名冊與預測摘要。正式結果留言為 03:48:54。這些紀錄沒有顯示偷看標籤，外部也無法靠事後上傳補成事前公證。

**具體缺口。** [gate.py 第 42–55 行](https://github.com/kuo1234/time-series-research-discovery/blob/f2f886257e555685bc51ccd8c4da20952566a168/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/tri_v2/driver/gate.py#L42-L55) 只要求 `pub["url"]` 非空，實際值以 `local-only` 開頭仍可通過。[stats.py 第 309–330 行](https://github.com/kuo1234/time-series-research-discovery/blob/f2f886257e555685bc51ccd8c4da20952566a168/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/tri_v2/driver/stats.py#L309-L330) 的 S 資格判斷沒有檢查外部公布證據。故 `eligible_independent=True` 只能依程式實際檢查的範圍解讀。保留 S 的數值結果，報告時稱「新合成批次、原機全批封存、缺事前公開時間證據」。

**修正與驗收。** 下一輪分開輸出原機驗證、登記公布、seal 公布及最終可主張範圍。若要主張公開事前驗證，保存可查的 PR 留言 ID、規範化內容摘要、平台建立及最後修改 UTC，綁定完整批次集合及摘要。登記須早於預測，所有 seal 的公告須早於開標。用空字串、非空本機字串、少一批、晚貼、事後改文、錯誤摘要逐一測試。均須無法取得公開驗證資格。經授權的本機模式仍可保留數值結果，明列限制。

### 高優先　真實資料路徑尚未就緒

[real.py](https://github.com/kuo1234/time-series-research-discovery/blob/f2f886257e555685bc51ccd8c4da20952566a168/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/tri_v2/driver/real.py#L1-L13) 的 `status()` 固定回傳零候選與 `NOT_RUN`，[real_manifest.py](https://github.com/kuo1234/time-series-research-discovery/blob/f2f886257e555685bc51ccd8c4da20952566a168/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/tri_v2/driver/real_manifest.py#L61-L89) 登記它，[gate.py](https://github.com/kuo1234/time-series-research-discovery/blob/f2f886257e555685bc51ccd8c4da20952566a168/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/tri_v2/driver/gate.py#L42-L55) 預期集合只含計畫種子並強制 R_NEW 狀態為 `NOT_RUN`。因此即使日後有核准資料，也不能只放入名冊便沿用此入口。這次確實沒有核准候選，沒有證據顯示有已登記的 R 被漏評。CPU 的模擬判決和舊資料回歸不能證明正式 R 路徑可用。

修正時將 R 資格和預期批次集合綁在同一份登記。以人工小例從登記走到封存、評分、匯出。無候選時保留 NOT_RUN，有登記少檔時全批停在驗證前或標 INCOMPLETE，只有三個含事件來源群時資格不足。四群以上仍須同驗全群及含事件群的差、區間和刪群條件。另測同源多通道、少量來源抑制及重複內容。若實作入口有變更，保留原偵測器與校準的版本證據，另行登記實作差異。上述發現限於本次 tri_v2 提交，不能據此推定其他分支也有相同限制。

### 判決欄位容易被誤讀

- [stats.py](https://github.com/kuo1234/time-series-research-discovery/blob/f2f886257e555685bc51ccd8c4da20952566a168/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/tri_v2/driver/stats.py#L470-L512) 分開計算聯合數值和資格。`S+R+CLOSE2 / recommend_replacement` 的分母 22 是子條件數。數值 FAIL，獨立資格 False，主張 INSUFFICIENT。即使將來補到 R，本輪可觀察的 S、CLOSE2、近距離失敗也不會自動變成 PASS。
- `reversal_0.01` 及 `reversal_0.001` 只檢查各項 PASS 與 FAIL 互換，不能直接視作原始差值改變正負。S 對 X 的作者 F1 在兩個嚴格檔都轉負。對原 A 的作者 F1 持續正，風險判決卻在兩個嚴格檔失敗。一對一反轉另查 `contrasts.one_to_one_reversal`。
- [evaluate.py](https://github.com/kuo1234/time-series-research-discovery/blob/f2f886257e555685bc51ccd8c4da20952566a168/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/tri_v2/driver/evaluate.py#L236-L299) 的 `reason=ranking` 表示事件內有某個候選、最終無正式峰命中。要再查 `in_pool_ORIG` 和來源座標，不能直接當成「原 A 候選遭排序打敗」。`component_truth` 依補段順序去重新增事件，分來源時另查 NO_A、NO_Y。對數量比較用 `risk_by_arm`，對論文最高分用 `contrasts`，切勿以總計欄的 F1 代替背景宏平均。

### 對照實作核讀

|路徑|核讀重點|
|---|---|
|[detect.py](https://github.com/kuo1234/time-series-research-discovery/blob/f2f886257e555685bc51ccd8c4da20952566a168/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/tri_v2/driver/detect.py#L220-L255)|讀取 29 路同一時軸未平滑分數，檢查 A=A11、B=B11、D=D111。Y 與 U 實際使用 D000。先各路平滑、再 Z 融合，U 不經時間平滑。沒有依真值、事件寬度或來源切換分支|
|[保留與補段](https://github.com/kuo1234/time-series-research-discovery/blob/f2f886257e555685bc51ccd8c4da20952566a168/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/tri_v2/driver/detect.py#L132-L214)|嚴格兩檔強核心必過。Araw 不要求 E。補段預算含基本名額，按連通段排名。這能解釋刪報機制已停止、補段仍然有成本的情況|
|[選峰與切段](https://github.com/kuo1234/time-series-research-discovery/blob/f2f886257e555685bc51ccd8c4da20952566a168/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/tri_v2/driver/detect.py#L98-L130)、[候選](https://github.com/kuo1234/time-series-research-discovery/blob/f2f886257e555685bc51ccd8c4da20952566a168/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/tri_v2/driver/detect.py#L266-L301)|先排 R，強峰資格和谷深決定是否再加峰。合格的 A／Y 中心可防止被切掉，沒有保證成為正式輸出。第一名若不強，整段維持單峰|
|[有效分離](https://github.com/kuo1234/time-series-research-discovery/blob/f2f886257e555685bc51ccd8c4da20952566a168/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/tri_v2/driver/evaluate.py#L168-L206)|有效分離以相鄰事件對計，要求原先共段、最後兩件仍覆蓋且不共段。切點總數、切入空隙數和有效分離對數不可互換|
|[配對與重抽](https://github.com/kuo1234/time-series-research-discovery/blob/f2f886257e555685bc51ccd8c4da20952566a168/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/tri_v2/driver/stats.py#L28-L94)、[比較](https://github.com/kuo1234/time-series-research-discovery/blob/f2f886257e555685bc51ccd8c4da20952566a168/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/tri_v2/driver/stats.py#L108-L148)|四背景完整枚舉。正常和注入綁成 pair，在 seed、背景、T 內共用相同抽樣，PCG64 種子 4218401、10,000 次。每次先合計再各自重選最佳檔。CLOSE2、Q3 標示描述性，不將共享背景的序列視為獨立重抽單位|

<a id="cases"></a>

## 3　直接追蹤合成個案

均為 Bi、α＝0.1、零起算，區間右開。以下只抄錄公開合成包。用 `<batch>/tables/events.csv.gz` 查 key 與 event_id，再查 `predictions/alarms.csv.gz` 對應段及 `pool_id`，同 key、方向、檔位再對 `candidates.csv.gz`、`cuts.csv.gz`。檔內 0.1 也會寫成 `0.10000000000000001`。候選池可跨方法共用，查聯結時不能只看方法名。

### 原 A 獨中單點的全部三件

|批次、來源、key|真點及原 A 峰|輸出的第一名|正確點排序|正確點為何沒輸出|
|---|---:|---:|---|---|
|S7 sin `17f07bcd1a1e5a373ae013b2`|1076|1079，R 11.206|第 2，R 10.237|Araw 通過且有 E。1079 同時是 G、D000、U 首峰，獲 A3、Y3 支持。試切 1077，谷差 −0.287，記 shallow|
|S8 square `7b41792f8cbb7d6a1d5c466f`|1159|1158，R 4.435|第 2，R 4.007|Araw 未過峰值門檻，正確點仍以 G 首峰進池。兩點 E 均為零，第一名未啟動拆段。兩點也相鄰，沒有合法中間切點|
|S8 ar `ccf3174b6ff3e03a4f69af62`|1795|1799，R 11.312|第 2，R 10.276|Araw 通過且有 E。1799 同獲 A3、Y3。試切 1796，谷差 −0.213，記 shallow|

三件輸出相對正確點分別在右、左、右側。第一與第三件即使把谷差門檻從 1 放到 0，該次嘗試的谷差仍為負。三個真點已在候選內，值得先驗神經定位頭是否能改善首選。不能從三件推導整批的通用位移，更不能用真值選擇要替換的峰。

### 三種不同決策的反例

- **GUARD 刪掉正確段。** S7 square `426a0feeb254b4d9dbe30d12`，真單點 1301。X 的 `[1254,1320)` 峰為 1301。H 最高 3.030，低於 core 3.479，agree、strong、nearby 都為零。GUARD 記 unsupported，QUOTA 會保留，NO_GUARD 仍標中 1301。只修改後面的排序救不回它。
- **TRIM 切掉另一件。** CLOSE2 square `b6fe89f0d3f37ee36ad6674d`，事件 1 為 `[694,695)`。X 和 GUARD 的 `[535,737)` 覆蓋這件，TRIM 收到 `[599,666)`。前後峰都是 633，FULL 失去覆蓋。NO_TRIM 恢復覆蓋，仍未標中 694。保峰與保邊緣是兩件事。
- **Y 的段外救回。** S9 chirp `96748726393385bc05abe4be`，單點 701。X 沒有覆蓋，Y 的 `[681,713)` 峰為 701，Y3 補出 `[697,706)`，FULL 標中 701，NO_Y 沒有標中。這件同時有來源與移除對照，支持 Y 在特定事件具互補性。
