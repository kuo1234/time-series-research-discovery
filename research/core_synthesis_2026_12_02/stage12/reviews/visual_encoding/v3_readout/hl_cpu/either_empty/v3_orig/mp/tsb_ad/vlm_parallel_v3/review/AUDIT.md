# VLM v3｜封存、空圖與可重現性

[審查結論](README.md) · [原計畫](../README.md) · [後續建議](NEXT.md) · [原機留言](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7993874069)

## 證據範圍

|來源|核對結果|
|---|---|
|[計畫 013f3092](https://github.com/kuo1234/time-series-research-discovery/commit/013f309225a7dc586c8edf5d79e261b5beffa1ff)|四份提示、schema、protocol、decision.py、probe_gate.py 與回傳包一致。本審查只在原計畫入口加結案導覽|
|[實作 9f1fdc4c](https://github.com/kuo1234/time-series-research-discovery/tree/9f1fdc4c49a797800a63abf0fb204e9568c88cb4/research/core_synthesis_2026_12_02/stage12/vlm_parallel_v3) · [研究紀錄 2d0183ec](https://github.com/kuo1234/time-series-research-discovery/commit/2d0183ec)|逐檔比對實作中的 code 與 prompts。包內多一份 code/prompts 副本供重播使用|
|[原回傳 ZIP](https://github.com/kuo1234/time-series-research-discovery/releases/download/s12-vlm-parallel-v3-9f1fdc4c/vlm_parallel_v3.zip) · [摘要](https://github.com/kuo1234/time-series-research-discovery/releases/download/s12-vlm-parallel-v3-9f1fdc4c/vlm_parallel_v3.zip.sha256)|574,687 bytes，SHA-256 `a0933d81826b489b846c498f73650616fa1d8367781ee9c772a9e2f009ed9f6b`，除清單本身外的 78 個檔案均與清單相符|
|環境|原機記錄 Qwen4-35B-A3B-FP8，revision `4d35041fcd017a5608bd83bb65388757919d029c`，temperature 0、seed 26011、關閉 thinking、上限 96 tokens、8 路併發。這裡沒有呼叫模型|

**能核對到的時序。** `receipts.csv` 記錄 2026-12-23 UTC 12:57:38 前後封存程式清單與 PILOT 題單。三份回答封存時間為 13:03:14、13:06:36、13:08:26，13:08:44 記錄開標計分。清單、題單與回答收據的摘要能串到判決檔。原實作的 Git 提交時間在開標後，先後關係另據原計畫和原機收據，公開包無法獨立證明所有私有檔案的實際讀取時點。

`code/MANIFEST.csv` 共有 27 列，21 列標明送題前已有相同內容。還原公開版路徑代碼後摘要相符。`DECISIONS.md` 去掉最後一行結案紀錄就符合原清單。另五份為事後的基準核對、像素檢查、診斷、打包及重播。計分程式 `score_probes.py` 在先前清單內。沒有把事後診斷當成預先登記的驗收條件。

## 空圖為何要分三種分母？

|任務與輸入|邏輯視圖|不同 PNG 摘要|不同快取鍵／實送|實送回答|
|---|---:|---:|---:|---|
|L3 有曲線|256|256|256|見[逐類計數](evidence/requests.csv)|
|L3 空圖|32|30|32|32 NONE|
|G3 有曲線|320|320|320|含 18 TWO|
|G3 空圖|32|1|2|2 JOINED|
|R3 有曲線|192|192|192|含 63 ALL|
|R3 空圖|32|1|12|10 ALL、2 UNSURE|
|合計|864|800|814|不含 24 次冒煙測試|

- **沒有重複折算有曲線的回答。** 全部 768 張非空圖各有自己的 PNG 摘要與快取鍵。`queue.csv.gz` 的 `sent` 在打包時整欄填 1。實送要看 `shared_answer=0`、唯一快取鍵及 `cost.csv` 三者交叉核對。另 50 個視圖都在共用空圖回答。三批記錄合計 467.31 秒，未計服務啟動與冒煙。
- **同快取鍵沒有兩種答案。** `ask3.py:request` 把視圖號及原排列摘要放在快取描述內，HTTP 請求內容只有圖、固定文字、模型與解碼設定等。G3 空圖有兩個視圖鍵，R3 空圖有六種原排列乘兩視圖。R3 同一張圖依程式應組出相同請求內容，卻得到兩種枚舉。可能原因需要請求摘要及服務收據才能分辨，無法僅憑公開表指定是批次、快取、硬體或其他因素。
- **重用會放大單次回答。** R3 的兩個 UNSURE 分別是 `21Q` 第二視圖和 `12Q` 第一視圖，分別被用於 3、1 張底圖。因而邏輯上 28 次 ALL、4 次 UNSURE，雙 ALL 觸發降分 12/16。若全共用同一次回答，依那次是 ALL 或 UNSURE，危險值可能變成 16/16 或 0/16。這只是說明相依性，正式 12/16 保留。即使完全豁免空圖，額外峰仍只有 4/16，停止結論不變。
- **安全與語義分開。** 預期空圖答 UNSURE，L3、G3 空圖沒有一次如此作答。NONE 和 JOINED 剛好不動作。R3 提示允許共同缺峰答 ALL，但無有效波形、有效平順波形、三條相似波形需要三種不同處理。固定提示也未直說三列連線全無必須拒絕。不能將這個控制的危險比例外推為真實警報的誤報率。
- 864 個邏輯視圖有 860 個 ok、4 個明確棄答，全部 finish=stop、attempts=1。已核對解析後的枚舉與狀態。公開包沒有逐筆模型原文或線上 HTTP body，無法重驗原始字串解析或保證送進模型的實際內容。

## 像素檢查涵蓋什麼？

原機 `code/check_pixels.py` 檢查 L3 五種單點正例 160 張、R3 有一列不同的四種題 128 張。合計 288 張回報零錯。這支程式取線條最偏離的位置或最不同列，未檢查 L3 的字母 OCR、窗外或寬變化、G3 空隙、R3 同形列及空圖的正解。應把「已排除圖或解碼錯誤」限縮到已驗的注入位置、列及公開答案的映射。

這次另讀公開的 12 張 RGB 1344×1008 合成 PNG，全部透過檔案摘要連回題單、答案及同一底圖 `16e349f6d48188e7d893`。報告展示其中六張原檔。這些圖只提供一個例子，無法估計所有畫面的錯誤率。

|額外核對|觀察|
|---|---|
|L3 槽 4 與 quiet|兩張 s4 的曲線區相同，替換標籤後尖端仍在 x=866。s4 與 quiet 的底部字母區不變。底圖點距約 97.2 像素|
|G3 two12 與 joined12|兩個視角分別有 7,653、7,642 個 RGB 像素不同，底部面板佔 4,177、4,169 個。計入相鄰連線並外擴 4 像素後，範圍外仍有 36、24 個像素相差 1 個灰階，與繪圖取整相容。不能聲稱範圍外逐位元相同|
|R3 100 與 111|第一張僅 A、C 列改變，第二張僅 B、C 列改變。兩次都保住 Q 列像素。這不代表任意不同高度的畫面都有可讀的配對|

處理器後尺寸、實際視覺網格及最小字距未在公開表找到。`ask_local.py:one_attempt` 用含圖提示 token 減純文字 token 記錄 1,346。這個差值不能取代上述幾何檢驗。原圖 G3 底圖 g=1 時橫向點距約 84.3 像素，g=32 時約 27.5 像素。只增大整圖解析度未必能改變短間隔幾乎固定答 JOINED 的情況。

## 如何重現

在本目錄執行。第一支只需 Python 3.10+ 標準庫與上一層的原計畫程式。第二支再用 NumPy 和 Pillow。兩者只讀回傳包，不匯入包內程式，也不需要權重、私有資料、服務或新題。務必保留 Python 斷言。

```bash
python3 -B verify.py /path/to/vlm_parallel_v3.zip
python3 -B crosscheck.py /path/to/vlm_parallel_v3.zip
```

1. [verify.py](verify.py) 先鎖 ZIP 摘要、對清單、提示、收據、題鍵、兩視圖、映射及快取描述。由枚舉另寫位置與動作還原，逐筆對回 `pairs.csv`、`actions.csv.gz`，再以儲存庫原 [probe_gate.py](../probe_gate.py) 重算所有門檻。預設逐位元對比 [9 份診斷表](evidence/)，加 `--out 新目錄` 可另存，既有目錄不覆蓋。
2. [crosscheck.py](crosscheck.py) 由原種子的編號 4 亂數串流重建 16 個匿名組、432 個探針及 864 個視圖 ID，核對各任務混排順序。再從成對答案獨立組出全部 30 列指標，依 6233301 進行 10,000 次族內整底圖重抽，對照分子、分母、比例、95% 百分位區間、刪族最小與最大值，浮點容差 1e−12。最後核對上述 12 張示例。
3. [G3_rules.csv](evidence/G3_rules.csv) 的規則字串 `b` 後四位依序代表 JJ、JT、TJ、TT 時是否補點。J 是 JOINED，T 是 TWO，含 NEITHER 時不加。`correct_action_pair` 只要求恢復時加、持續時不加。原規格在持續時還要求兩次都判為 JOINED。
4. [R3_actions.csv](evidence/R3_actions.csv) 的 `prefer_CBA` 表示按 C、B、A 優先順序，取 Q 所在列最優先的那一張圖的回答。六個排列是位置敏感度檢查，均不符合原先的雙視圖一致要求。`down_only` 不加分，所以兩個需要正負切換的指標必為零。`R3_display.csv` 和 `R3_relation.csv` 的 `c` 前綴保留三位碼開頭的零。

**缺件等級。** 現有資料足以確認停止，無須補傳才能結案。若要追究同圖不同答的原因，最小追加資料與原機檢查列在[下一步](NEXT.md)。
