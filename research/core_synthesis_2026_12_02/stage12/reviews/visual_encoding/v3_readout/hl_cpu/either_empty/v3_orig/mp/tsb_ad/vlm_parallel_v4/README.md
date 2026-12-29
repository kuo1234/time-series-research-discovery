# VLM v4｜一次跑完定位、多峰與降誤報的合成測試

2026-12-23 · PR #123 · **待原機執行** · [v3 詳審](https://github.com/kuo1234/time-series-research-discovery/blob/85822bd90349f37edb0ff7482949aa30ee89b15e/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/tsb_ad/vlm_parallel_v3/review/README.md) · [實驗矩陣](DESIGN.md) · [放行表與回傳](RETURN.md) · [提示、枚舉、版本](protocol.json)

**建議直接跑完整批次。** 一次做 12 組主測試、額外一條共用答案的降分規則、5 組診斷和同圖重問。每組先在相同的 16 張新底圖測試。所有通過的組別各自帶著對照進入 64 張新底圖確認。組間不用等回覆，也不用人工挑一個贏家。結束後只回傳一份結果 ZIP 與校驗檔。

|想先回答的問題|這次一起跑|最值得對照的差異|
|---|---|---|
|R3 是看不出異常，還是難以指出相同的兩列？|RP、RO、RF，另有 XP、XO|同圖改成找異列、逐列判斷。把上下位置與答案字母獨立打亂|
|能否只降明顯背景的分數，保護重複異常？|DQ、DF|直接問可否確認平順，對照三列均無特徵。兩者分開驗收|
|L3 為何選中間？|LV、LF、LZ、LG、LC，另有 LS、LM|原圖、只換提示、移除上下文、加對齊線、五張置中卡片，再查讀字和鏡射|
|G3 為何一律不補第二點？|GV、GS、GZ，另有 GX|把端點和峰間恢復拆成兩題，放大局部，再測並排時看不看得出差異|
|同一張圖重問是否穩定？|REPEAT|同一請求內容，以單路和八路各問 8 次。分開統計有峰、無峰與空圖|

這批只用新生成的合成波形、同版本的本機 VLM。沒有訓練、更新權重、重算 ViT、讀真實標籤或改動任何原警報。v3 的三個 `STOP_PILOT` 維持封存。這裡的確認只驗證看圖能力，不能直接填上 F1、VUS-PR 或真實誤報改善幅度。

## 原機工作單

### 1　準備一次

- 進入本目錄，使用 Linux 與上次能畫圖的 Python 環境。建議沿用 Python 3.12、NumPy 1.26.4、SciPy 1.16.3、Matplotlib 3.10.7、Pillow 12.0.0。無須重裝 vLLM。輸出請用新的可寫目錄，建議預留數 GB，不要指向 v3 目錄。
- 第一個參數指向原機 v3 的 `code/`。若使用本輪便攜包，可直接指定 `./deps/v3`。若只取 PR 目錄，可用[上次回傳 ZIP](https://github.com/kuo1234/time-series-research-discovery/releases/download/s12-vlm-parallel-v3-9f1fdc4c/vlm_parallel_v3.zip)解開的 `code/`，其內要有 `prompts/schemas.json`。載入前核對八個相依檔案的 SHA-256。
- 請先在原機自己的 GPU 時段啟動上次相同設定的本地服務。使用 `Qwen/Qwen4-35B-A3B-FP8`，服務別名 `qwen4-35b-a3b-fp8`，預設本機埠 `8013`。沿用 [v3 服務設定](https://github.com/kuo1234/time-series-research-discovery/tree/9f1fdc4c49a797800a63abf0fb204e9568c88cb4/research/core_synthesis_2026_12_02/stage12/vlm_parallel_v3/code)，原服務如在使用中不要重啟。公開包內啟動腳本含路徑代碼且可能會移除同名容器，不要直接執行。此批次不開關容器、不接外部模型、不自動上傳。
- 原機需核對 revision、量化、KV、影像處理器和 chat template。執行器檢查本機 `/v1/models` 的別名與回覆名稱，無法從名稱確認權重版本。模型設定與原機差異請記在回報。

### 2　執行一條命令

在便攜包的 `vlm_parallel_v4/` 內，服務就緒後執行以下命令。若從 PR 取檔，把 `./deps/v3` 換為 v3 的 `code/` 絕對路徑即可。

```bash
bash run_lab.sh ./deps/v3 "$HOME/vlm_parallel_v4_run01"
```

這會依序執行介面測試、非正式底圖繪圖檢查、重複性檢查、全體 SCREEN、依條件 CHECK、打包、從結果 ZIP 重播。**請等最後的 `VERIFIED` 與狀態。** 單元測試只使用模擬回答，暫存檔會在測試結束時刪除。正式交件永遠在第二個參數指定的目錄。

- 若 Python 不在預設環境、埠不同或希望限制繪圖程序，可在命令前指定 `PY=/path/to/python PORT=8013 RENDERERS=4`。推論並發固定最多八路。
- 若只有第一批的時段，初次執行時在尾端加 `--screen-only`。仍會跑全部組別並打包，符合確認條件者標為 `DEFERRED_CHECK`。這是獨立交件模式，已完成的包不覆寫、不在同一工作目錄切換模式。想一次完成建議保留預設模式。
- 只看預算可執行 `python3 -B batch.py`，不呼叫模型。只驗繪圖可執行 `python3 -B image_check.py ./deps/v3`。
- 執行中斷可用**相同參數、環境和目錄**重下命令。已寫收據會重用，未完成繪圖可能重畫。HTTP 429 或服務錯誤先確認資源，再續跑。任何已封存答案都不能挑錯重問。若送出後、落盤前中斷，該筆可能重送，回報中標明中斷時點。若程式、版本、參數或封存不符，保留原件，勿刪收據強行續跑。

### 3　估算時間

|階段|規模|邏輯請求上限|執行方式|
|---|---|---:|---|
|REPEAT|3 個刺激 × 2 種並發 × 8 次|48|刻意不共用回答|
|SCREEN 主測試|R 1,792、L 2,080、G 2,240|6,112|所有主方法跑完才統一計分|
|SCREEN 診斷|換列換字 1,152、星號 192、鏡射 288、雙圖 128|1,760|與主測試混排，不能單獨放行|
|CHECK|64 張新底圖，通過組與同題對照|0–24,448|無人通過就直接打包|
|全批|含重問，未計傳輸重試|最多 32,368|共用內容後通常較少|

v3 曾以八路實送 814 次、約 467 秒。若吞吐相同且忽略共用，第一批連重問約 76 分鐘，全數晉級約 5 小時 10 分鐘。這僅為推論排程估計，另加啟動、CPU 繪圖、單路重問及磁碟時間。建議一次排足一晚。

### 4　只回報一次

請將工作目錄中的 **`vlm_parallel_v4_results.zip` 和 `vlm_parallel_v4_results.zip.sha256`** 一起上傳新 pre-release，將連結、實作版本及 `VERIFIED` 摘要貼回 PR #123。即使全部停止也交同一套檔案。無須另外整理每張圖或先回報得分。詳見[回傳清單](RETURN.md)。

## 本次提供的內容

|檔案|用途|
|---|---|
|[run_lab.sh](run_lab.sh) · [batch.py](batch.py)|一條命令排程，依實際請求內容去重、保留收據、封存及打包|
|[protocol.json](protocol.json) · [pictures.py](pictures.py)|固定模型、隨機種子、提示與答案集合，重用 v3 繪圖元件|
|[suite.py](suite.py)|生成題單、物理位置還原、逐項驗收、互相獨立的晉級規則|
|[test_suite.py](test_suite.py) · [image_check.py](image_check.py)|模擬回答、錯誤輸入、續跑、驗包及畫面檢查|
|[replay.py](replay.py)|不呼叫模型，用本機可信版本讀回 ZIP，重建題單與判決|

這是實驗計畫及原機執行器。提交前做了程式與繪圖預檢，尚未在你的 GPU 或本機 vLLM 服務上跑正式批次。
