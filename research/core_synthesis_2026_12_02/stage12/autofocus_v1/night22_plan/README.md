# NIGHT22　長序列背景與合法候選

上一輪數字與診斷見 REVIEW.md。本輪依 PLAN.md、COMMON.md 和 RETURN.md 執行，若與舊建議不同以本輪預封規約為準。先用 [export_lc1.py](export_lc1.py) 互驗共同候選。

[PR #128](https://github.com/kuo1234/time-series-research-discovery/pull/128) · [NIGHT21 複審](REVIEW.md) · [原機平行計畫](PLAN.md) · [共用候選 LC1](COMMON.md) · [工單](jobs.csv) · [回傳與驗收](RETURN.md)

**原機先行**　P22 對帳後封 S0。CPU 同時做 R22、D22、G22、LC1 和 W22。先送 LC1 私有快取給 #129。GPU 可並行做方向描述與合成上下文。長檔與待補單點各 125 檔，交集只有 3 檔。排名和局部定位各有獨立的驗收。保留 J14 排名、M2 警報與 O 原位。未啟動部署或論文更新。

- [background22.py](background22.py) 讀 NIGHT21 快取、計算新分數、比較平台與匯出有號描述。另附 [測例](test_background.py)。
- [legal.py](legal.py) 與 #129 同版，盲生成、拒絕原因及全檔合法交換。[邊界測例](test_legal.py)。
- [check.py](check.py) 和 [上次執行紀錄](verified.txt) 核對三包歷史彙總。包含跨線上限，兩個分支均可獨立執行。與新實驗成績分開。
- [pack_return.py](pack_return.py) 依明列清單打包。下輪結果用 night22_results_v1.zip 及同名 .sha256 發布至預發布並回報本 PR。

本次原型供接線。原機需自行接入快取、圖像渲染、評分、求解、公開核對器及本機工作流程。各階段只讀指定輸入。直接按 [回傳文件](RETURN.md) 核對再執行。
