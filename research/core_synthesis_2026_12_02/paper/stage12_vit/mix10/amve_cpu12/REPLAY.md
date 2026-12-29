# CPU12 重現與審計

[報告](README.md) · [初始規約](PLAN.md) · [第二輪](SECOND.md) · [第三輪](RESERVE.md) · [檔案清單](SHA256SUMS)

保留相鄰的 amve_cpu09、amve_cpu10、amve_cpu11，從本目錄執行。第一行只需 Python 標準庫。第二行完整重算，已存在的合成分片可續用。使用獨立工作路徑，首次重建請用空目錄。已提交的結果逐位比對，生成器沿用 CPU09 鎖。原執行環境 Linux x86-64、Python 3.12.14、NumPy 2.3.5、SciPy 1.17.0，BLAS 單執行緒，各生成程序最多四個工作進程。不可用 -O。建議留 300 MiB 以上給中間檔。不讀網路、權重、GPU、真實資料或原始時序。不同浮點實作可能影響逐位比較。

```bash
python3 -IB verify.py
bash replay.sh /path/to/amve_cpu12
```

## 時序與資料

- `1339efa4` 先交規約。`33d35a91` 的 [islands.py](islands.py) 和 [panels.py](panels.py) 建候選。`b6cbd0cb` 鎖 [allocate.py](allocate.py) 和 [seal.py](seal.py)。`d7655885` 封存 [分片](results/panels.json) 與 [選擇](results/blind.json)，再由 [evaluate.py](evaluate.py) 對照事件。每個摘要納入批次順序、名額、每個方法的候選索引、中心及改組重播。`f4b1091b` 為主計分。
- `81e8bfe3` 新增 [challenge.py](challenge.py)。`29b2c4c2` 定義 [answer.py](answer.py)。`63c599fe` 存 [新資料的盲選](results/additional.json)，才用 [check_answer.py](check_answer.py) 開標。第二輪主看 `growth.vote8`。這是看過第一輪後的探索。
- `0d72cad1` 登記再追加的 [return_floor.py](return_floor.py)。`4e80f684` 固定 [reserve12.py](reserve12.py)。`8beeb6a0` [最後的選擇](results/final_blind.json) 包含每個分片、保留前綴和每個名額配置的摘要。[reserve_eval.py](reserve_eval.py) 才讀事件，主看 `old.v8` 與 `adaptive.v8`。這是看過前兩輪後的探索。早期規約優先於補充。
- [retention.py](retention.py)、[second_replay.py](second_replay.py) 另行生成圖並重跑原 HARD。同一檔比原 D、有序 HARD、原長點個數、五點窗種子及原長度，和新前綴逐元素比對。第三輪於抽取前獨立執行舊函式再與抽取頭逐列比對。所有方法只產生額外一欄，不回寫前綴。附 [第一輪](results/legacy_replay.json) 與 [第二輪](results/more_replay.json) 回執。這些都是同一套原函式的重播，未以另一個模型重建原判斷。
- 第一輪校準 stage 310，根 65536–73727，每根一張。其餘每根 16 塊、每塊兩版。一般及配對偏移 stage 311，75008–75263。雙長、填平 stage 312，76032–76159。第二輪額外正常 stage 320，81920–83967，留出 stage 321、322，86016–86143、88064–88191。第三輪沿用 321、322 函式，根改為 92160–92287、94208–94335，沒有共用底圖。合成幾何、尺度、背景族和生成公式仍同源。
- 混合版每個檔案對從六種背景均勻抽一種。少量偏移版按 1/32 機率把一般換成雙平台，無精確比例保證。正常與有注入的版本抽到相同背景。盛行率、混合背景、同圖重分批皆是重用，不能把資料列數當作獨立樣本數。正常版的標籤是空集合，強干擾仍算正常。雙長的一般版和增益版配對，填谷與凹陷由同一底圖生成，原路逐圖重算才凍結。
- 同一批內 128 個不同根，第一輪一般 32 批，雙長及後兩輪各 16 批。每批固定注入 0、1、4、8、16、64、128 版，其餘採正常版。原一般生成器有些按比例注入長度恰為 60，依實長列短。原路已命中的事件也不計入可救數。未給決策端檔名、根號、場景、注入率、答案、標註長度。額外長路只用三張長圖和原鎖，不把原短圖或未用短峰拿來加分。短圖仍會影響舊鎖與剩餘合法位置。

## 如何查表

- [legacy.csv](results/legacy.csv) 有 `old_s/i/l` 原短、單點、長命中與 `miss_s/i/l` 原漏且完全在 Bi 外的事件數，`windows` 是原 HARD 補窗，`centers` 含 D。新中心限 61 點支持、避開 Bi、與原長錨距離至少 61、不同 60 格、與舊點至少距 5，五點完全留在格內。
- [totals.csv](results/totals.csv)、[more.csv](results/more.csv)、[reserve.csv](results/reserve.csv) 按場景、每批注入數、方法查詢。`sent = long + short + normal + repeat + spill`。中心精確落在未中事件才得一件。`single` 為 `short` 子集。`repeat` 已有中心命中，`spill` 碰到不合格的舊框相交事件。`normal` 中心落正常，`empty` 五點全空，`normal5` 五點中正常點個數。`clean_active` 全正常版本獲得新窗，`silent` 其中原無 HARD 補窗的檔，聯集只算補窗通道。`gain_* / loss_*` 按同檔同一事件身份，相對 CPU11 區域面積舊門 `coarse.old`，最後一表同義為 `old.off`。`added_*` 僅計相對該分支鎖的補位。`vote8` 是第二輪的優先版重播。
- [gaps.csv](results/gaps.csv)、[more_gaps.csv](results/more_gaps.csv)、[reserve_gaps.csv](results/reserve_gaps.csv) 僅限原中一長且原漏一長的雙長檔。原漏兩件的不在這個分母，故不能直接和總表互換。第一表 `paid` 是正常流程通過的首選，`actual` 還包括強制付滿時所有候選都遭否決的原位回退。`matched` 的 gate 欄是純排序、沒有額外門。第二表 `has_support` 表示該檔有通過三圖查核的候選，未必該位置正確，`paid_supported` 才是帶該證據的正確追加。`as_single_repeat` 只重解同一張圖和同一個位置。
- [batches.csv](results/batches.csv) 含部分重點方法每批付款和超嚴門票數。`votes` 統一指該打分的校準嚴門票數，舊門不使用它。[peers.csv](results/peers.csv) 的得失相對同法原分批，`changed` 包含發送／拒答和位置變動。另見 [填谷誤拆](results/split_check.csv)、[合成追蹤例](results/cases.csv)。後者按順序最多取兩個例子，每列事件為左閉右開。
- [主區間](results/intervals.csv)、[新根](results/more_intervals.csv)、[保留版](results/reserve_intervals.csv) 為固定同伴、名額、門檻後，把同根所有版本的配對差加總，再重抽母波 4,000 次的 2.5% 與 97.5% 分位。`twins4` 是該間距所有注入檔，和只剩一件的分母有別。刪族欄是固定分配後扣除一個根餘數組，非重新部署。雙長母波族也受長度構造影響。沒有處理多重選擇，不是批次獨立或未見來源保證。[正常庫敏感度](results/normal_sensitivity.csv) 另固定測試輸入，四組正常庫各自有放回重抽 2,000 次和逐一刪組。最大值的重抽不能看見尚未出現的極端值。
- [verify.py](verify.py) 核 SHA、輸入摘要、資料列數、位置承諾、配額、事件加總、配對毛得失和保留約束。它不代替重新生成。完整運算以 replay.sh 為準。圖由 [figure.py](figure.py) 讀封存表重繪。

## 補充核對

- 第三輪第一次產生摘要時，雜湊函式收到路徑物件而中止。`778a9e5b` 改為讀取兩個上游檔案的位元組，決策函式、門檻和輸入不變。封存後才計分。
- [混批](mix_check.py) 在第三輪開標後，固定 55 法，把每批 1、8、16、32、64、96 個一般雙長注入版與其他檔交錯。其餘來自一般、隨機、雙平台、超寬的正常版或有凹陷的單件版。先算 [摘要](results/mix.json)，再重播評分。輸出由部分方法擴至全部 55 法，選擇摘要相同。這些資料已經開標。分別列雙長命中、其他檔重複及誤報。
- [smoke.py](smoke.py) 固定舊中心 155，自造高 6 的雙平台與填平例。分別檢查區域否決、谷底、拒答、空席補入與 0 額度。只測幾何和分配。第一輪圖表使用 [selection.svg](results/selection.svg)。
- 本次生成三輪合成圖和原路核對，另從已封存分片完整重播決策與計分，比對已存輸出。未另做第二次空目錄全量生成。SHA-256 用於重播一致性，不提供第三方獨立盲測證明。
