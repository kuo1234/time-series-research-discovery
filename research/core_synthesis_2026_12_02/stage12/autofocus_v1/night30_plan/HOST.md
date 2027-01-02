# 原機接線與執行邊界

[總表](README.md) · [P、D、L](DISCOVERY.md) · [R](RANK.md) · [Z](ZOOM.md) · [驗收](RETURN.md) · [NIGHT29 原始接線](https://github.com/kuo1234/time-series-research-discovery/blob/98eb392c42cff7001fddda522283876358f64f59/research/core_synthesis_2026_12_02/stage12/autofocus_v1/night29_plan/RUN.md)

## 1　先凍結執行規格

**S0** 在任何新開標前鎖計畫包、原機提交、可用快取、接線差異、主比較與控制、遮罩、原窗、評分器、參數、迭代次序、精度、種子、CPU／GPU 分項上限、合成題表、停止條件和公開核對器版本。記錄已看過的分析。公開計畫 commit 與原機實作 commit 分列。重用由原機判斷，須核相同檔集合、模型、白圖、幾何、欄序、分數位元、同分、正規化、窗、真值及評分器收據。來源去識別後按封存次序保存。

**S1** 單檔盲跑，僅用同檔影像、幾何、允許的歷史視覺鍵與鎖。原時序只給隔離的舊 renderer。禁止把標記、評分窗、正常前綴、來源、檔名、切分、可逆識別、舊命中、事件長或 P30 結果送入盲端。n 只用於對齊、合法座標和預算。CPU 單工人單檔、BLAS 一緒。用相同 42 檔含最長檔作幾何、峰值記憶體、慢快一致性核對，按可用記憶體保留 30% 再派工其餘 828。重試隔離，先寫暫檔核完整性再原子發布，避免部分輸出被誤當完整快取。

**S2** 全新程序反過來依檔序重建，原時間方向不變。核有效域、格網、dtype、逐欄與逐點位元、平台、候選、排序、每筆交易及讀出。獨立核對摘要以陣列內容與標準化欄位組成，勿用帶時間戳的容器位元取代。GPU 固定批組和補白，反檔序時保持同一批內排列。首個不符即留存兩份證據、原因和重核範圍。同名異版不能沿用。技術缺檔為 INCOMPLETE，設計上無合法支持為已處理的拒答。

**S3** 可信端隔離評估，僅收封存輸出。P30 和歷史 Z 可先進獨立程序，嚴禁藉開標結果挑檔、移中心或改主公式。盲端不載入 [audit30.py](audit30.py)。GPU 只依預先約定的整批啟動門檻，啟動後使用全體合法中心。新增想法另版。CPU 結果和新 GPU 結果各封存一次。

## 2　盤點表

|輸入|核對內容與用途|缺件處理|
|---|---|---|
|真值端|870 檔，33,768,217 點，913,261 陽點，34,554 件。1／2–60／≥61 為 26,763／4,714／3,077，135 個 n≥50,000 的檔合計 6 單點|不符先修名冊與座標|
|六舊原生 NONE|W_RX .705250350、WIDE_RX .706696390、RES_RX .708451872、S .706319896、U_ONLY .673198053、J14 .667907127。核完整收據至 1e−9，截短者核顯示精度|缺原分不能只以榜遮罩代做 R|
|49 路歷史榜|六舊加 NIGHT29 manifest 對應 43 路，完整位置和原榜身份。缺榜可用相同舊分重建。O28 97,928 個錨，命中錨 7,720，命中事件 3,963|缺身份不能由成對總量推出精確多方交集|
|原位置、警報與鎖|W_RX 早 floor 1% 的 K=337,340，三類命中 749／1,143／1,273，正常點 218,061，正常段 13,640。J14 單點 688。O 為 4,350 個五點窗、21,750 點、735 精確。歷史鎖聯集 637,448 點，另核 M2 Bi／CAP240 α=.1 原分和平滑峰、框及遮罩|先凍結副本，禁止重算一個近似鎖|
|W240 三層|G29 規則整圖 140,291＋139,840 張每方向。每層原始去白能量或已核的逐相位欄分位。若有 token 按 [depth29](https://github.com/kuo1234/time-series-research-discovery/blob/98eb392c42cff7001fddda522283876358f64f59/research/core_synthesis_2026_12_02/stage12/autofocus_v1/night29_plan/depth29.py) 重建|只有跨相位平均就只做舊榜 P 和另標單軌探索，禁止推回相位或自動全軸重取|
|W60／240／960 的 G21 欄|各圖 (15,30)，同一白圖校正的 15 行位移範數和 15 行水平差。只取規則整圖，去額外尾圖。W60／240／960 兩相位各 ≥4 張的預期檔數 870／860／573，依實物核|缺寬只跑有定義的消融。原本幾何不足與技術缺圖分開|
|W60 微定位|NIGHT28 XA 兩相位 q60、實體欄 key，按舊尾圖規則共同支持 33,717,480 點。u 依原版 RX、RMS、MORPH 各自中分位後逐點中位數。S 排名另用|q60、u 與 F60 不能代用，缺 q60 不進主 D|
|Z 歷史|G26F 逐中心答卷、四榜池、原選址、位置候選、舊 0／2 渲染和可重用 13 欄能量|無原答卷先列缺件，禁止按事後真值重選中心|

## 3　原型怎麼接

Python 3.12、NumPy 1.26.4。解壓進入 night30_plan。命令假設已由原機 adapter 依下表寫好私有 NPZ。依快取可直接 import 對應函式。輸出為私有逐點資料，絕不可放入公開 ZIP。

```bash
set -eu
sha256sum -c SHA256SUMS
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m unittest -v test30
python3 -B run30.py --help
mkdir "$PRIVATE/out"
for job in E F60 F240 F960 D L RD RL RDL PAY; do
  task=$job
  case "$job" in F*) task=F ;; esac
  python3 -B run30.py "$task" "$PRIVATE/$job.npz" "$PRIVATE/out/$job.npz"
done
# 僅在已有同一中心完整六組欄讀出後
python3 -B run30.py Z "$PRIVATE/Z.npz" "$PRIVATE/out/Z.npz"
```

**建議快取已齊時先走 PIPE**。每檔一個 `PIPE.npz`，嚴格十鍵 e、q60、u、f60、f240、f960、wide_rx、w_rx、lock、parent。執行 `python3 -B run30.py PIPE "$PRIVATE/PIPE.npz" "$PRIVATE/out/PIPE.npz"` 可一次串起四席、L 各版、三條固定榜與放榜曲線和六榜付款。主要輸出 R_D、R_L、R_DL 對應原生候選分數，pay_ 開頭的布林遮罩只用於診斷。各層完整池及去層消融仍用 D 單跑留存。

上述迴圈是各個獨立輸入的單檔示例。若從零建置，原機要先 E、F → 接到 D、L → 取 SPLIT 與 MAIN → 組 RD、RL、RDL、PAY，不能將整份上游輸出直接塞入下一步。GPU 在另一個未關閉 CUDA 的程序跑。CPU 支援非連續 NumPy view，但封存前固定 dtype、陣列序和時間順序。

- [run30.py](run30.py) 的 KEYS 是完整白名單，禁止 object、pickle、字串、隱藏鍵與額外欄。n、width、center 整數純量。座標零起算 [l,r)。原始讀出存有限 FP64，歷史精度另記。在 e、q60、f 類上只允許已核幾何空白以 NaN 表示。外部 adapter 要比對實體 key、缺位與原圖身份，遮罩為 bool (n,)。
- E 輸入 n、starts0、starts1 及 e4_0、e8_0、e12_0、e4_1、e8_1、e12_1。每相位 g 張，起點 pW/2+iW，完整到末張，無補尾，每層 (g,15) 未取分位的去白 RMS。輸出 e (3,2,n)，順序 4、8、12。若已有相同分位直接傳 e，勿重排。
- F 每寬各跑一次，n、width、starts0、starts1、cols0、cols1。兩相位各為 (g,15,30)。輸出 f60、f240 或 f960 (2,n)。若已存同版頻率單獨的相位分位，可免重算。整條 F29_DIRECT、舊 F_FREQ 或 R29_FIELD 均不可冒用。
- D 讀 e、q60 (2,n)、u (n,)，輸出各 bank、四席陣列 (4,4) 和跳過重複數。列為 l,r,t,layer，layer 的 0 為平均、−1 為逐點最低，缺席前三欄皆 −1。L 讀 e、f240、f60、f960，輸出 rows 的六欄依序為 l、r、EDGES、跨 W60、跨 W960、LOW，另供各臂 (m,2) 區間。只有 e 和 f240 可跑 L240，不能補入 L 主臂缺件。
- RD／RL／RDL 均用 base (n,) 與 lock。D 相關加 d=SPLIT，L 相關加 l=MAIN 與 f240。輸出 fixed、shadow 和動作帳。PAY 另以 W_RX 當 base，讀 lock、parent、d、l。所有指令的 lock 都是歷史必留支撐與 M2 兩版兩峰的聯集，母曲線最高群及切點平手由程式另鎖。parent 為兩平滑 α=.1 框聯集。六榜各有 mask、[入,出]、原因碼 0 成交、1 無供體、2 無入口、3 增段。
- Z 讀 W_RX 為 base、舊四榜 floor 聯集為 pool、center、scores (6,13)。輸出各版位置、平手和可分格數，−1 代表無解。詳見 [Z](ZOOM.md)。

## 4　原機還要實作什麼

|本包已提供|原機還要接上或獨立實作|
|---|---|
|[visual30](visual30.py) 的分位、F 投影、分層四席、拒答、L 連續區|私有 registry、盲端隔離、key／像素核對、所有舊對照、換層／位移／密集谷控制、校準凍結、匹配反例|
|[rank30](rank30.py) 的六榜、鎖、三重排、單筆交換|同額錯移、可行域求解器與見證、平滑重切、完整警報邊、原生與敏感度評分|
|[zoom30](zoom30.py) 幾何、單圖 token 讀出、共同合法選點|原封存 renderer、模型、歷史重播、GPU 預算、合成題、定批與反序核對|
|[audit30](audit30.py) 的逐件位碼、預算、長內部和配對重抽|全部私有逐件評分、來源與機制報表、各種一對一、統計與決策獨立複驗|
|[pack30](pack30.py) 回傳白名單與部分帳目|匿名化、公開科學核對器、竄改測試、發布與下載重驗。封裝通過不代表科學結論成立|
