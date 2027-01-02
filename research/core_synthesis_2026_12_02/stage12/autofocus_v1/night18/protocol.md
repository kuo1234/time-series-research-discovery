# NIGHT18｜原機程序

依 `fcc7173c2e71a86e5263057e9f09c8313e4bee2c` 的 `night18_plan` 及 `jobs.csv`。計畫 ZIP SHA-256 `f632ac6d33ba848ddd9bd50d8107d23d5e13abb4b293b21b476a1212a830bed1`；NIGHT17 結果 ZIP `164cfc5b531641006d6ce9eaadd9ac8f479e5f9d233a38083c70a290e9fb3621`。全體是已曝光開發證據。Full822 主評估，Tuning48、All870 僅描述。保留 J14、M2-P0、D0、PEAK、CTX。使用凍結的 ViT-B-16-plus-240，無訓練，沒有新增原時序數值偵測。

## 資料邊界與執行

在原機 `night14` 下透過 `bash ../night10/run.sh ../night18/程式.py` 執行。多工程序另向 VP4 `post/budget.py` 預留相同數量的工作名額。BLAS、OpenMP、HiGHS 單執行緒，`NUMPY_MADVISE_HUGEPAGE=0`。受限的來源、身份、答案、原生評估窗及檔案級收據留在原機。

1. `export18.py` 由信任端重建盲定位，`check18.py D0_SHA` 獨立核對。`tests18.py` 及計畫 `test_plan.py` 先行。`blind18.py batch2 12` 只取匿名視覺圖、舊分數、定位與母框。逐檔共用輸入，分別產生 R、C、H、A；A 等該檔六曲線完成才讀出。S0 固定規則與版本，S1 核對反序逐位相等。`opening.py batch2 S1_SHA` 另行驗證並寫 S2。
2. `native18.py prepare S2_SHA` 驗證前輪帳冊後排程。`native18.py peers S2_SHA WORK_SHA` 及 `local` 同時取工作。前輪 24 臂逐檔核對；新臂只允許在同檔曲線 bytes 相同時共用。每次實算使用原版原生 `get_metrics` 和獨立 `generate_curve(...,'opt',250)`。每來源固定選最短檔，平手依匿名鍵，30 臂全數無快取複驗。凡 R18 原有 1–8 對交換，每對各自撤銷，重新計分。分片只使用本機已有且摘要相同的答案，SSH 只串流單一曲線至記憶體。不寫跨機快取。
3. S2 後可並行 `cap18.py`、`loc18.py`、`alarm18.py`，各傳 S2_SHA。上限採 NIGHT16 同型二元規劃；當實際支付本身等於入池單點總數上界時直接核對見證。固定實選窗若不可行，單列分母。其餘可行解核對間距、窗、支付、必留事件、目標與 gap。`rankcheck18.py S2_SHA WORK_SHA` 重核舊 24 臂雜湊、重算點 F1、驗證複驗及四格逐件證明。`report18.py S2_SHA 新目錄 loc alarm rank` 僅輸出匿名表。來源序號在同面板內對應。配對差為候選減基準，`worst5` 是原差值最小的 5%（向上取整），正常點等成本欄低值較好。
4. 合成作業由另一台機器的 `gpu18.py ENGINE WEIGHTS` 與 `gpu_score18.py RECEIPT_SHA` 順序執行。使用 RTX 3070、FP32、停用 TF32。合成不接真實決策；真實 P3 停止。沒有在本線執行 VLM。
5. `finish18.py S2_SHA WORK_SHA public1` 以 Linux 檔案事件等待完整收據，再依序執行排名核對與彙總，並與先行的警報、定位、容量表逐位比較。`expand18.py public1 AUDIT_SHA` 依原機帳冊另核對原母框、已付事件、尺度與分組。`sources18.py 匿名表目錄` 只讀公開彙總。`match18.py GPU_AUDIT_SHA` 由已封存的合成預測重建拒答後實付比較，沒有第二次模型前向。

## 時間及版本

|節點|UTC，2026-12-28|SHA-256|
|---|---|---|
|S0 規則|05:34:10.369024|`81a19d608b974eb1b41528470c3ed3bc6bd462af3885899a50076b1f38eff0a8`|
|S1 盲算|05:34:43.121347|`829ded3de2a4ff39f7fe38092a09da1eb891c1e6af7711565966c09e660408ec`|
|S2 獨立開標|05:35:08.304262|`c59e3a4209f6fc2b7c6bda60b6d187a932b208ba627aa5d2378c2c0b6ea31736`|
|原生工作清單|S2 後|`aac8a1ec177a2710cff24dfbd7db04c339c82726baa012ffabf3fe4a3e4ddd78`|

CPU：中央 aarch64 Python 3.12.3，兩個 x86_64 分片 Python 3.12.12。NumPy 1.26.4、SciPy 1.16.3、pandas 2.3.3、scikit-learn 1.7.2。合成：Python 3.12.0、NumPy 1.26.4、PyTorch 2.8.0+cu128、open_clip_torch 3.2.0。`audit.json` 中 peer 0、1 為兩個分片，2 為中央；`seconds` 含分片傳輸，平行工時計時相互重疊，不能當成等待時間。

中央先以 7 工評分，警報完成後增加 4 工；兩個分片分別 24、20 工。`cost.csv` 列各機實際分工，原生實算含複驗與撤銷共 135,555 工秒，約 37.65 工時；最後一份於 06:17:34 UTC 落盤。盲算正反序 32.75 秒。合成前向 180.77 秒，峰值分配顯存 1,202,144,256 bytes。計時不含先前視覺特徵的生成、模型載入及人工審核。

統計重用 `night17_plan/stats17.py`。每次比較依原來源排序，整來源成對重抽，PCG64(16) 多項抽樣 10,000 次。檔均用差總和除同次抽出的檔數，宏 F1 每來源算一次；取線性百分位雙側 95% 區間，中心化雙側 p 加一修正。僅 Full822 的 `R18`、`B18`、`C18` 做 Holm 三重校正。不同來源的編號只供同面板內對照。`leave_low`、`leave_high` 是逐一去來源的極值；`trim` 去掉最大兩個正貢獻（不足兩個就只去正值）。絕對分數欄的 p 只對應零值，判斷 .69 和 .70 時直接看分數與區間。

## 名額及解釋

- W0/M0 重播 CTX；W1 在原池換第五窗；W2 加入至多四窗。M1 可重新分配全檔標點，LOCK 固定前四窗舊點並只轉移餘額。每檔 5 窗、25 枚，密集異常可以共窗。`flow` 的 `outside`、`visible`、`exact` 分別代表未入窗、可見未中、原位命中。`capacity` 的 `actual` 只固定實際五窗，標點仍可重選。
- H18 單獨計費。`stay` 與 `other` 各至多補一枚，`other` 是固定改選的對照。`offered`、`sendable` 指盲題具備兩個選項；沒有模型送題或解析。上限可選不加點，`min_normal` 可由零名額達成。`joint` 依新增事件、單點、短段、最少正常點依序選一個可行解，不能相加各別最大值。`keep` 包含 P0、D0 及 CTX 已付點；PEAK 只鎖首窗，未補造中心。
- `components` 的 gXY 是 Bi→CAP240 或同方向 M2→候選的框連通分量，0、1、2 各表示零、一、多。`peak_cross` 分原分與平滑分，old/new 分別指該政策下的 M2 與候選。`trim` 限警報副本，反端對照保持鎖點、等縮量和長件接觸限制，改從另一端優先；`same` 為只能重現原縮法的框數。
- `fixed_parent` 以同方向 M2 .1 的每一條母框×事件邊作單位。`shortened` 計其交集縮短，`lost` 計完全消失。`alarm` 的 `w0` 至 `w5` 對應候選混合權重 1、1/2、1/4、1/8、1/16、0；最後一項退回 M2。舊罩聯集只會保留或增加正常點，合框造成的空框下降不等於正常點減少。
- `paid_events` 納入 P0、D0 與 CTX 已付點；`outside` 的新增件排除任何已碰到原框或 PEAK 窗的事件。`per_positive` 是有目標檔案的平均精確件數，`recall` 為這些檔案的平均命中比例，`micro` 以所有目標為分母。掃描成本以候選起點和額外評估位置數報告。`handoff` 的新增、重複、正常點相對 keep，毛得失、長件邊和整群轉移相對 stay。
- `rank_change` 的 `upX_downY` 表示提分及扣分端，0/1/2/3 為背景、單點、2–60、≥61。`center` 為長段中央偏左點，`ends` 兩端，`short_peak` 為短件內 J14 首個最高點，`gap` 為事件間的正常點。變化量為檔內平均並列秩差；前 1% 向下取整、至少一點、平手取早。`undo_mean` 為 R18 減去單次撤銷後的 VUS-PR。`dup_taper` 只在重圖用 R_TAPER，其餘用 J14，`dup_j14` 反向。這兩項僅作診斷。
- `paid18.py S2_SHA` 將候選池改為與 REL3 相同的嚴格題目分母，逐檔窮舉。`h18_paid` 在有題檔強制付一枚，無題檔只能零枚。`second_short` 要求同母框 P0 命中、補中另一短件；`switch_second` 還要求 stay 未中該短件。`h18_ceiling` 的全合法池另允許只有一個合法峰的檔，各自最多一枚。兩表都不輸出逐題選擇。
