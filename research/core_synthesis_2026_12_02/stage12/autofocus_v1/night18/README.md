# NIGHT18｜匿名開發評估

先讀 [決策與數據](decision.md) 和 [各項狀態](status.csv)。Full822 是主評估，包含 U350 與 New472。New248 從 New472 去掉 YAHOO。`stress.csv` 的 `Full822/no_YAHOO` 另排除 U350 內的同來源 30 檔，剩 568 檔。Tuning48、All870 僅供描述。所有真實面板都已曝光。

870 檔 × 30 臂，共 26,100 份原生計分紀錄。舊 24 臂沿用 20,880 份；新 6 臂的 5,220 份中，5,195 份獨立實算，25 份與同檔曲線逐位相同。另有 690 份無快取複驗、1,071 次單對撤銷，不灌入正式分母。實算分工見 `cost.csv`，各階段摘要見 `audit.json`。

## 離線驗證

先在 ZIP 的父目錄核對外部 SHA-256，再檢查成員名稱、CRC 和解壓路徑。切到解壓後的 `night18_results_v1`，使用 Python 3.11+、NumPy（原機 1.26.4），不需網路、GPU 或模型。保留斷言，避免 `-O`。

```sh
python3 -IB verify_public.py
python3 -IB code/night18/test_public18.py .
```

第一個命令檢查清單、摘要與各表的數值關係。第二個命令在暫存副本改動欄位，驗證錯誤會被拒絕。如另有上一批 ZIP，可執行：

```sh
python3 -IB code/night18/prior18.py ../night17_results_v1.zip .
```

Git 版的匿名表在 `public/`，ZIP 放在頂層。`manifest.json`、`SHA256SUMS` 於打包時產生。上游程式在 `code/`，本輪原機流程與限制見 [protocol.md](protocol.md) 和 [deviations.md](deviations.md)。公開驗證可重算統計和守恆；逐件命中、排他鎖、原位與曲線位元核驗需要原機受限資料。

## 讀表

|問題|表與讀法|
|---|---|
|排名是否進步？|`ranking` 列原生檔均和未四捨五入門檻；`native` 分沿用、同檔共用、新算；`regression` 是無快取複驗。`rank_change` 看交換、重排與撤銷。|
|差異是否集中？|`cluster` 為來源充分統計量；`paired` 列檔均或來源宏差、95% 區間、p、去來源與最差 5%；`influence` 逐一去來源；`sensitivity`、`stress` 查重圖、尺度、長短與混合檔。`oracle` 的逐檔擇優讀取答案，只是庫內上限。|
|警報改了什麼？|`alarm`、`f1_source` 分原作者相交邊、一對一及逐點 F1；`components` 分解重切框；`fixed_parent` 追蹤原框與事件的每一條邊；`peak_cross` 交叉替換遮罩與分數；`trim` 是離線副本。|
|看見與點準差多少？|`outside`、`flow`、`dense` 列可見、原位及整群命中；`capacity` 分固定條件與可行分母；`paid_events` 另核對全部已付事件及候選掃描成本。|
|再加一枚有多少機會？|`h18_summary.json` 是雙線共用摘要，`intersections` 含零列；`h18_funnel`、`h18_ceiling` 分候選流失及保護上限，`h18_paid` 鎖定原合格題各一枚，`handoff` 列實付。|
|合成遮擋能否支持擴跑？|`synthetic` 依工程／保留組、背景、事件、消融、拒答拆分；`matched` 比較等付及共同接受的子集；`gpu_receipt.json` 提供成本與各階段摘要。|

`NA` 表示不適用、無分母或稀疏計數欄未出現；連通分量與交換轉移的缺格按零計。`INSUFFICIENT` 是單來源，僅列點估。`NOT_RUN` 不填模型分數。各面板、政策、集合可能重疊，不能跨列加總。實付和上限各自遵守本臂的名額。
