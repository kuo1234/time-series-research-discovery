# CAPACITY02｜E6 固定名額下的保護與合法選點

`capacity_e6_cpu_v1.zip` 合併兩份 CPU 計畫的交付欄位。**原機幾何核對 PASS，不是模型升級或論文准入。** [主結論](REPORT.md)；[E6 父包](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-vit-parallel2-12a9a3d6)；[原對照兩包](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-vit-controls-b170cbcf)；[原計畫](https://github.com/kuo1234/time-series-research-discovery/blob/589dba47/research/core_synthesis_2026_12_02/paper/stage12_vit/CAPACITY_CPU_PLAN.md)及[增補](https://github.com/kuo1234/time-series-research-discovery/blob/3b6f1190/research/core_synthesis_2026_12_02/paper/stage12_vit/CONTROLS_CPU_PLAN.md)。

## 驗包

使用可信提交中的檢查器，Python 3.10+，標準庫，不啟用 `-O`。外部 ZIP 不解壓執行。無參數檢驗乾淨的同版目錄。檢查器固定這一版的彙總與欄位、核對算術及證據狀態；不會從公開資料重建最優解或私有設計。

```sh
python3 -I -B verify_public.py /path/to/capacity_e6_cpu_v1.zip /path/to/capacity_e6_cpu_v1.zip.sha256
python3 -I -B tests/check.py
python3 -I -B tests/corrupt.py
```

## 原機重播（必須有受信任的私有工作區，不是公開包命令）

沿用 E6 完整圖、七端點與兩個 `Ukeep_plus`、重播證書、六例八類小樣、第二批公開鍵聯結。`inventory.csv` 記沿用範圍。固定 E6 U350，U279 按重疊旗標取同解子集。原檔及映射不得匯出。先驗 `manifest.json` 釘選摘要。私有封存中 `full`、`joined.json` 等均唯讀，禁止覆蓋。當次執行用共享 CPU 額度一工、各庫單執行緒；`cpu.sh` 為原機入口。可在受控副本執行下列命令；輸出目錄須為新名稱。補跑解的私有清單含時間，重新產生時要獨立核實後在驗證副本更新該清單的摘要與目錄，不能覆蓋歷史收據。

```sh
python3 -I verify_saved.py
bash cpu.sh compute NEW_SOLUTIONS
# 本輪 review_min 讀已釘選的 ctrl01 解；以下只重播，不需重算
bash cpu.sh review_min NEW_REPLAY
```

`proof.py` 先以區間掃描及逐點掃描核所有交集。逐名額增廣配對，另以有容量的流與等值割驗上限。只把短件及必要長件放在目標側，必要短件不從短件總數扣除。未配槽回退 RAW。`src/retention.py` 擴充約束；`src/independent.py` 重播，再從實際標記核事件身分、主峰、順序、每槽滿額、合法區間與容量割。AC_ALL 的不足集合由完整鄰槽重算；無解列不報部分合計。原機另驗 `minimum_moves` 保住 B/D 聯集。私有載入、驗標與去識別匯出器不隨包分發。

## 讀表

- `edges` 的邊見證僅適用 BOX；`hist` 的 untouched 是事件數。`capacity` 用 A/B 代表兩族；`Ukeep_plus` 強制保留 RAW 長件及 LOCK2 短件。`retention` 長件一律相對 RAW；短件在 actual 相對 RAW，其餘相對 LOCK2。`gaps` 是漏失分解。原始與增補解可因平手、回退不同而有不同的非目標事件。
- `capacity_retention` 對三組基準分列；相對 LOCK2 的新增分回收與全新，不受 baseline 欄改變。移動次數相對精修座標。`optimum` 採 RAW 回退；`target` 採 D 回退；`D_NORMAL_ONLY` 鎖所有原已命中座標，未配時沿用 D。`minimum_moves` 每個新增事件只取第一個新見證，其他全部還原 D。不是宣稱所有最優解都相同。`certificates` 的 exact 是可行且已證最優的檔數；不可行另列。
- 按增補 §6，避免揭露單一檔案，所有來源明細只在原機加總，兩面板分別核 23、21 群。`tests.json` 報來源損失群數；`checks.csv` 只計已驗的項目。人工例沿用小圖窮舉並新增反例；部分追加測例在首次求解之後執行。版本與 UTC 取自原機紀錄。E1 的 `readout_loo` 為獨立四列勘誤，不是 E6 分數；舊 ZIP 文案未改。
