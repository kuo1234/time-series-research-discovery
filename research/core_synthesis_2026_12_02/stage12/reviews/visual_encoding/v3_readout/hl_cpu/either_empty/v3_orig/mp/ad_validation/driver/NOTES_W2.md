# W2：偵測、重播、計分與跨批統計

介面維持原約定。以下從 driver 目錄執行，`ROOT` 下各批獨立，`OLD_FULL` 指上輪唯讀目錄（含 `mp_full.zip`、`seal.json`、`local/`）。`AD_EVALUATOR` 可指定作者 `evaluation_utils.py`，載入前查驗計畫的 SHA-256。使用原機 venv，禁用 `-O`。

```sh
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
"$py" test_w2.py
"$py" regress_old.py "$OLD_FULL" "$ROOT/old_regression.json"
```

第二個回歸參數可省；指定時以排他模式建立報告。建議指定，讓各批 `checks.json` 內含同版本的逐欄回歸結果，否則須另附回歸日誌。`test_w2.py` 在暫存目錄使用 SMOKE 清單和人工點分，故意驗證兩次 `INCOMPLETE` 後才跑成功路徑。它不會執行正式批次。另由整合端跑真正的編碼 SMOKE。

```sh
# 每批另開程序，EXPECTED_SEAL_SHA 使用事先公布的摘要。
# 正式批須等全部 S 與 Q 都封存、公布之後。
"$py" evaluate.py "$ROOT/$BATCH" "$BATCH" "$EXPECTED_SEAL_SHA"
# 只在 S1、S2、S3、Q 全數 PASS 後
"$py" stats.py "$ROOT"
```

評估先核對封存、實作、清單、NPZ、陣列及兩份預測檔，逐列以封存的 `.17g` 規則重播。全批通過後才讀真值；逐條重新驗陣列並重建預測計分。`checks.json` 存在就拒絕重寫，失敗時保留原檔與診斷。`stats.py` 讀 `ROOT/{S1,S2,S3,Q}` 並驗評估表摘要；輸出預設 `ROOT/summary/`，也可指定第二參數為空的輸出目錄。每批表均為 `.csv.gz`，跨批表 `.csv`。

## 口徑

- `direction` 是 `F` 或 `Bi`，`overview_P` 是 Pg。完整保存四主臂的所有要求標點，另存自身未平滑峰；融合臂的自身峰用兩路未平滑 Z 和。其餘偵測臂也存自身峰與 `LGM_0`。`D000_delayed16` 查 `t−16`，`advanced16` 查 `t+16`，端點複製。按 README §5 只對 D000 作固定時移後與 A 融合；A00、B00 各自作單路對照。延後與提前的 D 峰在原段取最早最大值，`candidates` 是所有並列最大值座標，以分號隔開。原始常數路列於 `checks.json:constants`，空集合為 `{}`。
- `parent_id` 在同批、key、方向、α、`parent` 內由零起算。`support`、`protect`、`top`、`trim` 皆直接繼承 `A+D` 原段的 ID 及原 `LGM_0` 峰，不重新選峰。`support_A/D` 一律用各自同向 0.1；`protected` 記原段符合短峰條件，`rescued` 只標 protect 因保護新增的警報。刪除後無新座標或峰。`fp_controls` 列逐條對照、`by_length` 列 T 分層。
- `per_series.peak`：A 用 A 原峰，其他方法用 `LGM_0`。`LGM_peak` 是全臂同一標點器，用於索引歸因以免混入換峰效應。`tp11/fp11/fn11` 為最大一對一敏感度。`match_F1` 與作者 `F1` 獨立取三檔最大。`by_source` 的計數是 0.1；全部檔及最佳檔、平手集合見 `thresholds`。`zero_den` 是 F1 分母為零的旗標。`NA` 代表無分母或不適用。
- `events` 以 key 加事件序號識別，`related/marked` 為母段 ID。`gain/lost_A` 比同向 A 原峰，`A_LGM` 比同向 A 上的三路峰，`same_A/same_local/same_LGM` 比同一組原段上的 A、Pℓ、三路峰，正值表示當列相對參考新增或失去。移除一路時 `GM_0/LM_0/LG` 對 `same_LGM` 即移除 Pℓ/Pg/M₀。`capacity` 每條每類只在首事件記一次以供加總；不可跨類相加。`markers` 與 `widths` 分別按寬度類與實際寬度彙總。`overlap.bits` 依 Pℓ、Pg、第三路順序；`L_only` 排除另外兩路，`L_vs_G_only` 只排除 Pg。聯集 gain/lost 方向為聯集相對三路峰。
- `pairs` 的投影僅作同位置診斷，正常側一律空真值。Q 另列 `square` 與 `square_summary`，`platform_v` 是構造式中的 v；跨邊緣比較只用共同寬度。Q 不重抽、不納入 S 或判決。`lag` 任一必要支撐無變異時該列留空並記原因。`index` 每個條件列重列同一開關的平均貢獻，守恆時每開關只取一次。
- `contrasts` 的 `target_F1/ref_F1` 保留比例，差值、重抽、刪一皆為百分點；`delta_AD` 的 Bi 對 F 是交互差。`source_delta`、`drop` 分別記每背景及刪該背景的差。主背景重抽完整枚舉 256 種；配對重抽依背景字典序、seed、T、pair 字典序，以同一 PCG64 串流逐格產生 `(10000, 格內對數)` 索引，所有方法、方向、檔位、計數口徑共用。合併 S 先加三批各檔計數再分背景取最大。逐批用相同格內索引。`pooled_thresholds` 與 `pooled_index` 另保留合併細表。
- `decisions` 的 `stable_F1max` 分 F 與 Bi，只有 F 是主比較。保留短事件允許平手，平手不算改善；定位要求相對兩個基準各自至少一類嚴格改善。索引判決按兩個平均差都正值，若下界或刪一未過零，註明僅方向一致。未登記 R，R 與跨域均為 `NOT_RUN`。

## 開發核對

舊批 576 條、14,400 個陣列摘要、3,456 次作者 A 比對。按舊版 `%.10g` 表示比 F1、F1-max，其餘計數精確比較。回歸專用的 25 路分支補算舊比較 `B+D`、`A+B00` 及舊標點 B、C，跳過缺少的 A 索引，涵蓋舊表每個鍵與全部共同欄。舊 66 列偵測與 132 列標點全符；新補 0.01 的 66 列標點無舊對照。正式 29 路分支不依賴舊批。
