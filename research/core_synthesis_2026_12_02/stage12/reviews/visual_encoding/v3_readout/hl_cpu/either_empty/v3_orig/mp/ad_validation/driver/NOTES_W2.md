# W2：偵測、重播、計分與跨批統計

## v1.1：已曝光 R、平行重播與評分

Owner 授權重用既有資料。`R_P11` 標為 `exposed; Owner-authorized; not independent`；`R_EXT6` 標為 `exposed; A+D selection data; circular`。所有 R 與跨域判決只檢查數值條件，**即使 PASS 也不構成獨立確認**。本輪不改 `detect.py`，不重編合成資料。以下沿用下節的 CPU、單執行緒數值函式庫、原機 venv 設定。

```sh
"$py" test_w2.py
"$py" test_w2b.py
"$py" test_w2b.py --cache
# 各 R 批先按 NOTES_W1.md 登記、預測、封存，待公布全部封存摘要後：
"$py" evaluate.py "$ROOT/$BATCH" "$BATCH" "$EXPECTED_SEAL_SHA" --workers 5
"$py" stats.py "$ROOT"
"$py" export.py "$ROOT" --batches R_P11 R_EXT6 --evaluation-utc "$EVALUATION_UTC" --deviation "$DEVIATION"
```

- 位置固定為 **`ROOT/<batch>/real_manifest.csv`**。打包核對其批次、順序、來源、key、長度、窗數、值摘要及曝光與授權欄，記錄檔案摘要；檢查 R 表摘要與欄名。`--batches` 選批次與點分，總包仍含整份 `summary/`；不指定則沿用四批合成加存在的 R。混合 v1 與 v1.1 時請指定兩個 R，勿把不同封存版本的原始碼放在同一份包。私密字詞用環境變數 `AD_PRIVATE_WORDS`（逗號分隔），其餘檔案掃描及 ZIP 雙層校驗同 v1。
- 評分 `--workers` 預設 1；大於 1 時先逐條平行重播、依清單順序逐位元組比對解壓後的兩份 CSV，全部通過才載入真值，再逐條平行評分、依原順序彙總及寫表。`old_regression.json` 如存在仍須屬於目前程式；請用新根目錄和新回歸，勿放入 v1 的舊回歸檔。取用舊 S/Q 統計只需複製四批的 seal、checks 和 tables，不需重跑評分。
- R 以連續陽性區段為事件。`side=real`、`pair=key` 僅用於清單識別，`checks.pairs=0`，不產生成對、投影或方波表。每條無事件序列均算純正常；`injected_fp` 在 R 指非純正常序列上的 FP。`fp_controls` 各類標中按真實事件分別累加。R 的 `per_series` 不附真值中繼資料，`events` 只用匿名 key、事件序號、寬度與類別、警報 ID、覆蓋、標中和得失等，不含真實起訖或逐點標籤。預測檔保留原本的警報及峰座標。
- `checks.orig` 逐條、三檔比較單向 A 與 ORIG，任何一檔 TP、FP 或 FN 不符就算該條不符；`differences` 以 key 列出不同檔的 A 減 ORIG。歷史差異只作診斷，作者評估器的即時計數及區間核對仍為必要條件。PAPER11 依序列名稱、dataset、值摘要對照 `orig.csv`（492 條、488 種值摘要，避免相同值不同標註誤配）；外部六來源用值摘要與來源對應 `either_empty.zip` 的舊 key，再查 `series.csv`。`--cache` 只用既有 PAPER11 ORIG 點分與 W1b 真值，外部僅驗證舊表關聯及人為差異診斷。
- `stats.py ROOT [SUMMARY_DIR]` 讀存在的六批子集，已有批次若不完整即報錯。四批合成齊全才計合併 S；其餘只列可讀的單批比較。`contrasts.population=all/event_groups` 分全群及有事件群；每群先合計三檔各自計數再取最大，最後群等權。群以 dataset 名稱排序，2–6 群枚舉有序重抽，超過 6 群以 PCG64 `4217302` 產生 `(10000,n)` 共用索引，逐群刪除與線性分位數同 v1。`R_P11`、`R_EXT6` 分列，保留所有正常序列。穩定性須至少四個有事件群，兩種群集的平均差、下界及刪一最小差全正；無純正常序列時 `fp/strict_risk` 證據不足，短事件任一必要類別缺席時 `retain_short/localization` 證據不足。`cross_domain` 只用單向 S 與 R_P11 的穩定性。`paper_table.csv` 的 F1 用比例，差值用百分點，A4 註明釋出版與論文差異。
- 開發回歸：v1 S1 複本用舊版 `scores.verify_code` 核對當時封存的原碼，新版 `evaluate.run` 執行全流程。單程序 42.28 秒，5 個工作程序 13.20 秒（單次 3.20×），兩次 13 份表的 SHA-256 都與原 checks 完全相同。v1 四批重算摘要 5 檔逐位元組相同；混合人工 R 表後全部 S/Q 欄位逐值相同。PAPER11 快取三檔 1,476 列，492 條一致，0 條不一致。這些測試未產生新 R 的 ViT 點分。

## v1 合成批流程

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
