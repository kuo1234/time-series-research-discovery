# 原機交付單　各階段完成後打包 ZIP、上傳並回報

> **另交 TSB-AD 補測。** [新增交付清單](../tsb_ad/RUN.md)要求五批合成另交 `nf_v1_tsb_v1.zip`、`.zip.sha256`，與原結果及統計訂正包分開保存。

[計畫](README.md) · [工作單](RUN.md) · [模型](MODELS.md) · [判決](EVALUATION.md)

**每一階段完成就打包上傳，勿只貼最高 F1 或截圖。** 所有公開 ZIP 均附同名 `.sha256`，包內根目錄另附 `SHA256SUMS`。只用核准公開的獨立 staging 目錄。舊 29 路點分和原始權重無須重傳。

## 1　請交哪些包

|原機里程碑|檔名|用途|
|---|---|---|
|C0–C5|`nf_v1_cpu.zip`|確認舊點分、資料身分、N0／N1／V2 比較可重播|
|核心模型凍結|`nf_v1_train.zip`|N2–N6、消融、每個初始化的入選權重、訓練曲線及正常校準|
|完成跨層實驗|`nf_v1_n7.zip`、`nf_v1_<batch>_layers.zip`|N7、copy、mean、去層對照及各舊合成 TRAIN、VAL、CAL 正常側的四層分數。若未做，改在 train 包附狀態與原因，不交假資料|
|確認完成|`nf_v1_results.zip`|新合成與獲准真實群結果、預測、封存、配對差及判決|
|與正式包一起|`nf_v1_S10_points.zip`、`nf_v1_S11_points.zip`、`nf_v1_S12_points.zip`、`nf_v1_CLOSE3_points.zip`、`nf_v1_Q4_points.zip`|新的 29 路、各臂的逐點輸出與收據。若已取層，每個正式合成批次再交 `nf_v1_<batch>_layers.zip`|
|僅原機受限區|`nf_v1_R_NF_private.zip`、`nf_v1_R_NF_points.zip`|保留來源清單、核准依據、完整評分、各模型和跨層收據，不預設上傳|

### 所有主包的共同檔案

```text
README.md
protocol.json
config.json
checks.json
code/
  commands.txt
  requirements.txt
  source_manifest.csv
  ...本階段可重播原始碼與測例
coverage.csv
errors.csv
resources.csv
SHA256SUMS
```

README 記計畫 SHA、實作提交與相依版本、階段、順序、缺件、偏離及已知限制。config 記程式／模型／評估器／參數／切分摘要、環境與時間。commands 要有各階段、各模型、各批實際執行命令和退出碼，用環境變數取代私人路徑。資源列原圖與 V3 編碼成本、層數、參數量、訓練及推論秒數、CPU／GPU 尖峰、牆鐘與重啟。若依賴檔已在前包且完全相同，可附完整 SHA 和原包定位，不能只寫「同前」。

### CPU 包另附

```text
archive_manifest.csv       原包、舊實作、每批 seal 與檔案摘要
split_manifest.csv.gz      合成 key、T、seed、pair、block、role、來源、輸入與 NPZ 摘要
isolation.json             跨角色、保留與曝光核對，舊真實資料只列彙總
legacy_regression.csv      N0 作者計數、N1、Y、A3P、雙向僅平滑一次
v2_identity.json           FULL 的版本、功能對照、未解歧義與等價狀態
v2_replay.csv.gz           舊合成逐條逐設定的遮罩、峰與提案／拆段摘要
tests.log                  預期／實際、故意損壞測例、缺群和缺件判決
dev/                       TRAIN、VAL 分表的八格、容量與正常風險
```

### 訓練與 N7 包另附

```text
model_registry.csv         每個模型、初始化、設定、用途與入選權重 SHA
data_access.csv            loader 讀取批次、角色、清單 SHA 和數量
history.csv.gz             每 epoch 各項 loss、VAL 兩批、選擇值、梯度、狀態
selected.csv               每個初始化選中 epoch、平手及未完成原因
weights/<model>/<seed>.safetensors
architecture/<model>.json
validation/                每條 d、p、遮罩、峰、分組結果及重播摘要
calibration.csv            ρ、方法、方向、seed、n、k、閾值、CAL 來源和封存
ablations.csv              移除路／層、難負例、靜態權重的直接配對
gates.csv.gz               N4 或 N7 的權重分布與實際消融影響
```

- 提供的是本輪訓練的小型融合網路。可用無 pickle 的具名張量 NPZ 替代 safetensors，附參數鍵、shape、dtype、初始化與匯入方法。原機保留最後狀態、optimizer、RNG、逐 epoch 排序摘要供續跑。不得夾帶整個 ViT、系統憑證或原始序列。
- 驗證輸出保留每個初始化的入選版本。N4_static 要附 TRAIN 平均權重。N7 包另交 `layer_manifest.csv`、`block12_parity.csv`、`layer_ablation.csv` 及 copy、mean、drop 各臂的設定與實際權重。對每個 block／視圖檢查 token 形狀、非有限值處置、時間回投與最終五路摘要。不可只交平均注意力圖。
- 合成層分數包用 `layers/<key>.npz`，陣列名 `block03,block06,block09,block12`，各為 `[T,5]`，按 `A,B,D000,local_P,overview_P` 儲存未正規化、未平滑的連續小端 float64。限該角色實際授權輸入，S6 只交正常側。無須整批傳原始 patch token。

## 2　正式評分包

```text
registration.json
isolation.json
model_registry.csv
calibration.csv
published_seals.json
verified/<batch>.json
verified/all_pass.json
reveal.json
R_NF/status.json
R_NF/approved_summary/
<synthetic_batch>/
  manifest.csv
  seal.json
  seal.json.sha256
  checks.json
  run.log
  predictions/             alarms、markers、V2 來源／去留／候選／切點、完整設定索引
  tables/                  per_series、events、widths、by_source、by_length、pairs 或 blocks
summary/
  thresholds.csv           contrasts.csv             seed_stability.csv
  event_cells.csv          event_exchange.csv        original_retention.csv
  risk_by_arm.csv          normal_overlap.csv        quiet.csv
  location_by_mask.csv     capacity.csv              split_quality.csv
  paired_controls.csv      ablations.csv             layer_effects.csv
  sensitivity.csv          decisions.csv             failures.csv
```

`verified/all_pass.json` 只在所有登記批次確實通過時建立。正式開標前的 seal 必須涵蓋所有已登記模型、checkpoint、通道、兩方向、校準和未評分輸出。驗證後產生的表另記摘要，不能改寫 seal。跨階段權重 SHA 與 train／n7 包相同。若 R 未跑也交 `R_NF/status.json` 和資格原因。

|欄位群|至少要能回查的內容|
|---|---|
|共用主鍵|batch、method、model_seed、checkpoint_sha、direction、alpha、mode。逐條另有 key，事件加 event_id，警報加 mask_id、parent_id、child_id。對照另附 ref_method、ref_seed、ref_direction。免訓練方法 seed 記 NA，不能當五份資料|
|逐條與來源|T、事件數、空預測、原段與峰、雙方計數、作者及一對一 P／R／F1、零分母、最高檔、平手、來源群與兩種群體、完整失敗紀錄。保留全空和正常序列|
|互補與定位|覆蓋、標中、仍覆蓋但失峰、三臂位元格、原 A／V2 獨中追蹤、相同段各峰、N／C／K4／K4p／K_any／P、共段／過拆、單點與 2–60 點、長事件及確切合成寬度|
|風險|FP、FN、正常 FP、含事件條 FP、事件外點和分母、正常觸發和分母、八格重疊、觸發反轉、各 T 及來源最差格、NF_QUIET 的代價和實際風險|
|配對與穩定性|各臂未捨入分數、百分點差、勝平負、失敗群、刪一、重抽單位／種子／區間、逐資料種子、逐初始化、方向交互、固定檔與最高檔、全群和有事件群|
|判決|每一範圍、比較、分母、數值結果、獨立資格、可下主張、未過原因及個別缺件。N7 或 R 不可用時保留空表頭與狀態，不可補零|

### 五個新點分包

命名為 `nf_v1_<batch>_points.zip`，其中 `<batch>` 依序替換為 S10、S11、S12、CLOSE3、Q4。

- `local/<key>.npz` 依 [tri-v1 29 路清單](../tri_validation/RETURN.md) 儲存原未平滑 ViT 分數。每條另存 `fusion/<model>/<seed>/<key>.npz`，包含未平滑 d、p，若 p=d 可存單份加明確別名。N4、N7 加逐點門控／注意力權重。基準和 V2 可由 29 路加完整預測重建，毋須製造不存在的單一 V2 logit。
- `receipts.csv.gz` 逐檔記 SHA，逐陣列記名稱、dtype、shape、C 順序位元組 SHA，保留原輸出精度、禁止 pickle。所有鍵和應執行設定對回 seal。S10、S11、S12 各 576 個原分檔，CLOSE3 672、Q4 544。允許按模型或完整 key 分卷，另附總索引與每卷名單，不能把同一個 NPZ 切斷。
- CSV 皆可無損 gzip，保留浮點往返精度，NA、0、缺表與未執行分開。若多檔共用遮罩或權重，必須附可重建的索引和校驗。

## 3　打包、上傳與公開範圍

1. 只把核准檔案複製到乾淨的 `$WORK/delivery/stage/$NAME`。真實來源採白名單，公開版只放核准的群組彙總、授權說明、資格、狀態與封存證明。禁放真實逐點分數、樣本 key／內容摘要、座標、完整 seal、原始時間序列、私人路徑、可識別的小格、模型快取及帳密。檢查 code、日誌及跨表連結。受限資訊以 withheld 清單說明，原機保留完整版本。
2. 對每個核准目錄使用 [v2 打包範例第 3 節](../tri_v2/RETURN.md)，`NAME` 換本頁指定的不含副檔名包名。每包根目錄 `SHA256SUMS` 涵蓋其餘所有檔案。核對 `unzip -tq`、內外摘要、清單集合、分卷聯集與重載。CPU、訓練、N7、正式階段各用新的 GitHub pre-release，例如 `s12-nf-v1-<stage>-<實作短SHA>`，不覆蓋舊版本。
3. **完成計算就上傳 ZIP 和同名 .sha256。** 換全新目錄重新下載，與上傳前原檔逐位元比對，再驗一次內層、收據、模型重載及預測摘要，附驗證日誌。公開範圍不足時先交核准部分，另說明缺口和受限項目。原機保留完整工作目錄至複審結束。

## 4　PR #123 回報順序

- **CPU 完成**　版本、C0–C5、v2 等價性、缺件、CPU ZIP 連結。
- **模型凍結**　TRAIN／VAL／CAL 清單摘要、讀取隔離、每個初始化的選中 epoch 與權重摘要、N7 層對齊狀態及各 ZIP 連結。
- **登記與預測封存**　先公告核准範圍、實作與參數，所有預測完成後再一次公布全部 seal、筆數及 UTC。尚未開標不得列正式結果。
- **完成與回傳**　全批驗證與開標 UTC、兩個主要對照、逐種子和逐群穩定性、固定檔誤報與短事件、未見資格、未過來源、偏離及所有 ZIP 的網址、位元組數、完整 SHA-256、重新下載驗證結果。
