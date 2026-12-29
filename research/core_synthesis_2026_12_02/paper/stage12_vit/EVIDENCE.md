# Stage 12｜論文主張與證據索引

2026-12-29 版。這是實驗來源表，不是相關研究的文獻表。[ViT 章節稿 v3.9](MANUSCRIPT.md) 只採 E1–E8 與其封存子項。E9 終版已另行登記，尚未納入正文。各連結固定在審查快照，避免將之後的實驗誤植到舊表。

v3.8 的[研究貢獻與文獻對照](CONTRIBUTIONS.md)未引入新實驗。第 V-F、VI-A 節的名額上限與漏失分解直接取自 E2e 的 `dense.csv`，選峰交換取自 `peak_swap.csv`；表 IV 的多峰對照另依 E6、E6e、E6h。兩種名額不可混用。匿名表的計數不能證明不同批次的框界逐點一致。

**F1 版本。** §V-D、表 III、圖 1、圖 6 及表 D.1 的作者程式版全相交 F1 沿用 [20] 的相交對數。預印本 [1] v2 第 11 頁的命中預測框數僅供說明。[定義測例](METRIC_NOTES.md)沒有新增實驗列。E2 的 `code/events.py:bounds_info`、`code/aggregate.py:f1` 和第二批的 `post/native.py`、`post/events.py` 均分開保留全相交與最大一對一計數。

## 已有來源

|ID|核對位置|可以寫到哪裡|
|---|---|---|
|E1|[M2 評估及資源控制](https://github.com/kuo1234/time-series-research-discovery/blob/dfbbcfea71eba19f9c9da9cde0cb7df4da7ae694/research/core_synthesis_2026_12_02/stage12/autofocus_v1/HISTORY.md#L38-L55) · [多尺度讀出](https://github.com/kuo1234/time-series-research-discovery/blob/12a9a3d6187bbf328722472140374dacb7dc0895/research/core_synthesis_2026_12_02/stage12/autofocus_v1/vit_parallel2/code/readout.py)|摘要及表 II。用同引擎 B0、同張數 TTA、等權融合分開回答。U350 為 350 檔、335 個相異的清理後輸入摘要。不能稱 350 次獨立複現。|
|E2|[M2 對 N0 逐項比較](https://github.com/kuo1234/time-series-research-discovery/blob/dfbbcfea71eba19f9c9da9cde0cb7df4da7ae694/research/core_synthesis_2026_12_02/stage12/autofocus_v1/m2_n0_cpu_v1/README.md) · [CPU 封存](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-m2-n0-cpu-v1)|表 III 的 U350、Bi 固定操作點、未合併。固定操作與等點數兩表不可互換。N0 為本研究重播，不是直接抄錄文獻成績。|
|E3|[全線複審 §1](https://github.com/kuo1234/time-series-research-discovery/blob/dfbbcfea71eba19f9c9da9cde0cb7df4da7ae694/research/core_synthesis_2026_12_02/stage12/autofocus_v1/review_20261224/README.md)|U350 未平滑 M2 相對 N0 為 257 勝、91 負、2 平。已有排名增益，但兩種誤報、固定 F1 與最高 F1 方向不必相同。M3-34～38 僅作固定預算的診斷。|
|E4|[第一批終版](https://github.com/kuo1234/time-series-research-discovery/blob/876ac341751235311a834122ed1f55e8e7db4b2a/research/core_synthesis_2026_12_02/stage12/autofocus_v1/vit_parallel1_final_20261225/README.md) · [F1 勘誤](https://github.com/kuo1234/time-series-research-discovery/blob/dfbbcfea71eba19f9c9da9cde0cb7df4da7ae694/research/core_synthesis_2026_12_02/stage12/autofocus_v1/vit_parallel1_f1_20261225/README.md)|V6_FULL 停止。拆框歸因要比較 NO_SPLIT 與 FULL；既有碎片不是新切口造成。REAL F1 重抽修正 96 項，88 個區間改變；勿用先行版區間。|
|E5|[第二批終版](https://github.com/kuo1234/time-series-research-discovery/blob/12a9a3d6187bbf328722472140374dacb7dc0895/research/core_synthesis_2026_12_02/stage12/autofocus_v1/vit_parallel2/README.md) · [配對表](https://github.com/kuo1234/time-series-research-discovery/blob/12a9a3d6187bbf328722472140374dacb7dc0895/research/core_synthesis_2026_12_02/stage12/autofocus_v1/vit_parallel2/stats/paired.csv)|W2_L4 排名是探索結果；U350 原分、AP、全排名及 Bi 作者程式版全相交 F1-max 對 M2 的區間均跨零。W5Q 拒報測試不能冒充排名結果。|
|E6|[第二批四格與得失](https://github.com/kuo1234/time-series-research-discovery/blob/12a9a3d6187bbf328722472140374dacb7dc0895/research/core_synthesis_2026_12_02/stage12/autofocus_v1/vit_parallel2/stats/counts.csv) · [定位實作](https://github.com/kuo1234/time-series-research-discovery/blob/12a9a3d6187bbf328722472140374dacb7dc0895/research/core_synthesis_2026_12_02/stage12/autofocus_v1/vit_parallel2/code/localize.py)|表 IV。A→C 是主候選 W1；A→B 是換選峰；C→D 是精修後換選峰。短＋長＋正常＋重複＝槽數。單點是短事件子集，不要再加一次。|
|E7|[第二批外審](https://github.com/kuo1234/time-series-research-discovery/blob/eca5b16c34ba57c13a9fde69cd89f519b2d3f073/research/core_synthesis_2026_12_02/stage12/autofocus_v1/vit_parallel2_review_20261225/README.md)|來源集中、後兩槽與長事件損失。對已觀察結果再分群屬事後分析；不能用同一批證明新假說。|
|E8|[第二批核對與計分界線](https://github.com/kuo1234/time-series-research-discovery/blob/12a9a3d6187bbf328722472140374dacb7dc0895/research/core_synthesis_2026_12_02/stage12/autofocus_v1/vit_parallel2/REPRODUCE.md) · [共同規格](https://github.com/kuo1234/time-series-research-discovery/blob/dfbbcfea71eba19f9c9da9cde0cb7df4da7ae694/research/core_synthesis_2026_12_02/stage12/autofocus_v1/parallel_plan_20261224/PROTOCOL.md)|方法、指標與成本。第二批有異機差異、工作程序超額與部分計時缺失，不能宣稱各組耗時相同。公開數據可複算聚合，不能替代私有資料逐點重播。|

## N0 重播與樣本關係的封存依據

以下沿用 E1 的選型紀錄與 E2 的歷史輸入，只補來源、設定及資料關係。未引入新一輪成績。外部論文與程式版本另見[方法稽核](BASELINE_PROVENANCE.md)和[文獻筆記](LITERATURE_NOTES.md)。

|ID|封存位置|主張與界線|
|---|---|---|
|E1b|[E1 開發封存](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-autofocus-dev2-c309fbe4) 的 `code2/devlist2.py`、`dev2_audit.csv`、`dev2.csv`、`run350/SELECTION.md`|§V-A、附錄 A.2。只核對選型曝光。`ds=tun` 的 `share_eva` 取 WSD 17、UCR 21、UCR 45，依序為 0.9850、0.9951、0.9857。32 個一階差分、雙方向、平均絕對值定標、四捨五入至小數兩位均依執行碼。分母為單一調校檔的相異指紋數，分子按評估來源聯集取交集。篩查限特定來源。補充開發檔有篩選，Tuning48 全保留。|
|E2c|[U 預測封存](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-tsb-u-detector-v1-8ba1cea) 的 `freeze.json`、`checks.json`，[開發封存 T01](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-autofocus-dev-v1-b5736f43) 的 `autofocus_dev_v1/b0_rescore_v1/{code/prep.py,SEAL_pred.json}`，E2 的 `freeze.json`、`protocol.json`、`code/replay.py`|§IV-D、§V-J、附錄 B.1。早期全景 A 經 T01 的 N0 對應 E2 原分 `H__N0__none`。檢查 T01 預測清單與 E2 輸入摘要、評估器、權重及實作來源。可確認歷史版本，不能宣稱與原作者逐點相等。|
|E2d|上述 U 預測封存的 `overlap.csv`、`README.md` 與 E2 的 `roster.csv`|§V-A、附錄 A.2。按匿名鍵和來源交叉核對所有排除旗標。30 檔整條相符、39 檔為子段，容差為 `rtol=1e-7`、`atol=1e-9`。另有 2 檔 MSL 僅確認常數片段，仍依凍結名冊排除。相同輸入摘要、歷史旗標與 E1b 的局部指紋不共用分母。|

以下核對只讀取四個原始 ZIP。檔案路徑可替換，順序固定。[核對程式](check_provenance.py)先驗完整 SHA-256，再檢查清單與欄位。它不執行壓縮檔內的程式，亦不從未公開的波形重新產生指紋或分數。

```bash
python3 -I check_provenance.py /path/to/autofocus_dev2_c309fbe4.zip \
  /path/to/tsb_u_detector_v1.zip /path/to/autofocus_dev_v1.zip \
  /path/to/m2_n0_cpu_v1.zip
```

## 主文圖 1 至 4 及附錄 C 的依據

圖 1 只改繪 §V-I 的構造例。以下為既有封存的細項索引，未增加實驗批次。圖 5、6 與附錄 C 的來源資料另見下方 E5c、E6b、E6c。

|ID|檔案及定位|圖表與主張|
|---|---|---|
|E1a|[E1 評估封存](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-autofocus-eva350-c309fbe4) 的 `PLAN.md` §§2、5、`SELECTION.md`、`code/eng.py`、`code/af350.py`、`code/official.py`、`code/readout.py` 及[歷史摘要](https://github.com/kuo1234/time-series-research-discovery/blob/dfbbcfea71eba19f9c9da9cde0cb7df4da7ae694/research/core_synthesis_2026_12_02/stage12/autofocus_v1/HISTORY.md#L38-L64)|§IV-A 至 IV-B、§V-A、表 II、圖 2。[四個尺度對照](tables/scale_controls.csv)全取歷史摘要的 Evaluation 表。舊 B0 不入表。Tuning48 選法與重疊限制取開發紀錄，未混入開發分數。|
|E2b|E2 的 `decision.csv`、`risk.csv`、`event_summary.csv`、`README.md`|表 III、圖 3。[兩種誤報成本](tables/alarm_controls.csv)用 U350、Bi、fixed、0.1、merged=0。差為 M2 減 N0。核對 VUS_NONE、AUTHOR_F1MAX_BI、MATCH_F1MAX_BI、F1_FIXED 各自配對區間。U279 另列同批 AUTHOR_F1MAX_BI。單點反例查兩組的 one、PN 及 matched_points（alpha=K），仍屬每框一主峰。|
|E5d|第二批 `code/explore.py:curves`、`code/methods.py:updates` 和 `release2/stats.py`|§IV-C 的 W2_L4 是整條曲線的修改。§V-E 的 matched_risk 只比較三個操作點，以覆蓋率及 α 字串依序擇優。|
|E6d|第二批 `code/gpu3.py:stripe,layers_for,encode`、`maps3.py:rebuild`、`legacy.py`、`methods.py`、`localize.py:layer_scores,seed_order,refine`|§IV-C、§VII-C。第四層直接正規化後比對。P2 定名額，A、B 各自選種子。LOCK2 凍結主峰，以卷積的線性投影在合法集合內找筆畫負載最大點。|
|E6e|第二批 `README.md` W1、`stats/counts.csv` 和 `alarm/events.csv.gz`|表 IV、圖 4。[長事件保護](tables/long_protection.csv)限 CHECK2、SHIFT2 的 long。以批內匿名檔案鍵與事件鍵核對 A 和 C_lock 的新增與失去。表 IV 的真實資料格沿用[既有摘錄](tables/localization.csv)。|
|E6f|[INK01 報告](https://github.com/kuo1234/time-series-research-discovery/blob/c06b28c7b6fdb5efb11c45bd744fbf4aae8c575b/research/core_synthesis_2026_12_02/stage12/autofocus_v1/ink01/README.md) · [算子與對照](https://github.com/kuo1234/time-series-research-discovery/blob/c06b28c7b6fdb5efb11c45bd744fbf4aae8c575b/research/core_synthesis_2026_12_02/stage12/autofocus_v1/ink01/METHOD.md) · [匿名彙總](https://github.com/kuo1234/time-series-research-discovery/blob/c06b28c7b6fdb5efb11c45bd744fbf4aae8c575b/research/core_synthesis_2026_12_02/stage12/autofocus_v1/ink01/aggregate.json) · [位置差診斷](https://github.com/kuo1234/time-series-research-discovery/blob/c06b28c7b6fdb5efb11c45bd744fbf4aae8c575b/research/core_synthesis_2026_12_02/stage12/autofocus_v1/ink01/margins.json) · [隨稿表](tables/ink01_ablation.csv)|§IV-C、§VI-A 表 IV 補充、§VII-C、結論與附錄 B。第二批事後機制核對，不改原四格與停止判定。只替換固定候選的筆畫讀出，不推論上游模型或未見來源。|

圖稿核對分兩層。單用本目錄即可執行 `python3 -I check_paper_figures.py`，檢查當地摘錄、表 II 至 IV 的主要欄位及 SVG 一致性。要追溯至封存，先執行下文的 `check_tables.py` 和 `check_subgroups.py` 核對依賴的定位及來源表，再於論文目錄執行以下指令。可將歷史摘要存到工作區外，請以未使用的檔名接收。

```bash
history_file=$(mktemp)
gh api -H 'Accept: application/vnd.github.raw+json' \
  'repos/kuo1234/time-series-research-discovery/contents/research/core_synthesis_2026_12_02/stage12/autofocus_v1/HISTORY.md?ref=dfbbcfea71eba19f9c9da9cde0cb7df4da7ae694' > "$history_file"
python3 -I check_paper_figures.py --sealed "$history_file" \
  /path/to/m2_n0_cpu_v1.zip /path/to/vit_parallel2_results.zip
```

[核對程式](check_paper_figures.py)先驗收指定歷史檔及 ZIP 的完整 SHA-256。歷史檔摘要為 `ef73b909a63983e17f3c9e747e5121b291d1685bfc9c8980630d5085d8bdb86d`，與 E1 執行前清單 `SEAL.sha256` 的摘要 `c309fbe4ae51ba69e85821fef769dc676f5cb549631e9b5cddb251f742ad730e` 用途不同。另加 `--output 新目錄` 可輸出三份表與七張圖，不覆寫原稿。此流程不重跑 E1 圖像或計分，也不從已四捨五入的值估計區間。

## 附錄的封存依據

以下子編號沿用上表已封存的 E2、E4、E5、E6 及 E8。只新增資料構成、執行環境與成本的核對位置，主表的比較與判定不變。版本依序為 [M2 CPU v1](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-m2-n0-cpu-v1)、[第一批 876ac341](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-vit-parallel1-876ac341) 與[第二批 12a9a3d6](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-vit-parallel2-12a9a3d6)。下列路徑相對於各自 ZIP 根目錄。

|ID|版本與檔案|採用範圍與限制|
|---|---|---|
|E2a|M2 CPU v1 的 `protocol.json`、`code/replay.py` 中的 `align` 和 `one`、`roster.csv`、`environment.txt`|附錄 A.1、A.2、B.2。U350 比對原檔、保留列、輸入與標記。335 組按 `input_sha256` 辨識，不能改用原檔摘要 `file_sha256`。U279 依 `overlap=0` 篩選。該批清理紀錄不外推至 New472。|
|E4a|第一批 `roster.csv`、`rank_summary.csv`、`code/generate.py`、`code/mother.py`、`env.txt`、`REPRODUCE.md`、`paired.csv`、`f1_errata/paired.py`|§V-H、附錄 A.2、A.3、B.1、B.2。按切分、波形族與底圖編號辨識母波。M2、NONE 的 `files` 為輸入檔數，`eligible` 為排名有效檔數。編碼端與 N0 的裝置及精度分列。|
|E5a|第二批 `roster.csv`、`code/preflight.py`、`code/mother.py`、`code/syn.py`、`code/cal.py`、`code/open_batch.py`、`stats/ranking.csv`、`stats/paired.csv`|附錄 A 與 B.1。真實資料依 `panel` 多重歸屬計數。合成依切分、族與母波分組，CAL2 排除。M2、NONE 的 `valid` 為有效檔數。M2 對 W2_L4 原分另核 `denominator`，配對表的 `valid` 是有效重抽次數。|
|E6a|第二批 `stats/counts.csv`、`stats/paired.csv`|表 A.1、附錄 A.4。`S` 包含 `single`，`N = S + long`。`loc_S` 的 DONLY_RAW 對 DONLY_LOCK2 分母對應 `S`。Old129 與 REST150 僅作構成分析，不增列確認結果。|
|E5b|第二批 `env.json`、`code/gpu3.py` 中的 `run`、`release2/registry.py`、`cache.csv`、`stats/cost.csv`、`checks.json`、`receipts/device.csv` 及 E5 的成本說明|附錄 B.2、表 B.1。每個切分按快取鍵計一次，圖片及秒數加總，`peak_bytes` 取最大。保留 `NA_MASK_TIMER`、超額程序與異機差異。缺少完整耗時，不能比較各方法的端到端效率。|

[附錄核對程式](check_appendices.py) 不帶參數時檢查章節稿與整合稿是否同步。傳入三份 ZIP 後，先驗完整 SHA-256，再比對表 A.1、A.2、B.1 的數值欄、部分集合關係、分母與兩批配對表的差值方向。檔案無須解壓。請使用 Python 3.10 以上，在可信任的論文目錄執行。

```bash
python3 -I check_appendices.py
python3 -I check_appendices.py /path/to/m2_n0_cpu_v1.zip /path/to/vit_parallel1_results.zip /path/to/vit_parallel2_results.zip
```

此檢查不讀取私有序列。文字敘述、環境版本、清理程式與實驗判定仍須對照上表人工審讀。第 VI 節的兩張 CSV 使用下方的 `check_tables.py` 核對。

## U279 的分組分析與圖稿

以下沿用 [第二批 12a9a3d6](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-vit-parallel2-12a9a3d6) 的既有統計。問題與圖表為事後整理。子集已在原表中，沒有另切樣本、重抽區間或補算新成績。下列子編號沿用 E5、E6 及 E8 的版本與限制。

|ID|原檔與欄位|對應內容與限制|
|---|---|---|
|E5c|`stats/paired.csv`、`release2/stats.py` 的 `pairf` 與 `final`|圖 6、§VI-C。原分用 `NONE_VUS-PR`，N0 → M2 與 M2 → W2_L4 分開。作者程式版全相交 F1 取 `Bi`、`CAP240` 的 `F1_fixed` 及 `F1_max`。逐檔平均與來源等權依 §V-H 分開。|
|E6b|`roster.csv`、`stats/counts.csv`、`stats/paired.csv`|圖 5、表 V。面板限定 Old129、REST150、U279。A 和 C 取 `DONLY_RAW` 及 `DONLY_LOCK2`。`w1new`、`w1lost`、`w1delta` 只計短事件。`loc_S`、`loc_one`、`loc_long`、`loc_pair`、`loc_normal` 的分母依序為 `S`、`single`、`long`、`pairs`、`T`。|
|E6c|`stats/effects.csv` 的 `source`、`left_sum`、`right_sum`、`denominator` 及 `stats/paired.csv` 的 `valid`、`status`|§VI-C、§VII、附錄 C。只比較 A → C 的同一來源計數。分母為零仍保留來源列。來源內淨差無法識別每件事件的得失。REST150 的密集雙中即使有效重抽的區間兩端相同，仍按原表標為證據不足。|
|E6g|衍生自固定稿 `58a20cd0` 的 E6b、E6c，限 `tables/u279_counts.csv`、`u279_sources.csv`、`u279_paired.csv`|[事後敏感度摘要](SOURCE_SENSITIVITY.md)與[逐項結果](tables/u279_leave_one_source_out.csv)。以整數計數重新計算單點與密集雙中，率差為 C 減 A 的百分點。分母為零時效果欄記 `NA`。不改原始區間、驗收或主文。|

[分組配對](tables/u279_paired.csv) 的差值一律為 `candidate − reference`，比例沿用 0–1 尺度。原始排名列為 M2 減 N0，F1 列卻為 N0 減 M2。後者互換方法及點值，改用 −Δ、[−U,−L]。`archive_left`、`archive_right` 和 `archive_status` 保留原方向，因此這組 F1 的 `STABLE_DOWN` 表示 M2 較高。未將原表的最差刪群值直接取負抄入新表。`INSUFFICIENT` 不依有效重抽構成的區間改判。E2 的重播區間與 E5c 的區間不得互換。

[計數](tables/u279_counts.csv)保留原欄位，另從原名冊讀取檔案數。[來源明細](tables/u279_sources.csv)保留原表對應的來源列。從可信的論文目錄執行[核對程式](check_subgroups.py)，使用與 `check_tables.py` 相同的第二批 SHA-256。它檢查表 V、子集互斥及聯集、名額守恆、短事件得失、各來源分子與分母、配對方向，再逐位元組比對三份 CSV 與[兩張向量圖](FIGURE_PLAN.md)。加 `--output 新目錄` 可另存重建檔，無須模型與私有序列。

```bash
python3 -I check_subgroups.py /path/to/vit_parallel2_results.zip
```

[刪來源核對程式](check_source_deletions.py)僅使用論文目錄中的公開 CSV。執行 `python3 -I check_source_deletions.py` 核對 E6g，再以 `python3 -I test_source_deletions.py` 驗證逐項減法、缺列、重複列、來源互換、零分母與方向。它不重建原始抽樣序列。

## 表 IV 補充：固定候選的筆畫讀出

[ViT 版 c06b28c7](https://github.com/kuo1234/time-series-research-discovery/blob/c06b28c7b6fdb5efb11c45bd744fbf4aae8c575b/research/core_synthesis_2026_12_02/stage12/autofocus_v1/ink01/execution.json) 採第二批 Bi、α = 0.1 的固定名額。U350、CHECK2、SHIFT2 共 2,270 檔；OLD、OVER、REST 是 U350 的分組，U279 = OLD + REST，不重複計檔。原機按檔核對 426,001 張 60 點視窗的有序圖像摘要，另用正標記連通段重建事件，核對 602 個彙總欄位。`event_set_diff_vs_dual` 是逐檔命中事件對稱差大小的總和；`position_diff_vs_dual` 計算座標不同的槽，分母為 `movable`。得失均對同一種子的原位計算。隨機位移只列 20 回短事件命中均值。

- [補充包與 SHA-256](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-vit-ink01-c06b28c7)：`eb768eb6de93eeba43676a41f866d88b760ab1224e97233785415ad971603220`。`aggregate.json`：`17bde01562857922cfcf7ca7e645e2c0c3955277b38110e5700447b417ff4030`。
- 稿件端執行 `python3 -I check_ink01.py`，核對隨稿 CSV 與既有定位、長事件得失和表 IV。另可在上述固定 ViT 版本的 `ink01` 目錄執行 `python3 -I verify.py --zip /path/to/ink01_results.zip --parent ../vit_parallel2/stats/counts.csv`，核對彙總、附件與原批對照。公開資料不含逐檔集合、座標或圖像，無法僅靠這些檔案重算原始命中。

## v3.6　控制條件與完整配對表

|ID|固定來源|使用位置及限制|
|---|---|---|
|E2e|[E2 CPU 封存](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-m2-n0-cpu-v1) 的 `protocol.json`、`decision.json`、`decision.csv`、`direct_pairs.csv`、`alarms.csv.gz`、`dense.csv`、`peak_swap.csv`、`code/replay.py`、`code/finish.py`|§V-A、B、D、F、H 及 §VI-A，附錄 D.1、D.2。[F1 表](tables/f1_controls.csv)取來源等權、M2 減 N0、未合併、固定 0.1 及來源擇優。Bi 為預列比較，CAP240 為診斷。[交換主峰](tables/peak_controls.csv)取 Bi、0.1、所有來源、短事件，`method` 決定框，`peak_source` 決定原分。上限僅依真值計算。|
|E2f|沿用 E2e。[表 D.2 四列](tables/peak_controls.csv)及[差值分解](tables/peak_decomposition.csv)，執行 `python3 -IB check_peak_decomposition.py`|v3.9 §VI-A、§VII-A、附錄 D.2。Bi、α = 0.1、同檔、每框一點。以同批對角的淨差分解上限及差距，再交換次序核算兩條路徑。只作事後計數，未新增實驗、顯著性檢定或事件身分歸因。|
|E6h|[第二批終版](https://github.com/kuo1234/time-series-research-discovery/tree/12a9a3d6187bbf328722472140374dacb7dc0895/research/core_synthesis_2026_12_02/stage12/autofocus_v1/vit_parallel2) 的 `stats/paired.csv`、`stats/counts.csv` 與封存包的 `plan/RETURN.md`|§V-A、§VI-A、B 及附錄 D.3。[定位配對](tables/position_controls.csv)取 U350 的 `loc_S`、`loc_one`、`loc_pair`、`loc_normal`，按右減左計差。短率區間由原比例轉百分點，正常峰取計數差 `delta_num`。只有 A → C 是原定定位主比較。Other327 的短命中率差下界為零。|

- **E1、E1a。** §IV-A、B 的繪圖與讀出取 `run350/` 的 `run.sh`、`code/eng.py:raster`、`code/af350.py:encode`、`code/official.py:build,check,judge`、`code/readout.py:mx`。`official.py` 在清單中的 SHA-256 為 `e18c8df52059e19c417f47f150fa386b0c27a643e08ee07fcb98a3ae4a07123b`。正式入口是 `M2`，`DEEP=False`。`AF`、`AF_equal` 做中位數截斷，`B0`、`TTA`、`LEN` 直接取單一尺度曲線。表 II 後的來源等權及檔長分組均值沿用 E1 歷史摘要。
- **E4、E5、E5a、E5b。** §VI-B 拆框兩臂見第一批 `code/pipeline.py` 和 `code/methods.py`。拒報條件見第二批 `code/cal.py`、`code/predict.py:reject`、`stats/reject_by_source.csv`。第二批原生入口見 `post/native.py`。§VI-C 與附錄 A 的分組界線取[第一批外審 §1](https://github.com/kuo1234/time-series-research-discovery/blob/dfbbcfea71eba19f9c9da9cde0cb7df4da7ae694/research/core_synthesis_2026_12_02/stage12/autofocus_v1/vit_parallel1_review_20261225/README.md)，另以第二批 `roster.csv` 及 `cache.csv` 的 REAL 匿名鍵與 T 核對。舊旗標、整檔長度及事件長度分開解讀。
- **E6f。** §VI-A、C 的長命中得失取 `ink01_ablation.csv` 中 DUAL 相對同一種子 RAW 的 `gained_long`、`lost_long`。此項只核對已公開封存的得失。#7 留言的私有雙中交集未納入正文。

在本目錄依序執行。第一項核對隨稿三表、方向及名額，第二項另驗兩份原始 ZIP 摘要、摘錄和分組。它由 E2 的 `events_per_alarm` 加總逐框相交數，核對 TP、FP、FN 與一對一計數關係，再按來源彙總固定門檻及擇優值，比對表 D.1 各列的兩側原值。兩者均不重抽、不執行 ZIP 內程式。新增附錄沿用原批的分類，未開新檢定。

```bash
python3 -I check_paired_controls.py
python3 -I check_paired_controls.py --sealed /path/to/m2_n0_cpu_v1.zip /path/to/vit_parallel2_results.zip
```

## E9　第三批終版已交付，未納入 v3.8

[事前計畫](https://github.com/kuo1234/time-series-research-discovery/blob/dfbbcfea71eba19f9c9da9cde0cb7df4da7ae694/research/core_synthesis_2026_12_02/stage12/autofocus_v1/vit_parallel3_plan_20261225/README.md) · [驗收規格](https://github.com/kuo1234/time-series-research-discovery/blob/dfbbcfea71eba19f9c9da9cde0cb7df4da7ae694/research/core_synthesis_2026_12_02/stage12/autofocus_v1/vit_parallel3_plan_20261225/RETURN.md) · [短版證據表與來源](E9_EVIDENCE.md) · [離線核對程式](check_e9.py)

終版 2c7b9c88 已封存及發布，獨立外審 6e142e78 已完成。R1 對 M2 未通過首關，後續對 W2_L4、N0 的順序檢定未啟動。L1 僅保留提案，H 僅驗介面。維持 M2-P0。外審的來源內置換及共同名額對照另列為事後診斷。此項登記不擴充 v3.8 的正文證據範圍。

## 事後補查候選｜尚未納入 v3.8

[分工](https://github.com/kuo1234/time-series-research-discovery/pull/131#issuecomment-8094874913) · [固定提交 b170cbcf](https://github.com/kuo1234/time-series-research-discovery/commit/b170cbcf8887682b0274fdba8a09c78f3fb43781) · [發行包與外部摘要](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-vit-controls-b170cbcf) · [審查附記及阻塞項](CONTROLS_AUDIT.md) · [標準庫核對程式](check_controls.py)

- **READOUT01.1（沿用 E1）**　[均值與對比](https://github.com/kuo1234/time-series-research-discovery/blob/b170cbcf8887682b0274fdba8a09c78f3fb43781/research/core_synthesis_2026_12_02/stage12/autofocus_v1/readout01/summary.json)可重算兩面板 14 項點估計，來源重抽區間僅有原機摘要。U350 均 KEEP 的逐刪最低差在 README 和 JSON 間不一致，等候原機釐清，暫停引用該欄。封存 `readout01_results.zip` 的 SHA-256 為 `72b5cebc7028705849e62111ccbf552e8d00b164d768c8074a6edf9ccd3a776a`。
- **CAPACITY01（沿用 E6）**　[容量彙總](https://github.com/kuo1234/time-series-research-discovery/blob/b170cbcf8887682b0274fdba8a09c78f3fb43781/research/core_synthesis_2026_12_02/stage12/autofocus_v1/capacity01/aggregate.json)的分母、計數差與[既有附記](CAPACITY_AUDIT.md)界限相容。完整邊與選點見證留在原機，無法由此包獨立求解全部上限。封存 `capacity01_results.zip` 的 SHA-256 為 `213aa8c004f06214b552e7f8ac6c064f254f20066d07043971ea609a072a41b5`。

這兩項登記保留原始批次與比較條件，不另編為已准入結果。U279 是 U350 的子集，原表、主檢定及停止判定維持原狀。

### 後續狀態｜READOUT01.1 勘誤與 CAPACITY01 待驗項

上列為封存時紀錄。[初審](https://github.com/kuo1234/time-series-research-discovery/pull/131#issuecomment-8095190090)後，[原機回覆](https://github.com/kuo1234/time-series-research-discovery/pull/131#issuecomment-8095273712)確認 88 次逐來源剔除的四個最小值與原摘要相符，並在 [4bbdf209 更正面板文字](https://github.com/kuo1234/time-series-research-discovery/blob/4bbdf20922210dba7db5bc8219139b00df07ba6b/research/core_synthesis_2026_12_02/stage12/autofocus_v1/readout01/README.md#L28-L35)。[審查附記 §7](CONTROLS_AUDIT.md)已逐欄核對 `b170cbcf` 的 `pp.both_keep[3]` 及 `pp.both_clip[3]` 與勘誤表。依均 KEEP、均 CLIP 順序，U350 為 +1.470、+2.103，U279 為 +1.434、+1.819 個百分點。原 U350 均 KEEP 的文字疑義結清。原包、14 個點估計、區間及判定不變。私有逐刪及重抽未由公開資料重算。

CAPACITY01 的兩個 16 件差額仍待[同保短長事件與重播補查](CONTROLS_CPU_PLAN.md)。CAPACITY02 證書在原機驗收中，本次不登錄為完成結果。兩項均未升入主稿。

### CAPACITY02 交付後｜取代上段待驗狀態，保留原始登記

[任務與原機回覆](https://github.com/kuo1234/time-series-research-discovery/pull/131#issuecomment-8097613851) · [固定提交 7c1801a0](https://github.com/kuo1234/time-series-research-discovery/commit/7c1801a01a87a5b17fd91d939393cd02b5726c8f) · [兩包及外部 SHA-256](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-vit-capacity02-7c1801a0) · [獨立審查與待補項](CAPACITY02_REVIEW.md) · [核對程式](check_capacity02.py)

- **CAPACITY02（E6 事後容量診斷）**　`capacity_e6_cpu_v1.zip` 的 SHA-256 為 `417bc2b83ee6485930f9327b24eb4d85f81dc4949f1d93deabbfb88b26c3c457`。固定原合法槽與真值下，D 已中短長件逐件保留，U350 短件 449→465、長件維持 619，U279 短件 419→435、長件維持 572。相同 16 件包含 B 獨有 4 件與兩臂皆未中 12 件。公開 E6 可構造四槽回退和條件式上限，原機另報僅移動 16 個正常槽的完整解。AC_ALL 有一檔缺額 1。未公開完整圖、選點與割，不能稱為盲選成績或公開逐點重播。
- **READOUT01.1（E1 勘誤收據）**　同包 `readout_loo.csv` 的四列原機最低值均與先前固定欄位相差小於 $10^{-11}$ 個百分點，88 次逐刪有原機收據。逐來源明細與重抽未公開。維持原包和勘誤並引。
- **WHITE01.1（合成 DEV4 限定診斷）**　`white01_dev_v1.zip` 的 SHA-256 為 `ec6b27b7a308201aad0f0698cc7c854e2c937bf0f81da45696b0e06c98f21538`。七組均值、18 項差與逐刪方向見審查 §6。W3−W4 的 VUS-PR 與 AP 差均負，W4 僅一套抽樣，中心與協方差一起變動。限已曝光合成資料快算，與 E6 分開登記。

本次僅登記研究附記。原表、主稿 v3.8、主檢定與停止條件不變。

### BDT01 交付後｜E6 已曝光資料的事後盲選

[交付留言](https://github.com/kuo1234/time-series-research-discovery/pull/131#issuecomment-8098536247) · [固定提交 a0103dc6](https://github.com/kuo1234/time-series-research-discovery/commit/a0103dc62cebaeded924d08c207e8677ae72696b) · [發布包](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-vit-bdt01-a0103dc6) · [審查](BDT01_REVIEW.md) · [核對程式](check_bdt01.py)

- `bdt01_blind_v1.zip` 的 SHA-256 為 `6ba13533f9f47c3462a3206365b5d72207ef3136d85eafaa2069b95790efc7f5`。依封存主臂 P 的原機逐件彙總，U350 短 449、長 619，U279 短 419、長 572。相對 D 短長皆零損零增，B 獨有找回 0/4，指定新增 0/12，未同保聯集。U279 為同一預測的子集。CAPACITY02 上限不列為盲選成績。
- P 不替換 D。R-POS、R-ALT 的 `unpermutable` 欄已由下列 BDT01.1 更正。公開資料無法重播 P 的逐件座標。審查 §5 的事後推導、其他消融與隨機對照均不升入主稿，未作未見資料確認。

### BDT01.1 勘誤與 MIX10 平行開發｜不列入主比較

[原機回覆](https://github.com/kuo1234/time-series-research-discovery/pull/131#issuecomment-8098929387) · [固定版 9347106c](https://github.com/kuo1234/time-series-research-discovery/commit/9347106c2a43f920619a716b0598f762bfb3f703) · [發布包](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-vit-mix10-9347106c) · [獨立核對](mix10/audit_public.py)

- **BDT01.1**　`bdt01_erratum_v1.zip` SHA-256 為 `740868a516dcbf1b4760f97df023af31f67778384e47018ec4f6e5897d825f42`。取代舊包隨機表 R-POS、R-ALT 的 `unpermutable`。U350 為 960、955，U279 為 843、839。與原封存 600 列逐格核對，僅該欄 400 格更動。舊包及其核對器仍保留作歷史重現，研究判定不變。
- **MIX10 原機**　`mix10_v1.zip` SHA-256 為 `48e136b812aae0e347ba97d722d69842b6d3935f067c33601c99f02783232b3c`。E6 已曝光 10 檔、8 來源，沒有單點。兩輪共 166 列可核公開算術。固定同檔 K 共 184 點，D 短 / 長 37 / 28，第二輪 GAIN 39 / 28、TWO 40 / 29。原機均報舊短長零損、正常中心 63。第二輪看過第一輪，TWO 為探索。原機只保舊錨最多換 10 點，原封存未含補洞上限。[後續原機回覆](https://github.com/kuo1234/time-series-research-discovery/pull/131#issuecomment-8099469800)已提供容量彙總。依[交接清單](mix10/REAL_CPU_HANDOFF.md)完成[真實資料重播與事後反證](mix10/real_cpu/README.md)，僅供開發，不升入主表。
- **MIX10 雲端**　[規則](mix10/PLAN.md) · [預測封存](mix10/results/sealed.json) · [研究附記](mix10/README.md) · [數表](mix10/TABLES.md)。另建十題視覺分數與幾何代理，固定 K 共 147 點。只用於反證、實作核對和選擇後續原機測試。與原機實測、未見確認及論文主表分開。

## v3.9 研究附記，排除於論文成績之外

- [基準查核](benchmark_20261229/README.md)及[固定版本與 SHA-256](benchmark_20261229/sources.csv)以 2026-12-28 的 TSB-AD 發行快照與已封存的 NIGHT14、16、20、21 為準。[870 檔分組](benchmark_20261229/all_panels.csv)優先列出原機全量，再列 Full822 與 U350。NIGHT16.1 的排序值可重建檔均，來源區間取原機配對表。NIGHT20 的正常及長件降分按查詢計數。350 檔外部對照仍缺本地對外部的逐檔配對核驗。僅正文 [42]–[48] 的協議和技術說明採自該次查核。不得用外部均值或 J14 更換主表、推定官方名次或引用為未見結果。
- [研究路線](ROADMAP_v3.9.md)將後續排名、固定警報及有限修正分開。NIGHT22 與 REL7 待回報。未收案、停線、資料不足三者均不能填成零。正文表格仍限 E1–E8 與子項。

## 等待證據，不放入摘要或主表

- **E10｜下游判讀。** [交接草案](https://github.com/kuo1234/time-series-research-discovery/blob/6a26be9c/research/core_synthesis_2026_12_02/stage12/vit_vlm/HANDOFF_v2.0-draft.md) · [VLM 審查線](https://github.com/kuo1234/time-series-research-discovery/pull/129)。若日後寫聯合實驗，先對齊候選版本、可見範圍、回退規則、呼叫預算與同題配對。以真值求得的幾何上限只能放在分析章。

## 表格重建

|已發布來源|本稿採用的欄位|
|---|---|
|[第一批 ZIP](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-vit-parallel1-876ac341)|`rank_summary.csv`，核對跨批共用 M2 面板。第一批 F1 以終版 `paired.csv` 為準。|
|[第二批 ZIP](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-vit-parallel2-12a9a3d6)|`stats/ranking.csv`、`stats/paired.csv`、`stats/counts.csv`。輸出 [配對摘要](tables/paired.csv) 與 [四格計數](tables/localization.csv)。|

從可信任的文件目錄執行，兩個參數依序指向第一、二批 ZIP，不須解壓：

```bash
python3 -I check_tables.py /path/to/vit_parallel1_results.zip /path/to/vit_parallel2_results.zip
```

程式內釘選兩份完整 SHA-256。預設唯讀比對；加 `--output 新目錄` 另產生兩張 CSV，不會覆寫舊表。`candidate − reference` 是差值方向。`files` 是切分內的檔案數。排名的成對有效檔數與 `loc_S` 的短事件分母見第二批原表 `denominator`，不能直接代入 `files`。`paired.csv` 數值沿用 0–1 尺度，轉百分點要乘 100。`source_status` 為原統計表的單項標記，不是方法晉級判定。

**範圍限制：** 上述程式擷取與核對彙總表，不會重新編碼圖像、重抽私有群組或重跑官方評分。表 II 的早期 TTA、等權等資料和表 III 的警報計數取自 E1、E2，並非由兩份並行 ZIP 新計算。各批的重抽種子和比較集合不同，禁止把某次的點估計、另一次的區間拼成一列。
