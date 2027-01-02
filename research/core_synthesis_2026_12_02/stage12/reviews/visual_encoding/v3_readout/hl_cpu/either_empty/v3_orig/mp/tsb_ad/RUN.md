# 原機 CPU 工作單與交付

[測試要求](README.md) · [規格](protocol.json) · [參考函式](tsb_score.py) · [原機測例](lab_check.py)

**所有計算由原機執行。** 建議先交 PAPER11，再交五批合成。兩者都只需重播已凍結輸出，有快取時不用再訓練或跑 ViT。這份補測需要原始輸入取窗、真值、偵測曲線、最終警報。只有彙總 CSV 或 [R1 統計訂正包](../neural_fusion/review/AUDIT.md) 不夠。R1 可獨立完成，請勿覆寫它。

## 1　校驗評估器

在 PR 工作樹根目錄執行。使用原機現有 Python 環境，需 NumPy 1.x、SciPy、scikit-learn、statsmodels、matplotlib 和原驅動依賴。用獨立目錄掛入指定上游版本。下段只做評估器測例。批次讀取、彙總及交付要由原機按第 2–4 節接入原流程。

~~~bash
set -euo pipefail
umask 077
MP=research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp
TSB_SPEC=$(realpath "$MP/tsb_ad")
TSB_WORK=$(mktemp -d "$HOME/s12-tsb.XXXXXXXX")
TSB_SRC="$TSB_WORK/upstream"
PY="$HOME/vlm4ts_phase_r/venv/bin/python"
rev=2d7471eb05d94061bdb5ffbbc38741201124e9e9
git init -q "$TSB_SRC"
git -C "$TSB_SRC" remote add origin https://github.com/TheDatumOrg/TSB-AD.git
git -C "$TSB_SRC" fetch --depth=1 --no-tags origin "$rev"
git -C "$TSB_SRC" checkout -q --detach FETCH_HEAD
test "$(git -C "$TSB_SRC" rev-parse HEAD)" = "$rev"
(cd "$TSB_SRC" && sha256sum -c "$TSB_SPEC/upstream.sha256")
export PYTHONPATH="$TSB_SRC:$TSB_SPEC${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES='' MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" "$TSB_SPEC/lab_check.py" -v
~~~

記錄上游 SHA、[來源檔摘要](upstream.sha256)、Python 與依賴版本、測例結果。測例直接對照兩個上游入口，含單點、密集、首尾、空警報、全正常、全異常和拒收錯誤輸入。空預測可能觸發上游精確率警告，保留日誌。正式計分若使用加速版，先在同一批固定測例及各組按 key 排序的首條合格序列和官方版逐欄核對，NA 完全一致，有限值絕對差 ≤ 1e−12。未通過就使用原版。

## 2　只讀取原檔，還原曲線與遮罩

### PAPER11

- 沿用 [all 原機環境與名冊](../paper11_benchmark/RUN.md)，校驗 [all 包和程式摘要](../paper11_benchmark/review/AUDIT.md)。保存的 `$P11_WORK/paper11_all/private_predictions.jsonl` 每列是 `[key, decisions]`，每筆決策為 `[method, seed, direction, alpha, segments]`。每段是 `[a,b,peak]`。核對 [protocol.json](protocol.json) 中的預測摘要。缺私有預測檔時在新目錄用原版 all 還原，同一摘要通過才使用。
- 用 [run.py](../paper11_benchmark/run.py) 的 `roster`、`load_points` 讀 R_P11 的 29 路，`layers` 讀 `$P11_WORK/paper_layers`，`models_for("all", info)` 載凍結權重。原版只封存區間與峰。若沒有連續分數快取，照 `predict` 的 `infer.run` 在 CPU 重播 d、p，N7 需要第 3、6、9、12 層。若缺層先報缺口，只標受影響的 N7 為未完成，禁止末層代填。
- 在相同驅動環境以 `real.rows("R_P11")` 取 x、核對 `input_sha256` 和 T，以 `real.truth("R_P11")[key]["y"]` 取得 y。真值字典只載一次。所有逐條資料留原機。

### S10–S12、CLOSE3、Q4

- 用 [正式發行包](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-nf-v1-results-9423e4f) 或原工作目錄。`nf_v1_results.zip` 含名冊、seal、`predictions/alarms.csv.gz` 和 `fusion_index.csv.gz`。各批 `nf_v1_<batch>_points.zip` 提供 `local/<key>.npz` 與 `fusion/<model>/<seed>/<key>.npz`。核對收據及索引摘要，只讀已存 d、p。已含 N7 輸出，無須重新取層。
- 在 [9423e4f9](https://github.com/kuo1234/time-series-research-discovery/commit/9423e4f96259301e04bf82914169358f86e7b85b) 原機環境用 `nf_cohorts.inputs(batch)` 重建 x，逐條核對名冊與輸入摘要。用 `nf_cohorts.truth(batch)` 的 `events` 按 `[a,b)` 還原 y，核對 `tables/truth_events.csv.gz`。先依名冊和模型清冊建全設定，再左接警報，沒列的已驗證設定為空。不可把缺模型當空預測。
- 從 `alarms.csv.gz` 按 `batch,key,method,model_seed,direction,alpha` 取原始模式。保留基準的字串 `"NA"`，讀 CSV 時設 `keep_default_na=False`，輸出統一轉固定模型 `seed=0`。V2 取 `method=V2`。不得另併 `v2_alarms.csv.gz`、PICK、QUIET 或同段換峰的記錄。

### 共同核對

用原版 `nf.free_scores(pts, direction)[method]` 取 N0、N1 的 H、loc。神經臂用 `nf.smooth(np.asarray(d, dtype=np.float64), direction)` 取 H。以 `nf.alarms_from` 或 `nf.learned_alarms` 對照原三檔逐段逐峰，V2 以原版 FULL 或已驗封存對照。校驗 `0 ≤ a ≤ peak < b ≤ T`、排序、最大連通段和各檔原制 TP／FP／FN。先核完所有預測再評分。缺輸入、名冊或重播不合，該批標 `INCOMPLETE`，保留錯誤紀錄。

## 3　接入逐條評分

下列片段放在原機評分階段。每個 key 只取一次 w，每組方法、種子、方向只呼叫一次 `score_series`。它是逐條參考函式，沒有更動已封存的原版 runner。

~~~python
import numpy as np
from tsb_score import SPEC, score_series, window_for

w = window_for(x)
# settings yields one checked detector curve (None for FULL) and the
# three complete lists of (start, end, peak), including empty lists.
for method, seed, direction, H, segments in settings:
    masks = {}
    for alpha in SPEC["fixed_alphas"]:
        pred = np.zeros(len(y), dtype=np.int64)
        for a, b, peak in segments[alpha]:
            pred[a:b] = 1
        masks[alpha] = pred
    for row in score_series(method, y, w, H, masks):
        write_private(batch, key, source, method, seed, direction, w, row)
~~~

`settings` 和 `write_private` 是原機讀取與寫檔介面。每組設定留 33 筆，包含 4 項排序、5 項真值選檔和 3 × 8 項固定檔，NA 仍留鍵。FULL 的前九筆為 `NO_CURVE`。官方固定檔入口只用分數向量核對長度，FULL 在該次呼叫使用等長佔位向量，測例會比對另一向量的結果。每條另記 `T, n_positive, y_at_start, y_at_end, constant_curve`，逐檔記 `n_predicted, empty_alarm`。沿用[評分及成對比較規格](README.md)，先核鍵與母數再產生彙總。可按批次和 key 分片續跑，不得因耗時僅交高分方法。

## 4　完成後請打包、上傳 ZIP 並回報 PR #123

分成 `paper11_tsb_v1.zip` 和 `nf_v1_tsb_v1.zip`，各附 `.zip.sha256`。允許先交完成的批次。每包有下列檔案，含 NA 與失敗說明。

|檔案|最少內容|
|---|---|
|`README.md`、`protocol.json`、`checks.json`、`code/`|版本、指令、依賴、上游及輸入摘要、名冊與預測核對、原機測例、例外、耗時、實際使用的接入與彙總程式、與規格差異|
|`coverage.csv`、`errors.csv`|每組原條數、雙類、純正常、全異常、首尾狀態、w 分布、常數曲線、空警報、全漏、各欄缺值原因、解析或執行失敗數。無錯也交表頭|
|`by_group.csv`、`macro.csv`|`scope,source,method,seed,direction,mode,alpha,metric,n_total,n_eligible,n_valid,value`。宏平均另列群數、等群和等條兩列，分數 0–1。三種模式分列，無 α 留 NA|
|`contrasts.csv`、`stability.csv`|每項的比較雙方、方向、模式、α、共同母數、配對差（百分點）、指定指標的群區間及 S 成對區間、勝平負、最差群、刪一、種子反轉|
|`risk_and_peaks.csv`|同檔作者計數、FP／FN、正常點分母與誤標點、純正常觸發、單點及 2–60 點事件母數／覆蓋／標中。既有彙總可核對後引用，另註明相同區間換峰是否保持遮罩|
|`per_series.csv.gz`|僅合成包公開逐條長表，含 key、pair／block、w、曲線與遮罩摘要、狀態和原始分數。PAPER11 只在原機留存此表，公開包給整檔 SHA-256|
|`SHA256SUMS`|包內所有交付檔案的摘要，清單本身除外|

嚴禁把原始輸入、真實逐條資料或警報、真值、權重、私人路徑和整個工作目錄放入公開包。用獨立 staging 目錄，沿用 [原機打包與校驗](../neural_fusion/RETURN.md)。例如已有 `9423e4f9` 驅動時，設定 `NF_DRIVER` 為該版 `neural_fusion/driver`，將兩份審過的公開內容各自放在 `$TSB_WORK/public/<name>/`。

~~~bash
for name in paper11_tsb_v1 nf_v1_tsb_v1; do
    "$PY" "$NF_DRIVER/nf_export.py" pack "$name" "$TSB_WORK/public/$name" "$TSB_WORK/out"
done
~~~

上傳新 pre-release，核驗發布資產摘要，留言附兩個 ZIP 連結和完整 SHA-256。先報 N0、N1 與神經臂的雙向 VUS-PR／AP，再報包含 FULL 的雙向固定 0.1 結果、單向對照、純正常風險與短事件得失。列出任何缺群、缺種子及例外。成績只代表這次測到的資料。
