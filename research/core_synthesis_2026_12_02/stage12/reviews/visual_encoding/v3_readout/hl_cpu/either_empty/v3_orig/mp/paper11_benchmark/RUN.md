# 原機補測　PAPER11 完整基準

> **新增必測步驟**　完成 all 後，依 [TSB-AD 原機工作單](../tsb_ad/RUN.md)還原連續分數，核對最終區間，另交 `paper11_tsb_v1.zip` 和 `.zip.sha256`。原版 `run.py` 只產生下述原論文比較包。

[結果與範圍](README.md) · [準備版本](prepare.sh) · [補測入口](run.py) · [名冊規格](datasets.csv)

本輪只加一份固定基準報表。所有曝光過的條目照收，不要求新來源或重新登記。原始 VLM4TS 成績僅引用刊載值，不呼叫語言模型。已有的原 A、X 和 FULL 可直接引用。需要補的是已凍結神經模型在相同 492 條上的結果。所有推論、評分、打包及上傳都在原機執行。

|命令模式|硬體與輸入|輸出與時機|
|---|---|---|
|`baseline`|CPU，既有 29 路 NPZ、原機名冊和真值|重播 ORIG、X、FULL，檢查 198 列及 Table 4。可先執行，若直接跑 core 或 all 亦內含這些檢查|
|`core`|CPU，同上加已凍結 N2–N6 的五組權重|主補測，含三個基準及 N2–N6 各 5 個種子。無須等 N7 或重跑 ViT|
|`layers`|GPU，PAPER11 原有輸入和 ViT 權重|僅供 N7。獨立目錄擷取 block 3、6、9、12，逐條對原點分驗末層。不產生成績包|
|`all`|CPU，core 的全部輸入、通過核對的各層分數、N7 五組權重|完整 N0–N7 與 FULL。若層或權重未齊，先交 core，勿把缺項填零|

## 1　準備

從包含本文件的 repo 執行。主機須能讀取以下舊資產。

- `~/explore_2612/S12_AD_V12/work/R_P11/{seal.json,local/*.npz}`。亦可由[舊封存](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-ad-v12-79b3b63) 的 `ad_v1_results.zip` 取 `R_P11/seal.json`，將 `ad_v1_R_P11_points.zip` 的 `local/` 放在同目錄。非預設路徑對每個模式都加 `--ad /path/to/R_P11`。程式檢查固定 seal 及每個 NPZ 摘要，不會因相同輸入 SHA 而合併兩個 key。
- `~/explore_2612/S12_PAPER11/{inventory.csv,orig.csv}` 與 `~/vlm4ts_phase_r/` 的當初原始檔、`anomalies.csv`、`e_expand_scripts/g1_pilot_metrics.py` 及釋版評估器。沿用執行版 `real.truth("R_P11")` 解析標籤。原點分 ZIP 本身不能重建授權標註。
- 神經模型用原機 neural-v1 的 `train/`，內含 `model_registry.csv` 和 `weights/<model>/<seed>.safetensors`。沿用純合成訓練、驗證選定的權重，程式檢查 registry 和每個權重摘要。先完成相應權重凍結，再用獨立目錄推論，請勿把 PAPER11 加入 TRAIN、VAL 或 CAL。若仍在訓練，只先跑 baseline。
- 使用神經融合實驗的 Python 3.11 以上環境。基準需要 NumPy、pandas、SciPy 及原機標籤程式依賴，神經推論另需 PyTorch、safetensors。N7 取層沿用相同 CUDA、Agg、字型、FP32 及 ViT 權重。不得使用 `python -O`。

`prepare.sh` 只解開三個固定版本到全新目錄。原機若仍在跑神經訓練，不要在訓練中的 shell 覆蓋 `NF_WORK`。下列命令只給單次子程序指定環境。

```bash
set -euo pipefail
umask 077
cd "$(git rev-parse --show-toplevel)"
MP=research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp
PY="$HOME/vlm4ts_phase_r/venv/bin/python"

# 在已取回本 PR 檔案的工作樹執行。若只有基準可先省略 FROZEN_TRAIN。
# 若原機已設定 NF_WORK，以下會指向原有的模型清冊。
if [[ -n "${NF_WORK:-}" && -f "$NF_WORK/train/model_registry.csv" ]]; then
    export FROZEN_TRAIN="$NF_WORK/train"
fi
stage_log=$(mktemp)
bash "$MP/paper11_benchmark/prepare.sh" | tee "$stage_log"
P11_WORK=$(sed -n 's/^New PAPER11 workspace: //p' "$stage_log")
test -f "$P11_WORK/runner/run.py"
printf 'P11_WORK=%s\n' "$P11_WORK"
```

若在另一個 clone 執行，可建一個新的 detached worktree 取本 PR，不必切動原實驗分支。`prepare.sh` 會依需要抓取 `exec/s12-tri-v1`、`exec/s12-tri-v2`、`exec/s12-nf-v1`。實際版本釘選 `4841f6ea`、`f2f88625`、`edfcc627`。若補測前未掛入權重，設定 `FROZEN_TRAIN` 為原機已凍結的 train 目錄，執行一次 `ln -s "$(realpath "$FROZEN_TRAIN")" "$P11_WORK/train"`。程式只讀 registry 及選定的權重，不存取訓練樣本或修改模型。

## 2　執行順序

```bash
export PYTHONDONTWRITEBYTECODE=1
export NF_EU="$HOME/vlm4ts_phase_r/VLM4TS/src/evaluation/evaluation_utils.py"
export AD_EVALUATOR="$NF_EU"
export NF_MODEL="$HOME/explore_2612/S12_PAPER11/upstream/model.pt"

run_paper11_cpu() {
    NF_WORK="$P11_WORK" CUDA_VISIBLE_DEVICES='' "$PY" "$P11_WORK/runner/run.py" "$@"
}

# 有現成三組結果，這一步可跳過。也可以先用它檢查所有原機依賴。
run_paper11_cpu baseline

# 凍結 N2–N6 後
run_paper11_cpu core

# 若有 N7，另做取層。預設一個 GPU 程序，避免干擾其他工作。
NF_WORK="$P11_WORK" "$PY" "$P11_WORK/runner/run.py" layers --gpu-workers 1 --cpu-workers 4
run_paper11_cpu all
```

各評分模式使用不同輸出目錄。若中途失敗，保留失敗目錄和原機日誌，改用新目錄或先把該失敗目錄另行命名。取層可在原工作目錄繼續，完成時須通過每條收據、末層五路位元及原 29 路一致性。禁止以末層複製填補缺層。N7 受阻可單獨交付其餘方法。這份補測只跑 N2 到 N7 主模型，研究用的 drop、copy、mean 等消融維持原計畫。

## 3　比較口徑與核對

1. 固定 `R_P11` 492 個 key。核對 29 路原點分。三個基準使用原 tri_v2 的 `detect.predict`，ORIG 與 X 逐段逐峰核對神經版 N0、N1。N2–N7 沿用各自凍結版 `infer.run` 與 `nf.learned_alarms`，種子 26011–26015 分開列。每臂同一未平滑輸出產生 F 和 Bi。空預測要寫入。全批預測寫完保存摘要才讀真值。
2. 對所有方法用作者評估器核對 TP、FP、FN。每對相交區間計 1 TP，未相交警報及未被覆蓋事件分別為 FP、FN。另算一對一。原 A 單向再比對 492 條 × 3 檔歷史計數。三個基準按資料集及方向比對 [198 列](existing_counts.csv) 的計數、覆蓋與標中。失敗停止輸出成績包，先檢查版本與資料。
3. 對每個資料集、方向、種子、門檻先合計計數，計算 P、R、F1。三檔 0.1、0.01、0.001 各自報告，F1-max 在每個資料集各取最高，再對 11 組等權平均。平手保留完整清單，展示偏向較大的 α。一對一另選最佳檔。固定 0.1 查風險與短事件，嚴格兩檔並列。`seed=0` 僅標記無訓練的固定基準。
4. 相對刊載 ViT4TS 的差用原表 61.2% 與刊載各格兩種方式分列，VLM4TS 65.9% 同理，只作描述。直接成對比較對原 A F，再對同方向原 A、X、FULL，按組名排序，PCG64 種子 4218402、有放回抽 11 組共 10,000 次。報 2.5% 和 97.5% 分位數、勝平負、最差組與刪一組後最小差。這是基準集合敏感度，並非推估未見真實來源。
5. [資料規格](datasets.csv) 另對照附錄 Table 4 總點數、異常點數、單點與集體事件。差異原樣列入 `coverage.csv`，P11 歷史版本不變。若要查差異，先對版本與時間戳、重複時間、缺值、時間網格、首尾端及標籤閉區間轉換作逐檔核對。請勿以調整資料長度來追刊載分數。

## 4　打包與回傳

程式自動在 `$P11_WORK/paper11_<mode>/` 產生 `paper11_<mode>.zip` 和 `.zip.sha256`，另保留私有的 `private_predictions.jsonl` 與 `private_seal.json`。壓縮檔只收入以下彙總及校驗資料。

|檔案|用途|
|---|---|
|`coverage.csv`|11 組名冊、附錄屬性與實際差距|
|`counts.csv`|每臂、種子、資料集、方向、三檔 P／R／F1、計數、一對一、正常觸發及短峰|
|`selected.csv`|各組作者最佳檔、全部平手、該檔風險、獨立一對一最高分、刊載與同向差|
|`macro.csv`、`fixed.csv`|11 組等權 F1-max、組間母體標準差、刊載差，以及固定門檻宏平均與風險總數|
|`contrasts.csv`|對原版及兩個融合基準的直接差、配對區間、刪組、勝平負|
|`checks.json`、`SHA256SUMS`|程式、模型登記、權重、輸入與預測摘要，基準回歸及壓縮檔成員校驗|

**完成後上傳已完成模式的 ZIP 和同名 .sha256，將連結及摘要貼回 PR #123。** 若 all 已完整交付，無須再補交內容重複的 baseline 或 core。可先交 core。回報缺模型、層或版本差異。只上傳程式產生的彙總包，不要打包整個工作目錄、真值、原始輸入、逐條警報、模型權重或內部路徑。
