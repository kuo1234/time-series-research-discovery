# I94 第二階段評估契約

第二階段從 Draft PR #95 的 `547f3e9` 接手，沿用第一階段的 synthetic fixture、時間投影、tie-aware AP 與 frozen ViT4TS。DEV 為探索性比較，使用既有 30 個基底（AR2、SEAS、RWS 各 10）。SMOKE 只用於執行與數值平價檢查，CONFIRM 在有候選且完成獨立審查前保持封存。

## 比較範圍

- **數值基線**覆蓋 DEV CORE（68 條件／基底）與 LITE（48 條件／基底）。比較以固定 `knn_ens`、`knn3_ens`、`num_ens` 為主，另列固定 `knn1_m4` 的局部 AP 與長事件 guard 取捨。依事件長度選 kNN 視窗只作診斷，無推論契約。
- **不 encode 的幾何**覆蓋 4 種弱事件、7 種強事件、SAME/FAR 與 21 種映射。由 WS 擬合映射，將同一組參數套到 WS、W、S。弱與強事件位移均為逐點反事實差的最大畫布高度。強事件突出度以遠離兩個事件的區域為對照，另計邊界占比、越界率、正常帶寬、座標漂移。RS 額外回報事件視窗被信任與乾淨視窗被排除的比例。
- **ViT4TS DEV**覆蓋 4 種弱事件、`BUMP64_a3`／`SHIFT128_a3`、SAME/NEAR 的完整交叉條件，連同配對 W/S、N0/N1、BEN_LVL/BEN_AMP。用 OWN、D1_SAFE、TRIM 作基線，RS_SOFT（ρ=2）與 ASINH（a=0.5）作幾何選入的候選。兩個視覺比對臂為 M0 FIXED 和 OEWK，RS_SOFT 另測其可信視窗版 M0g/OEWKg。M0g 保留當前 query 視窗於記憶，OEWKg 仍排除視窗重疊，可信不重疊參考不足時回退 OEWK。FIX0 只在 WS 評估，以 W-only 的線性 detrend 與 min/max 固定映射，其 S-only 對照及 FAR 門檻沿用同臂 OWN。
- **共同評估**在完全相同的 `(base, condition)` 比較數值與視覺方法。每個基底與方法的閾值從其他 29 個基底的 N0/N1（58 條、83,520 點）取得，目標 FAR 為 1%、2%、5%，告警使用嚴格大於閾值。回報 N0/N1、BEN_LVL/BEN_AMP 的實測 FAR 與每千點告警 episodes，連同 WS 的容許 ±8 點事件召回與事件內點覆蓋率。不同方法的同名目 FAR 需搭配實測 FAR 解讀。
- **比較統計**先逐條件配對，再在基底內平均，最後以 30 個基底做 2,000 次配對 percentile bootstrap。事件類型、相對位置與 generator 分層保留。閾值型指標的區間以已擬合閾值為條件。主指標為長強事件共存時的 weak local AP、halo AP 及 WS−W 差；guard 包含 strong masked/local AP、WS−S、召回、覆蓋與誤報。全序列 point AP 及 TSB-AD VUS-PR 一起報告。

若視覺臂有局部優勢，需同時對照其 W-only 成績、候選相對 D1_SAFE 的 WS−W 差、強事件 guard、實測正常／benign FAR，以及固定數值基線。只在可提出具體增量且 guard 取捨可接受時，才凍結候選並開啟 CONFIRM。另依 DEV 至高 weak local AP 選擇一個部署型候選做 Yahoo/NAB 診斷，目的是檢查取捨在已曝光資料的表現。切片與 Yahoo/NAB 結果均為探索性。

## 重跑方式

在 `research/i94_weak_anomaly_rescue_2026_11_27/` 執行。使用 `kuo` 既有的 `vlm4ts_phase_r` venv 和權重。

```sh
source "$HOME/vlm4ts_phase_r/venv/bin/activate"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/phase1/eval_fixture:$PWD/phase2_wip/reference_coordinates"
RUN=$(mktemp -d "$HOME/i94_phase2.XXXXXX")
SRC="$HOME/vlm4ts_phase_r/VLM4TS/src"
WEIGHTS="$HOME/.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
NUM=phase2_wip/cross_layer_diag

python -m pytest -q phase1/eval_fixture/test_i94_eval.py phase2_wip/reference_coordinates/test_i94_rctr.py
python phase2_wip/tail_preserving/tp_geometry.py "$RUN/geometry_dev.csv" 6 --reference
python "$NUM/p2x_numeric_run.py" DEV "$RUN/numeric_dev" LITE
python "$NUM/p2x_numeric_run.py" DEV "$RUN/numeric_core" CORE
python "$NUM/p2x_score_eval.py" "$RUN/numeric_lite_eval.csv.gz" "$RUN/numeric_dev"
python "$NUM/p2x_score_eval.py" "$RUN/numeric_core_eval.csv.gz" "$RUN/numeric_core"
python phase2/run_dev_vit.py "$SRC" "$WEIGHTS" "$RUN/vit_dev_baselines" --device-score --modes OWN D1_SAFE TRIM
python phase2/run_dev_vit.py "$SRC" "$WEIGHTS" "$RUN/vit_dev_candidates" --device-score --modes RS_SOFT ASINH_a0.5 FIX0
python "$NUM/p2x_score_eval.py" "$RUN/vit_eval.csv.gz" "$RUN/vit_dev_baselines" "$RUN/vit_dev_candidates"
python phase2/summarize_dev.py "$RUN/numeric_core_eval.csv.gz" "$RUN/dev_summary.csv.gz" --vision "$RUN/vit_eval.csv.gz"
python phase2/verify_real_archive.py --repo ../.. --output "$RUN/real_archive_audit.json"
python phase2/trust_stress.py "$RUN/trust_stress.csv"
python phase2/run_real_candidate.py "$RUN/real_rs_soft_oewkg" --repo ../.. --mode RS_SOFT --arm OEWKg --natural all
```

CUDA 分數路徑保留原有 harmonic、插值與 stitch，在正式評估前以相同 tokens 驗證 CPU/CUDA 分數差。每個 base 的分數 NPZ 以 SHA-256 納入 run manifest，讀回時核對全部 base、條件、方法、標籤與 manifest。沿用既有輸出資料夾重跑時會先核對來源與程式雜湊。
