# OFFICIAL_REPRODUCTION_AUDIT

## 1. 版本、資料與授權

- 官方程式：https://github.com/kimanki/CANDI，commit `28c9679e503832f59e351208cde63657fcb51cad`（Initial commit，2026-03-23）。這和舊專案 pin 的版本相同。repo 內附 MIT LICENSE。
- 資料：repo 內附 `data/ServerMachineDataset/preprocessed/machine-{1-7,1-8,2-1,2-4,3-2}_{train,test,test_label}.pkl`，以及每台機器與 SWaT 的 `results/<m>/MLP/checkpoint_best.pth`。sha256 見 `results/data_manifest.json`。
- SWaT：有 checkpoint，但沒有資料。資料要向 iTrust 申請，**本輪 BLOCKED**。所以只有 SMD 一個來源家族，第二個 case 是同一家族中預先選定的 held-out 機台。
- 不提交第三方程式碼與資料；執行時依 commit clone。

## 2. 官方流程（逐行核對）

1. `main.py`：`set_seeds(SEED)` → `build_model` → `trainer.load_best_model()`（`TRAIN.ENABLE=False`，因為 checkpoint 存在）→ `Predictor.predict()`。
2. `Predictor.predict()`：依序算 train、val、test 分數和 test labels。wo_tta 的 Thresholder 只用於報表；TTA 的 Thresholder 改成 `ratio`，也就是 `percentile(val_scores, 100-α)`，只用 validation。
3. TTA 迴圈：每個 test batch（256 個 windows，stride 1，不 shuffle）**先用當下模型算分數，再呼叫 `adapter.adapt(inputs, scores)`**。所以是 batch 粒度的 score-before-update。
4. FPM（`adapter_candi.py`）：
   - hard：`score > threshold` 且 latent（`encoder(x + sana_in(x))`，L2-normalize 後）與 val top-α% 某一筆的 Mahalanobis² 小於 `chi2.ppf(0.05, df=128)`；
   - moderate：`score < threshold`（原本 Q1–Q3 的 mask 被這行覆寫）且與 val Q1–Q3 某一筆的 Mahalanobis² 小於門檻；
   - 兩個佇列各自累積到 `MIN_SAMPLES=16` 後，做 `STEPS` 次 SGD（loss 是 `mse(recon - sana_out(recon), x)`）。backbone 凍結，只更新 SANA in/out。
5. SANA 在 adapter 建構時才新建，初始化會消耗 seeded RNG，所以 `SEED` 只改變 SANA 初始化與後續軌跡（舊專案 C3 的 SEED-ACTIVE）。

## 3. 保留不修的官方缺陷（baseline 性質）

- label 計數器的 offset 用 `iter*len(scores)`，最後一個變長 batch 錯位；只影響診斷計數，不影響行為。本輪改用穩定 window ID 計數。
- moderate 的 Q1–Q3 score mask 被 `scores < threshold` 覆寫。
- FPM latent 用的是**當下**的 `sana_in`，所以 query 不是 adaptation-invariant。
- 官方 adapter 建構時收下 `test_labels`（只給計數器用）。本輪的 V4 用 label permutation 驗證這不影響行為。

## 4. 本輪的執行環境改動（不改官方檔案）

| 改動 | 原因 | 影響 |
|---|---|---|
| `Tensor.cuda` / `Module.cuda` 改成 identity，在 CPU 上跑 | 本機沒有 GPU；使用者先前的 GB10 不在本 issue 範圍 | backend 不同。CPU 版本可逐位重現，但與 GB10 的軌跡不逐位相同（見 §5） |
| `DATA_LOADER.NUM_WORKERS=0`、`PIN_MEMORY=False` | sandbox 中 loader worker 子行程會卡住 | 順序不變（shuffle=False）；base-seed 抽樣在 `_BaseDataLoaderIter` 中仍然發生，RNG 消耗相同 |
| 用 stub 取代 `wandb` | 官方 config 是 `WANDB.ENABLE=False`，只有 import | 無 |
| `RESULT_DIR` 導到本輪的 run 目錄 | 避免覆寫作者 cache | 無 |
| `reformer_pytorch==1.4.4` | `layers/SelfAttention_Family.py` 的 import | 與舊專案 venv 版本相同 |

## 5. Pre-freeze smoke（只看官方 arm，未算任何 harm 對照）

SMD_2-1、α=5.0、seed 0、CPU：

- 未修改的官方流程：AUROC_w_tta 0.7603，AUPRC_w_tta 0.3186，88 次 update，wall 951 s。官方計數器：hard 308/77，moderate 10730/106。與論文 Table 3 的 310/76 和 10948/107 同一量級。
- instrumented OFFICIAL 與未修改版本相比，score stream 的 max abs diff = **0.0**，final SANA hash 相同，可以當成 V2 的預檢。
- frozen 分數與作者 cache `test_scores.npy` 的 max relative diff 是 5.2e-7。
- 舊專案 GB10 seed0 同條件的 AUPRC 是 0.3318（seed 0–4 範圍 0.300–0.349）。CPU 是 0.3186，差 0.013，仍在 GB10 跨 seed 的範圍內。這是 backend 浮點差異經過 adaptation 放大，不是程式差異。所有 arm 都在同一個 CPU backend 上配對比較，所以 harm 對照的內部效度不受影響；但**本輪不宣稱與 GB10 數值逐位相同**。
