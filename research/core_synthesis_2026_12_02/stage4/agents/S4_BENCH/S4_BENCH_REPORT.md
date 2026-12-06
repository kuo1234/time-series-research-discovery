# Stage 4 共用 benchmark 報告（進行中）

## 摘要

- 【更新 2026-12-06】依 Owner 優先順序，DEV-A harness reproduction 與確認資料程式先完成；A/B 已回報，現恢復純 FP32 throughput profile。全量 cohort 尚未重啟。
- 【完成】DEV-A harness reproduction 12/12 成功：3,743 forwards、770.66 GPU 秒；allocated/reserved peak=3.32/4.34 GiB。啟動前本研究 GPU 程序 1 個、`free -g` available=34 GiB；依 Owner 澄清不把 VLLM/MPS 計入研究程序數。12 條 MatrixProfile CPU baseline 全成功，總 CPU 時間 14.35 秒。
- 【完成】`harness_repro_v1.csv` 含 108 列：每條序列的 `AP_k3_ovl`、`AP_k3_ovl_PCW`、`AP_k3_ovl_W`、`FIXED` 的 LMP/P-only，以及 MatrixProfile 單一輸出；official whole-series TSB-AD VUS-PR/AUC-PR 均無缺值，11 條 UCR 各方法均有 top-1，YAHOO 序列的 UCR top-1 為 N/A。官方 evaluator 12/12 evaluated、0 skipped、4,466 metric rows。
- 【結果】DEV-A 11 條 UCR 上，PCW 相對原始 `AP_k3_ovl` 的 official VUS-PR：LMP 平均差 +0.1649（9 勝／2 負），P-only 平均差 +0.2113（11 勝／0 負）。與 lab 慣例的 +0.226 方向一致；完整逐序列 VUS-PR、AUC-PR、top-1 在 CSV。
- 【修正】首輪 official metrics 未載入 MatrixProfile，原因為 baseline 路徑被重複拼接 `baselines/`；修正 `s4_metrics.py` 後在獨立輸出目錄重算，未重跑 GPU，保留首輪檔案作為 `*_vit_only_attempt`。新增路徑 CPU regression。
- 【完成】新增 `harness/s4_confirm_run.py`：僅可讀 INCART 精確 numeric NPZ 欄位及 verified MCM `values/mcm` Timestamp/Value TSV；不 import metrics、不讀 labels/`sealed/`。GPU 門檻只計 `/proc` 命令列屬於 `core2612/S4_*` 的 Python CUDA 程序，排除 vLLM/MPS；`--execute` 額外要求 freeze commit 與明確 push confirmation；本輪只做 `--dry-run`。
- 【完成】確認資料 dry-run：INCART 75 條、MCM 56 條，共 131 條、預估 99,686 image forwards；MCM 4 條 label-free 排除（3 條 manifest 標示 nonfinite、1 條短於 240 點）。零 encode、零指標、零 sealed 讀取。權重 SHA-256=`8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba`；runner SHA-256=`8cb2f78ea3c363e02b1c50ff8012f5a918e4512c795d4ec74b479701bc44b9d0`；程式碼 bundle SHA-256=`5f850d06340194f08e148fceaa370eb4407b8a154350e216a0d0cca537e6e682`。逐序列 hashes / inputs / forwards 見 `confirm_dry_run_manifest_v1.json`。
- 【事實】資料 manifest 已涵蓋 TSB-AD-U 870 條、UCR Archive 2021 250 條；以原始值 SHA-256 配對後，去重工作範圍為 900 條、630,493 個 ViT 視窗。
- 【事實】ViT4TS runner 已加入 PC、W、PCW、NW、NWP 幾何臂，以及 `AP_k1_ovl_PC`；新臂在同一次 encode 後評分，不增加 image forward。
- 【事實】每臂都輸出 LMP 與 P-only 的逐 view 與逐點分數；診斷值存於每序列 NPZ。
- 【事實】`py_compile`、M0 regression、alias regression，以及 nuisance covariance CPU regression 通過；後者逐項對照 E6 covariance、抽樣、trace ratio、對稱 inverse square root 和 NW/NWP 置中。
- 【事實】CPU baseline smoke 的 3 條序列均完成，每條 11 種方法無失敗；合計約 1,147 秒 CPU 時間。
- 【事實】修正 `score_m0` 的空 P-only concatenate 後，marker=0.1 GPU smoke 3/3 成功、共 285 forwards；10-series parity encode 亦成功。S4_BENCH ledger 現累計記帳上界 19,056 forwards（含前次 failed 長序列的 14,997 planned-forward）。
- 【事實】舊 marker=2.0 的 10-series metrics（2,400 rows）不能作為 parity 證據。改以 marker=0.1 重跑後，10-series metrics 3,040 rows，anchor parity 通過。
- 【修正】差異追查到渲染 marker size：Stage 4 原用 2.0，E-EXPAND 實際 `preprocess.py` 入口覆寫為 0.1。以 0.1 重繪的五條 E-EXPAND parity 序列影像與保存影像逐像素完全相同；runner 預設已改為 0.1。
- 【修正】舊 `mem_get_info()<10 GiB` gate 曾阻擋啟動；現依 GB10 規則改以 `free -g` Mem: available ≥10 GiB 為唯一門檻，CUDA free 僅記參考值。先前 fraction OOM 後曾用 query/ref=2/8 驗證 parity；此方案已依吞吐量優先的新要求停止使用，現改為可調大塊並重新作容差 parity。
- 【事實】marker=0.1 smoke 啟動時 host available=25 GiB、CUDA free 參考值=6.88 GiB；parity runner 啟動時 available=18 GiB、CUDA free 參考值=6.24 GiB，均通過新 gate。
- 【事實】10-series parity 的輸出皆為 marker=0.1；NW/NWP 的 LMP/P-only keys 均存在且有限值，nuisance pair diagnostics 齊備。CPU metrics 10/10 評估成功、3,040 rows；anchor 數值 parity 通過。
- 【歷史基準】舊 query/ref=2/8、相容 tile 版本的 5-series GPU parity 有 280 個 AP arrays 逐值相同、allocated/reserved 峰值 1.26/1.63 GiB；這只驗證舊版小分塊，不能代表目前採用的高速分塊。

## 新幾何臂實作

輸入是同一序列、同一次 frozen ViT encode 的 L/M/P token。所有新臂沿用 OEWK 的 reference IDs、時間重疊排除、跨 patch 最大 cosine similarity、跨 reference 的第 k 小距離、L/M harmonic readout、插值與 view stitching；變更只發生於 token 比對前。

| 臂 | Token 幾何 |
|---|---|
| `AP_k3_ovl_PC` | P 依 patch 位置減去全序列所有視窗的該位置平均 token，再用 pinned upstream mean-pooling masks 產生 L/M |
| `AP_k1_ovl_PC` | 同上，k=1 |
| `AP_k3_ovl_W` | L/M/P 各自以全序列全部 view-position token rows 估計平均值與 population covariance，使用 λ=0.1 shrinkage ZCA |
| `AP_k3_ovl_PCW` | P 先 per-position centering，再用 upstream mean pooling 產生 L/M；三尺度各自估計全域平均與 shrinkage covariance 並做 ZCA |
| `AP_k3_ovl_NWP` | 只由原始 P token 估計 view-nuisance covariance；P per-position centering 後乘其對稱 inverse square root，再由轉換後 P 以 upstream masks pool 出 L/M |
| `AP_k3_ovl_NW` | 同一 nuisance whitening，但不做 per-position centering，只減全域平均；L/M 同樣由轉換後 P pooling |

已檢查 pinned `clip_vision.py`：P→L/M 的 `multi_scale_aggregation` 對 mask indices 做算術平均，是線性 pooling。因此 PC/PCW 依需求從置中後 P token 套用同一組 upstream masks 產生 L/M；W 與 PCW 的 ZCA 則依需求在 L/M/P 三尺度分別估計。所有統計只使用該序列自身 token，不讀 labels。

Nuisance covariance 依 E6 參考實作定義：僅配對起點精確相差 `j×60`（`j=1,2,3`）的視窗，將原視窗欄 `c+3.75j` 線性內插到移位視窗的欄 `c`，跨全部列與合法欄累積 `δδᵀ/2`；可用配對超過 200,000 時用 seed 0 無放回抽樣。之後做 λ=0.1 trace shrinkage 與對稱 inverse-square-root。輸出 `nuis_trace_ratio`、實際採用的 `nuisance_pair_count` 及可用的 `nuisance_pair_available_count`。

Per-series 的 layer-12 P 診斷值為：

1. `pos_var_share`：全域置中後，patch 位置平均間變異量除以總變異量。
2. `pca_top8_variance_ratio`：全域置中 token covariance 最大 8 個 eigenvalues 的比例。
3. `random_token_pair_mean_cosine`：固定由 series ID 派生 seed，抽 8,192 組兩端點不同的 token pair，計其平均 cosine。

診斷值另記錄 pair 數與 seed。ZCA 採 streaming covariance、temporary memmap 與 batch transfer，避免把整條長序列 token 常駐 GPU；temporary files 在單序列輸出完成後清理。

## Forward 預算與去重執行順序

- 【事實】UCR-250 共 321,728 views；Eva-350 共 301,460 views，其中 69 條（62,383 views）與 UCR 有 exact raw-SHA match。兩側 keys 都會保留，UCR 先 encode 後可將相同分數檔 label-free alias 到 TSB key，Eva 其餘 281 條需 239,077 forwards。
- 【事實】全 manifest 1,120 keys 有 881,560 views；220 組跨資料集 exact raw-SHA duplicates 共 251,067 views。按每個 raw 序列只 encode 一次，UCR+TSB 全集需 630,493 forwards，低於 800,000 cap。
- 【取消】曾並行啟動 UCR/Eva ≤3,000-view cohort，但因 64-view 序列已耗時約 28 GPU 秒而依 Owner 指示停止；UCR 完成 0 條、Eva 完成 19 條，輸出保留於遠端 `vit4ts_chunk2x8/`。之後需先完成新方法 throughput profile，再依全量預估決定 cohort 順序。
- 【更新】本機 ledger 已與遠端對齊至 27,918 個 S4_BENCH forwards（含既有 DEV-A reproduction、保留輸出與先前 profile）。本輪 profile 預計新增 2,595 forwards，規劃累計 30,513；profile 完成後再同步新 ledger 記錄。

## 驗證與限制

- 【事實】E-EXPAND 5-series whole-series VUS-PR：ORIG 最大絕對差 `3.9129e-6`、FIXED `2.8995e-6`（歷史 CSV 四捨五入至 5 位）。P3 5-series：FIXED 對 M0 最大差 `7.16e-7`，AP_k3_ovl 對 AP_k3_ovl 差 `0`。10/10 無 metrics skip。
- 【事實】Parity 指標檔 `parity_metrics_marker01_per_series.csv.gz`；whole-series official VUS-PR，E-EXPAND reference CSV 為 5 位小數，P3 M0/OEWK reference 保留完整精度。
- 【事實】最長 UCR 序列 `UCR2021::241_UCR_Anomaly_taichidbS0715Master_250000_837400_839100`（14,997 views）先前於 batch=32、fraction=0.05 下 OOM：啟動 host available=29 GiB、CUDA free 參考值=15.88 GiB；失敗時 CUDA free=4.45 GiB，配置需求 6.44 GiB 超過 6.08 GiB 程序額度。這是 fraction-cap OOM，並非 system/host OOM；依 Owner 新指示修正後重跑。
- 【歷史事實】第一次直接縮小 GEMM 維度造成 max 6.56e-7 rounding 差異；當時以舊 tile 相容 padding 修正，適用於先前逐位相同驗證，不再作為目前性能設計要求。
- 【事實】啟動 parity 時誤重複提交同一 job；較晚程序在約 19 秒後停止，避免並行覆寫。該程序未寫 per-series ledger；forward cap 仍保守預留最多 108 forwards。主要 parity 程序正常完成 7 條序列。
- 【事實】本機與遠端 CPU 合成測試驗證 nuisance covariance 與 E6 參考定義一致；NW/NWP whitening 輸出有限，對稱性與 trace ratio regression 通過。
- 【事實】marker size=0.1 下，五條 E-EXPAND parity 序列影像與 Stage 4 renderer 逐像素一致；marker size=2.0 的 smoke/parity scores 不能視為同一渲染契約。
- 【事實】TF32 scoring parity（query/ref=32/256）不符合容差：5 條序列、95 個共同 score arrays 的 max point-score diff=`2.9288e-5`；95 組 official whole-series VUS-PR max diff=`6.5561e-4`。已停用 TF32，parity 差異表保存在 `tf32_point_parity_diffs.csv` 與 `tf32_vus_parity_diffs.csv`。
- 【事實】TF32 trial profile（query/ref=32/256）測得 78–108 views 約 5.84–8.38 GPU 秒、597 views 57.61 秒、1,497 views 221.51 秒；1,497-view allocated/reserved peak=3.62/5.30 GiB，fraction=0.05 下無 OOM。
- 【暫停】runner 已改為每幾何/尺度只計算一次 query-patch×reference-window 距離，k=1/3 共用同一矩陣；harmonic readout 向量化。CPU/nuisance/alias regressions 通過。純 FP32 query/ref=32/320 profile 因 Owner 將 DEV-A reproduction 提升優先而中止：6/7 條完成，包含 78–597 views；597-view 為 123.70 GPU 秒，allocated/reserved peak=3.53/4.63 GiB。1,497-view、純 FP32 parity 和完整 profile 尚未完成；cohort 未重啟。
- 【進行中】已恢復 pure-FP32 profile（batch/query/reference=32/32/320，fraction=0.05），遠端 PID `2349586`，7 條、2,595 forwards；包含 99、597、1,497 views，及其餘近 100-view 對照。啟動前本研究 S4 GPU 程序 1 個、`free -g` available=34 GiB，低於兩個 S4_BENCH 程序上限，且 ledger 預估未超 800,000 forwards。
- 【待續門檻】此 profile 完成後仍須以純 FP32 與 anchor 逐點驗證 max abs ≤1e-5、official VUS-PR 差 ≤1e-4，且 allocated peak <5 GiB；再依 99/597/1,497-view GPU 秒估算 UCR+Eva cohort 時間。若估計逾 8 小時，依 Owner 規則先停在 profiling 並回報，不啟動全量 cohort。
- 【新引用規則】n≤1,500 exact all-refs；n>1,500 固定使用 `np.unique(np.linspace(0,n-1,1500,dtype=int64))`。以至少 5 條可精確計算序列另跑 exact `AP_k3_ovl` LMP/P-only，兩者以獨立 score keys 保存供遠端官方 VUS-PR 比較。
- 【預估】UCR-250 與 Eva-350 去重後約 560,805 forwards；以先前中斷 profile 的 597-view、123.70 秒僅作粗略參考，線性估計約 32.3 GPU 小時。必須以本輪 profile 的完整量測更新；目前未啟動 cohort。若新估計仍逾 8 小時，先回報並等 Owner 決定是否只跑 Eva 非 UCR 子集。
