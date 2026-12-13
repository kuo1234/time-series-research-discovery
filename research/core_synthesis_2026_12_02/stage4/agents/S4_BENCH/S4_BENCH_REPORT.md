# Stage 4 共用 benchmark 報告（進行中）

## 摘要

- 【更新 2026-12-06】DEV-A harness reproduction 與確認資料程式已完成；A 表已回報。TF32 refinement 在 GPU parity 未驗證前停止；現正以 IEEE FP32 執行 prereg label-free confirmation，全量 DEV cohort 等確認完成後再啟動。
- 【完成】DEV-A harness reproduction 12/12 成功：3,743 forwards、770.66 GPU 秒；allocated/reserved peak=3.32/4.34 GiB。啟動前本研究 GPU 程序 1 個、`free -g` available=34 GiB；依 Owner 澄清不把 VLLM/MPS 計入研究程序數。12 條 MatrixProfile CPU baseline 全成功，總 CPU 時間 14.35 秒。
- 【完成】`harness_repro_v1.csv` 含 108 列：每條序列的 `AP_k3_ovl`、`AP_k3_ovl_PCW`、`AP_k3_ovl_W`、`FIXED` 的 LMP/P-only，以及 MatrixProfile 單一輸出；official whole-series TSB-AD VUS-PR/AUC-PR 均無缺值，11 條 UCR 各方法均有 top-1，YAHOO 序列的 UCR top-1 為 N/A。官方 evaluator 12/12 evaluated、0 skipped、4,466 metric rows。
- 【結果】DEV-A 11 條 UCR 上，PCW 相對原始 `AP_k3_ovl` 的 official VUS-PR：LMP 平均差 +0.1649（9 勝／2 負），P-only 平均差 +0.2113（11 勝／0 負）。與 lab 慣例的 +0.226 方向一致；完整逐序列 VUS-PR、AUC-PR、top-1 在 CSV。
- 【修正】首輪 official metrics 未載入 MatrixProfile，原因為 baseline 路徑被重複拼接 `baselines/`；修正 `s4_metrics.py` 後在獨立輸出目錄重算，未重跑 GPU，保留首輪檔案作為 `*_vit_only_attempt`。新增路徑 CPU regression。
- 【更新】`harness/s4_confirm_run.py` 僅讀 INCART 精確 numeric NPZ 欄位及 verified MCM `values/mcm` Timestamp/Value TSV；不 import metrics、不讀 labels/`sealed/`。新增 Owner 明確授權的 pre-freeze `--execute` 路徑；manifest 保留執行授權、程式／權重／輸入雜湊、forward 與 GPU 秒數。無 vLLM 時採 available≥20 GiB、全體最多 6 個 GPU 程序、本 agent 最多 4 個及 per-process fraction=0.08；vLLM 出現即回退舊門檻。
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
- 【事實】全 manifest 1,120 keys 有 881,560 views；220 組跨資料集 exact raw-SHA duplicates 共 251,067 views。按每個 raw 序列只 encode 一次，UCR+TSB 全集需 630,493 forwards，低於現行 1,200,000 累積 cap。
- 【取消】曾並行啟動 UCR/Eva ≤3,000-view cohort，但因 64-view 序列已耗時約 28 GPU 秒而依 Owner 指示停止；UCR 完成 0 條、Eva 完成 19 條，輸出保留於遠端 `vit4ts_chunk2x8/`。之後需先完成新方法 throughput profile，再依全量預估決定 cohort 順序。
- 【更新】本機 ledger 已以 JSON canonical row 去重合併遠端缺少的 242 筆（37,855 forwards）；目前 826 筆、234,542 forwards。新 TF32-refinement profile 執行中的記錄尚待結束後同步；confirmation／全量仍須逐序列記帳。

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
- 【完成】舊 pure-FP32 32/320 profile 已完成 7 條、2,595 forwards；1,497 views 花 666.85 GPU 秒，allocated/reserved peak=4.01/4.83 GiB（fraction=0.05）。
- 【失敗並記帳】新額度下 64/512 在 INCART 1,282-view 試跑 OOM：GEMM 申請 6.18 GiB，process 當時已用 4.76 GiB、額度 9.74 GiB；已以 `failed` ledger 記錄 1,282 image forwards，未輸出分數。
- 【未達吞吐門檻】pure-FP32 48/512、image batch=32、fraction=0.08 的 INCART I01（1,282 views）全臂成功，但需 882.48 GPU 秒，peak allocated/reserved=7.10/8.93 GiB；超出單條 180 秒目標。另一次重複 profile 在寫輸出前中斷；scratch 證實完成 1,282 image forwards，已另記 failed ledger、GPU 秒數未知。
- 【停止】新增實驗路徑 TF32-screen/FP32-refinement 雖通過 CPU candidate-coverage regressions，但尚未完成 GPU 逐點 parity；依 Owner 指示不採用。INCART I01 profile 已在確認 1,282 image forwards 後中止並記為 failed，GPU 秒數未知。
- 【更正】依 Owner 指示及 PREREG，確認集為 131 條可執行（INCART 75、MCM 56），MCM 原始 60 條中 4 條因非有限或短於窗口而排除；預估 99,686 forwards。
- 【授權，2026-12-06】主模型授權將 S4_BENCH 累積 forward guard 從 800,000 提高至 1,200,000。原因：Owner 未設定 encode 上限，原 800,000 是主模型配額；提高後才能在已執行的 confirmation 與歷史 ledger forwards 之外完成 DEV 全量。`s4_vit4ts.py` 與 `s4_confirm_run.py` guard 及 provenance manifest 均記錄 cap、日期、原因與授權者 `main model`。
- 【更新】`s4_confirm_run.py --arms prereg` 僅算 ORIG/FIXED、raw AP_k3_ovl、PCW 的 LMP/P-only，以及 W/PC 的 P-only；不算 k1、NW/NWP。all-pairs scale score 次數由 18 降為 8；CPU 僅算 MatrixProfile、Sub_PCA、POLY、IForest、多尺度 discord、NUM_knn1_m4、DIFF、train-prefix AB-join（MCM 不適用）。確認執行固定使用 IEEE FP32。
- 【中止並記帳】新的 TF32-screen/FP32-refinement 1,282-view profile 依 Owner 要求在 parity 未通過前停止；1,282 forwards 已確認並列 failed ledger、GPU 秒數未知，不使用該路徑。
- 【初始確認執行歷史】prereg dry-run v3 核對 INCART 75、MCM 56、排除 4、99,686 forwards；初始 bundle SHA-256=`c7e719104ae8422e4bdfa0e6910e6f006a6e132a9ae2bf807cbdbecb9b855a9a`，weights SHA-256=`8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba`。輸出保留於遠端 `~/core2612/S4_BENCH/out/confirm_prereg_v1/`；加速前核驗 12 條 GPU score artifacts（15,384 forwards）及 12 組 CPU baselines 完整有效，其餘序列未完成。
- 【加速執行中，2026-12-06】未完成的 119 條分成 4 個 GPU-only shards（各約 21.1k forwards），CPU baselines 由 6 個 worker 分流、每個 2 threads（共 12）；worker 強制 `CUDA_VISIBLE_DEVICES=""`。第一次分離 CPU worker 時，TSB 依賴建立了 CUDA contexts，GPU context 數曾短暫達 7/6；4 個 GPU runner 因總程序 guard 在 scoring 前退出。停止該 CPU pool，保留其已原子寫入的 26 組 baselines，後續 worker 會驗證並跳過、不重算。重啟於 2026-12-06 16:30 UTC；目前為 1 個既有 S4_BLINDV + 4 個 scorer（5/6），CPU workers 無 CUDA context。預估 5–6 小時完成（約 21:30–22:30 UTC）。目前確認與 DEV 全量的 cumulative 上界為 765,820/1,200,000 forwards；全程不讀 labels、metrics 或 `sealed/`。輸出將合併至 `~/core2612/S4_BENCH/out/confirm_prereg_resume_v2/confirm_run_manifest_merged.json`。
- 【RareCLIP/MuSc 式參數臂，預備中；尚未在確認資料執行】新增 `score_memory_geometry(xs=...)`，用同一個 per-query-patch × reference-window 矩陣，取每 query 最小 `ceil(X*m_q)` 距離平均；`m_q` 是排除 overlap 後的 reference 數、至少 1。`--arms prereg_plus_rarity` 保留 prereg 臂並新增 raw/PCW × X={0.05,0.10,0.30} 六個幾何臂，每臂輸出 LMP/P-only；不增加 image forwards。程式未同步到遠端，主確認 runner 維持原始 hash／工作集。
- 【DEV 驗證】僅讀 `TSBADU::001_NAB_id_1_Facility_tr_1007_1st_2014` 的 Data 欄、重用既有 layer-12 token cache（T=4,031、65 views、0 新 forwards），使用 60 refs 使 `ceil(.05*m_q)=3`。raw 與 PCW 的 x05/x10/x30 patch scores 對照 S4_MAIN `e15_rarity.per_window_dist_stats` 最大絕對差分別為 raw `0/1.49e-8/1.49e-8`、PCW `0/5.96e-8/5.96e-8`；新臂 view readouts 皆有限。LMP/P-only 與三尺度整合另由 CPU regression 覆蓋。此 DEV 探索不讀 labels/metrics/`sealed/`。
- 【定義澄清】當 x05 的選取數為 3 時，RareCLIP 統計是最小 3 距離的平均；現有 `k=3` 是第 3 小距離。實際 DEV 輸出不同（raw max abs `0.0406`、PCW `0.1061`），除非值相同，不應要求兩者相等。已按 e15 參考程式保留 top-3 mean 定義。
- 【確認資料時間估算】確認 outputs 不保存 INCART/MCM 的 token12（現行 `token12_saved` 規則只保存符合條件的 UCR DEV），故若修正案核准後補跑 131 條，仍需重新 encode 99,686 forwards。以已完成 12 條 INCART 的 15,384 forwards / 11,353 GPU 秒估算，約 20.44 GPU-hours aggregate、四程序理想 wall time 5.11 小時；考量啟動與新 top-k scoring，保守估 **5.5–6.5 小時**。這是估算，未在確認資料執行。
- 【預備程式 SHA-256】`s4_vit4ts.py`=`662724fc78615d715f521deb9965905cf7f76ecb0b2bb2cbaaf2845f7ef33915`；`s4_confirm_run.py`=`717580aa503c4f521c18cb8c9840b775f2497df5fadd8af7f449ba6ba3e51008`；bundle=`cf3a86aae18dda18984dd984e1bfd0bea63630b58d51f42a8a195c63a3a3ce0b`。以上僅本機預備版 hash。
- 【新引用規則】n≤1,500 exact all-refs；n>1,500 固定使用 `np.unique(np.linspace(0,n-1,1500,dtype=int64))`。以至少 5 條可精確計算序列另跑 exact `AP_k3_ovl` LMP/P-only，兩者以獨立 score keys 保存供遠端官方 VUS-PR 比較。
- 【全量排序】先完成 UCR Archive 250 與 TSB-AD-U Eva 350（531 條實際 scoring、69 條 raw-SHA alias，560,805 forwards），回報該族群摘要後再跑其餘 DEV（369 條實際 scoring、151 條 alias，69,688 forwards）；合計 900 unique series、630,493 forwards。四 shard 分配與 5 條 exact-reference 量化序列見 `dev_full_execution_plan_v1.json`。
- 【停止舊確認 runner，2026-12-06 17:11:56 UTC】依主模型決定，僅對舊 `--arms prereg` GPU PID `2569058/2569061/2569064/2569067` 發 SIGTERM；四者以 143 結束。舊 launcher 完成收尾，CPU workers 全部正常退出（status 0）；舊 `confirm_prereg_v1/` 與 `confirm_prereg_resume_v2/` 輸出均保留，未刪除或覆寫。
- 【新確認 run 啟動，2026-12-06 17:25:39 UTC】遠端程式另存於 `~/core2612/S4_BENCH/code/confirm_prereg_plus_rarity_v1/`，輸出新目錄 `~/core2612/S4_BENCH/out/confirm_prereg_plus_rarity_v1/`。新 dry-run 核對 INCART 75、MCM 56、排除 4、99,686 forwards；四 GPU shards 分別 26/26/38/41 序列，24,924/24,924/24,918/24,920 forwards。
- 【新 run CPU 基線】先驗證並以 symlink 重用舊目錄中的 131/131 個有效 baseline artifacts；六個 CPU worker 已全部完成，131 筆皆 `skipped_existing`、0 失敗，未重算基線。
- 【預算與執行門檻】啟動前遠端 available=101 GiB、既有 GPU contexts=2、既有 S4_BENCH GPU 程序=0；新 runner 限四個 GPU 程序。遠端 ledger 已記 61,281 forwards；加上新確認 99,686 與後續 DEV 全量 630,493，上界為 791,460/1,200,000。
- 【確認 run 完成，2026-12-06 23:57 UTC】新輸出 `~/core2612/S4_BENCH/out/confirm_prereg_plus_rarity_v1/` 合併 manifest 狀態 complete；INCART 75、MCM 56，GPU 131/131、CPU baseline 131/131，實際 99,686 forwards、92,272.518 GPU 秒。四 GPU shards、六 CPU workers 均 status 0；labels／`sealed/` 未讀，metrics 未計算。final manifest 記錄 runner bundle `1086e147e963e7216bd577026b69c0dbd828bf193f8c514f718fe17bf11ff337` 與 weights `8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba`。
- 【PREREG 逐點一致性通過】`prereg_consistency_check.json` 比對舊 `confirm_prereg_v1/`、`confirm_prereg_resume_v2/` 的 INCART I01/I02/I03；每條比較 `score_AP_k3_ovl_PCW_PONLY`、`score_AP_k3_ovl_PONLY`、`score_FIXED`，每陣列 77,100 points，容差 `1e-6`。3/3 序列、9/9 比較通過，最大絕對差 `0.0`；labels／`sealed/` 未讀，metrics 未計算。
- 【DEV 全量已啟動，2026-12-06 23:59 UTC】確認 run/parity 完成後通過 GPU 啟動 gate：available memory 98 GiB、vLLM absent、既有 GPU contexts=2、既有 S4_BENCH runners=0；新 run 使用最多四個 runner。forward ledger 160,967 + DEV 上界 630,493 = 791,460/1,200,000。輸出 `~/core2612/S4_BENCH/out/dev_full_plus_rarity_v1/`；第一階段 UCR+TSB-Eva 已啟動四 shard（136/132/132/131 IDs，140,198/140,202/140,203/140,202 forwards），完成後 alias 69 條再啟動第二階段 TSB non-Eva 369 unique scoring + 151 aliases。全程不 materialize labels/event metadata、不讀 `sealed/`、不計算 metrics。runner SHA-256=`0a46280d8bd7b4bcfcd4f5d94639dfc1a8626a03dd8604fa3efa7e5c25d55142`；六檔 bundle SHA-256=`490a4e363d95b8bf57ab7c6e09c775aa92799ff7402fc964d4ce9f6a3fe739cb`。
- 【DEV 首輪 shard 失敗診斷，2026-12-07】00、02、03 均非 system OOM-killer；三者都在 `OEWK_PCW_k3` 的 `F.interpolate` 將整條序列所有 views 一次從 15×15 放大到 240×240 時，因單次需額外配置 2.32 GiB 觸發 PyTorch `OutOfMemoryError`，隨後 runner status=1。當時 runner 設 per-process GPU 上限 0.08（9.74 GiB），已保留 8.84 GiB；GPU 可用量最低記錄 4.04 GiB。01 在停止前完成 12 條；其後執行中的序列尚未產生 artifact。launcher 原本按 PID 順序逐一 `wait`，因此在等 01 時延遲了 02/03 狀態記錄；03 同樣的 OOM traceback/status=1 在 01 結束後確認。沒有已完成輸出被覆寫；首輪共有 60 個有效 artifacts、19,046 forwards，均為 TSB-AD-U Eva unique keys。
- 【DEV 加速/穩定性修正】`score_memory_geometry` 將放大插值改為每 128 個 views 分塊，插值與 top-4 view reduction 定義不變，避免長序列 2.32-GiB 單一臨時 tensor。`render_views` 重用 Matplotlib Agg 畫布，直接讀 RGB buffer，取代逐 view 建/關圖、PNG encode/decode 與 PIL round trip；對三條已完成真實序列的首/末 views（6 張圖）與 pinned renderer 逐像素相同。500 張圖 microbenchmark 5.077s→1.741s（2.92× render throughput）。同 GPU 空閒時完整 3-series isolated A/B 命令時間 64.36s→60.72s（1.06×）；score wall median 1.01×，主要重算仍由多臂 OEWK 之 patch/reference 距離矩陣支配；比例 rarity 本來就在 GPU 上共用排序距離，未另做重複 CPU 統計。新加 stage timings（render/encode/ZCA/OEWK/nuisance/寫出），失敗 ledger 也記錄已耗 score wall 秒數；新 launcher 用 `wait -n -p`，子程序退出即記錄 PID/shard/status。
- 【DEV 數值 parity】以隔離目錄重跑 3 條已完成序列（各 163 views），新舊每條 33 個 `score_*` 陣列逐點比較全通過；最大差 `2.9802322e-8`（門檻 `1e-6`）。所有三條 score keys 相同；測試 artifacts 不寫回主 DEV 目錄。畫布逐像素 parity 亦通過。遠端 CPU regression 11/11、`py_compile`、`bash -n` 通過。
- 【DEV 舊估時已被 dev_core 取代】前述全臂 UCR+Eva 5–6 天 ETA 不適用於新縮減 profile。2026-12-07 04:43 UTC 依主模型要求停止 `--priority-only`：對四個 GPU runner 發 SIGTERM，launcher status=2；中止時共有 79 個有效 full-profile artifacts（TSB Eva 60、UCR 19），均含全部 dev_core score keys，故沿用、不覆寫。沒有 aliases 已生成；剩餘 452 unique GPU IDs、533,998 forwards。
- 【dev_core 定義】新增 `--arms dev_core`：M0 僅算 FIXED 的 LMP/P-only，不算 ORIG；raw P 與 per-position-centered + P-scale ZCA(λ=0.1) 的 PCW P 各呼叫一次 `score_memory_geometry(scales=("P",), readouts=("PONLY",), ks=(3,), xs=(0.30,))`，每序列共 **2 個 P-scale all-pairs 距離矩陣**，每個矩陣同時產出 k=3 與 x30。略過 L/M、W、PC、NW/NWP、x05/x10 與層診斷。n≤1,500 用全部參考；n>1,500 沿用 `np.unique(np.linspace(0,n-1,1500,dtype=int64))`。輸出六個指定 `score_*` keys；CPU baseline 僅讀 `x`、raw hash 及必要 label-free manifest 欄位。
- 【dev_core 逐點 parity】隔離重跑兩條已有完整臂輸出的序列（UCR n=1,326、TSB-Eva n=8,330），比對 FIXED LMP/P-only、raw k3/x30 P-only、PCW k3/x30 P-only 共六個全序列 score arrays；兩條 12/12 比較通過，最大差 **0.0**，兩版本 reference IDs 完全相同。全臂與 core 的 8,330-view GPU score wall 分別為 10,518.43s 與 609.03s（**17.3×**）；1,326-view core 為 90.64s。遠端 `test_s4_vit4ts_cpu.py` 11/11 通過，先前 runner/CPU regression 合計 22/22；`py_compile`、`bash -n` 通過。
- 【dev_core 新 ETA 與範圍】79/531 unique 可沿用，剩 452 unique、533,998 forwards；工作量 proxy `Σ n×min(n,1500)=687,495,957`。兩 pilot 的 raw+PCW scoring rate 約 `3.2644e-5s/proxy`，其餘 encode/M0/PCW fit 約 `0.02463s/view`，預測單程序等效約 9.89 GPU-hours；按歷史多 runner 吞吐和餘裕，估完整 UCR+Eva 約 **8–12 小時**（UCR 約 5–7 小時），低於 24 小時，因此本輪跑完整優先範圍：UCR 先、Eva 後。非優先的 TSB non-Eva 仍暫緩。CPU baseline 600 logical IDs 中驗證重用 3 組，597 組由 6 個 CPU workers（每 worker 1 thread）補 `MatrixProfile`、`Sub_PCA`、`discord_multiscale`、`NUM_knn1_m4`；CPU workers 設 `CUDA_VISIBLE_DEVICES=""`，和 GPU scoring 同時執行。
- 【dev_core 啟動與啟動修正】首次啟動時四個 GPU shards 因 runner process gate 把 6 個純 CPU `s4_baselines.py` workers 也算成 S4 GPU runner，均 status=1，未開始 scoring、未新增 GPU artifact。修正 policy 僅將 `s4_vit4ts.py`／GPU `s4_confirm_run.py` 計入 GPU runner guard；`--gpu-only` 續啟沿用已執行中的 CPU pool，避免重複提交。2026-12-07 05:25 UTC snapshot：四個 UCR GPU runners、六 CPU workers active；host available=114 GiB，4 個 GPU contexts（總研究 GPU contexts ≤6），UCR 四 shard 約 57–58 IDs 各。
- 【dev_core 輸出與 provenance】campaign `~/core2612/S4_BENCH/out/dev_full_plus_rarity_v1/dev_core_v1/`；GPU scores 延續寫入 `~/core2612/S4_BENCH/out/dev_full_plus_rarity_v1/vit4ts/`，既有 79 個 artifacts 不覆寫。新 runner SHA-256=`a775695c02a523eee2b13f1a552d5b1d7a4c631bd88739be11ebd3c7261115fc`；CPU baseline code SHA-256=`36a113f0b735c3ed70360b0d9a9e7b9e0365cc7bb8db9d2fbd4dd86d46be759b`；新 launcher SHA-256=`ed2b9e17878ef8cfc93b35bc6b401784e0d59ae2c5e6aefcc9e8d30cb26510bc`；dev_core helper bundle SHA-256=`fc1f5bf0eab983b1273c20207a4f5c72fa44e736a11eb92631e3ce649eee33af`。權重 SHA-256 不變。score 與 CPU baseline 均不讀 labels／`sealed/`、不算 metrics；待 GPU/CPU cohorts 完成後驗證 600 logical IDs 並產生 manifest。
- 【dev_core 全部完成，2026-12-07 19:54 UTC】GPU UCR cohort 05:25:08–14:21:46 UTC、Eva cohort 14:21:46–19:52:30 UTC，四 runner 均 status 0；GPU launcher 最終 status 0，GPU wall 14 小時 29 分（UCR 8 小時 57 分、Eva 5 小時 31 分），比 8–12 小時估計略久但低於 24 小時。累計 226,174.12 GPU 秒（62.83 GPU-hours）、560,805 forwards；沿用原 79 個 full-profile unique artifacts，新增 452 個 dev_core unique artifacts，建立 69 個 raw-SHA aliases（零 forwards）。CPU 六 workers 全數 status 0，597 組補跑完成，原有 3 組沿用；600/600 logical IDs 均有四種 CPU baseline。CPU pool 約 7 小時 31 分（05:21–12:51 UTC）。
- 【dev_core 最終驗證】`merge_dev_core.py` 完成並產生 `dev_core_manifest.json`（status=`complete`）：UCR 250 + TSB-AD-U Eva 350 = 600 logical IDs；531 unique score rows 均為 `ok`、69 aliases 均為 `aliased`。六個 core GPU score keys、四個指定 CPU baseline keys、輸出長度/有限值、raw/z hashes、forward counts、reference IDs 與 raw-SHA alias provenance 全部通過驗證；CPU/GPU artifact 均標記未讀 labels／`sealed/`、未計算 metrics。manifest 摘要：`merge_summary.json`；GPU cohort logs、CPU worker logs 與 alias 摘要保存在上述 campaign 目錄。TSB non-Eva 仍依範圍決策暫緩。
- 【dev_core DEV 官方指標完成，2026-12-08 06:38 UTC】以 `agents/S4_BENCH/analyze_dev_core.py` 等價分析器重用 `harness/s4_metrics.py::evaluate_one` 與官方 `TSB_AD.evaluation.metrics.get_metrics`，whole-series `VUS-PR`（主要；`version=opt, thre=250`）及 `AUC-PR`，並按正常 train prefix q99.5 操作點計算 test event recall（±8）、point FAR、false episode 原數/千 test 點。Kuo 上 `nice -n 10`、3 CPU workers，600/600 IDs × 10 方法 = 6,000 rows；10,000 次 source-group paired bootstrap、seed `20261208`，900 組 arm/contrast/population 結果；無 official evaluator errors。全程只讀 dev_core manifest allowlist 的 DEV labels，未讀 INCART、MCM、Stage 1 CONFIRM 或 sealed。
- 【DEV 官方主要結果】Eva-350 series mean：`PCW_x30` VUS-PR/AUC-PR=`0.6508/0.5609`，`RAW_k3`=`0.5690/0.4813`，`FIXED_LMP`=`0.5453/0.4690`，最強非視覺 `Sub_PCA`=`0.4234/0.3742`。Eva source-group paired VUS-PR 差：`PCW_x30−RAW_k3`=`+0.0818` [0.0619, 0.1015]；`PCW_x30−RAW_x30`=`+0.0619` [0.0364, 0.0880]；`PCW_x30−Sub_PCA`=`+0.2274` [0.1743, 0.2788]。全 DEV source-group macro：`RAW_k3−FIXED_PONLY`=`+0.0825` [0.0518, 0.1120]；`PCW_k3−RAW_k3`=`−0.0077` [−0.0298, 0.0151]；`PCW_x30−RAW_k3`=`+0.0746` [0.0569, 0.0928]；`PCW_x30−RAW_x30`=`+0.0566` [0.0362, 0.0776]；`PCW_x30−Sub_PCA`=`+0.2065` [0.1606, 0.2536]。均為描述性 DEV 比較，非獨立確認。
- 【DEV 指標輸出與邊界案例】正式交付檔：`S4_BENCH_DEV_TABLE.md`、`S4_BENCH_DEV_per_series_metrics.csv`（6,000 列）與 `S4_BENCH_DEV_group_bootstrap.csv`（900 列），均在本目錄。69 raw-SHA alias/source pairs 合併到 27 個來源組；全體 295 groups，Eva 350 對應 274 groups。3 條 UCR 序列實際 label 全零，TSB-AD 1.5 VUS implementation 對空 anomaly interval 會 `IndexError`；其 VUS-PR 明確記為 undefined/NA，AUC-PR 保留官方 `basic_metricor.metric_PR` 值，其他 597 條 VUS 均有效。全 DEV 有 4 條無 test event 而 event recall 為 NA，其中 Eva 1 條；逐列有效狀態見 CSV。
