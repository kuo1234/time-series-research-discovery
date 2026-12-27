# NIGHT16.1 重播方法

公開包先以發行頁外部 SHA-256 驗證，再從解壓根目錄執行 `python3 -IB verify_public.py`。它讀取內部清單、逐臂匿名標量、來源總量與各線彙總。原始模型推論、逐件配對與重抽需要具權限的原機資料。`code/` 保留相鄰依賴，另需既有 NIGHT11、14、15 私有封存、VP2 預測與標記、VP4 原生計分環境與 SCORECACHE02。請使用全新工作目錄；封存含時間，重播時應另立預註冊、更新相應 PIN。

## 凍結與開標

發行包依副檔名限制把父檔摘要存成 `code/night16_plan/parents.sha256.txt`。原機重播請先還原為 `parents.sha256`；內容位元不變。

CPU 作業從 `night16` 啟動，每次 `run.sh` 使用一個共享名額，含其他工作總上限 12。`night16_plan` 僅放 v1.1 封包原有的 24 份檔案，`parents.sha256` 自上一層核對。`smoke_r`、`smoke_b` 與 `smoke_x` 是從相同盲檔抽出的四鍵測試。`precommit.json` 取自模板，寫入實作、規約、環境、輸入、程式及 smoke 摘要，先在 PR 公告。三份正式封存可並行。

```bash
export NUMPY_MADVISE_HUGEPAGE=0
run() { bash ../night10/run.sh "$@"; }
run -m unittest test_controls test_native16 test_rank_report
run ../night16_plan/seal16.py rank ../night11 smoke_r --cpu ../night14/cpu --smoke
run ../night16_plan/seal16.py outside ../night11 smoke_b --smoke
run controls.py --smoke
# 預註冊及公告後：
run ../night16_plan/seal16.py rank ../night11 rank --cpu ../night14/cpu
run ../night16_plan/seal16.py outside ../night11 outside
run controls.py
run commitment.py "$R" "$B" "$X"
```

以三份 SEALED、PUBLIC、規約及時間完成 S0 公告，核 GitHub API 的公告時間與內文後才可切到隔離評分環境 `night14`。以下 EPOCH 為 GitHub 建立時間的 UTC 秒，OPEN 為 `native16.py open` 的輸出，另須三庫別名驗證全過。三線開標工作可並行，查閱和警報按各自入口執行。

```bash
run ../night16/native16.py open "$PUBLIC" "$EPOCH"
bash ../night16/launch16.sh "$OPEN" 8 logs1
run ../night16/movement.py "$OPEN"
run ../night16/regression.py "$OPEN"
run ../night16/cost_blind.py "$OPEN"
run ../night16/alarm/open_alarm.py "$R" --authorized
run ../night16/check_fixed.py "$OPEN" "$ALARM"
run ../night16/review/open_review.py --announcement "$URL" --rank-pin "$R" --outside-pin "$B" --controls-pin "$X"
run ../night16/review/recheck.py run "$OPEN"
run ../night16/report_rank.py "$OPEN" "$MOVES" "$ALARM" "$MAIN" rank_pub
run ../night16/audit_rank.py rank_pub "$LEDGER"
```

MOVES 是進出點統計摘要；ALARM、MAIN 分別取自警報收據及查閱主差私有表。`native16.py` 按檔互斥，以正式分數庫的環境、協議、真值、窗、長度與 float64 曲線鍵查找。舊獨立核對另驗 NIGHT15 帳本、同一 BOOK 及檔內曲線摘要。新曲線另跑官方 opt-250。`rank_values` 每一指標分開排序，無跨欄檔案識別；`rank_sources` 只給匿名群總和。`preflight` 中 `opt_shared` 已含於 `opt_reuse`，`fresh` 為正式快取未命中。各模式成本可並行，耗時不宜相加當作牆鐘時間。

## 讀表

* `paired` 列三主差及兩組排名次族，`source_ci` 另含絕對區間和探索比較。查閱與警報次族各自出表。差一律是前者減後者；全域重複數越低越好。`trim` 去掉至多兩個順向貢獻最大的來源，`drop_file` 刪一個順向貢獻最大的檔案。`leave_out` 只列排序後的逐刪結果。
* `turnover` 用 M2 各自平滑的固定 .1 點數。zone 0–2 在帶外、3–5 在帶內，各依距鎖點 0–4、5–30、>30 分組。長件首尾各 30 點為 edge。`unchanged_peak` 是舊原分短件第一個最高點原分沒變卻掉出預算的件數。`extra_seen` 是已見事件淨多佔點數的正部合計。`scales.valid` 是雙側支持成立數，`chosen` 另要求未鎖、正提案、取最長半徑。`added` 才是超過底線的點數。
* `oracle` 是開標後的逐檔可達上限，cover 要兩種 .1 讀出都保長件相交，cover_peak 再保峰，無可行解才回 M2。`routing` 只以無限制上限算落差。`subgroups` 的層可能重疊，少於兩來源標為 INSUFFICIENT。
* 保護、單點可見和原位精確命中分列。相距很近時接受共用 61 點窗；密集群的全中和任中另算。各臂獨立支付標點，不能把多臂結果合併成單一方法。

## 合成重播

使用獨立 GPU 工作樹，從 `code/` 對應層執行。`ENGINE` 及 `WEIGHTS` 指向受信任的原版元件，`frame.npy` 與引擎同目錄。只使用新合成檔。每個階段輸出的摘要在下一階段明確帶入。`gpu_lock.json` 與 `gpu_done.json` 是去識別的階段成本、環境與決策摘要，沒有私有逐案輸出。

```bash
python -Bu night16/gpu/run_gpu.py dev "$ENGINE" "$WEIGHTS" trial
python -Bu night16/gpu/audit_gpu.py trial dev "$DEV"
python -Bu night16/gpu/lock_gpu.py trial "$DEV"
python -Bu night16/gpu/run_gpu.py holdout "$ENGINE" "$WEIGHTS" trial "$LOCK"
python -Bu night16/gpu/audit_gpu.py trial holdout "$DONE"
python -Bu night16/gpu/export_gpu.py trial public "$LOCK" "$DONE"
python -Bu night16/gpu/plateau.py trial "$LOCK" "$DONE"
```

`gpu_plateau.csv` 是開標後的失敗診斷，只分類原有單點答案的漏失，無新前向。若目標不在首窗，計 outside；在窗內但分數較低計 lower；同分卻因取早而錯失計 tie_lost。三者與 exact 互斥。`early1` 等位移統計可能與這三類重疊。
