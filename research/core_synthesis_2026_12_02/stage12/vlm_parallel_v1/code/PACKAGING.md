# RETURN §4：驗包與交接（2026-12-22）

所有步驟只在原機、已載入環境、`$VWORK/code` 中執行。`VWORK` 須為實體絕對路徑。打包不呼叫模型、評分器或 GPU。請先完成 `vfreeze.py verify` 和人工檢查。以下為交接命令，這次僅用暫存假資料測試。

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
nice -n 15 "$PY" -B test_vpack.py -v      # 約 15–25 分鐘；VPACK_E2E=0 只跑單元測試（數秒）；VPACK_U=P|R|R,P|0
# 確認評分完成後由 VE 建立 release.json；即使 STOP_R + STOP_P 也要有收據。
# 若放行 U，須先完成相符任務的 U 封存和計分，再做下列兩步。
"$PY" -B vaggregate.py decide
"$PY" -B vaggregate.py export
"$PY" -B vassemble.py
"$PY" -B vcheck_bundle.py "$VWORK/release" --pack-check
# 人工檢視完整 release/（含壓縮表、命令、偏離與測試），確認後：
bash vpack.sh
```

`vassemble.py`、`vcheck_bundle.py` 和 `vpack.sh` 皆可加 `--tasks R`、`--tasks P` 或 `--tasks R,P` 核對 U 放行集合；省略時依確認收據。兩線停止時省略，包中沒有 U 目錄或資料列。V 只跟 R 放行。DEV、confirm 均須含 R、V、P 和對照。缺件請先修正並交代，不用假列補齊。`vpack.sh` 自動核對所有階段封存；若另給位置參數，必須正好是全部 `$VWORK` 內的 pred 階段目錄。腳本拒絕重覆輸出；保留舊包。由固定 NF 版本 scan、pack、verify，另核內外摘要、解壓、路徑和重複項。結果在 `out/`，無上傳動作。

## 先決條件（缺一即拒絕組包）

1. **凍結順序。** 打包程式（本檔以外的 `vassemble.py`、`vcheck_bundle.py`、`vpack.sh`、`test_vpack.py`）須在 `vfreeze.py freeze` 前定稿。組包逐檔比對 `freeze.json`：非 `.md` 檔須位元相同，`.md` 只能在凍結內容後追加。凍結後若改任何程式，組包以 `frozen source differs` 拒絕，須另版登記。
2. **凍結前清理。** `$VWORK~V1~sprivate/vpk-*` 是 `test_vpack.py` 的暫存假資料（含 confirm／U 名稱的目錄），測試結束會刪除；若測試被中斷，凍結前須手動刪除，否則 `vfreeze` 的後續階段檢查會拒絕。
3. **VG／VP／VM 原機檔。** 各階段 `private/{n0,queue,pred}/<stage>/` 封存鏈完整且唯讀；`private/answers/<stage>/{<task>.jsonl,runs.jsonl,answers_index.csv}`，`quarantine.jsonl` 不存在或為空；`private/render/<stage>/render_index.csv` 與 PNG；合成階段 `private/audit/<stage>/{consistency.csv,summary.json}`、`private/synth/<stage>/`（`generator.json` 含 `cross_split_dedup.ok`）；DEV `private/smoke/dev/smoke_report.csv`。
4. **VE。** 各階段 `private/eval/<stage>/{seal_check.json,ksel.json,ksel.sha256,tech.csv,errors.csv,agg.json}`，合成另需 `fixed_done.json`、`fixed_R_pairs.csv`、`fixed_P_pairs.csv`、`synth_done.json`；`private/eval/release.json`（STOP 時也要）；U 放行時 `private/eval/U/{pub_roster.csv,events_done.json}`、`bundles/U350/{manifest.csv,prepare_checks.json,settings.csv,READY}`、`scores/U350/DONE`。之後依序 `vaggregate.py decide`、`export`。`public/` 只能有登記成員、`freeze.json`，以及可略過的 `synth/fixed_summary.csv`。
5. **日誌（人工審查後）。** `logs/commands*.txt`（實際命令，只用環境變數代表路徑，勿含端點、秘密或主機名稱）；`logs/tests_*.jsonl` 或 `.csv`（status、test、file、utc、seconds；保留歷次失敗及修復；凍結時的位元組前綴不可改）；每階段 `logs/n0_<stage>.jsonl`；`logs/serve_args.txt`、`vllm_version.json`、`structured_check.json`（摘要須等於 `freeze.json`）；可選 `logs/cost*.csv`。

## 依賴與判讀

- `public/` 為唯讀來源。VF 提供 `freeze.json` 和原機摘要。VE 提供 `decision.json`、`synth/{manifest,counterfactual,strata}.csv`、`tech.csv`、`series.csv.gz`、`events.csv.gz`、`{metrics,risk,rank_effects,matched_k,veto,peaks,ceiling,paired,drop_one}.csv`。`synth/fixed_summary.csv` 與 `synth/strata.csv` 的 `table=fixed_summary` 重複，不打包。`tech.csv` 打包，因 U 的技術失敗分母只在這裡。放行時另需 `u/{overlap,n0_replay}.csv`、`u/official/Uni_<method>_<direction>.csv`。單 P 只列 N0 兩方向；R 放行共十二表。VM/VP/VG 檔案依 FORMATS.md。打包會讀已封存的索引、圖片、嘗試及合成 Q，以核對摘要和配對；不讀前輪原始 U 或查詢外部服務。
- 驗包依 VE 實際輸出（FORMATS [VE] 2026-12-22）：`events.csv.gz` 只有連續臂，P 的逐事件欄位（`P*_exact`、`P*_transition`）只在 N0 Bi 0.1 列；合成 `series.csv.gz` 的 far 子集涵蓋每檔，`far_active=1` 恰為有凍結遠參考題的檔，其餘是 N0 複本，U 無 far；`ceiling.csv` 與 `synth/strata.csv` 的 `any_position` 是段數，不是座標；`strata` 的 `P_layer_by_pair` 列 stage 留空，以匿名鍵前綴核對分割；串接後的計數可能寫成 `3.0`，驗包只接受整數值；`strata` 同時有 `N`（上限分母）和 `n`（固定題），欄名重複以大小寫敏感判斷。
- `cost.csv` 只加總 `kind=calls`；一次實體嘗試只記一次，retries 已含於 attempts，診斷與固定控制題可由 actions 的 task、variant、control 分辨。每檔呼叫與 N0 成本見 roster，逐題見 actions。延遲為各次嘗試，吞吐採各批次 wall_s，不能相加當作 GPU 時數。若缺批次計時留空並標明。另可供 `logs/cost*.csv`（stage,kind,utc,startup_s,gpu_s,gpu_peak_bytes,cache_hits,wall_s；kind=startup 或 resources，每個共用區間只填一次）。VM 原生日誌沒有實測忙碌時間、快取跳過數及服務記憶體；未量測項留空，勿將重用視為新呼叫。原始畫面大小由 PNG 驗證；processor 的預估及實測依 `prompts/layout.json`，token 依逐次記錄。
- 以 `(stage,key)` 對齊。R_far 與 R_near 只在抽中檔案列官方分數。proposal_id 是每次組包隨機重編的識別碼，與 actions.question_id 相連，重排後不可由列號推回格號。固定與 smoke 題保留匿名編號。P 換序先在原機以映射還原，分開比較有無新增與實際新增位置是否相同。V 的保護與同量刪除見 veto。技術分母以主流程結束狀態計，控制、冒煙與稽核另列，不投票。使用者須人工審查命令、測試名稱、自由文字、偏離、缺量及可公開性。
- 時間順序以秒比較：VE 收據只到整秒，VP／VM 封存含微秒。

## 公開副本及還原

只產生新的 `release/`，不改 `public/`、原始封存或工作程式。略過內部簡報、環境腳本、隱藏檔（含 macOS `._*` 附檔）、機器路徑和原始日誌。固定掃描器會把相對路徑、測試中的虛構位址與四段版號視為私有資訊；只在公開的 code 和 freeze 副本做可逆轉寫。還原時在另一份副本把 ASCII `~V1` 接 `~s` 的四字元序列換成斜線，`~V1` 接 `~d` 換成句點。`vcheck_bundle.restore(bytes)` 可直接使用。`code/MANIFEST.txt` 是 CSV，列原始、公開和凍結 SHA-256，含 prompts（原文不轉寫）；freeze 原始摘要見 release 收據，公開摘要見 checks 和內部 SHA256SUMS。還原後才重跑程式；解壓驗包針對未改寫的公開版。不得用轉寫隱藏真實機器資訊。

## 測試（`test_vpack.py`，2026-12-22）

全部 CPU、`nice -n 15`、BLAS 單執行緒，只寫 `$VWORK~V1~sprivate/vpk-*` 暫存目錄，結束即刪（`VPACK_KEEP=1` 保留）。不讀真實 DEV 答案、真值、U、CLIP 結果，不呼叫模型或 GPU，不上傳。

- 單元：轉寫可逆且公開副本無路徑、位址、帳號或主機名；固定 `nf_export.py scan` 掃全部公開程式副本無命中；隱私偵測對圖片、陣列、向量、座標欄、回覆 JSON、逐題 ID、IPv4、主機路徑、e-mail、token、連結與硬連結皆拒絕，對 `any_position` 等合法聚合欄放行；放行矩陣（無 U、單 R、單 P、R+P）與各種不一致收據；固定 NF 驅動摘要。
- 端到端：複製本目錄到假 `$VWORK`，用真生成器在暫存樹產生 DEV 與 CONFIRM（不印數值），假 N0 分數，真 propose／render 索引（空白 1344×1008 圖）／parse／audit／smoke／apply，腳本化回覆含一次無 HTTP 重試與一次無效輸出，真 VE seal／ksel／tech／fixed／synth／release／decide／export，再跑 `vassemble.py`、`vcheck_bundle.py --pack-check`、`vpack.sh`。實測結果為 `STOP_R`、`STOP_P`、V `NOT_RUN`：包內無 `u/`，`--tasks` 任一值皆拒絕；原始碼還原逐檔相符；ZIP 內外摘要、解壓及成員一致；拒絕覆寫既有包、竄改 ZIP、竄改封存、U 殘檔、未清隔離檔、重組既有 release；在公開副本加入座標欄、原始回覆、IP、主機路徑、私名、逐題 ID、向量、未放行 U 表、改判決、改 protocol、圖檔、截斷表或改清單後，即使重簽 checks 也拒絕。
- 單任務 U：同一假世界再把指定任務的確認關卡強制為 PASS（只限假資料），以假前輪樹（350 鍵、23 組、71 凍結鍵結構）跑 VE 的 U 鏈（bundles 的上游核對改用假清單，評分器照常）。預設 `VPACK_U=P`；`VPACK_U=R`、`R,P` 或 `0`（略過）。核對 U 決策、V 隨 R、官方表數、未放行任務無 U 列、`--tasks` 不符時拒絕、少表或多表時拒絕。

## [VK] 本次判讀

已追加到 `DECISIONS.md`（標記 `[VK]`）：不打包 `synth/fixed_summary.csv`、打包 `tech.csv`；驗包依 VE 實際輸出的各項規則；封存時間比較到秒；測試假資料位置與凍結前清理；單任務 U 測試只用假前輪樹；測試字串拼接以通過固定掃描。
