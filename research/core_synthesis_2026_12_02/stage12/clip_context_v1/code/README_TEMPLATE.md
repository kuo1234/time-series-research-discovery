# clip_context_v1 — 純 CLIP 背景匹配 v1 結果包

> 範本：把每個 `〔…〕` 換成實值或 `null（原因）`，不刪欄位。全部時間 UTC。不寫主機名、帳號、路徑或 IP，以環境變數名代替。

## 1　摘要

|項目|值|
|---|---|
|計畫 commit / PR|05350217 / #123|
|實作 commit|〔短 SHA 與不可變連結〕|
|總判決|〔INCOMPLETE / INSUFFICIENT / STOP_SYNTH / NO_STABLE_DOUBLE_WIN / HOLD_RISK / ADOPT_C〕|
|合成 M（確認集）|額外峰〔C 正確率、C−G、C−S 及 95% 區間〕；缺峰〔同上〕；通過〔是／否〕|
|合成 D（確認集，C Bi 對 N0 Bi，α=0.1）|VUS-PR 差〔pp〕；等量 K FP 差〔件〕；FP／outside／FN／全漏／D0 脈衝被碰差〔…〕；單點、2–60、>60 covered／exact 差〔…〕；狀態〔PASS/FAIL/INSUFFICIENT/INCOMPLETE〕|
|U350|VUS-PR 差〔pp, 95% 區間, 刪一最低〕；作者 F1-max 差〔同上〕；V〔〕 F1〔〕 R〔〕 L〔〕|
|U279|〔同上〕|
|U281（僅描述）|〔VUS-PR、作者 F1-max 點值〕|
|固定 0.1（U350/U279）|FP 段〔〕 outside〔〕 FN〔〕 全漏〔〕 等量 FP〔〕 短事件 covered／exact〔〕 原命中失去〔〕|
|固定段換峰|〔四格摘要，標中得失〕|
|警告|〔PAIRING_WARNING／C 未勝 G 或 S／總量保留逐件有失／其他〕|
|偏離與例外|〔清單；無則寫「無」〕|
|未執行|〔例如 U：NOT_RUN，原因〕|

## 2　時間線（UTC）

|事件|時間|
|---|---|
|開始|〔〕|
|確認鎖定（freeze.json）|〔〕|
|合成確認生成（first_read）|〔〕|
|合成確認預測封存（SEAL.json utc）|〔〕|
|合成確認首次讀取真值|〔private eval synth_done.json / mech_done.json〕|
|U 放行（u/release_gate.json）|〔或 null〕|
|U 預測封存|〔或 null〕|
|U 首次讀取真值（bundles prepare_checks.json）|〔或 null〕|
|完成|〔〕|

已曝光資料：TSB-AD-U Eva 350 條在前輪已多次曝光（U279/U350 共用預測，非未見泛化）。開發集 root 6122101 開發時已讀；確認集 root 6122102 首讀時間見上。是否曾改版：〔〕。

## 3　檔案對照（RETURN §2）

|RETURN 名稱|本包檔案|備註|
|---|---|---|
|README.md、protocol.json、freeze.json|同名|protocol.json 為本計畫原檔|
|code/、environment.txt、commands.txt|同名|評分器差異 `code/tsb_ctx.diff`、摘要 `code/tsb_ctx.sha256`|
|checks.json、tests.csv、errors.csv|同名||
|receipts.csv、time.csv|同名||
|decision.json|同名|M、D、U 判項及總判決|
|synth/manifest.csv … synth/stages.csv.gz|同名|開發與確認以 `stage` 欄分列；開發僅探索|
|synth/neighbors.csv.gz|同名|`module` 欄：M＝三筆入選，D＝固定抽樣與 C/N0 得失事件附近|
|C 長序列表|`synth/…`、`u/…`|`series.csv.gz`＝逐鍵官方 33 列；`risk.csv` 有 `level`＝file/group/ALL|
|u/official/Uni_<method>_<direction>.csv|同名，8 份|file＝匿名鍵；Time＝該檔一次推論總秒數，四法共用|
|u/n0_replay.csv|同名|check＝history（對前輪 methods.csv）與 same_batch_replay|

欄位單位：`*_pp` 為百分點差；`*_count` 為件數或點數差；機率與原分數為 0–1 全精度；`n_*` 為整數分母。

## 4　重現（環境變數名）

見 `commands.txt`。順序：test → dev → freeze → confirm predict → seal → confirm score → M,D → U predict → seal → U score → CPU audit → verify → pack。

## 5　解讀限制

- 只有 C Bi 對 N0 Bi 支持主要結論；G、S、F 方向只作診斷，不遞補。
- 合成區間只反映生成器內不確定性；U 區間逐指標、未校正，兩範圍重疊，不是兩次獨立驗證。
- 風險保護按原始總量判，不是統計非劣性檢定。α 不等於實際誤報率。等量 K 表僅診斷排序，不能跨表排冠軍。
