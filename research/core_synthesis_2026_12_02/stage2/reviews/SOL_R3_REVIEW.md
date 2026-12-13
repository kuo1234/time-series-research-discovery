# Stage 2 凍結前獨立審查｜SOL_R3

實際模型：`openai/gpt-6.2-sol`；本工作階段未暴露可獨立核對的 variant。

- **總判決：`DO_NOT_FREEZE`。** v3 科學設計已處理 R2 的主要混淆，但目前的 runner、M 分析器與 D 決策都無法按凍結規則完成。
- **Runner／ledger：** R2 雙 coordinator 競態已修；現有 prereg SHA 不符，且即使更新 SHA，第一批成功 smoke 後 `182` 固定檢查仍會阻斷 M/D。每臂 700 的 sham cap 與機械觸發也未落實。
- **Block M：** 正式 NPZ key 無法解析；繞過 parser 後，DISP 的實際計算仍崩潰。INTERP 的 183 次去重正確，但分析器未做草案指定的描述性修補誤差。
- **Block D：** `D_NONE` 144/144 逐值正確；D 主／sham manifests 可核對。決策 CLI 有未定義名稱，Holm 可錯放第二名，sham 評分仍用原遮罩。
- **S2B Erratum 2：** followup2 已交代重跑與樣本選擇限制；followup1 有一處把強覆蓋誤標為弱 AP。
- 全程唯讀，只寫 `stage2/reviews/`；0 CLIP encode、0 GPU，沒有新增 production ledger reservation。

## 1. 草案 v3 與 manifests：已核對可保留

- **【事實】** [`PREREG_V1P_DRAFT.md:19–49,51–81`](../PREREG_V1P_DRAFT.md#L19) 已把 M 改為同一介入作用於 c/c̃，使用共同 BASE N0-IQR、明定 H1 的 8–60 距離、將 CLS／early/late 限於敏感度，並保留 ref=c̃ 的分析。D 已指定同融合族、遮罩內先還原再正規化、單一 WS weak AP 主終點、兩臂安全守門、未證實與等價有別、便宜對照及 matched-FP 獨立診斷。`FREQ`／contextual／多事件邊界明列未測，未把 score-splice `+.002` 當作影像修補上界。
- **【事實／已測】** [`§7.1–7.6`](../PREREG_V1P_DRAFT.md#L103) 的三個 D 來源 SHA 與現存檔相符。重新 join `d_manifest.json` 和 `d_fold_views.csv` 的 outer score/tau rows，676/676 的 fold、base、條件、view、pixel／patch 欄和 key token 完全相同。Sham 的 114 個 chosen offsets 都不碰當 fold gate、mask hash 正確、逐條件 raster view 數與主臂相同；另實際重繪 3 組，view、pixel／patch／token 都一致。`freeze_sham_manifest.py:87–190,224–269` 只用 raw、LMP、fold gate 和原 raster 生成 placement，未見 D outcome 依賴；30 個不適用條件沒有主 raster，不是 30 個有處置但找不到 sham 的條件。
- **【事實／已測】** [`build_pilot_manifests.py:388–533,538–586,828–897`](../agents/S2C_forkenc/build_pilot_manifests.py#L388) 和產物：M c↔c̃ K 非空 183 pairs、SHIFT 子集 109、DISP 有解 137（六 base 都有），INTERP 有 183 對 raster 非空且兩側 image SHA 相同；756 對 INTERP raw／image SHA 均相同。Smoke 是 21+21+6+6=54；M=2,139，D_main=1,352，每個 sham=676。排程全跑兩個 sham 是 **4,897** 新 forwards；含歷史 182 為 **5,079**，探索實際排程餘 **1,921**。`pilot_forward_counts.json` 的 4,945 是以 sham cap 1,400 計的新用量上界；草案 §5 的 5,310 是所有 phase caps 的合計上界，兩者皆未動用 2,520 確認保留。

## 2. Canonical ledger 與 fail-closed runner

**【事實／已測】R2 的跨鎖競態已修。** [`canonical_ledger.py:507–579,660–724,763–795`](../ledger/canonical_ledger.py#L507) 的 RPC 寫入同一 store，cap check 與 fsync reservation 在同一 flock。重跑 R2 型測試：兩端使用不同 mirror、同一 canonical store、同時各請 6／cap 10，只允許一端，已預留 6。既有 thread／process、未完成 reservation、phase cap 不可借用、確認 allocation 測試也通過。實際唯讀 snapshot：兩端一致，仍是 182、0 新 reservation、0.0003675082 GPU-device-hours。

1. **BLOCKER｜實際 v3 preflight 已 fail-closed，且 ledger 判斷卡死於首批。** [`gate.py:42–53,104–108,209–218`](../agents/S2C_forkenc/pilot_v1p/gate.py#L104)、[`runner.py:406–429`](../agents/S2C_forkenc/pilot_v1p/runner.py#L406)。  
   **【證據／已測】** 現有草案 SHA `2098cc1c…b068d`，`pilot_forward_counts.json:66` 綁 `41ed52f5…da5a`；正式 `python -O --mode cpu-preflight --stub-gpu` 拒絕 `preregistration changed since manifest generation`，故 Erratum 3 較早的 preflight pass 不適用此快照。凍結時移除 DRAFT 標頭、加入 dispatcher pin 也會改 bytes，單純改名不能解決。測試暫模擬 SHA 修正及 smoke 已成功的 236 帳目，仍在 `total_forwards == exploration_forwards == 182` 被擋；正常的 M、D、sham 續跑都會失敗。刻意的 `-O` 負對照仍正確拒絕，問題是 gate 的狀態條件，不是 Python 略過檢查。  
   **建議：** 對最終凍結 bytes 重建／綁定 artifacts；只驗歷史 import 本身恆為 182，其餘依 phase、已結案 receipts、成功狀態及 cap 放行。用 CPU fake RPC 從 smoke→M→兩個 D→條件式 sham 完整演練，含失敗與 retry 規則。
2. **BLOCKER｜未有可凍結的 dispatcher／正式資料交接；遠端舊入口仍存在。** [`runner.py:173–254,377–450,456–475,518–571`](../agents/S2C_forkenc/pilot_v1p/runner.py#L377)、[`PREREG_V1P_DRAFT.md:5,19,97–108`](../PREREG_V1P_DRAFT.md#L97)。  
   **【證據】** `run` 強制要求 repo 內 dispatcher，其 SHA 必須在凍結文件；交付的 `pilot_v1p/` 只有 gate、runner、單元測試與 README，現有 v3 沒有這個 dispatcher 的路徑／SHA。測試只模擬 JSON 回傳；runner 驗 result manifest SHA，但沒有實際將 smoke checks、M token packs、D OEWK view scores 與凍結 input rows 串起來的 worker。M scorer 的 `m_final_score_parity_cpu_summary.json` 雖存在，未在 runner 的 15 檔 rebuild／比對清單、input manifest 或 `verify_bundle` 檢驗；不同磁碟環境尚未由該入口保證同一技術門檻。SSH 查得 `~/core2612/S2_S2C_forkenc/gpu_pilot.py` 仍是 R2 歷史 SHA `d1503035…27c0`，不是本機已封住的 legacy 入口。  
   **建議：** 先交付可稽核的 dispatcher 與 score/token export，綁定 worker、依賴、M parity、frozen masks、修補 recipe 與產物 schema；用**同一正式命令** dry-run 到 mock export／分析。正式 runner 只允許 canonical 入口，明列遠端舊入口不屬於本 pilot。GPU 時數預留另應對上 scheduler 的硬 walltime×裝置數；目前 runner 只在結束後比較回報用量。
3. **BLOCKER｜D sham 的觸發並未由 D 科學決策推出，各臂 700 上限未原子執行。** [`runner.py:273–275,330–374,432–437`](../agents/S2C_forkenc/pilot_v1p/runner.py#L330)、[`canonical_policy.json:7–13`](../ledger/canonical_policy.json#L7)、[`decide_block_d.py:315–336`](../agents/S2B_routing/pilot_d/decide_block_d.py#L315)。  
   **【證據／已測】** 觸發要求 `approved_by="Sol R3"` 和字串 `increment_confirmed`，但正式 D 主臂通過安全/Holm、未跑 sham 時輸出 `INCREMENT_PENDING_CONDITIONAL_SHAM`。runner 只綁一個 successful *encode* result，不讀決策產物、兩臂的共同 Holm 或安全 guardrails。CPU mock 中，只有 encode 檔、無指標或決策的自算 hash JSON 可通過。不同 batch ID 對同一 sham 兩次預留各 676，canonical 帳准 1,352，違反每臂 700；`batch_forward_count` 固定單次數量而不限制累計。  
   **建議：** **主模型**負責核准派工，Sol 負責獨立審查，不設 Sol 為執行審批者。使用明確的機械前置狀態 `PENDING_CONDITIONAL_SHAM`，以 D scorer/decision 的已凍結程式產物綁定兩個主臂、試驗 SHA、指定 sham 與各項安全輸出；主模型核准只能確認證據完備，不能挑選哪個已通過臂去執行。需要時用受控渠道發批准；自算 SHA 只能校驗內容。Canonical transaction 對 `(phase,arm)` 累計預留（含失敗）檢查 700，並凍結不足以重跑整臂時的停止規則。
4. **MINOR｜Smoke 文字／程式應統一 ID3 與變化量精度。** [`§7.5:130`](../PREREG_V1P_DRAFT.md#L128)、[`runner.py:293–301,541–553`](../agents/S2C_forkenc/pilot_v1p/runner.py#L541)。  
   **【證據】** 草案只寫 `cos(c_KB,c_FINAL)` 不全 1；runner 另外要求 `ID3_finite_and_O_changed=True`。54 次計數本身正確。決定是兩臂都需有 O 變化或 ID3 只需 finite，並凍結 cosine dtype／容差，避免 exact-1 的浮點判決。

## 3. Block M 分析器

1. **BLOCKER｜真實條件名使 pack parser 拒絕；繞過後 DISP 仍會崩潰。** [`analyze_block_m.py:56–69,165–201,936–981`](../agents/S2C_forkenc/analyze_block_m.py#L165)。  
   **【證據／已測】** `split("|")` 強制 FINAL 3 段、arm 4 段；任何 `S|SHIFT128_a3|SAME` 都多出兩段。使用真實條件字串和合法形狀的合成 NPZ，兩入口都拒絕。繞過 parser，將 actual manifests、合成的 no-op packs 和 CPU toy scorer 跑入 `analyze()`，在 DISP `:959` 拋 `expected 3, got 2`：`token_delta` 回傳 `(mean,count)`，不能當 `delta_KB,delta_FINAL,count` 讀。即使只改 unpack，FINAL 分母仍必須另外用未介入 c/c̃ 計算。另 `_arm_tokens:244–264` 會把**任何未提供**的 view 靜默補 FINAL，且會讀入任何多出的 arm view；目前不查 manifest 對每臂、side 的精確 keys。  
   **建議：** 保留中間整段條件名或採結構化 index；每臂驗證 exact keys／alias 與 image/input/result SHA；僅未被派送的 view 可用 FINAL。DISP 對同 137 pairs 各算 KB、DISP、FINAL Δ，先用同一 O 集逐條件，再做 base-level paired contrast。加正式 schema 的整合 no-op 和正向注入測試（現有 no-op 單測只到 helper）。
2. **MAJOR｜INTERP 退化已在草案修正，分析器仍輸出退化比率並用了另一個 O。** [`§7.2:112–116`](../PREREG_V1P_DRAFT.md#L110)、[`analyze_block_m.py:653–756,817–875,1044–1074`](../agents/S2C_forkenc/analyze_block_m.py#L653)。  
   **【證據／已測】** 程式用「內插後 c_interp/c̃_interp 相同」的 `O_interp_patch_ids_bitwise_equal`，比原先 O 多 **5,024** 個 patch IDs，並繼續對 INTERP 寫 ρ、成對 Q、R；未算 §7.2 的 `d(c_interp,c̃_FINAL)`，也未用共同原始 O 與兩個對照並列。raw 和影像去重規則本身正確。  
   **建議：** INTERP 從比例及判定排除，按原始 O 報三個單側距離與一致 weighting；如要輔助報 H1，標為描述且不使用退化的 paired improvement。
3. **MAJOR｜無法評估的 base、空間特異失敗及 O 的解釋未完全凍結。** [`§2:29,42–49`](../PREREG_V1P_DRAFT.md#L25)、[`analyze_block_m.py:78–83,117–134,792–934,983–1041,1079–1081`](../agents/S2C_forkenc/analyze_block_m.py#L983)。  
   **【證據／已測】** H1 的距離、同一 FINAL ref、LMP/P 分開、每 base/readout 的 N0-IQR、`Q_FINAL ≤ .05×IQR` 排除、先條件等權再取 base ratio、seed/draws 都符合草案。可是 `base_bootstrap` 丟 NaN 後一個 base 也給 `[R,R]`；測 `[.8,NaN×5]` 即可滿足 score gate。零有限值則 NaN 可能在 `allow_nan=False` 產物輸出失敗。`elif token_gate` 在 **R 已過、只 spatial gate 失敗** 仍報「對分數傳導未證實」，與三個判準不符。Manifest 的原始 O 內有 **6,301** 個 O∩K 的 patch occurrences；這些像素不變，但 `key_block` 不保證其 query 與事件鍵隔離。它們適於量「像素不變」的效果，不能當作「outside-K 必然封閉」檢查。  
   **建議：** 凍結 R／DISP 最低可評估 base 數、零／很小 FINAL 分母規則和不適用狀態，另報絕對 paired ΔQ、base IDs／理由；將 token、score、spatial 三個判決分列。保留事前 O 主量；欲確認架構隔離時加報 O\\K，必要時於同一 O\\(K∪DISP) 子集作匹配空間診斷。僅描述 ref=c̃、分層與 CLS/early/late，不作新 gate。

## 4. Block D 評分、Holm 與 sham

**【事實／已測】** [`score_block_d.py:75–96,134–172,545–619`](../agents/S2B_routing/pilot_d/score_block_d.py#L75) 中，D_NONE／VIEWEX／KB／INTERP 的共同架構先 stitch、遮罩內恢復原 LMP、全序列 robust-z 與 NUM 等權、in-mask clamp，再做每臂 outer-LOBO。`D_NONE` 對 frozen Part A primary **144/144** 逐值一致、no-op 修補也逐值一致；候選白名單不含 label/type/c̃。現存 calibration normals 無 mask，借同值的 `D_NONE` normal score 不改 sham tau。D_VIEWEX 使用 aligned NUM；matched-FP 用 held label 的整數 FP budget，與合法 tau 分離。

1. **BLOCKER｜決策 CLI 無法執行，Holm 也缺 step-down。** [`decide_block_d.py:104–144,242–315`](../agents/S2B_routing/pilot_d/decide_block_d.py#L104)。  
   **【證據／已測】** 完整 CLI 路徑讀取合成、帶 SHA 的正規輸入後，`SHAM_METHODS` 未定義，在 `:299` 即崩潰。獨立呼叫 `_primary_holm` 的六 base 反例：rank 1 p=.0332、97.5% CI 下界 `−.002833` 未過；rank 2 p=.0400、95% 下界 `+.001667` 卻被標 pass。Holm 在第一項不拒絕時必須停止，不能把第二個 CI 各自當 Holm-pass。Safety 各閾值與 90% equivalence helper 本身符合 §3，既有一個 coverage safety failure 單測通過。  
   **建議：** 明定兩側 Holm step-down（含 ties/邊界）與正向 CI 的資格規則；第一順位未拒絕，後續全部不能通過 Holm。將真正 CLI 跑入測試，覆蓋雙臂失敗、單臂 pending、兩臂 pending、等價、sham veto／確認及 safety failure。
2. **BLOCKER｜Sham 只換 view 清單，還原／clamp 仍用原 mask；可能把科學控制做成混合規則。** [`score_block_d.py:311–365,552–598`](../agents/S2B_routing/pilot_d/score_block_d.py#L311)、[`§7.3:120–122`](../PREREG_V1P_DRAFT.md#L118)。  
   **【證據／靜態】** scorer 從 frozen sham 讀 shifted `view_ids`，但傳給 `candidate_score` 的 `mask` 永遠是 `masks[fold_i,i]` 的原始 DET_TRIM；選移位清單後沒有讀 `chosen_shift` 或 `chosen_mask_sha256`。因此 view 用 sham mask 介入，步驟 2/4 卻在真 mask 還原／clamp，和「sham 走完全相同拼接／融合」不一致。  
   **建議：** 明訂 sham 在步驟 2/4 也用平移後 mask，從原 mask＋chosen shift 重生並核對 SHA（若要固定真 mask 作控制，必須先在契約明訂那是不同 estimand）；比較仍在既定可配對子集重算兩臂與 D_VIEWEX。正常無 mask 時維持全 pipeline 的 no-op。
3. **MAJOR｜D_GATE 對照未做註冊的尺度對齊；正式 scorer 還讀 DRAFT 而非 frozen。** [`score_block_d.py:69–72,154–165,680–710`](../agents/S2B_routing/pilot_d/score_block_d.py#L154)、[`§3:61–69`](../PREREG_V1P_DRAFT.md#L61)。  
   **【證據／已測】** D_GATE 直接寫入 raw NUM，與草案和 D_VIEWEX 用 `rz_aligned_to` 的契約不一。以同一 reachable 定義只把 raw NUM 改 aligned NUM，**114/144** 條件的 D_GATE 分數不同；目前測試 `test_block_d.py:64–85` 刻意比 raw NUM，不能證明規格。正式 scorer 到輸出 CSV 後才硬讀 `PREREG_V1P_DRAFT.md`；按草案改名凍結則寫完表、在建 `run_manifest.json` 時失敗。  
   **建議：** 用對齊 NUM、明定 gate reach 是原 mask 或 ±16；用 frozen path＋SHA 並在讀結果前驗。只有在 runner result manifest 已驗 fold/arm/view/ref/pixel/score provenance 時才接受修補 cache；現有 `load_repair_cache:222–238` 只查 shape／finite 和 key 格式。次表要實際匯出 WS SAME/NEAR/FAR 的 base-level 統計（目前 condition CSV 有 `position`，decision grouping 只讀 `group`）。

## 5. S2B followup Erratum 2

- **【事實】followup2 回應完整。** [`S2B_FOLLOWUP2.md:95–110`](../agents/S2B_routing/followup2/S2B_FOLLOWUP2.md#L95) 已承認首輪無法稽核、不宣稱兩次一致、限定先前 exposure 與 Part A 選臂，補兩個次要臂各 18/22；不改 R2 獨立重現的 primary 22/22。
- **MINOR｜followup1 matched-FP 小數的指標名寫錯。** [`S2B_FOLLOWUP1.md:195–201`](../agents/S2B_routing/followup1/S2B_FOLLOWUP1.md#L195) 其餘已回應固定 tau、CI、ties、fallback 和 AP 排名；`:199` 的 `.88487 vs .90267` 是 **強覆蓋**，非弱 AP（見 [`matched_fp_summary.csv`](../agents/S2B_routing/followup1/matched_fp_summary.csv) 與 R2 重放）。修正欄名即可，inner64 `.72005 vs .76085` 正確；不影響 pilot 決策。

## 6. 實際檢查

- Repo 根目錄：`R="$PWD/research/core_synthesis_2026_12_02/stage2"`；`PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -u "$R/reviews/sol_r3/check_integrated_contracts.py"`。重現 race／per-arm cap、M parser 與整合 DISP、單 base CI、D Holm/CLI/對齊差、676 列與 3 組 raster、sham trigger、post-smoke gate。
- `TMPDIR="$R/reviews/sol_r3" PYTHONPATH="$R/agents/S2C_forkenc:$R/agents/S2C_forkenc/pilot_v1p" PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v "$R/agents/S2C_forkenc/test_canonical_ledger.py" "$R/agents/S2C_forkenc/test_analyze_block_m.py" "$R/agents/S2C_forkenc/pilot_v1p/test_gate.py" "$R/agents/S2B_routing/pilot_d/test_block_d.py"`：27/27（8 canonical、4 M helpers、7 gate、8 D），這些測試未涵蓋已重現的整合失敗。
- `PYTHONDONTWRITEBYTECODE=1 python3 -O "$R/agents/S2C_forkenc/pilot_v1p/runner.py" --mode cpu-preflight --stub-gpu`：exit 2（草案與 manifest SHA 不符）；加 `--self-test-fail-closed`：exit 2（刻意負對照）。
- `PYTHONDONTWRITEBYTECODE=1 python3 "$R/ledger/ledger_status.py"`、本機 `shasum -a 256` 與 `ssh -o BatchMode=yes -o ConnectTimeout=30 kuo` 上的 `sha256sum`／檔名查核：canonical mirror 相符，遠端 182 forwards、零預留；未啟動任何 dispatcher。

## 最終結論：`DO_NOT_FREEZE`

**BLOCKER 清單：**（1）草案／manifest SHA、post-smoke ledger gate 與缺失的正式 dispatcher；（2）D sham 觸發未綁機械判決、每臂 cap 不受原子約束；（3）M 正式 pack parser 與 DISP 無法完成；（4）D 決策 CLI、Holm step-down 及 sham 遮罩契約。完成修正後，應以凍結候選 bundle 走一次包含 smoke 成功、兩臂合成結果及條件式 sham 的端到端 CPU dry-run，再以該 bundle 作凍結依據。
