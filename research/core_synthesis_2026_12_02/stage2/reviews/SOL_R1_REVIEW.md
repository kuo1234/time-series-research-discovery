# Stage 2 獨立審查｜SOL_R1

實際模型：`openai/gpt-6.2-sol`。派工指定 variant `high`；本工作階段未暴露可獨立驗證的實際 variant。

- **S2B_routing — `ACCEPT_WITH_FIXES`。** 144 條件確實共用 label-free 路由；但最終 LOBO 間接讀到 held-out 正常點，且 `VIEW_EXCLUDE`／`CP_SEGMENT` 各有一項實作偏離預註冊。修正並重算前，現有候選操作點與遮罩設定不能作為 pilot 凍結依據。
- **S2C_forkenc — `ACCEPT_WITH_FIXES`。** 遠端 CPU 實證逐影像／逐 head mask 順序和兩種 layout 正確；固定 Own fit 正確，歷史 parity 與 182 次 forward 有記錄支持。下一輪前需界定像素 footprint，並讓 cap／ledger 涵蓋失敗與重試。
- **S2E_state — `ACCEPT`。** 已測三個分數臂的 DEV 負結果成立；`ZFUSE_NUM` 與 S2B 逐條件分數及主指標相同。AR 冷啟動確實壓低少數早發強事件的覆蓋，排除後結論不變。
- 審查只寫入 `stage2/reviews/`；0 CLIP encode、0 GPU，未存取 CONFIRM。S2B `followup1/` 不在範圍。

## S2B：共同評估與 routing

### 問題清單

1. **BLOCKER｜最終 1% 門檻間接使用 held-out base。** [`s2_harness.py:335–355, 437–461, 501–511, 866–876`](../agents/S2B_routing/s2_harness.py#L335)，對照 [`STAGE2_BRIEF.md:65–66`](../STAGE2_BRIEF.md#L65) 和 [`S2B_ROUTING_REPORT.md:20–22`](../agents/S2B_routing/S2B_ROUTING_REPORT.md#L20)。  
   **【事實】** 每個 base 自己的 gate 門檻確實只用其餘五個 base 的 N0/N1。問題是對 outer held-out `H` 校準最終門檻時，直接池化已分別以各自 gate 評分的其他 base `b`；`gate[b]` 使用了 `H` 的 N0/N1。這些是完整 pipeline 輸出，但不是同一 outer fold 的 pipeline 輸出。**已用實際 DEV 及反事實測試證實**：只把 `AR2_202612010001` 的 N0/N1 輸入放大 100 倍，該 held-out 的 `GATE_CP_SEGMENT_TILE` 門檻由 2.672336 變 2.646659，即使它自己的 gate 完全不變。對原資料用同一 outer-fold gate 重跑校準 normal，60 個候選×fold 門檻有 5 個改變，均為 `GATE_CP_SEGMENT_TILE`；共 212 個 alarm 點、74 個條件的 FAR、12 個條件的 episodes 改變。本批其他臂門檻數值未變，仍須修正資料流。  
   **建議修正：** 以 `held_base` 為最外層；先用其餘五 base normal 建一組 gate，凍結後同時套到校準 normal 及 held-out 每條件，再從校準側的完整輸出取 1% 門檻。所有 score-only／實際修補臂都依此做；若採內層 cross-fit，內層任何 gate 也不可讀到 `H`。在 regression test 中變更 `H` 的 N0/N1，要求 `H` 的校準 gate 與最終 tau 皆不變。
2. **MAJOR｜`VIEW_EXCLUDE_DET_TRIM` 排除了原遮罩相交窗，沒有排除預註冊的 ±16 點。** [`PREREG_0ENCODE.md:12`](../agents/S2B_routing/PREREG_0ENCODE.md#L12)；[`s2_harness.py:117–122, 209–230, 253–263, 305–313`](../agents/S2B_routing/s2_harness.py#L209)。  
   **【事實】** `footprint=0`，遮罩內保留原 LMP，遮罩外只平均未接觸原遮罩的 **query view**，無存活 view 用 local fallback；另有一條 ±16 的 forward 清單，但不參與 score restitch。**已測試**：獨立逐點重建確認原遮罩排除 288/288 條件×分支；只將全 mask 外 restitch 的排除半徑改為 ±16，126/288 條件×分支、35,400 點的融合前分數改變。另依 #103 唯讀 worktree `tsrd-i102/research/i102_temporal_evidence_attribution_2026_12_01/code/` 的 `tea_run.py:64–68` 及 `tea_core.py:38–44, 99–112`，存活 query view 的 OEWK cache 仍可能使用與遮罩重疊、但與該 query window 不相交的 reference view；這是 upstream eligibility 的直接結果，未重跑 kNN 驗證影響大小。  
   **建議修正：** 依預註冊重跑 ±16、明定「可及」以原遮罩或擴張遮罩計算，並保留現行版本為「原遮罩、僅 query 端重 stitch」的 DEV 對照。若要宣稱 query＋reference 都排除，須另外重算 OEWK eligibility，並預先規定參考不足時如何退回。
3. **MAJOR｜`CP_SEGMENT` 搜尋範圍偏離預註冊，足以改變擬選 pilot mask。** [`PREREG_0ENCODE.md:13`](../agents/S2B_routing/PREREG_0ENCODE.md#L13)；[`s2_harness.py:161–172`](../agents/S2B_routing/s2_harness.py#L161)；[`S2B_ROUTING_REPORT.md:99–105`](../agents/S2B_routing/S2B_ROUTING_REPORT.md#L99)。  
   **【事實】** 預先規則只在 LMP 閘段 `[a,b)` 找變點，實際在 `[a−32,b+32)` 找，再按命中數外擴。**已測試**：NUM 144 條件中 13 個遮罩不同；`RWS_202612010002|BEN_AMP` 實作 365 點，預註冊版 208 點；同 base `BEN_LVL` 338 vs 261 點。本批沒有只因擴搜而從空遮罩變成非空的條件，但內容和成本會變。  
   **建議修正：** 重跑預註冊版；若選 ±32 版，將現有數字、767 view 預算及 mask recall 明確歸於該實作，作為 DEV 探索，另外在新資料前凍結選定版。
4. **MINOR｜H3 `0.0` 數字成立，但 oracle 未被現有 parity 表測到。** [`s2_harness.py:543–554, 701–726`](../agents/S2B_routing/s2_harness.py#L701)、[`h3_parity.csv`](../agents/S2B_routing/h3_parity.csv)、[`S2B_ROUTING_REPORT.md:9, 26–45`](../agents/S2B_routing/S2B_ROUTING_REPORT.md#L26)。  
   **【事實】** `parity_table` 用 legacy 名稱查映射，字典卻是 harness→legacy，`FZ_TRIM_TILE` 無匹配而被跳過；舊表的合併 `BEN` 也沒有直接對應。**已測試**：現有 130 格是五個基線各 26 格，最大差 0.0；本審查重新評分舊契約 oracle 並合併 BEN，對到其 28 個 legacy 格，最大差 `1.11e−16`。  
   **建議修正：** 改正映射、對 legacy 比較明確合併 BEN，驗證 expected key 集合和格數；將 parity 稱為共享 evaluator 的**聚合平均重現**，不可推及 deployable 候選或 raw/render。
5. **MINOR｜±8 目標點不是事件本體，oracle 比率也不全是正向 headroom。** [`s2_harness.py:760–790, 924–966`](../agents/S2B_routing/s2_harness.py#L760)、[`S2B_ROUTING_REPORT.md:13, 46, 64–67, 87`](../agents/S2B_routing/S2B_ROUTING_REPORT.md#L46)。  
   **【事實】** 37%／36.5% 的分母含 strong span 周圍的正常點，程式只計算 mask 外的 strong±8 點，並未檢驗這些都是事件本體或其分數已被移除；真正 score 替換另受 `gate_triggered` 限定（`:490–494`）。`oracle_headroom.csv` 的比率也接受負分母，例如 higher-is-better 的覆蓋遇到 oracle 本身衰退時，正比率可代表同向惡化。這兩點為**靜態證實**。報告正文對弱 AP／VUS 明確稱點估計、非 pass，且沒有把含 0 的 CI 判作不劣；這些措辭應保留。  
   **建議修正：** 報「strong±8 目標區落在 mask 外比例」，另列 active oracle 的事件本體比例；比率欄先以指標好壞方向判定 oracle 真的有改善，再稱「回收」。未校正多重比較的區間及排序應明標 DEV 探索。

### 已核對可保留的部分

- **【事實】** 資料載入以條件名查 `self|OEWK` row、重生 raw；該元資料用於重建基準輸入，未傳進候選。候選白名單只有 raw、各分數、view scores 和門檻；c̃ 及 gold labels 限 oracle／診斷。空 mask、無 view fallback、以及 robust-z 的 MAD／std 分支皆由實際資料決定。144 筆輸入與 1,440 組候選輸出全為 finite；對全部 144 筆擴跑 1,584 次元資料變形檢查，輸出不變。沒有發現依條件型別、標籤、c̃ 有無的直接或間接 routing；LOBO 問題是不同層次的 held-out 資料依賴。現有程式未對未來非有限輸入 fail-fast：NaN 可傳入 median、排序與過濾，故不宜把本批全 finite 的實證外推至新輸入（[`s2_harness.py:282–331, 358–367, 514–530`](../agents/S2B_routing/s2_harness.py#L358)）。
- **【事實】** 共用 [`H3 analyze_headroom.py:88–93, 129–183, 211–212`](../../agents/H3_headroom/analyze_headroom.py#L129) 及 `research/i96_r1_temporal_refinement_2026_11_27/code/vendor_i94/i94_eval.py:77–94, 189–220, 240–252`。弱局部 AP 是真弱事件點對其 ±240 鄰域、且距所有事件超過 16 點的負樣本，ties 用 sklearn AP；覆蓋是實際 span 內 `score > tau` 的比例，inner64 取 SHIFT128 中央 64 點；far 的分母是所有事件 ±8 外點數；VUS-PR 是 WS 弱／強聯集、固定 TSB-AD `window=16`（每側最多 8 點），不使用 LOBO tau。召回只需 ±8 內任一 alarm，joint 為兩個 hit 都成立。Episodes 合併間隔 ≤8 個未告警點的 runs，合併區間若與任一事件 ±8 相交，整個 episode 不計假警；因此低 episodes 不能取代 point FAR。指標符合 H3 與 brief，適用於這批探索的排序、覆蓋與誤報比較。
- **【事實】** [`s2_harness.py:533–602`](../agents/S2B_routing/s2_harness.py#L533) 每 base 先等權平均條件，同 base 成對作差，重抽 10,000 次（seed `202612021003`）；從 condition CSV 獨立配對驗證，WS `VIEW_EXCLUDE_DET_TRIM_NUM` 對 `ZFUSE_NUM` 弱 AP +.049911，95% CI `[.018395,.084828]`。DEV 候選相對 `ZFUSE_NUM` 的 VUS +.006 仍不足以支持全面優越；相對較弱 `ZFUSE` 的 oracle gap 比例不構成通過。另，同面積 sham 的 view 數非同成本：報告中 CP NUM 為 767 對 599；若 pilot 用來識別處置本身，另需 matched view 成本對照（[`S2B_ROUTING_REPORT.md:89–105`](../agents/S2B_routing/S2B_ROUTING_REPORT.md#L89)）。

## S2C：fork encoder、parity 與 ledger

### 問題清單

1. **MAJOR｜`spill_px=1` 不是歷史 renderer 的保守 pixel footprint。** [`s2_fork_encoder.py:139–180`](../agents/S2C_forkenc/s2_fork_encoder.py#L139)、[`S2C_FORKENC_REPORT.md:45`](../agents/S2C_forkenc/S2C_FORKENC_REPORT.md#L45)；遠端 `~/i96_r1/code_v5/vendor_i94/i94_pipeline.py:184–205`。  
   **【事實】** 名義映射先以 `t−view_start` 當像素欄，再用 `p//16` 得 patch 欄；實際 Agg 在無 margin 的 240 px 寬座標中佈置 240 個樣本，sample 座標跨度 239，另有 1 pt 折線、接點及 antialias，不能保證單點只影響其 ±1 欄。**已在正確遠端 renderer 上測試**：非平坦小序列改動 local index 45，一共改變 pixel 欄 42–50；預設 footprint 僅選 patch 欄 2，漏了欄 3（48–50）。row-major patch 索引本身正確，漏在「哪幾個欄」的近似。另對既有 pilot 的單一 I1 gold SHIFT128 個案實測，原 c 與 c̃ 的 pixel 差沒有落到該 gold footprint 外；反例限制的是一般保證，未推翻該單例。  
   **建議修正：** pilot 把此臂定義為幾何近似，或在凍結前以可重放 raster 差異驗證保守映射：使用固定 Own fit 的可部署替代序列，覆蓋不同斜率和 patch 邊界，預先登記可接受的漏選與附帶遮罩量。真 c̃ 僅用作 oracle 診斷。
2. **BLOCKER（下一輪 GPU 記帳）｜已成功批次帳正確，失敗與重試漏記。** [`gpu_pilot.py:120–164, 185–190, 257–258`](../agents/S2C_forkenc/gpu_pilot.py#L120)、[`STAGE2_BRIEF.md:77–82`](../STAGE2_BRIEF.md#L77)。  
   **【事實】** `main` 有整輪的啟動上限檢查；每筆 `encode_logged` 卻在 `tokens` 和事後 CUDA 同步都成功後才寫帳，追加時才再次查 cap。中途失敗、同步失敗或在追加前中止，可使已派送的 image-forward 不入帳，下一輪按現有 ledger 重試會少算。**已用 mock 證實**：使 `tokens` 拋錯，確認已呼叫 `tokens` 但完全未呼叫 `append_ledger`；未做真 GPU 故障注入，也沒有歷史漏帳的證據。  
   **建議修正：** 每個派送批次先以原子／加鎖方式查 cap 並寫落盤保守預留，成功或例外再記實際計時／狀態；硬中止留下的預留仍先算入上限，重試另記一筆。兩端 ledger 核對沿用同一批次 ID。
3. **MINOR｜`repair_render` 的 spill 參數不改重繪清單，`identity` 預設仍能讀 CLS。** [`s2_fork_encoder.py:98–103, 236–289`](../agents/S2C_forkenc/s2_fork_encoder.py#L236)、[`S2C_FORKENC_REPORT.md:40–47`](../agents/S2C_forkenc/S2C_FORKENC_REPORT.md#L40)。  
   **【事實】** `repair_render` 依原始 time-mask／view 半開區間重疊選窗；`spill_px` 只在選中的分支做驗證，與「spill selects whether a view is redrawn」註解不符。**已測試**：邊界遮罩下 `spill_px=0` 與 `16` 清單相同。對獨立切片再畫的 fixed-fit 修補，未更動時間點的 view 本就可不重繪，此處問題是 API 語義。`identity(include_cls=False)` 的 `blocked[:,1:,1:]` 只禁其他 patch，patch→CLS 仍可用，此為**靜態證實**；報告「patch token 只看自身」會把仍有 CLS 回流的控制說成完全隔離。  
   **建議修正：** 文件明訂按 raw slice 選重繪窗並移除無效參數，或讓 spill 真正控制選窗；把 identity 預設定義為 patch-to-patch identity 且 CLS 保持開放，完全隔離使用 `include_cls=True`。
4. **MINOR｜現行 GPU gate 信任舊 `all_pass`，未綁定本次重繪來源。** [`gpu_pilot.py:167–172, 192–198, 215–234`](../agents/S2C_forkenc/gpu_pilot.py#L167)、[`parity_replay.py:142–175`](../agents/S2C_forkenc/parity_replay.py#L142)。  
   **【事實】** summary 記錄 renderer、fixture、core 雜湊；GPU 程式啟動只檢查布林值，重新產生的原條件影像沒有再次比對原始 pixel hash。這是**靜態證實**的重跑漏洞；本次看到的既存 artifacts 相符，無歷史錯配證據。  
   **建議修正：** 下一批綁定目前 runtime／來源和歸檔 plan、manifest、ledger 的實際 SHA，並核對當批原始輸入；新修補影像另記實際 bytes 與 recipe hash。

### 已核對可保留的部分

- **【事實】** [`s2_fork_encoder.py:80–96, 301–338, 355–366`](../agents/S2C_forkenc/s2_fork_encoder.py#L301)：`[B,1,L,S] → [B,H,L,S] → [B*H,L,S]` 是 `b*H+h`。遠端 CPU 直接執行 `_forward` 中擷取的 mask packing，再送入 OpenCLIP 3.2.0 的小型 `ResidualAttentionBlock`（內含 `nn.MultiheadAttention`，沒有 vision tower）。3 個不同 per-image mask、2 個 heads、同一權重比較 batch 與逐張 2D mask；`batch_first=True/False` 的最大差均 **0**，刻意 head-major 的負對照最大差 **.286638／.669732**。另核對 batch slicing、CLS=0、patch id +1；conv flatten 與 `r*15+c` 在 pilot stride 16 同為 row-major。`stride_w≠16` 時 patch 網格不同，不能直接把固定 15 欄的 `footprint` 產物帶入。
- **【事實】** [`s2_fork_encoder.py:255–289`](../agents/S2C_forkenc/s2_fork_encoder.py#L255) 只呼叫 `Own.apply`；[`gpu_pilot.py:226–233`](../agents/S2C_forkenc/gpu_pilot.py#L226) 確實傳 `Own().fit(i1_raw)`。遠端 spike 修補測試兩張 view 均與固定 fit 的直接 render 逐像素相同，重新 fit 的負對照則不同。
- **【事實】** [`raw_render_parity_summary.json:7–14`](../agents/S2C_forkenc/raw_render_parity_summary.json#L7) 的計數與 [`raw_render_parity_by_case.csv`](../agents/S2C_forkenc/raw_render_parity_by_case.csv) 的 252 個唯一 key 一致。遠端把每列 expected SHA 直接與 H1 raw、P1 plan／cache manifest、I1 ledger 比對：P1 raw/global/tile 各 144/144、I1 c̃ **render** 108/108，均無 mismatch；另獨立重生 pilot 的 I1 gold 條件，其 raw／global／tile／c̃ render SHA 均與歸檔相符。I1 是歷史 renderer pixel parity；原始 raw 已在 P1 的 144 條件驗證。歷史 GPU parity 是 21 張無介入對 cache、同 21 張全允許對無介入 `max|Δ|=0`；gold key-block 與 render repair 是單條件 sanity，並未證明 CLS 間接路徑消失或方法有效（[`gpu_parity.json:15–71`](../agents/S2C_forkenc/gpu_parity.json#L15)）。
- **【事實】** [`ledger/S2C_forkenc.jsonl:1–6`](../ledger/S2C_forkenc.jsonl#L1) 六列為 `21+21+6+6+64+64=182`、33 筆首次輸入、1.323029 秒；同一影像不同 fork 或 throughput 均按 image-forward 計。帳目與 [`gpu_parity.json:2–4`](../agents/S2C_forkenc/gpu_parity.json#L2) 及遠端 ledger SHA `6224caaf…424d40f1` 相符，歷史記錄在 200 配額內。

## S2E：state／innovation

1. **MINOR｜AR 暖機將少數強事件覆蓋固定為零，須在解讀時列明。** [`replay_state.py:86–119`](../agents/S2E_state/replay_state.py#L86)、[`S2E_STATE_REPORT.md:27, 46–52, 82–86`](../agents/S2E_state/S2E_STATE_REPORT.md#L46)。  
   **【事實】** 前 256 個點 score 固定為 0。**已測試**：9 個 strong span 在暖機內開始；`AR2_202612010002` 的 3 個 FAR SHIFT128 條件（S×1、WS×2）inner64 `[187,251)` 全在暖機。以現有檔案、原門檻排除這三個條件，fixed WS inner64 `.06554→.07031`、adaptive `.01345→.01345`，仍遠低於同批 `ZFUSE_NUM=.559`；沒有弱 AP 的 ±240 評估鄰域落入暖機。因此確有強覆蓋比較上的冷啟動成本，未推翻弱定位或涵蓋不足的主結論。  
   **建議修正：** 報出冷啟動成本與固定原門檻、排除冷啟動的敏感度；將長事件分數消失限定為此 AR 設計與操作點。兩個尺度臂共用 predictor，差值不能單獨歸因於 predictor 更新。
2. **MINOR｜`CP_STATE` 測的是相鄰對比，沒有判定變點哪一側是異常。** [`replay_state.py:157–169, 474–476`](../agents/S2E_state/replay_state.py#L157)、[`S2E_STATE_REPORT.md:19, 48–52, 94–98`](../agents/S2E_state/S2E_STATE_REPORT.md#L48)。  
   **【事實】** 程式實際取兩側相鄰均值差的 **max**，不是「nearest」的一側。**已測試**：`0→8→0` 玩具資料的邊界 `[96,160)` 都找對，但三段獲完全相同的 9.2376 分數，正常 flank 也亮。這是已測 CP 分數的可解釋缺陷，未發現標籤或校準程式不公平地壓低它。  
   **建議修正：** 對現有臂把規則寫成 max adjacent contrast，並保持「此分數失利」的範圍；將「變點有無定位價值」與「能否判斷異常側」分開。這些負結果不判決尚未測的段約束 attention 或雙頭方法。

**【事實】** [`replay_state.py:191–208, 256–277, 370–389`](../agents/S2E_state/replay_state.py#L191) 候選分數不吃 gate，故先一次產分，再用其他五 base 的 N0/N1 池化是合法的；不同於 S2B 的已經過 fold-specific gate 的 score。另有因果擾動測試：只改 `t≥500` 的 raw，兩 AR 臂 `t<500` 分數不變。重算三臂 432/432 score hash 相符；S2B／S2E 的 `ZFUSE_NUM` 144/144 score hash 相同，1,962 筆共用 condition-level 指標與其 tau 完全一致。另 84 筆 `weak_local_contrast_iqr` 的分母設定不同（S2B 固定 1，S2E 用 own N0 IQR；[`s2_harness.py:514–524`](../agents/S2B_routing/s2_harness.py#L514)、[`replay_state.py:289–293`](../agents/S2E_state/replay_state.py#L289)），不宜混作同一欄；不影響 weak AP、覆蓋、FAR、episodes 或 VUS。WS 的 AR weak AP `.480/.494` 對 NUM `.815`、CP `.186` 對 `ZFUSE_NUM=.888` 是無門檻的排序差，無法用 1% 校準或 ties 的保守操作點解釋掉。

## 實際檢查與結果

以下命令均自 repo 根目錄執行；遠端使用已授權 venv、CPU 專用張量與關閉 CUDA 裝置可見性。

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 -u research/core_synthesis_2026_12_02/stage2/reviews/sol_r1/check_routing_state.py
ssh -o BatchMode=yes -o ConnectTimeout=30 kuo \
  'source ~/vlm4ts_phase_r/venv/bin/activate && CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice python -' \
  < research/core_synthesis_2026_12_02/stage2/reviews/sol_r1/check_fork_cpu.py
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v \
  research/core_synthesis_2026_12_02/stage2/agents/S2E_state/test_replay_state.py
ssh -o BatchMode=yes -o ConnectTimeout=30 kuo \
  'cd ~/core2612/S2_S2C_forkenc && source ~/vlm4ts_phase_r/venv/bin/activate && CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/dev/null nice python -m unittest -v test_s2_fork_encoder.py'
```

- [`check_routing_state.py`](sol_r1/check_routing_state.py)：本機 Python 3.14.6／NumPy 2.5.3，重放 DEV、outer-fold 擾動、VIEW／CP 規格差異、H3 聚合 parity 和配對 CI、S2E 逐分數 hash／因果／冷啟動檢驗，結果見上述各項。
- [`check_fork_cpu.py`](sol_r1/check_fork_cpu.py)：遠端 torch 2.13.0+cu130（CPU）、OpenCLIP 3.2.0，只走小型殘差 attention block、NumPy 及 renderer；驗證兩個 layout、負對照、fixed Own、spill、mock ledger 例外、逐列 parity SHA。
- S2E 原有測試 **3/3**；S2C 原有測試在遠端代理工作目錄 **7/7**（最初在 repo 根以模組匯入，原測試找不到 sibling 模組；遠端從其目錄執行通過）。本機 `import torch` 確認未安裝；未以此限制推測 mask。
- `shasum -a 256`（本機）／`sha256sum`（遠端）核對 S2B 預註冊、S2C 程式、parity 與 ledger 檔；S2B prereg `e0ef25ac…652fb6` 與 manifest 相符，雜湊本身不能獨立證明凍結時間。S2C parity CSV `7a779b23…fa9e1283`、summary `12f0807c…d864c626` 及 ledger 在本機／遠端一致。
