# Stage 2 獨立審查｜SOL_R2

實際模型：`openai/gpt-6.2-sol`；派工指定 `high`，本工作階段未暴露可獨立驗證的 variant。

- **S2B v2／Erratum 1 — `ACCEPT`。** R1 的 100× 擾動重跑，156 個 fold×arm 門檻完全不變；±16 query-view 排除及 CP `[a,b)` 分別獨立核對 288/288。
- **S2B followup1 — `ACCEPT_WITH_FIXES`。** 同遮罩 c̃ 的 WS VUS `+.002085` 正確，配對 CI 約 `[−.017,+.019]`；弱 AP `+.0208`。固定 tau 未造成此結果；尺度與 c̃ 合約限制解讀，數字不能當 Block D 的上界。
- **S2B followup2 — `ACCEPT_WITH_FIXES`。** 24-base 主候選 22/22、216 列門檻與 1,272 分數雜湊均獨立重現。凍結檔早於現有輸出證據；第一次 runner／輸出已被覆寫，尚不能稽核兩次跑的差異。
- **S2C Erratum 1 — `ACCEPT_WITH_FIXES`。** Raster、CLS 語義及單 coordinator 故障預留修正有效；目前預設遠端路徑仍是舊版，另有跨鎖競態及 `python -O` 跳過 gate。
- **V1′ 草案 — `REJECT`（暫勿凍結）。** M 的 c/c̃ 需同介入配對，D 需明確定義同規則比較、未達門檻的解讀與不可匹配 sham；以實際 raster manifest 重編預算。
- 全程唯讀審查，只寫 `stage2/reviews/`，0 CLIP encode、0 GPU、未讀取 CONFIRM。

## 1. S2B v2 與 Erratum 1

**【事實】R1 主項已修正。** [`s2_harness.py:403–423, 546–602`](../agents/S2B_routing/s2_harness.py#L546)：對 outer held-out `H`，以其他五 base N0/N1 校準 gate，對校準側及 H 使用同一組 gate，再由其他五 base 的完整 normal scores 求各臂 tau。獨立重跑全部六個 H 的 R1 擾動（只放大 H 的 N0/N1 raw、LMP／view、TILE、NUM 100 倍），六組 gate、156 個 fold×arm tau 逐值不變，含 oracle 參照。代理的 [`v2/test_routing_v2.py`](../agents/S2B_routing/v2/test_routing_v2.py) 也 2/2 通過。

**【事實】** [`s2_harness.py:178–196, 234–264`](../agents/S2B_routing/s2_harness.py#L178) CP 主版只搜尋 `[a,b)`，單點 ±32／多點 span±8 是命中後擴張；舊搜尋 ±32 獨立命名 `PM32`。VIEW 主版以 ±16 擴張 mask 排除 query windows、以擴張區計可及、原遮罩內原樣保留、可及且無存活 query 時才用 local fallback。逐點獨立核對 TILE/NUM 各 144 條件，兩項各 288/288 相同。OEWK reference 未重算；[`v2/CHANGES.md:10–15`](../agents/S2B_routing/v2/CHANGES.md#L10) 已正確限定為 query-side。Parity CSV 確認 224 格均為 0；Erratum `:147–153` 正確分開 strong±8 與事件本體、排除 oracle 負向 gap 的「回收」解讀。無未修正的 R1 blocker。

## 2. S2B followup1：oracle、融合與 matched-FP

**【事實】** [`run_followup1.py:69–108, 138–195, 292–338, 403–474, 636–664`](../agents/S2B_routing/followup1/run_followup1.py#L69) 的 3 規則×2 遮罩×2 local 分支均可重放，6,192/6,192 歸檔 score hash 一致。四格 oracle 中，保留因子只改 gold 區內的 LMP，尺度因子改 LMP median 與 scaled-MAD，local 分支固定；四格對每 base／branch 的正常 tau 相同。從 condition table 獨立核對 16 組 Shapley 結果：兩個主效應各分一半交互作用，兩者相加即總差；交互作用另列，不應再加第三次。結論限這個 score splice 描述性實驗，無獨立機制或部署因果主張。

1. **MAJOR｜`+.002` 是特定分數比較，不能視為影像修補剩餘空間的上限。** [`run_followup1.py:219–243, 562–632, 648–657`](../agents/S2B_routing/followup1/run_followup1.py#L219)、[`S2B_FOLLOWUP1.md:161–178`](../agents/S2B_routing/followup1/S2B_FOLLOWUP1.md#L161)、[`PREREG_V1P_DRAFT.md:7–12, 53–69`](../PREREG_V1P_DRAFT.md#L53)。  
   **【事實／已測】** c̃ score 只在原 detector mask 外替換，並固定 `SCALE_SAFE_VIEWEX_DET_TRIM_NUM` 的 scale。WS 72 條件的 detector masks 均非空，且候選可及區以外 c̃ 與原 LMP 數值一致；實測只在可及區替換得到完全相同的指標。實際程式對三臂分別求 tau、`paired_oracle_gaps` 分別讀值，並未強制共用；這批六個 fold **數值全相等**，故報告稱固定 tau 在本批成立，且 VUS／局部 AP 不使用 tau。獨立重算如下（CI 是探索性、六 base paired）：

   | WS：same-mask c̃ − SCALE_SAFE route | 差值 | 95% CI |
   |---|---:|---:|
   | VUS-PR | +.00209 | [−.01700,+.01882] |
   | 弱局部 AP | +.02080 | [+.00668,+.03579] |
   | 強覆蓋 | −.01693 | [−.04970,.00000] |
   | SHIFT inner64 | −.03559 | [−.10417,.00000] |
   | FAR | +.00360 | [−.00125,+.01016] |
   | episodes/1k | −.10610 | [−.26042,+.06752] |

   **【事實／已測】** Gold-mask − same-mask 在相同尺度的 VUS `+.03726`、inner64 `+.12891`；這也把較多真事件點切回原 c score，不能推為其他遮罩或像素修補可得到的增益。試讓 same-mask c̃ 自身全序列 robust-z，對原 SCALE_SAFE 路由 VUS 差反成 `−.00513`、inner64 `−.16710`、FAR `−.00386`；固定尺度未見系統性壓低 c̃，卻明顯改變取捨。以 Block D 型全序列 ZFUSE＋in-mask PRESERVE 做 WS score-splice 診斷，同遮罩 c̃ 對同族 view exclusion 為 VUS `+.00666`、弱 AP `+.02719`、inner64 `−.01606`。這不是已重編影像，也不是各種修補可達分數的上界。  
   **建議修正：** 正文與草案改稱特定 c̃ score-splice 參照；一併報 AP、CI 和兩種操作點。最好在程式顯式使用 candidate tau（或檢驗各臂 tau 相等）以兌現固定 tau 合約。I1 的 c̃ 移除整個強事件，也改變遮罩外漏網事件本體；它並不是「保留事件而只移除 halo」的完美修補。
2. **MINOR｜matched-FP 是「不超過同一 FP 預算」，有 ties 時不保證精確配平。** [`run_followup1.py:490–546`](../agents/S2B_routing/followup1/run_followup1.py#L490)、[`S2B_FOLLOWUP1.md:134–147`](../agents/S2B_routing/followup1/S2B_FOLLOWUP1.md#L134)。  
   **【事實／已測】** 以 WS 標籤排除所有事件 ±8，按 base 匯集外側點、用 `ZFUSE_NUM` 合法 tau 的 FP 數作目標；strict `>` order statistic 保守處理 ties。CSV 有 14 個 base×arm 少 1–3 個 FP 點，該批無浮點 floor 少算。重點 same-mask c̃ 和 SCALE_SAFE route 在各 base FP **精確相同**；matched FP 後覆蓋 `.88487 vs .90267`、inner64 `.72005 vs .76085`，較低覆蓋不只是 fixed tau 把兩者放在不同 FAR。  
   **建議修正：** 報實際 FP 計數／容差，保留為 held-label 診斷；新版本可直接傳入整數 FP 預算，避免 `floor((k/n)*n)` 的浮點脆弱點。
3. **MINOR｜尺度 fallback 規格未完全落實；最高 AP 說法亦不符主表。** [`PREREG_FOLLOWUP1.md:20–22`](../agents/S2B_routing/followup1/PREREG_FOLLOWUP1.md#L20)、[`run_followup1.py:58–62, 86–97, 224–233`](../agents/S2B_routing/followup1/run_followup1.py#L86)、[`S2B_FOLLOWUP1.md:77–79, 159`](../agents/S2B_routing/followup1/S2B_FOLLOWUP1.md#L159)。  
   **【事實／已測】** 預註冊 safe-slice MAD 近零應 fallback 到 full series，但 `scale_stats` 已先以 std 取代 MAD，造成「MAD=0、std>0」的 safe slice 不 fallback。玩具例 safe 960 點、原 MAD 為 0，報 `fallback=False`、scale `.003226`；六 DEV 的四種遮罩×分支未出現這一退化。另 DET 的 AP `.940` 不是最高，CP 為 `.946`；DET 的 VUS 才最高。  
   **建議修正：** 在 safe slice std fallback 前判斷原始 scaled-MAD；修正排序文字，不影響本批 `+.002`。

## 3. S2B followup2：元件拆解與 24-base replication

**【事實／已測】** Part A 八個元件格及兩個具名對照重放 1,440/1,440 score hash 相同；兩個具名對照各與其相應元件格逐條相同，沒有多出兩種獨立方法。[`PREREG_REPLICATION24.md:10–18, 26–36, 44–52, 64–71`](../agents/S2B_routing/followup2/PREREG_REPLICATION24.md#L10) 的 003–010（每個 generator）和 Part A/reference 001–002 完全不重疊；每 base 共 53 條，其中 24 條是主分析同型，BUMP16／VAR64／BUMP64 留在 scope。遠端 CPU 用 Stage A archive normal 和已存 NUM 逐值重建 216 列 gate／tau，確實只用 23 base 的 46 條 N0/N1；`run_replication24.py:458–526` 校準側與 held 共用 gate。獨立用 `[a,b)` 的 DET_TRIM 首末 NUM hit 生 mask，再以 `ZFUSE_NUM` 加上 mask 內的點對點 `max(fused, rz(full LMP))`，1,272/1,272 主候選 score hash 與輸出相同；無 view score、label、c̃ 進入主 formula（[`run_replication24.py:127–177`](../agents/S2B_routing/followup2/run_replication24.py#L127)）。從 condition rows 手算同條件配對、base 平均、10,000 次 bootstrap，主臂 22/22 與 decision 表一致。如期保留 WS weak AP `+.00686` 的 CI 跨零，沒有把 weak AP 稱為顯著改善。

1. **MAJOR（來源／重跑可稽核性）｜現有凍結相容證據充分，前一次 runner 和輸出差異不可稽核。** [`PREREG_REPLICATION24.md:3–18`](../agents/S2B_routing/followup2/PREREG_REPLICATION24.md#L3)、[`run_replication24.py:336–399, 650–657, 681–690`](../agents/S2B_routing/followup2/run_replication24.py#L336)、[`S2B_FOLLOWUP2.md:3–14, 83–93`](../agents/S2B_routing/followup2/S2B_FOLLOWUP2.md#L3)。  
   **【事實／已測】** 本機、遠端、sidecar、runner 常數和 manifest 的 prereg digest 均是 `aa22d3ae…76eec`；Part A manifest SHA 也匹配。遠端檔案 UTC：prereg/sidecar mtime `16:10:34.129/.192`，最終 runner SHA `5932d3c0…060c25` mtime `16:20:38.543`（birth `16:10:34.004`），`condition_metrics.csv`／`manifest.json` birth `16:19:41.910/42.639`、mtime `16:29:24.069/.629`；可證既有結果檔早於最後 runner 版本，被最後一跑覆寫。現行 runner 在 Stage A summary、metadata、archive／raw-生成讀取前檢查 prereg/sidecar，且釘住 `code_v5` 的 NUM SHA；現有 evidence 支持 **現行程式／結果遵守凍結規格**。mtime/birth 無法證明獨立於此程式的資料讀取歷史；可查的目錄只保留最終 runner、stdout 與 CSV，不能核實中途修改是否只修載入或也影響過第一版數字。本審查未見更改 prereg 或替換主候選的證據。  
   **建議修正：** 追加重跑原因、前後 `runner SHA + diff`、第一輪是否看過結果、前後主判準差異；若第一版已不可找回，明記無法驗證，保留「按現行已凍結規格重現」。日後每次嘗試保存不同輸出目錄與時間戳。
2. **MINOR｜Part A 的 selection 與已曝光範圍要在結論說清楚。** [`run_part_a.py:19–26, 97–129`](../agents/S2B_routing/followup2/run_part_a.py#L19)、[`PREREG_REPLICATION24.md:20–36, 64–71`](../agents/S2B_routing/followup2/PREREG_REPLICATION24.md#L20)、[`S2B_FOLLOWUP2.md:3, 9–14`](../agents/S2B_routing/followup2/S2B_FOLLOWUP2.md#L3)、`research/i96_r1_temporal_refinement_2026_11_27/RESULTS.md:3, 27–44`。  
   **【事實】** Part A 在已看過的六 base 做 8 格分解，再依覆蓋與誤報挑一個主臂；效應門檻的設計也已看 Part A，prereg 主文有揭露。這會使 Part A 對候選／終點的發現偏樂觀，但候選 2/3 和 scope 沒有拿來救 Part B。#97 早已發表同一 30-base DEV 的合計基線結果，故「24 個未曝光」應精確限定為「未用於這次 routing 開發、與 6-base 選臂樣本不重疊」，不能稱從未曝光或獨立確認。22 個是同一單一主臂的聯合 guardrail 檢查，不是 22 個獨立發現；bootstraps 重抽已算好的 base 差，沒重新擬合每次校準。  
   **建議修正：** 用「合成 DEV 預先指定重現」措辭；保持主／次分析分級，保留新生成機制確認。
3. **MINOR｜次要臂未列完整預註冊判準。** [`PREREG_REPLICATION24.md:71`](../agents/S2B_routing/followup2/PREREG_REPLICATION24.md#L71)、[`summarize_replication24.py:124–217`](../agents/S2B_routing/followup2/summarize_replication24.py#L124)、[`S2B_FOLLOWUP2.md:45–54`](../agents/S2B_routing/followup2/S2B_FOLLOWUP2.md#L45)。  
   **【事實／已測】** prereg 要求對兩個次臂也套用同組 endpoints／guardrails，但 decision 程式固定 primary，報告只列部分 WS 失敗。獨立重算兩臂均 **18/22**，都失敗於 WS FAR／episodes 與 BEN_LVL FAR／episodes 的配對 CI 上界。  
   **建議修正：** 補完整 secondary decision rows，維持主臂判決不變。

## 4. S2C Erratum 1：CPU 驗證與上線缺口

**【事實／已測】** [`s2_fork_encoder.py:105–110, 190–234, 290–349`](../agents/S2C_forkenc/s2_fork_encoder.py#L190) 的 raster 用實際 RGB/灰階 diff 的欄聯集映射到 patch，R1 的 index 45 反例現在選欄 `[2,3]`；同一 Own fit 保留。`spill_px=1` 可選多一張相鄰窗，但其 raster diff 為空；因此 select/render 和 encode eligibility 應分開。CPU 測得 `identity` 預設保留 patch→CLS，`include_cls=True` 則只剩對角線。Ledger 正常單 coordinator 路徑先預留、失敗也計；原三個 ledger unit tests 通過。原先 182 forward 的 ledger 未改動。

1. **BLOCKER（共用 pilot 上限）｜兩個 coordinator 鎖目錄可同時通過 cap；部署端只寫遠端鏡像。** [`ledger_protocol.py:245–265, 267–297, 370–396, 465–482`](../agents/S2C_forkenc/ledger_protocol.py#L370)、[`gpu_pilot.py:235–275, 367–376`](../agents/S2C_forkenc/gpu_pilot.py#L367)。  
   **【事實／已測】** cap 的 read→check→reserve 在各自 `ledger_dir` 的 lock 內；remote append lock 只包 append，不重查全域 cap。模擬本機 worktree、GPU host 兩個不同鎖，共用同一份 remote mirror，兩邊各預留 6，在 cap 10 下同時獲准，總帳 12（僅 mock，0 encode）。`gpu_pilot.main` 的 coordinator local 目錄為遠端 `OUT/stage2_ledger`，writer 也是遠端 `OUT/ledger.jsonl`；這個入口本身不寫 repo 的本機 ledger。此外 hard kill 只有 `reserved.gpu_seconds=0.0`，forward 保守計入，但未完成 GPU 時數需另外按 job 記。  
   **建議修正：** 全部 Stage 2 runner 共用同一 canonical host lock，由單一原子交易做跨臂/phase cap＋預留；本機 ledger 用相同 batch ID 鏡像與核對。預留涵蓋探索 7,000、各 block 及總額，另記失敗／中止的 GPU job 時數。
2. **BLOCKER（開跑路徑）｜修正後預設遠端路徑仍指到舊產物。** [`gpu_pilot.py:38, 87–95, 115–158, 355–375`](../agents/S2C_forkenc/gpu_pilot.py#L115)、[`S2C_FORKENC_REPORT.md:82–88`](../agents/S2C_forkenc/S2C_FORKENC_REPORT.md#L82)。  
   **【事實／已測】** 遠端 `~/core2612/S2_S2C_forkenc/gpu_pilot.py` 還是舊 SHA `d1503035…27c0`，同目錄 summary 還是 `12f0807c…c626`。新版來源在 `gpu_gate_cpu_20261203_v2/`、綁定新版 summary 在其 `out/`（`0ef827ee…400f`）。遠端 CPU 用核准 runtime stub：真正 `validate_render_gate()` 預設 `OUT` 拒絕舊 summary；指到 staged `out/` 後來源／歸檔 hash 均通過。舊入口沒有新版帳務；不能直接沿用既有目錄啟動。  
   **建議修正：** 凍結版本用明確、成套的 runner／gate artifacts 路徑，與 canonical ledger 路徑分開；啟動前對**同一正式命令**做 CPU preflight。這不是歷史 parity 失敗。
3. **MAJOR｜前置 gate 用 `assert`，Python `-O` 會略過比對。** [`gpu_pilot.py:115–158, 378–405, 449–473`](../agents/S2C_forkenc/gpu_pilot.py#L115)。  
   **【事實／已測】** 擷取同一 `validate_render_gate` 用 optimize=1 編譯，原本被擋下的 stale summary 直接通過。另 `encode_logged:300–306` 只拒絕「整批完全相同」的修補，不會自動篩掉同批內個別無 diff 的窗；若依 redraw 而非 raster nonempty 出貨，會白花已計數 forward。  
   **建議修正：** 把安全關卡改為顯式 exception；派送使用凍結的 per-view nonempty manifest 規定 KB／INTERP 是否允許重編無變窗，按實際呼叫保守計數。幾何 `footprint:154–158` docstring 仍稱 ±1 保守，應修正為已知近似。

## 5. 主模型 V1′ 草案：凍結前必改

### Block M：attention 路徑

1. **BLOCKER｜現行主判準把「遮罩使分數下降」和「強事件反事實差減少」混在一起。** [`PREREG_V1P_DRAFT.md:19–20, 24–49`](../PREREG_V1P_DRAFT.md#L24)。  
   **【事實／可算反例】** `Q_KB=s(c_KB,ref=c)−s(c̃_FINAL,ref=c)` 只介入有事件側，softmax 重新正規化、CLS 被切、正常鍵值被移除均可改分數；草案雖已有 `M_SHAM_CT=c̃_KB`，卻只拿 `A_sham` 過一個中位數 gate。若六個 base 都有 `Q_FINAL=1, Q_KB=.50, A_sham=−.25`，現行 R=.50、CI >0 與 sham 容差皆通過；同介入的配對反事實 `s(c_KB)−s(c̃_KB)=.75`，真正 paired 減幅僅 .25。固定 ref=c 合法辨識 **query-side**，但不能外推 ref 或雙側，且 LMP pooling/upsampling 仍可把 in-mask token 變化寫到事件外時間點。  
   **建議修正：** 用已規劃的四格 `c/c̃ × FINAL/同一 K、同 CLS 的 KB`，主對比用 \(Q_{\rm FINAL}-(Q_{\rm KB}-A_{\rm sham})\)，同單位同 base／條件配對；對 base 的 `Q_FINAL≤0`／近零，預設只報絕對差或明定不可評估。把驗證 pixels 相同的 outside-patch token 差列為 task-free 主量或必要檢查；固定 ref=c 的 P/LMP 與 `ref=c̃_FINAL` 快取敏感度分列，並報受影響 token→pooling/stitch 的傳導。多層 token 比較要凍結讀出層與空間 weighting；避免把同一「8–60」同時當成 timepoint 與各 view patch 的無歧義規則。
2. **MAJOR｜現行 CLS／分層／sham 可供機制診斷，不能定位唯一層或宣稱事件特異。** [`PREREG_V1P_DRAFT.md:25–48`](../PREREG_V1P_DRAFT.md#L25)、[`s2_fork_encoder.py:89–110, 361–398`](../agents/S2C_forkenc/s2_fork_encoder.py#L89)。  
   **【事實／靜態】** `both` 同時禁止 CLS 讀 K、outside 讀 CLS；`none` 則都保留，兩臂的差不是單一 CLS 邊的效應。early-only 後六層仍可再寫入、late-only 保留前六層已寫入狀態，不能把差值當成某層範圍的因果定位。Oracle raster K 依真 c̃ 選在確實改變的 patch 欄、整欄 15 列都阻隔；同 K 的 c̃-sham 只量無真事件時的操作擾動，未測「有強事件但切同樣多別處鍵」的空間特異性。Encoder 明確只加 CLS，沒有顯式 register tokens；高範數 patch 可是被擋的鍵值訊號，單靠 norm 位置不足以指稱 registers 或排除 softmax 效應。  
   **建議修正：** 以 full-block 的已知架構限制＋同介入雙圖驗證隔離為主；early/late、CLS-open 只稱時間段／CLS 政策敏感度。若想判斷空間特異性，加真 c 上同 view、同 key 數／幾何條件的位移 sham；若要單獨歸因 CLS 兩段，先凍結 `cls_blocked_from_in`、`out_blocked_from_cls` 的對照並列成本，否則保留「相容」措辭。ID3 失敗不能否定其他路徑，主判準不過也只停止該介入的結論。
3. **MAJOR｜各臂 own-N0-IQR 在 S-only Block M 未定義。** [`PREREG_V1P_DRAFT.md:24, 39–49`](../PREREG_V1P_DRAFT.md#L39)、[`REVIEW_PR104_2026-12-03.md:16,27`](../REVIEW_PR104_2026-12-03.md#L16)。  
   **【事實／靜態】** M 沒有介入正常 N0，gold K 也不適用正常 N0。`Q` 同時寫 common/own IQR、P-only/LMP，判準未指明要用哪一欄；若以各臂不同分母算比例，解讀與共同分母不同。未說清 CI 對的是 median R 還是 mean R，base 內如何匯總。  
   **建議修正：** 以可直接由 cache 得到的 common BASE-N0-IQR（或 raw score／token）鎖定主讀出和統計量，預先寫 base aggregation、paired CI 及分母規則；如要 own-N0-IQR，需另定無標籤的正常介入、正常 reference 與帳目。將 H1 半開區間和 patch 中心／point 選取定義寫清。

### Block D：公平比較、判定與 sham

4. **MAJOR｜「只換 mask 外 LMP」需鎖定拼接位置與分數尺度，不能以 SCALE_SAFE 結果替新族設定結論。** [`PREREG_V1P_DRAFT.md:53–69`](../PREREG_V1P_DRAFT.md#L53)。  
   **【事實／靜態＋cache 診斷】** OVERLAP view 的 token 換掉後正常 stitch 會連同遮罩內分數一起改；`max(score, rz(原 LMP))` 只設下限，不能強制等於原值。即使 stitch 後把遮罩內 raw LMP 恢復，重估全序列 robust-z 也能改變區內分數與 NUM 相對權重；這可以是合法 operational comparison，尚不能歸因成「唯一是去 context」。VIEWEX 沒活 query 時用 NUM 當 LMP，再與 NUM 融合，與兩種修補的視窗可用性不同。現行草案用另一融合族 `+.002` 建立 D 的負向預期，本審查同族 score-splice 結果不同，見 §2。  
   **建議修正：** 凍結共同 mask、orig/branch patch 到 timepoint 的拼接順序、reachable／fallback、clamp 取值及數值上同樣的 no-op 控制；明訂是「branch-specific full score」的 operational 比較。加共同 LMP scale／固定合法 tau 和 label-aware matched-FP 診斷用來拆增量；主表仍遵守 full pipeline 的各臂 outer-LOBO。對實際修補與 KB，使用同一 raster-nonempty view IDs，並驗證評分函式不偷讀標籤或 c̃。
5. **BLOCKER｜「任何改善」與「無增量」不對稱，條件式 sham 也無可執行的全樣本規則。** [`PREREG_V1P_DRAFT.md:67–70`](../PREREG_V1P_DRAFT.md#L67)。  
   **【事實／已測】** 兩修補臂、兩基準、AP 或 episodes 的選擇未固定「同一終點是否須同時贏兩基準」，也無多臂成功判決的 multiplicity 處理。未達 CI 門檻（六 base）只表示未證明有益，不能判等同「無增量」。Sham 的 `≥50%` 未指定分母、基準、endpoint、CI 或兩主臂都觸發時的計數分配。使用歸檔 DET NUM raster 設定，逐條枚舉「與 gate 不交集的同長連續區」匯出的幾何 view 數上限，**28** 條件無法達主臂的實際 raster view 數；例 `AR2_202612010002|S|SHIFT128_a3|NEAR` 長 16、主臂 6，合法連續窗最多 5。平移**整個多段遮罩形狀**時，此幾何上界反證為 0 例，但尚未證明 raster 等成本有解。  
   **建議修正：** 凍結單一優越性主終點或對明定 endpoint×arm 規則控多重比較；區分「證實增量」「未證明增量」「安全門檻失敗」，若要證明無實質增量另設最小效果界和雙邊推論。sham 可條件執行以節省預算，但應先在 CPU 盲建同形狀、同 raster view/key 數的 placement manifest，列無解時按事前規則（如預先固定可配對子集並對主臂重算同子集；不足則不作機制判定）。舊觀察結果不能用於決定 sham 能否改規則；sham 若作方法的 operating-point 對照，本身也要在同個 fold 的 normal 過完整 pipeline。

### 配額與 Owner 指定控制

6. **MAJOR｜總算式正確，arm 清單的 eligibility 和 phase 上限尚未成為可執行預算。** [`PREREG_V1P_DRAFT.md:16–18,25–37,55–63,78–88`](../PREREG_V1P_DRAFT.md#L78)、[`STAGE2_BRIEF.md:77–82`](../STAGE2_BRIEF.md#L77)、[`ledger/TOTALS.md:5–13`](../ledger/TOTALS.md#L5)。  
   **【事實／已測】** 歷史 raster CSV 的 S 原 c↔c̃ 非空 view 183（SHIFT128 子集 109），若六個 M treatment 都共用此 eligibility，ID3 也只做 SHIFT 的這些窗，預算 `6×183+2×109=1,316`；若 ID3 對 18 個 SHIFT 各跑全部 21 窗則是 `1,854`，超 1,700。DET NUM 幾何 ±16 預算 721 不是 raster 個數：歷史修補有 **676** 個非空 raster view，兩臂 1,352；這批 12 條 normal × 六份凍結 gate 均無 DET NUM mask，實測此次無 normal 重編，但未來仍要計所有 fold 不同的修補、去重只限相同影像＋相同介入。50 smoke 足以包含一次 21＋21 parity，不夠從頭重跑現有 182-forward 的 S2C 腳本。`9,520−182−4,750=4,588` 對；最多可再用於探索/重試 **2,068**（無 sham 為 **3,568**），其餘 **2,520** 是獨立確認保留。  
   **建議修正：** 依凍結 raster／sham manifest 計數到 arm、fold、實際 image-forward 與重試，明訂 ID3 選窗、smoke/失敗後停止、兩個 sham 的 cap 優先／不足規則、phase 與 4 GPU-device-hour 上限。不要將零 encode 的 rerender 或快取 kNN 誤加為 forward。
7. **MAJOR｜Owner 點名的便宜對照與操作點輸出尚未完整列入草案。** [`PREREG_V1P_DRAFT.md:56–71`](../PREREG_V1P_DRAFT.md#L56)、[`REVIEW_PR104_2026-12-03.md:27–28`](../REVIEW_PR104_2026-12-03.md#L27)、[`STAGE2_BRIEF.md:68–74`](../STAGE2_BRIEF.md#L68)。  
   **【事實／靜態】** 草案有 BASE_LMP、ZFUSE、ZFUSE_NUM、FINAL、identity／分層 asymmetry、label-free/gold 與 interpolate。缺明列 D 的 **BASE_P、TILE_P、NUM 單臂、普通同遮罩 score-gating**（`D_ROUTE_NONE` 是 preserve，不等同 gate 替換）；也未預列 matched-FP、WS SAME/NEAR/FAR、W-only 弱召回、WS joint recall、gate 觸發／mask 誤差的必報清單。Owner 另要求關注 FREQ、contextual/benign、多事件邊界；目前 144 條件只覆蓋 BEN 與一強一弱，不能為未測 FREQ／contextual 作結論。  
   **建議修正：** 用現有 cache 補必要的便宜對照、全表和獨立的 matched-FP 診斷；鎖定 scope 並把無該資料的 FREQ／contextual 證據列為未測或另用已獲准的 zero-encode scope check，不需為本 pilot 臨時擴張資料或掃參。M 失敗限制已測 intervention；D 未證明增量不否定替代架構。

## 6. 實跑的唯讀檢查

所有指令自 repo 根執行。`R=research/core_synthesis_2026_12_02/stage2/reviews/sol_r2`：

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -u "$R/check_routing.py"
PYTHONDONTWRITEBYTECODE=1 python3 -u "$R/check_replication.py"
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -u "$R/check_pilot_and_ledger.py"
ssh -o BatchMode=yes -o ConnectTimeout=30 kuo \
  'source ~/vlm4ts_phase_r/venv/bin/activate && CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice python -' \
  < "$R/check_replication_remote.py"
ssh -o BatchMode=yes -o ConnectTimeout=30 kuo \
  'source ~/vlm4ts_phase_r/venv/bin/activate && CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice python -' \
  < "$R/check_fork_remote.py"
```

- 上述五個重放／診斷均完成，結果見各節；remote CPU 只讀指定 DEV cache／程式、用 renderer 作小測，沒有啟動 pilot 主程式，沒有讀取或輸出 replication raw/NUM 陣列到本機。
- 以 `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v` 跑 S2B `v2/test_routing_v2.py` **2/2**、S2C `test_ledger_protocol.py` **3/3**。後者用 `PYTHONPATH` 指到 `agents/S2C_forkenc`，`TMPDIR` 指到審查子目錄；直接模組匯入時測試檔原先找不到 sibling module。
- `shasum -a 256`／遠端 `sha256sum` 和 `TZ=UTC stat -c '%y %z %w %n'` 核對 freeze artifact、runner、各批輸出和 C gate 檔。草案審查快照 SHA `aacdf7e6…d7c`。另用一次性唯讀 Python 重算 same-mask 各指標配對 CI 與 safe-MAD 退化反例。
