# AUDIT C — 既有實驗追蹤（防止把做過的事當新點子；找出過早終止的方向）

審查基準：commit `ef9785b`（Draft PR #76，`codex/tsad-next-round-71-75`）。唯讀；我只從 `git archive` 匯出的副本讀取，未寫入 repo、未用遠端、未用 GPU、未下載資料、未碰種子 7201–7220。
所有數字均來自我打開的檔案（路徑附在旁邊）；標「重算」者是我在本機 CPU 上對已提交 CSV 重算的結果。

**範圍聲明 / 偏離：**
1. 所有 `origin/research/*` 實驗分支相對 `origin/main` 的 `git diff --name-only origin/main...` 皆為空（已併入 main），因此一律從 ef9785b 樹（`research/vlm4ts_o1_temporal_scale/…`）閱讀，沒有逐分支單獨比對。
2. 各 O1 子目錄的長篇協定／附錄（P51、MMR、GX、H3/H4/H5、I38–I48、syn1 等）只讀了索引文件（`paper/EVIDENCE_MAP.md`、`paper/appendix/evidence_rows_O1.csv`、`PAPER11_THREE_TRACKS_SYNTHESIS.md`、`discovery_2026-11-10/*`、`next_round_2026_11_13/*` 及 Reviewer 評論）與各結果檔的標頭／表格，沒有逐行重審其程式碼。凡「由索引文件轉述、未回到原始程式碼」者，下面標 `INDEXED`。
3. 重算範圍：E-LAYER Stage A/B 對比（bootstrap 10,000 次，自選 seed，故 CI 與封存值差 ≤0.0015）、PXD-1 密度對比（逐 benchmark 平均）、Paper11 逐 benchmark DIFF vs FULL/P_ONLY/Chronos、UCR/WSD 各臂平均、G2 合成 26 臂表、E-HYB 各組平均。未重算 DX-1/2/3、MA-P0、Scale、PPM、CPD 的 CI。
4. 沒有取得 `ram-design-review` 分支的 AUDIT-2 PH2 原檔（只讀到 I65_DIAGNOSIS 對它的引述），PH2 相關敘述標 `INDEXED`。

---

## 0. 一頁結論

1. **本輪（#71–#75）幾乎所有「新」想法都有前例，但有四條讀出／定位側的線從未有有效執行**（§3）：真實分數上的替代讀出（RO-1 只做了合成 Gate 0，且主臂 `RO_PURE_NOT_IDENTIFIABLE`；事後看到的 BIL_MIN 與 RO-INK 從未上真資料）、ln_post 對齊後的淺層單層特徵（E-LAYER 的 B6/B9 與 A0 差 `ln_post`，且只配 M0 記憶，沒配 OEWK）、G2 的「條件式參考 × 完整讀出」2×2 缺格、同一 240 點上下文下的原生可變密度／亞 patch 位移多版本。
2. **E-LAYER B6 的 NO-GO 只對「B6 直接替換 A0（M0 記憶、無 ln_post、SMD proxy 標籤為主）」成立**。我從 CSV 重算確認 Stage A（A3 +0.0297 [0.002, 0.0511]、NABDEV −0.0189）與 Stage B（−0.0501 [−0.0903, −0.0127]，44 條，SMD 占 40）。但 B6 從未在任何第二個點異常來源（A4、A1、A2）上評分，Stage B 的主要來源是 SMD（與 Stage A 的假說領域相反的情境族）。因此「淺層無用」不能由此推出；`PAPER11_THREE_TRACKS_SYNTHESIS.md` §5 把「改用其他 encoder 層」列為排除方向是過度延伸（CONFIRMED_DEFECT，文字層面）。
3. **PXD/DX 密度結果的數字我重算一致**（T60−W240_1V：A1 +0.056、A2 +0.111、A3 +0.269、A4 +0.185；NAB −0.186…−0.041；MSL −0.112、SMAP −0.127；11 組等權 −0.010、序列加權 +0.0938）。但它是「單一密度水準（4 px/pt）× 單一版本 × 重新設計的記憶單位」的比較，五個混淆（pooling 跨度、tile 邊界、版本數、參考單位、位置嵌入 OOD）都未拆開；Fable 報告「Q-A 大致被推翻」說得比設計能支持的更強。
4. **「簡單數值 DIFF 勝過全部 CLIP 臂」的範圍極窄且穩定**：Yahoo A3（97/100 序列 DIFF>FULL）、A4（94/100）、A1（接近平手 36/64）；A2 不是（8/100），NAB、NASA、SMD、TELCO、UCR、WSD 上 DIFF 全面落後 CLIP（§6）。這定義了「讀出改進可能有意義」的目標區：Yahoo 合成點異常，但 Chronos 在那裡也更強。
5. **資料帳：沒有任何已記錄為「乾淨」的 confirm 來源**。唯一未被渲染／評分的是 SMD 的 720 條 `NOT_SELECTED_QUOTA` channel（已被 label-presence 預篩，機器層面只有 5 台與 E-LAYER 的 23 台不重疊，EVIDENCE_MAP §3），其餘全部已讀；TELCO（PPM 內一次性讀標籤）、MSL_P-10（G2）、SWaT/HAI 未列在 EVIDENCE_MAP §3 的帳上（帳本過時）。

---

## 1. 追蹤表（協定 → 程式 → 結果 → Reviewer 判定）

欄位：實驗｜問題｜設計（資料、臂、n、指標）｜重點數字｜判定｜能排除什麼 / **不能**排除什麼｜資料曝光。
`E`=標籤已讀，只能算探索。路徑前綴 `O1/` = `research/vlm4ts_o1_temporal_scale/`。

| 實驗 | 問題 | 設計 | 重點數字（出處） | 判定 | 能排除 / **不能**排除 | 資料曝光 |
|---|---|---|---|---|---|---|
| E-ALIGN → E-CONFIRM | harmonic `idx+1` 錯位是否有影響 | Stage 0 偏移量預註冊；Stage 1 A3 100；confirm A4 100＋NABU | Stage 0 中位偏移 −2（預測 [−12,−3] 失敗）→ `E_ALIGN_STOP_NEGLIGIBLE`；但 A3 ΔM1 FIXED−ORIG +0.0500 [0.0314, 0.0738]；A4 confirm +0.0210 [0.0110, 0.0313]（EVIDENCE_MAP 列 1） | Stage 0 的 STOP 後來被 Stage 1/confirm 推翻；`REPAIR_CONFIRMED`（raw 分數層）；告警路徑 M2 −0.0199（有害） | 排除：「偏移可忽略」。**不能**排除：causal EWMA 告警路徑的改善 | A3 E；A4/NABU confirm 一次後即 E |
| E-CTX-0 v1（O1/ectx） | 單 patch column 介入，遠處 pixel-identical patch token 是否變、FAR 是否升 | 合成 7 背景 28 series，w240，A0/B9/B6/C0 | E1 Δ_feat 0.0421 [0.0407, 0.0436]=0.18·Ḡ；E2 ΔFAR −0.0010 [−0.0021, +0.0001]（`E_CTX_RESULT.md`）；SPIKE drift d=8–10 約為 d=0 的 12%；B6 遠端 drift 約 A0 的 1/10 | `CONTEXT_EFFECT_OBSERVED`＋`NO_HARMFUL_SPILLOVER_DETECTED`；E-CTX-1 算子（V–V/NACLIP/STRIP_APPROX）**未觸發、未執行** | 排除：patch 層 FAR 升高。**不能**排除：事件層／定位層傷害；errata E-a 撤回「下四分位讀出」相關事後假說；E-b：B6/B9 對 A0 混 ln_post | 純合成 |
| E-LAYER A（O1/elayer） | B6/B9 取代 A0 token | Stage A A3 100＋NABDEV 11，M0 記憶，其餘上游管線不變 | B6−A0 A3 +0.0297 [+0.0017, +0.0511]（82/100），NABDEV −0.0189；B9 −0.0093／+0.0260；PONLY A3 0.495>B6 0.470（`E_LAYER_A_RESULT.md`；重算 +0.0297 [0.002, 0.0511]） | `STAGE_A_SIGNAL(B6)`，閘門 −0.0189≥−0.02 僅勉強過 | 排除：無。**不能**排除：加 ln_post 後的淺層、配 OEWK 的淺層 | A3/NABDEV E |
| E-LAYER B（含 B0 v1/v2/v3、A1、A2） | B6 在未讀資料上確認 | 46 條合格，44 有標註：SMD 40（23 機器）、NAB-KC 2、Stock 2；SMD 標籤為 `interpretation_label` 聯集（**proxy**） | B0 v1/v2 `STAGE_B_DATA_INSUFFICIENT`（eligible 4→6，要求≥10）；v3 後 B6−A0 −0.0501 [−0.0889, −0.0124]，11/44；重算 −0.0501 [−0.0903, −0.0127]；B6−PONLY −0.0342 [−0.0806, +0.0106]；machine-cluster −0.0507 [−0.0950, −0.0118]（`E_LAYER_B_RESULT.md`、`_APPENDIX.md`） | `STAGE_B_HARM`（B6）；Reviewer `B6_NO_GO` | 排除：B6 直接替換在 SMD-proxy 為主的族上。**不能**排除：點異常族（A3 型）上的淺層；ln_post 對齊後；OEWK | SMD 40 channel 已讀（之後又被 E-HYB/PPM 用作 ELB_SMD 選擇資料） |
| E-ENC（O1/e_enc） | CLIP vs 隨機 ViT／像素 | P/X/Z 群（A3/A4 不在） | CLIP−PIX +0.140 [0.042, 0.282]；vs SubPCA −0.028 CI 含 0 | `CONFIRMED_WITHIN_SCOPE` | 排除：隨機 ViT≈像素。**不能**推到 A3/A4（ARCH 報告 E1 列） | Z 群含 Exathlon 30 檔（16 unique），已讀 |
| E-EXPAND | 簡單基線覆蓋缺口 | TSB-AD-U X 188 條 | FIXED 0.459 最高單一方法；POINT 層 TimesFM 0.794、Chronos 0.721、\|diff\| 0.631 vs FIXED 0.343（`E_EXPAND_RESULT.md` L40–52） | `Q1_NONE` | 描述性 | E |
| MM-1/2/R/D/RXF（O1/mm） | 記憶體匹配：相位、kNN、時間排除、cardinality | MM-2 A3/A4/NABDEV/NABU 245 條；MM-D 145 條重 encode 6,917；RXF 0 encode | NABDEV OEWK−M0 +0.2056；NABU +0.0702；A3 +0.0146；A4 +0.0112；RXF F1 +0.0263 [+0.0104, +0.0438]、F2 +0.0013；MM-D D5 失敗（隨機減參考 +0.0133） | 探索；相位條件化無獨立增益 | 排除：「增益主因是相位」。**不能**：把「95% 來自時間排除」當因果（代數拆解） | 全部 E，且 A4/NABU 為第二次使用 |
| MM P1（合成）→ P3（UCR 82／WSD 79） | 重複異常遮蔽；封存確認 | P1 435 條 42,195 encode；P3 sequence-disjoint within family | P1：k3−k1 +0.0685（R∈{2,3}），R=1 時 −0.015；P3 UCR OEWK−M0 +0.2901 [+0.2177, +0.3650]，73 好/6 差；WSD +0.0203 INCONCLUSIVE；重算 UCR：OEWK 0.483、MP 0.395、M0 0.192、DIFF 0.048；WSD：OEWK 0.646、M0 0.626、med 0.662、MP 0.025 | `MEMORY_GAIN_CONFIRMED`（UCR，family 內）；WSD INCONCLUSIVE | 排除：UCR 上 median 原型。**不能**：OEWK 勝過 MP（97.5% CI 含 0；Facility −0.0695）、時間排除的普遍性（UCR +0.0016、WSD +0.0443） | UCR/WSD 之後無乾淨殘餘（EVIDENCE_MAP §3） |
| Paper11-C（O1/i65/PAPER11_C_RESULT） | centering | 11 組 P1 | +0.0174 [−0.0037, +0.0408]；S1（C 從未算過的 5 組）−0.0429 [−0.0630, −0.0229]；OEWK−FIXED +0.0681 [+0.0475, +0.0902] | INCONCLUSIVE；C 停止 | 排除：C 作為穩定增量。**不能**：NAB Art +0.164／Tweets +0.122（異質） | 11 組 E |
| Paper11-MA-P0 | R0–R5 記憶聚合 | 0 encode | R0 +0.0323 GAIN；R1 +0.0064 NS；R2 +0.0295 GAIN；R3/R4≈0 | `MEMORY_AGGREGATION_EXTENSION_STOP` | **不能**：order statistic 無用；k 只測 {1,3}；R2 有 cardinality 混淆 | E |
| Paper11-Scale-P0 | L/M/P 單尺度 vs FULL | 4 臂 | SP −0.0119（raw p 0.0288, Holm 0.0576）；SL −0.0151；SM −0.0187 HARM；序列加權 SP +0.0283；Yahoo4 SP +0.0502 vs NAB5 −0.0525 | `FUSION_BASELINE_RETAINED`；`ADAPTIVE_FUSION_NO_GO` | **不能**：FULL 最優；LM/LP/MP 未測；H-DIL 與來源混淆 | E |
| I65 P0-C／RO-1 Gate 0 | 讀出 operator 的模型無關上限 | 純合成 24 條 | FIXED 理想偵測器 VUS 0.72–0.75；DIFFLIKE 0.93；RO-1：GIR FWHM 29.5→8 但 VUS +0.0066（OR）／+0.0380（MEAN） | `RO_PURE_NOT_IDENTIFIABLE`；Gate 1/2 不進真資料 | 排除：純 GIR（nearest+min）。**不能**：BIL_MIN（oracle VUS +0.03～+0.08，事後看到）、RO-INK、任何真資料讀出 | 純合成 |
| M-G0/M-G1 | whitened cosine | 145 向量 | NAB +0.0068 [−0.0133, +0.0271] `MG_INCONCLUSIVE`；NABDEV +0.0393 [+0.0125, +0.0679]；A3 +0.0205 [+0.0072, +0.0322] 73/27 | INCONCLUSIVE | 分層描述有正向，主判定未過 | E |
| E-HYB（O1/ehyb） | label-free 與 DIFF/POLY 融合 | 6 組 288 條，spike gate κ | H_max A3 +0.376、A4 +0.349，NABDEV −0.072、NABU −0.106、SMD −0.076；κ 中位 A3 1.71 vs SMD 7.79；admissible set 空 | `NO_NONINFERIOR_CANDIDATE`；Stage B `NOT_RUN` | **不能**：第三種 router；只有 dataset-identity router 全勝 | E；720 SMD channel 被保留 |
| PPM／PXE／CPD | 相位條件記憶 | PPM Stage A 288 條 26,539 encode；TELCO 12 KPI 單次；PXE 0 encode；CPD 純合成 | PPM−APk3_ovl TELCO −0.0164 [−0.0599, 0.0204]（NOT_SUPPORTED）；PXE−kNN NABU −0.067、SMD −0.047、TELCO −0.052；CPD drift+period AP 0.9412→0.0270（erratum） | `PPM_INCREMENT_NOT_SUPPORTED`、`PHASE_I_STOP`、`P0_NO_GO_MECHANISM` | 排除：硬相位遮罩、score 層 PXE、CPD 乘性懲罰。**不能**：其他相位建模 | **TELCO 標籤已讀** |
| G1／G1N（O1/g1） | w28 vs w240 | A3 80 條 confirm；NAB 描述 | A3 ΔM1 +0.2451 [0.2229, 0.2656]；Art −0.0984、AdEx −0.1633 | A3 `G1_CONFIRM_PASS`；NAB `HARM` | 讀出幾何可重現量級（I65，充分性） | A3/NAB E |
| G2-D0/P0/P1/FC（O1/g2；**舊 G2＝coarse-to-fine，與本輪 G2 同名**） | 預算式 coarse-to-fine 是否可行 | CPU 反事實；FC 為 focus+context 渲染 pilot | D0 K=10 覆蓋 0.531 vs 隨機 0.165；P0 `P0_APPROX_VIABLE`（5 條）；P1 `P1C_GATE_FAIL`（gate 對 100% 窗口都通過）；FC `FC_PILOT_STOP`（A3 只恢復 ~10% 增益，門檻 50%） | `REFRAME`／`NEGATIVE_STOP` | 排除：該 gate 與該 FC 渲染。**不能**：實際 sparse-memory coarse-to-fine 局部重編碼（Issue #6 原案從未執行） | A3/NAB E |
| Fable DX-1/PXD-1/DX-2/DX-3（discovery_2026-11-10） | 表徵、像素密度、上下文、雙密度融合 | paper-11 492 條，ssh:kuo | 見 §4 與 §6 | `CONTINUE_VIT4TS_WITH_SCOPED_OEWK`；全探索 | 見 §4 | paper-11 全 E |
| G1A（next_round） | 固定 NCE 淺深相容分數 | 20 保留合成種子 201–220，10 臂 | 非線性 NCE 0.972954；joint kNN 0.965838；NCE−kNN +0.007115 [+0.005334, +0.008824]（<0.02） | `NO_DEMONSTRATED_INCREMENT`；NO-GO | 只否定這個 4-D 合成 NCE | 合成（種子 201–220 已用） |
| layer_probe／waveform_probe | 層抽取工程；配對波形響應 | 4 張 A3 TS2 影像；20 base×4 寬度 100 影像 | B12+共享 ln_post 與最終 token 差 0；width=1：B3 支撐質量 0.989 vs final 0.437 | 工程 PASS；機制診斷（oracle，非分數） | 不是偵測器證據 | A3 TS2 已讀；合成 |
| real_baselines／real_probe | 小樣本真實序列審查；插值介入 | 5 realAdExchange＋5 A3；1 序列＋8 sham | realAdExchange 點 AP：ORIG .3751、FIXED .3547、OEWK .3568、diff .1286；A3：OEWK .1067、diff .5937；插值 P-only 分數上升（−0.00255） | 探索；候選落在標註事件外（假陽性）；4/8 sham 落在事件區間 | 不能排除對真事件的修復 | NAB AdEx 已讀 |
| G2 本輪（masked-context B3） | 條件式參考＋觀察到的 B3 形態 | 合成種子 7101–7105（117 窗）；MSL_P-10 | G2 AP .05684；numeric contextual .10861；joint kNN .15457；DIFF .30344；reference_b3_OEWK3 .2271 vs …_column .0419；MSL_P-10 G2 AP .10042，raw concordance .37227，裁切 63.54% | `G2_FIXED_MASKED_CONTEXT_B3_NO_GO_ACCEPTED` | 只否定這個固定 scorer；見 §4 的缺格 | 合成；MSL_P-10 已讀；7201–7220 未開 |

---

## 2. 「已做完，不要再當新點子」清單（DONE）

每項附：做過什麼、在哪、結論。

1. **淺／深層融合與單層（B6/B9）**：E-LAYER A/B（B6、B9、LMIX 的分數層平均，M0 記憶）。LMIX 在 Stage B −0.0085 [−0.0288, +0.0118]（17/44）。G1A（淺深 NCE 相容分數）與 layer_probe/waveform_probe（B3/B6/B9/B12 抽取、局部性診斷）也已做。**注意**：B3 在 G2 的 reference 臂（`reference_b3_OEWK3` AP .2271）已跑過合成與 MSL_P-10；「B3 單層」並非全新。
2. **P-only／尺度消融**：E-LAYER PONLY；Paper11-Scale-P0（FULL/P/L/M）；E-EXPAND PONLY。P_ONLY>FULL 在 Yahoo 四組一致（重算：A1 .545 vs .511、A2 .882 vs .845、A3 .506 vs .455、A4 .358 vs .280），NAB/NASA 反向。
3. **多尺度自適應融合／router**：E-HYB（κ 方向錯）、Scale-P0（L/P 幅度比為 Simpson 型）；NO-GO 兩次。
4. **row/column 讀出變體**：只在 DX-1（column AP，讀出前診斷，P 尺度）與 G2（ink-weighted P-column，與 L/M 融合同時被拿掉）做過；**沒有一個乾淨的讀出變體對照在真實分數上執行**（見 §3）。
5. **max vs mean 池化**：兩視圖融合的 ZMEAN/ZMAX（DX-2，8 變體）；分數融合 H_mean/H_max（E-HYB）；記憶體 order statistic min/k3/median（MM、MA-P0）。**視窗內／縫合的 max vs mean（RD3）與 harmonic→mean/max 未測**（§3）。
6. **ink weighting**：僅 G2 內部（`legacy.py` L47–50，P-only）；不算「做過」。
7. **更高渲染解析度／px-per-pt**：G1（w28=8.6 px/pt）、PXD-1（T60 4 px/pt、WIDE_interp/tile）、DX-2/3 雙密度。GX（renderer 幾何）只有工程交付（`BLOCKED_PROVENANCE`、無分數）。
8. **視窗長度**：w28（G1）；w240/step 60 為預設。**w60/w120、step≠60 未測**。
9. **kNN k／排除變體**：k∈{1,3,median}、self/ovl、隨機排除 RX/RXF、近鄰互不重疊 OEWK_NT（+0.008 [−0.001, +0.018]）。k=2/5、排除寬度≠3 未測。
10. **數值差分混合（E-HYB）與 DIFF/Chronos/MP/POLY 融合**：E-HYB、PPM C2、DX-2/3（8 變體）。
11. **相位條件記憶**：MM-1/2（PCWK）、PPM、PXE、CPD；TELCO 單次確認 `PPM_INCREMENT_NOT_SUPPORTED`。
12. **centering／whitening**：Paper11-C、M-G0/G1。
13. **E-CTX 洩漏量測**（合成、w240）與其 E-CTX-1 算子 pilot 的**觸發條件已判未觸發**。
14. **Synthesis 的 Q-B（Yahoo 劣勢屬 memory 還是視覺管線）**：DX-1 已答（CLIP−RAWD Yahoo −0.106 [−0.125, −0.087]）。Q-A（寬畫布）：PXD-1 已跑（有混淆，§4）。
15. **Stage 2（VLM 刪除／增補）**：I38–I48，皆 12 條序列、替代 VLM，`INCONCLUSIVE`／`NO_GAIN`。
16. **反事實修復／插值**：real_probe（單序列單目標）；Reviewer 也認為只是單點診斷。

---

## 3. 「從未實際（有效）測試」清單（NEVER ACTUALLY TESTED）

證據來源以 `ARCH_dataflow_and_bottlenecks.md`（discovery 子報告，§1 與 §4–§5）為索引，並用我讀到的結果檔核對沒有後續執行。

| # | 構想 | 紀錄裡它在哪被提出 | 為何不算已測 |
|---|---|---|---|
| N1 | **Issue #6 原案：預算式線上 coarse-to-fine 局部重編碼** | `RESEARCH_STATUS_2026-10-24.md` L46：「did not deliver … experimental verdict」 | 後繼 G2-D0/P0/P1/FC 只做了 CPU 反事實（樂觀 hybrid：用整條 w28 全記憶，**不是**局部稀疏記憶）、記憶保真（5 條）、一個從不觸發的 gate、一個 FC 渲染 pilot。**命名撞車**：舊 `O1/g2` ＝ coarse-to-fine，本輪 `next_round/g2` ＝ masked-context B3，PR 評論裡的「G2 NO-GO」只指後者。 |
| N2 | **真實分數上的替代讀出**（bilinear 15→240＋top-60 列平均＋4 窗等權縫合） | RO-1 v2（`RO1_PROTOCOL_v2.md`）；ARCH 排名第 1 | Gate 0 純合成：主臂 GIR `RO_PURE_NOT_IDENTIFIABLE`（G0-c 在 FUSED_OR +0.0066<0.03）。BIL_MIN（VUS +0.03～+0.08）與 RO-INK 是**事後／次要**，依封存規則不得升為主臂，也從未上真實分數。top-60 列聚合（RD2）AUDIT-1 `TECH_BLOCKED`（A3 ink 可及列中位 208>200）。 |
| N3 | **ink-masked／前景限定的列聚合放進 legacy 讀出** | E-CTX 候選步驟 2（前景限定 collapse），但 errata E-a 撤回其對上游讀出的事後假說 | 唯一一次 ink 加權在 G2 `legacy.py` L47–50，與「P-only、拿掉 L/M 融合、1D 插值」捆綁。 |
| N4 | **B3-full-readout vs column-readout 2×2（Reviewer 第三輪建議）** | `comments.md` review 5901639192 §B | 重算 `g2/results/synthetic_means.csv`：26 臂中有 `reference_b3_OEWK3`（無條件參考＋完整 L/M/P 讀出）、`reference_b3_OEWK3_column`（無條件＋column），以及 `candidate_b3_context`（條件式＋column）；**缺「條件式＋完整讀出」這一格**，故 2×2 不完整。 |
| N5 | **任何稠密特徵 attention surgery**（NACLIP/SCLIP/ClearCLIP 類）作用於 CLIP patch token | E-CTX-1（V–V/NACLIP/STRIP_APPROX） | E-CTX-1 因 E2 未達 `HARMFUL_SPILLOVER_OBSERVED` 而**未觸發**；E-CTX 本身也只在 pixel-identical 合成介入上量 token 漂移，從未改 attention。 |
| N6 | **亞 patch 位移多版本（step≠60，如 15/20/30）或同窗亞 patch x 位移** | ARCH R3/RD3：step=60 與 patch 16 互質，同一點只落在 patch 內 {0,4,8,12} 四種偏移 | PXD-1 顯示「4 版本平均 vs 1 版本」本身 +0.0468（Yahoo VUS，重算 CSV 行 `versions`），但只測了標準 4 版本；**更多版本／更細偏移沒有測**。H4（同預算多視角）只在 w28、5 條。 |
| N7 | **淺層單層 token 加 ln_post 對齊（或各層同規則正規化）** | Fable 審查 #71 條；ARCH E2 列 | `ln_post` 單獨 UNTESTED；B6/B9 掛 `resblocks[5]/[8]` 的原始殘差（`elayer_score.py` L27–28），A0 走 `encode_image` 末端 ln_post。 |
| N8 | **配 OEWK 的淺層單層／融合** | Issue #71 H-SD2 | E-LAYER 全程 M0 median 記憶（`m0()`，`elayer_score.py` 約 L38–42）；G2 的 B3-OEWK 只在合成（種子 7101–7105）與 MSL_P-10 一條上跑過，且參考庫為 117 窗年代順序庫。 |
| N9 | **全域 detrend／min-max／ylim、線寬／marker／抗鋸齒、CLIP mean/std 正規化** | ARCH S1,S2,R2,I1 | grep 全 repo 未見改變它們的執行（ARCH §4）。 |
| N10 | **同一 240 點上下文的原生可變密度** | Issue #74；Fable 審查 | PXD-1 的 T60 同時改上下文 240→60；WIDE 的位置嵌入為 OOD；沒有一個臂「只改密度」。 |
| N11 | **受控注入因子實驗**（事件長度 ℓ × 密度 × 版本 × 表徵，同底序列） | Fable §G.1；Issue #74 Gate 1 | 提出但未執行。 |
| N12 | **縫合規則（RD3：max／窗內位置加權／中位）、harmonic→mean/max（B2）、尺度正規化融合（F1）、L/M 核大小（P2）、非 cosine 距離（D1）** | ARCH §4 | 未見執行。 |
| N13 | **跨序列／外部 normal reference；mean/medoid/coreset 原型** | ARCH MEM1/MEM2 | 未見執行。 |

---

## 4. 可能過早的 NO-GO（含最小檢查）

分類：(a) 單一來源 (b) 混淆對比 (c) 讀出／契約不一致 (d) 檢力不足 (e) 已知實作問題。

### 4.1 E-LAYER B6（A3 +0.0297；NABDEV −0.0189；Stage B `DATA_INSUFFICIENT` → 後來 HARM）

- **歷程**：B0 v1 eligible 4（標註 2）、v2 eligible 6（標註 4）均 `STAGE_B_DATA_INSUFFICIENT`（`runB/E_LAYER_B_STATUS.md`）；A1/A2 修正後（SMD 加入）才跑，結果 HARM。`DATA_INSUFFICIENT` 本身不是科學結論，且該狀態文件寫明 Stage A 在當時「unconfirmed」。
- **(b) 混淆對比 — CONFIRMED_DEFECT（程式碼）**：`elayer_score.py` L27–28 對 B6/B9 取 `resblocks[5]/[8]` forward-hook 的輸出（`o[:, 1:, :]`，殘差流，未經 `ln_post`）；A0 是 `encode_image` 的最後 block＋`ln_post` 輸出（`__call__` 約 L29–30 注解「identical to ms.vit_tokens for A0」，並以 gate ≤1e-6 對 FIXED 驗證）。因此 `B6−A0` ＝ 深度 ＋ 正規化 ＋（可能的）高範數／離群維度。layer_probe 顯示原始 token 平均範數 B3 4.93、B6 7.60、B9 13.08、B12 22.34，加共享 ln_post 後 28.28：未經 LN 的 cosine 距離與 LN 後的度量並不等價。`ERRATA_2026-11-04_Ea_Eb.md` 已承認。
- **(b) 只配 M0 — CONFIRMED_DEFECT（程式碼）**：`m0()` 使用 `ms.medref`（median 原型）。OEWK 在 paper-11 上是 +0.0681 的來源；淺層 token 配 OEWK 的組合從未算過。
- **(a)(c) Stage B 與 Stage A 的假說領域不同 — EVIDENCE_SUPPORTED**：Stage A 的訊號在 A3（點異常，DIFF 0.903）；Stage B 44 條中 SMD 40，標籤為 channel 層 `interpretation_label` 聯集（`E_LAYER_B_APPENDIX.md`：「not equivalent to the standard SMD multivariate benchmark ground truth」），且 A3 型來源沒有進 Stage B。B6 在這個領域 −0.05，是「直接替換在 SMD-proxy 上有害」，不是「B6 在點異常上無效」。
- **(d)/(a) Stage A 訊號脆弱 — CONFIRMED（重算）**：A3 下界僅 +0.0017–+0.002，NABDEV 閘門 −0.0189 對 −0.02 只差 0.0011；A3 AP 增益極小（I65_DIAGNOSIS：A0 0.116、B6 0.122、B9 0.118）；PONLY（0.495）比 B6（0.470）在 A3 上更好；B6−PONLY 在 Stage B −0.0342 [−0.0806, +0.0106]（含 0）。
- **仍成立、我不能挑戰的部分**：B6 直接替換 A0（M0、無 ln_post）在 SMD-proxy 上 HARM 為負向（SMD −0.0517、NAB-KC −0.0507、Stock −0.0154，三個來源方向一致；machine-cluster 後仍 −0.0507 [−0.0950, −0.0118]）。
- **最小檢查（推翻／確認）**：(i) 用已快取的 A3/A4/A1/A2 影像，B6 與 B12 以**相同**規則（皆過共享 ln_post，或皆不過）各算一次 M0 與 OEWK，預先固定一個主對比（B6_LN−A0，OEWK 記憶），報 A1–A4 各自與 SMD 的符號。2,500 影像量級、~30 s GPU（E-LAYER A 用 3,000 forward 39.3 s）。若 A4/A1/A2 上 B6_LN−A0 皆不為正，則「淺層對點異常有益」假說被推翻；若為正而 SMD 為負，則淺層是 regime-conditional。(ii) 不需要新資料即可看 PONLY×B6_LN 的交互作用。
- **文字層面過度延伸（CONFIRMED_DEFECT）**：`PAPER11_THREE_TRACKS_SYNTHESIS.md` §5「排除的方向」：「改用其他 encoder 層：B6 在未讀 SMD 上為 HARM」；`I65_DIAGNOSIS.md` L159「最反對：shallow-layer feature 融合」；L99 H-T「證據偏反對」。三者都把一個 M0、無 ln_post、單 regime 的負結果升格成整個方向的排除；前者的證據基礎（PH2 天花板、Stage B）與 Issue #71 自己的敘述（「此 NO-GO 僅否定 B6 直接替換」）不一致。`INDEXED`（PH2）。

### 4.2 PXD-1／DX（像素密度）

- **重算確認**：T60_FULL−W240_1V_FULL 逐 benchmark：A1 +0.056、A2 +0.111、A3 +0.269、A4 +0.185、MSL −0.112、NAB_AWS −0.125、AdEx −0.042、Art −0.186、Traffic −0.041、Tweets −0.098、SMAP −0.127；11 組等權 −0.010，序列加權 +0.0938（`pxd1_per_series_arm.csv`，與報告一致）。Yahoo VUS +0.1554 [0.1376, 0.1738]；Yahoo M1（零容忍）+0.1776，P-only M1 +0.2591。
- **(b) 混淆 — EVIDENCE_SUPPORTED（Fable 審查與本人閱讀一致）**：T60 同時改變 encoder 上下文（240→60 點）、L/M pooling 的時間跨度（縮 1/4）、tile 邊界 token 比例（4×）、記憶單位（重疊窗→不重疊 tile）、版本數（1 vs 標準 4）。WIDE 臂用內插或重複位置嵌入（OOD）；NASA 上 interp +0.056、tile −0.080，符號相反。
- **(a)(d) 單一密度水準、單一資料集群組內的符號分裂**：只有 4 px/pt；沒有 2 px/pt；符號與資料來源完全重合（Yahoo 合成 vs NAB/NASA）。唯一的同來源線索是 A1（n=64）：POINT +0.152（15）、MIXED +0.070（28）、LONG +0.035（5）、SHORT −0.052（16），檢力不足。
- **「Q-A 大致被推翻」過強**：被推翻的只是「這兩種位置編碼處理下，寬畫布能兩全」。
- **DX-2/DX-3 融合**：8 變體、事後挑選；DX-3 同密度對照使 P1 −0.018。這是「大贏小輸」，不是推翻。
- **最小檢查**：(i) 若 T60 token 仍保存在 kuo：以**時間跨度匹配**的 L/M kernel（4 px/pt 下 L=12×12、M=8×8）重算分數，只改 pooling，不重新 encode；看 NAB/NASA 的 −0.099／−0.120 是否消失。(ii) 同一批窗口 ×{1,2,4} px/pt ×4 重疊版本、固定 240 點上下文（#74 Gate 1/2 的設計）。(iii) A1 的 ℓ 分層在合成注入資料上重做（N11）。

### 4.3 G2（masked-context B3）的 NO-GO 之內的可疑點

- **(c) B3 column 讀出對 B3 有強烈、對 final 沒有的影響 — CONFIRMED（重算 `synthetic_means.csv`）**：`reference_b3_OEWK3` AP .2271／AUC .7166；`reference_b3_OEWK3_column` AP .0419／AUC .2421（低於機會）；`reference_final_OEWK3` AP .0556／AUC .4308；`reference_final_OEWK3_column` AP .0550／AUC .4356。column 讀出同時把 L/M 融合、2D bilinear＋top-60、列池化（ink 加權和）換掉（`legacy.py` L40–60），Reviewer 已指出不能單獨歸因於柱狀池化。G2 candidate／unconditional／random-context 全部 AUC <0.5（.3175／.3353／.3299），說明失敗發生在三者共用的 column 讀出而非條件式檢索本身；**未能把「條件式參考選擇」的貢獻與讀出分開**（缺 N4 的那一格）。
- **(e)? OEWK 在這個合成庫上反而遠不如 FIXED — EVIDENCE_SUPPORTED（重算）**：`reference_final_FIXED` AP .2438、AUC .8471，`reference_final_OEWK3` AP .0556、AUC .4308；與 paper-11 的 OEWK≥FIXED 方向相反。117 窗年代順序庫（原 33 窗版本不合格）與重複 motif 結構可能是原因，未隔離。這代表此 fixture 不是檢驗「OEWK 系」的有代表性場景。
- **(d)** 5 seed、96 正例／1440 取樣點，Reviewer 已要求只做描述性分解。
- **最小檢查**：Reviewer 建議的 2×2，只用已存 token/score，同一庫同一 scorer，補上「條件式＋完整 L/M/P 讀出」一格；若需新 GPU／調參則停止（Reviewer 原文）。

### 4.4 其他

- **E-ALIGN Stage 0 `E_ALIGN_STOP_NEGLIGIBLE` 被後續推翻（EVIDENCE_MAP 列 1）**：偏移中位數 −2 被判可忽略，但 FIXED 在 A3 +0.0500、A4 confirm +0.0210。這是「預註冊偏移門檻與影響大小不對應」的先例；對 RD3（縫合偏差）等「小偏移」類 NO-GO 要保持警覺。
- **Paper11-Scale 的 `SP` 不顯著（Holm 0.0576，raw 0.0288）與序列加權 +0.0283**：不顯著取決於 11 組等權與 Holm-3；但「FULL 為折衷」因為 NAB/NASA 與 Yahoo 相反，單尺度本身是有條件的。這只是 (b)/(d)：沒有證據說 FULL 最優，也沒有證據說 P 最優。
- **G2-P1 `P1C_GATE_FAIL`（gate 在 100% 窗口都通過）**屬 (c)：gate 的閾值（mean+2std 的最長連續高分段）選得讓它永不啟動，等於測了「always refine」（A3 +0.1565，NAB 受損），沒有真正測 selective coarse-to-fine。
- **PH2 A3 天花板（INDEXED）**：Issue #71 已承認 A3 上 slope-only AUROC=1.000 是 positivity／ceiling 混淆，不能用來證明 CLIP 沒有額外資訊。

---

## 5. 資料曝光帳

| 資料 | 讀標籤的紀錄 | 狀態 |
|---|---|---|
| Yahoo A1–A4、NAB 6 族、NASA MSL/SMAP、TSB-AD-U Eva/Tuning | 多輪（E-EXPAND、E-ENC、MM、Paper11、DX、PPM…） | 已讀；僅探索 |
| TSB-AD-U X/Z（含 Exathlon 30 檔=16 unique）、E-ENC | 已讀 | 排除（HOLDOUT_AUDIT.md） |
| UCR 82／WSD 79 | MM-3 P3 後已讀；P0 排除的 58+11+6 非乾淨 | 無經稽核的殘餘（EVIDENCE_MAP §3） |
| SMD：E-LAYER Stage B 40 channel（23 台）；之後作 E-HYB/PPM 的 ELB_SMD | 已讀 | 已讀 |
| SMD：720 條 `NOT_SELECTED_QUOTA`（28 台，E-LAYER 未讀僅 5 台、121 channel） | 未渲染、未評分、未讀逐點標籤；但**已依 label-presence≥1 預篩**，且屬同一 SMD family | 只能算「machine-disjoint 5 台 within-family」候選；是否在遠端仍可用，記錄未寫（資料來自 A2 的 OmniAnomaly 下載；是否仍留在遠端為我的推測，記錄未寫） |
| TELCO 12 KPI | PPM TELCO：「first and only read」`TELCO_labels_test.csv`（`PPM_TELCO_RESULT.md`） | **已讀**；EVIDENCE_MAP §3（11-04）未列，帳本過時 |
| MSL_P-10 | G2 本輪（131 正例） | 已讀（單一軌跡） |
| NAB realAdExchange 5、A3 5 | real_baselines/real_probe | 已讀 |
| SWaT（48 事件／正常案例）、HAI、SKAB valve1/1 | 早期 P0.x、HAI 路線、MG2 | SWaT 探索；SKAB 家族排除 |
| 合成種子 | MM-1/P1、SYN-1、P0-C、CPD、G1A 種子 201–220、G2 7101–7105 | 7201–7220 **保留未開**；G1A 的 201 號種子曾有 generator-invariant 檢視（G1A_AMENDMENT_2） |
| 外部候選 | PSM（條件式，未過 source gate）、CESNET-TimeSeries24（無事件標籤）、Exathlon/SKAB（排除） | 無任何一個已清空 |

結論（依 repo 記錄）：**沒有乾淨的 confirm 來源**；`HOLDOUT_AUDIT.md` 結論 `CONFIRM_BLOCKED_NO_UNSEEN_SOURCE` 類。其「使用者明令禁止」的字句已被其附錄自行修正為研究協定的保守選擇。

---

## 6. DIFF 與 CLIP 臂的比較總表（目標區）

指標為 VUS-PR（除非另註）。CLIP 臂＝FULL（OEWK，`p11sc_per_series_arm.csv`，重算）或 FIXED。「DIFF>FULL」＝序列數。

| 來源 | n | CLIP 臂 | DIFF | 其他簡單臂 | 誰贏 | 出處 |
|---|---|---|---|---|---|---|
| Yahoo A1 | 64 | FULL .511／P_ONLY .545／FIXED .535 | .558（36/64>FULL） | Chronos .591 | 簡單略勝，近平手 | p11sc csv；`p11ma_macro_vus_table.csv` |
| Yahoo A2 | 100 | FULL .845／P_ONLY .882 | .656（8/100） | Chronos .950（91/100>FULL） | **CLIP>DIFF**；Chronos>CLIP | 同上 |
| Yahoo A3 | 100 | FULL .455／FIXED .440／P_ONLY .506 | **.903**（97/100） | Chronos .881、MP .476 | **DIFF** | 同上；E-LAYER A |
| Yahoo A4 | 100 | FULL .280／FIXED .268 | **.689**（94/100） | Chronos .739 | **DIFF/Chronos** | 同上 |
| NAB Art | 6 | FULL .680 | .136（0/6） | **MP .720**、POLY .500 | CLIP>DIFF；MP>OEWK | `p11ma_macro_vus_table.csv` |
| NAB AdEx | 5 | .376 | .169（1/5） | POLY .346 | CLIP | 同上 |
| NAB AWS | 16 | .492 | .151（1/16） | POLY .465 | CLIP | 同上 |
| NAB Traffic | 7 | .558 | .185（1/7） | POLY .538 | CLIP | 同上 |
| NAB Tweets | 10 | .352 | .128（0/10） | POLY .257 | CLIP | 同上 |
| NASA MSL | 27 | .608 | .146（2/27） | Chronos .320 | CLIP | 同上 |
| NASA SMAP | 53 | .669 | .137（3/53） | MP .456、Chronos .321 | CLIP | 同上 |
| 11 組等權 | — | FULL .530；FIXED .462 | .350 | Chronos .422、MP .326 | CLIP | `p11ma_macro_vus_table.csv` |
| SMD（E-LAYER B，proxy 標籤） | 40 | A0(FIXED) .426 | .165 | MP .090 | CLIP | `E_LAYER_B_RESULT.md`（重算 `elayer_B_per_series.csv`） |
| NAB realKnownCause | 2 | .253 | .112 | MP .086 | CLIP（n=2） | 同上 |
| TSB-AD-U Stock | 2 | .801 | **.968** | MP .839 | **DIFF**（n=2） | 同上 |
| E-HYB ELB_OTHER | 4 | A0 .527 | .540 | POLY .563 | 近平手（n=4） | `ehyb_A_per_series.csv` 重算 |
| NABDEV／NABU（FIXED） | 11／33 | .336／.393（OEWK .542／.464） | .151／.151 | POLY .430／.417、MP .462／.149 | FIXED 輸 POLY/MP；OEWK 贏 | E-HYB、MMD posthoc |
| TELCO | 12 | OEWK .621、M0 .334、PPM .605 | .134 | MP .207、POLY .122、RAW_APk3_ovl .417 | CLIP | `PPM_TELCO_RESULT.md` |
| UCR（P3） | 82 | OEWK .483、M0 .192 | .048 | **MP .395**、POLY .135 | CLIP>DIFF；MP 接近 | 重算 `p3_per_series_arm.csv` |
| WSD（P3） | 79 | OEWK .646、M0 .626、med .662 | .171 | POLY .385、MP .025 | CLIP | 同上 |
| TSB-AD-U X（188） | 188 | FIXED .459（POINT .343） | .175（POINT .631） | TimesFM POINT .794 | 全體 CLIP；POINT 層簡單方法勝 | `E_EXPAND_RESULT.md` |
| real_baselines 點 AP | 5 realAdExchange | OEWK .3568、ORIG .3751 | .1286 | median .1186、seasonal .1431 | CLIP | `real_baselines/RESULT.md` |
| real_baselines 點 AP | 5 A3 | OEWK .1067 | .5937 | median .5585 | **DIFF** | 同上 |
| G2 合成（AP，5 seed） | 5×1440 | final-FIXED .2438（AUC .8471）、B3-OEWK3 .2271 | .3034（AUC .8196） | Chronos .1725、joint kNN .1546 | DIFF（AP）；FIXED 的 AUC 反高於 DIFF | `g2/results/synthetic_means.csv` |
| G2 MSL_P-10（AP） | 1 | final-FIXED .0737、B3-OEWK3 .1293 | .0916 | raw concordance **.3723**、numeric contextual .1647 | 簡單數值最強；CLIP 與 DIFF 皆低 | `g2/RESULT.md` |
| PXD-1 密度後（Yahoo VUS） | 364 | T60 P-only .658 | .701 | Chronos .790、RAWD(1px) .652 | 密度提升後仍輸 DIFF/Chronos | 報告 §E.2 |

**目標區（讀出改進可能有意義）**：Yahoo A3/A4（以及 A1 的一半）的點異常合成序列、TSB-AD-U POINT 層、MSL_P-10 這類單軌跡。其餘（NAB、NASA、SMD、TELCO、UCR、WSD）CLIP 已遠勝 DIFF，讀出改進的邊際價值受 NAB/NASA 的反向損傷約束（PXD-1、G1N）。而在目標區，Chronos／TimesFM 同樣更強（POINT 層 .835 vs FULL .493，Synthesis §3.3），因此任何讀出改進都須與 DIFF、Chronos 並列，且要顯示 NAB/NASA 的損失。

---

## 7. 我不能挑戰的既有結論

1. OEWK−FIXED +0.0681 [+0.0475, +0.0902] 只對 NAB/NASA（重算 NAB 各組 OEWK−FIXED：Art +0.376、AWS +0.104、Tweets +0.072、AdEx +0.001、Traffic −0.011；Yahoo 四組平均 ≈ +0.001）；MM-3 UCR +0.2901 的封存確認（範圍 family 內）。
2. E-LAYER B6 直接替換在 SMD-proxy 上 HARM（三來源方向一致）。
3. PXD-1／DX-1 的原始數字（我重算 T60−W240_1V 一致），及其「符號依來源分裂」的描述。
4. G1A、G2（本輪）對各自固定候選的 NO-GO；G2 的 182 行指標由 maintainer 重算，我未重跑，只用 CSV 核對。
5. PPM/PXE/CPD/Paper11-C 的 stop。
6. 沒有乾淨 confirm 來源。

## 8. 建議的判別實驗（皆未執行；需 Reviewer／owner 授權）

1. 淺層／ln_post 對齊 × OEWK 的小因子實驗（§4.1 檢查 i），主對比事前固定為單一格。
2. G2 缺格：條件式參考＋完整 L/M/P 讀出（只用已存 token）。
3. 密度解耦：時間跨度匹配的 pooling kernel（若 T60 token 仍在）；#74 的受控注入因子設計。
4. 更多重疊版本（step 30／20／15）對 +0.0468 版本平均效應的劑量反應（N6）。
5. RO-1 的 BIL_MIN／RO-INK 作為**新協定**（揭露事後挑選），先 Gate 0 再 Gate 1。
