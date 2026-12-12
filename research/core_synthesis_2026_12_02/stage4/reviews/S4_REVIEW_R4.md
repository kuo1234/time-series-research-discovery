# S4_REVIEW_R4｜Stage 4 第四輪獨立反方審查

> 來源：Owner 以網頁版 GPT 對 repo 進行的獨立審查，Owner 於 2026-12-07 轉交主模型。審查版本：commit `0ad8258ac3df733313e4e04beda77a1e7e73227a`。以下為原文內容（移除網頁介面的圖表殘留、勾選框計數與「複製」按鈕文字；圖表改以文字敘述保留其數字）。主模型處理：執行前必須修正的項目見 `agents/S4_MAIN/MAIN_LOG.md`「E21-A2 修正案」。

## 審查判決：REVISE_BEFORE_ANALYSIS（暫不放行）

審查對象 Draft PR #104；審查版本 `0ad8258`；研究協定 E21-A1；研究假說 WORTH_TESTING；評估器執行：需要 E21-A2；E21-A1 真實結果曝光：無；GitHub 操作：唯讀。所有相對路徑以 `research/core_synthesis_2026_12_02/stage4/` 為根目錄。

## 0. 核心判斷

相較於 R3，E21-A1 已經有實質改善，不是單純修改文件：DEV-A 的 RR 與各臂效能已改為同一次距離矩陣計算；τ 候選改為來源組加權；加入固定政策控制與退化路由判決；增加 RR 退化防護、反方診斷及合成機制對照；將路由假說是否成立與是否值得外部確認分成兩層判決；將判決寫進正式分析程式。但我仍然不建議直接執行目前的 `e21a_analyze.py`。剩餘問題主要集中在輸入完整性、特殊情況處理、路由有效性的定義及部分診斷契約，而不是研究方向本身。

## 1. 獨立重算：資料清單與來源分組

【中】【事實】R3 指出的 DEV-B 組數錯誤已正確修復。

| 資料分層 | 序列數 | 來源組數 |
|---|---|---|
| DEV-A MULTI | 194 | 185 |
| DEV-A UCR | 75 | 18 |
| DEV-A NONUCR | 20 | 20 |
| **DEV-A 去重合計** | **289** | **222** |
| DEV-B MULTI | 137 | 136 |
| DEV-B UCR | 76 | 13 |
| DEV-B NONUCR | 21 | 21 |
| **DEV-B 去重合計** | **234** | **169** |
| DEV-B 排除 PROTO | 188 | 165 |
| DEV-B UCR 排除 PROTO | 30 | 9 |

獨立檢查：E21 清單 523、重複 ID 0、manifest 1,120、manifest 重複 0、group／split 不一致 0、DEV-A／DEV-B 共用來源組 0、PROTO 涉及 DEV-B 序列 46、PROTO 來源組 4。此部分可以接受；這證明的是 repo 內凍結清單與 manifest 一致，尚不等於遠端實際產出的每筆結果均符合清單。證據：`e21_list.csv:1–524`、`dev_split_v1.csv:1–1121`、`MAIN_LOG.md:236`。

## 2. R3 §12 的 11 項要求逐項驗收

| R3 要求 | 嚴重度／證據 | R4 判定 | 理由與位置 |
|---|---|---|---|
| 1. 修正 DEV-B 組數、核對清單 | 【中】【事實】 | 已解決 | 獨立重算全部一致。`MAIN_LOG.md:236` |
| 2. E20／E21 完整性 fail-closed | 【嚴重】【事實】 | 部分解決 | 尚未驗證 JSON 內部序列 ID、原始 T、版本及 RR 欄位完整性。`e21a_analyze.py:29–74` |
| 3. 固定分片、續跑及禁止靜默覆寫 | 【中】【事實】 | 部分解決 | 已修正剩餘清單重新分片問題，但沒有鎖定 N，也沒有並行寫入互斥。`e21a_router.py:47–54,105–112,158` |
| 4. DEV-A RR 與效能來源一致 | 【嚴重】【事實】 | 已解決 | RR、readout、metrics 共用同一組 S grid，E20 不再參與選模。`e21a_router.py:138–151` |
| 5. RR 退化防護 | 【嚴重】【事實】 | 部分解決 | 一般 NaN fallback 正常；非有限白化、全無有效 RR 仍未完整處理。`e21a_router.py:62–97,138–141`、`e21a_analyze.py:71–74,92–97` |
| 6. Top Patch 定義與排名 | 【中】【事實】 | 已解決 | 固定 23 patches、stable sort、保存 top-window 與參考數統計。`e21a_router.py:39,57–97` |
| 7. τ 候選權重、平手及固定政策 | 【中】【事實】 | 部分解決 | 組加權正確，但候選合併後的高原定義仍有歧義，且缺空集合防護。`e21a_analyze.py:92–142` |
| 8. RR 反方控制 | 【中】【事實】 | 部分解決 | 已事前登記 RRk、RRsym、RRrand 與 toy，但沒有完整實作所有組級 Spearman。`MAIN_LOG.md:243`、`e21a_analyze.py:215–222` |
| 9. 主要判決、Oracle Gap 防護 | 【嚴重】【事實】 | 已解決 | A／B 判決與 Oracle Gap 公式基本完全符合修正案。`e21a_analyze.py:175–213` |
| 10. 完整 DEV-B／no-PROTO 判讀 | 【嚴重】【事實】 | 已解決 | no-PROTO 已成為外部確認必要條件；揭露 DEV-B 的歷史曝光。`MAIN_LOG.md:246–248`、`e21a_analyze.py:169–170,194–213` |
| 11. 具名修正案、保存原始凍結規則 | 【中】【事實】 | 已解決 | `dd49b90` 確實包含 E21-A1 事前規則；toy CSV 於其後提交。`MAIN_LOG.md:234–249` |

已解決 6／11、部分解決 5／11、完全未解決 0／11。這一輪的剩餘問題不是推翻 E21-A1，而是使其符合原本承諾的研究與執行契約。

## 3. `e21a_router.py` 詳細審查

### 3.1【輕】【事實】Top-23 Patch 與 RR 定義正確
s_w^(j) = 各臂自行選出 Top-23 patch 的平均；r_w = s_w^x30 / s_w^k3；RR = median_{Top_x30} r_w / median_{OK} r_w；n_top = max(3, ⌈.01 n_ok⌉)。`ceil(22.5)=23` 的修正正確；視窗排名使用 stable sort。論文應明確描述：這是兩種近鄰統計各自最高分 Patch 的聚合比例，不是相同 Patch 的逐位置距離比例。證據：`e21a_router.py:39–43,57–83`。

### 3.2【中】【推論】`n_ok < 10` 與 `structural` 防護合理，但不能視為充分條件
當 c_w ≤ 10 時 k30 ≤ 3，x30 平均不會大於第三小距離，structural 防護有數學依據。獨立重算 523 條：長度對應 523/523、最短 1,000 點、零合法參考序列 0、全視窗參考數中位數 ≤ 10 有 8 條（依全視窗結構，非 E21-A1 經 ok 過濾後的 structural 數）。仍有限制：10 個高度重疊視窗不代表 10 個獨立觀測；可能只有部分視窗是 structural 但剛好是最高分視窗；短序列 ntop ≥ 3 的選取比例可能遠高於名義的 Top 1%。**建議保留現有門檻，不再調整 10、1e-6 或 1e-12**，只需寫清楚限制。輕微：`k30_med` 是先取 c_med 轉整數再算 ceil，不必然等於實際 k30 的中位數，建議改名或直接計算。證據：`e21a_router.py:70–97`、`e20_equal_count.py:60–79`、`data_manifests/dev_series_v1.csv`。

### 3.3【中】【推論】fallback 到 PCW-x30 合理，但會改變主要估計對象
RR 無效時主要配對差為 0；整體估計 Δ = (1/G)Σ_g (1/n_g)Σ_{i∈g} I_i (VUS_k3,i − VUS_x30,i)。若研究問題是「包含 fallback 的完整路由政策能否改善 PCW-x30」，這是正確的估計方式，但它不等於「RR 在可路由序列中的辨識能力」。合成示意：非 fallback 覆蓋率 70%、非 fallback 平均 +.050 → 完整政策 +.035。DEV-A 與 DEV-B 覆蓋率不同時，完整政策效能可能明顯不同；fallback 也可能稀釋負效益，使政策看起來更安全。建議 E21-A2 加入固定診斷（不改主要比較）：各 split 的 valid／invalid／structural／fallback 比例、逐序列與來源組等權覆蓋率、各 stratum 覆蓋率、eligible-only 路由效能（標記為診斷）、ALWAYS_X30／ALWAYS_K3 與自適應政策選擇比例分開呈現。不建議移除 fallback，也不建議增加新的成功門檻。證據：`MAIN_LOG.md:240,246`、`e21a_analyze.py:80–89,100–106,178–181,222`。

### 3.4【嚴重】【事實】非有限 PCW token 的 fallback 承諾無法實際完成
PCW token 非有限時，程式跳過 RR 也跳過 PCW-k3／PCW-x30 的效能計算，analyzer 又要求四臂兩指標都存在。PCW 白化拋出例外（例如完全退化的 covariance 在 `w ** -0.5` 得到非有限值）不會被 token 檢查捕捉。E21-A2 必須區分：(1) RR 無效但兩個 PCW 評分臂有效 → 合法 fallback；(2) PCW 評分本身無效 → 評估器 fail-closed，不得假裝 fallback 成功。不建議此時增加 whitening regularization 或改 fallback 為 RAW。證據：`e21a_router.py:138–158`、`e21a_analyze.py:50–54`、`e8_pw_design.py:25–30`、`e3_whiten_mech.py:24–30`。

### 3.5【中】【事實】RR 的無效視窗修復，不等於評分路徑修復
評分路徑仍呼叫 `lab.readout()`，其中 `np.nan_to_num(grid, posinf=0.0)` 會把無參考視窗當成零分。凍結的 523 條不存在零合法參考視窗，因此這是潛在缺陷而非已發生的污染；執行前只需確認 min_w c_w ≥ 1。未來評估外部資料時再修正 readout 對無有效參考的契約。證據：`lab.py:151–164`、`e20_equal_count.py:60–79`、`e21a_router.py:147–148`。

### 3.6【中】【事實】分片與原子寫入大致正確，但「不可覆寫」不是完全成立
相同 N 下分片穩定、刪除已完成項目不改變分片、不依賴 Python 隨機 hash、JSON 與 NPZ 各自原子替換：正確。未實作：JSON／NPZ 共同原子提交、續跑檢查既有 JSON 版本、避免兩個 worker 同時覆寫、將 N 綁定 run manifest。文件寫 `sha256(name) mod N`，實際用前 32 bits。`os.replace()` 是原子替換，不是禁止覆寫。不要求重跑全部 router，只要求確認本次所有 worker 的 N 一致、沒有重疊 assignment、既有結果的 code_sha 符合預期，這些檢查可以不揭露 RR 與效能數字。證據：`e21a_router.py:44–54,105–112,122–123,152–159`。

## 4. `e21a_analyze.py` 逐段審查

### 4.1【嚴重】【事實】Fail-closed 沒有完整驗證序列身分
沒有驗證 `d["series"] == r["name"]`；只檢查 JSON 內 ID 彼此不重複，同組兩條序列互換可能通過。`bool(d.get("crop")) == bool(r["crop"])` 使缺 crop 欄位在預期 False 時通過，字串 "False" 會被轉成 True。必須修正：JSON 的 series 與檔名及清單一致；清單與 manifest 無重複 ID；crop 必須是合法布林值；驗證凍結清單的 SHA-256；欄位不存在、JSON 損毀時明確 INVALID_INCOMPLETE。證據：`e21a_analyze.py:29–66`。

### 4.2【嚴重】【事實】T 與視窗數只做到內部自洽，沒有做到原始資料一致
應以 `data_manifests/dev_series_v1.csv`（523 條皆可對應）驗證 expected_T = min(original_T, 40000) if crop else original_T，並驗證 n 與 n_ref。`no_positive` 不能只因 JSON 寫了就排除，需可靠證據。證據：`e21a_analyze.py:48–59,69–70`、`e21a_router.py:117–125`。

### 4.3【嚴重】【事實】RR 有效性判斷使用 `notna()`，而不是有限數值檢查
`notna()` 對 ±inf 為 True；structural 欄位不存在時預設 False。建議驗證 RR 型別、原因碼及結構性欄位後建立 valid = rr_finite & rr_reason_ok & ~structural & (n_ok ≥ MIN_OK)；保留無效原因；允許 `too_few_ok_windows` 合法地缺少後續統計欄位。證據：`e21a_analyze.py:71–74`、`e21a_router.py:74–97,156–158`。

### 4.4【嚴重】【事實】全無有效 RR 時，`wquantiles()` 會觸發 IndexError
已以合成資料重現。應區分：輸入缺失或損毀 → INVALID_INCOMPLETE；完整資料但沒有可用 RR → NEGATIVE_DEGENERATE_TAU；RR 存在但最佳為固定臂 → NEGATIVE_DEGENERATE_TAU；RAW 次要分析無法計算 → 保留 PCW 主要判決、標記 RAW 診斷不可用。證據：`e21a_analyze.py:92–97,109–142,157–183`。

### 4.5【輕】【事實】`wquantiles()` 的組加權公式基本正確
每個至少有一條有效 RR 的來源組總權重 1，以加權經驗 CDF 的 inverse 取分位數；不需改成插值。完全無有效 RR 的組不參與 τ 候選分布，但仍透過 fallback 影響政策效能目標；這種不對稱合理。

### 4.6【中】【事實】候選去重與固定政策控制基本合理，但高原中點有歧義
相同路由 mask 的 τ 候選合併，保留首次出現者；longest-run 在去重後的候選索引空間計算。建議不改變選模規則，而在 E21-A2 明確凍結：相同 mask 保留最先出現的 q／τ；最長連續區段以去重後索引計；等長且與 q50 距離相同時取較低分位數；ALWAYS_X30 與 ALWAYS_K3 平手時優先 ALWAYS_X30；保存原始候選到去重後候選的對應。不主張改成最寬分位數區間。證據：`e21a_analyze.py:109–142`、`MAIN_LOG.md:242`。

### 4.7【中】【事實】`routed()` 對 NaN 的處理正確，固定政策例外需要說明
數值 τ 下 NaN RR 走 x30，正確。ALWAYS_K3 讓無效或 structural 序列也走 k3；接受現行實作，不應改成混合政策。文字應區分：數值 τ 時 invalid／structural 必須 fallback；ALWAYS_K3 不使用 RR；若 DEV-A 選中固定對照，Level A 自動判為退化路由。

### 4.8【輕】【事實】`frac_k3` 索引計算正確
以非連續索引 [10,21,32,43] 抽 [21,43] 測試，預期 .5、實得 .5。前提是 index 唯一（成立）。`frac_k3` 是逐序列等權，建議補 `frac_k3_group_weighted`。

### 4.9【輕】【事實】`gboot()` 的組級配對正確
先組內平均 A、B，再算組差、對組差重抽 10,000 次。限制：來源組視為近似獨立；CI 不包含 τ 選模本身的不確定性。不需改成 nested bootstrap；建議對空子群、缺值及預期 stratum 消失設防護。

### 4.10【輕】【事實】Level A 判決完全符合 E21-A1 主要規則
四條判準與程式一致；Oracle 先逐序列取大再組平均，正確；Oracle Gap < .01 時 gap-closed 為 NaN，合理。Oracle 不受 RR 有效性限制，是完整候選臂的理論 Oracle，不是 fallback-constrained router 的上限；可補 constrained Oracle 作診斷，但不得取代原始分母。

### 4.11【中】【事實】Level B 公式符合修正案，仍有空分層漏洞
七個條件全部正確實作；但 `for s in sorted(B.stratum.unique())` 只檢查實際留下的 strata，應由凍結清單取得預期分層。三個強基線的傷害判準使用點估計，符合 A1，不應改寫成需要 CI 下界 > −.010。證據：`e21a_analyze.py:191–213`。

### 4.12【中】【推論】δ_min = +.015 與 −.010 傷害容許可以接受
+.015 ≈ DEV-A Oracle Gap .048 × 30%，在結果曝光前固定，具研究設計合理性；應稱為「事前固定的最低研究增量與外部確認資源投入門檻」，不是已證明的實務最小重要差異。−.010 只表示願意容許的點估計損失，不是統計非劣效。

### 4.13【中】【事實】反方診斷與修正案文字尚未完全一致
修正案承諾四種統計量的 AUROC 與組級 Spearman，程式只對 RR 計算 Spearman。AUROC 逐序列等權、Spearman 組平均，估計對象不同；AUROC 沒排除 structural；Spearman 的 RR 與效能平均可能來自不同樣本。建議：記錄配對序列與組數；同一診斷用相同有效樣本；分開報告全部有限 RR 與 operationally valid RR；補齊四種組級 Spearman；不得以診斷結果重新選擇主要 RR。

### 4.14【中】【事實】RAW 與次要診斷可能阻斷正式主要判決
現行順序是 PCW → RAW → results.csv → Level A／B → 診斷 → decision.json，次要分析失敗可能使主要判決無法寫出。建議先完成、原子寫入主要決策，再將次要結果及診斷附加至獨立 artifact 或以錯誤狀態封裝；`json.dumps()` 使用 `allow_nan=False`、不可計算者為 null；以 run ID、輸入 fingerprint 或獨立輸出目錄避免舊結果被誤認。

## 5. 獨立合成單元測試

在隔離環境逐段轉錄 `gmean()`、`gboot()`、`wquantiles()`、`routed()`、`choose()` 等核心函式測試，未執行正式 `e21a_analyze.py` 頂層程式，未使用任何 E21-A1 遠端結果。

| 測試 | 預期 | 實際 | 判定 |
|---|---|---|---|
| 組加權分位數 | 大來源組不因衍生序列而過度加權 | 正確 | PASS |
| NaN RR 數值政策 | fallback x30 | 正確 | PASS |
| ALWAYS_X30 | 全部選 x30 | 正確 | PASS |
| ALWAYS_K3 | 全部選 k3 | 正確 | PASS |
| 固定政策勝出 | 判為退化政策 | 正確 | PASS |
| 全部有效 RR 相同 | 合併重複路由 | 正確 | PASS |
| 非連續索引 frac_k3 | 正確取得子群 mask | 0.5 | PASS |
| 組級配對 bootstrap | 依組差值抽樣 | 正確 | PASS |
| 全部 RR 無效 | 合法退化判決 | IndexError | FAIL |
| 非有限 RR | 判為無效 | inf 可通過 notna | FAIL |
| JSON 身分與檔名不一致 | 拒絕 | 可能通過 | FAIL |
| 缺少 crop 欄位 | 拒絕 | 預期 False 時通過 | FAIL |

8 PASS、4 FAIL（本次獨立構造，非 repo 既有測試套件）。組加權分位數測試（a1 .1／.5、a2 .2／.5、b1 .8／1、c1 NaN）得 q50 = .2、q55 = .8，符合定義。全無有效 RR 時 `choose()` 實際得到 `IndexError: index 0 is out of bounds for axis 0 with size 0`，應列為 E21-A2 必修。

## 6. `e21a_toy.py` 與 `e21a_toy.csv`

### 6.1【輕】【事實】事前預期有 Git 歷史支持
`dd49b90` 版 MAIN_LOG 已包含「PCW_RR(repeat5) > PCW_RR(single) 於 3 個來源都成立」，toy CSV／log 之後才新增。Git 歷史無法獨立證明遠端執行者在提交前從未看到未提交的數字，這部分依賴執行紀錄與聲明。

### 6.2【輕】【事實】Toy 的事前方向預期 3/3 成立
| 來源 | Single RR | Repeat5 RR | 差值 |
|---|---|---|---|
| SVDB-17 | .7960 | .8387 | +.0427 |
| SVDB-1 | .9241 | .9610 | +.0369 |
| MITDB-3 | .7223 | .8554 | +.1331 |

反方證據：三個來源中有兩個的 none RR 仍高於 repeat5 RR。RR 能在這三個對照中區分 single 與 repeat5 的相對方向，但不能直接視為能區分正常序列與重複異常的統計量。

### 6.3【中】【推論】Toy 支持遮蔽假說，但 MAIN_LOG 的「確實產生 k3 遮蔽」過度
Repeat5 三個來源皆 PCW-x30 優於 PCW-k3，但 toy 同時改變異常出現次數、異常總點數與 prevalence、全序列正規化統計、PCW 共變異數、參考視窗中的局部型態分布，也沒有追蹤最近鄰是否來自其他異常副本。建議改為：「在三個預先指定的合成注入來源中，repeat5 條件下的 PCW-k3 效能均低於 PCW-x30，且 RR 相對 single 條件均上升，結果與重複異常近鄰遮蔽假說相容，但未直接辨識近鄰來源及其因果機制。」不要求新增 toy 或擴大樣本。

### 6.4【中】【推論】RAW RR 的訊號可能比 PCW RR 更強
RAW RR 的 repeat5 − single 差值在三個來源都高於 PCW RR，RR 捕捉的訊號可能不是 PCW 專屬，而與參考密度、近鄰數及聚合方式有關。n=3，不能推論 RAW 在真實資料上路由更好，也不能據此改主要假說。PCW 的三個 single／repeat5 組合 RR_pct 都等於 0，尚未證明 RR 升高來自相對隨機選窗的高比例異常結構。

## 7. E20 次要審查

### 7.1【輕】【事實】E20 的交互作用公式正確
I = (x30 − o30) − (m3 − k3)；I_geom = I_PCW − I_RAW；先組內平均、再 factorial contrast、再對組差 bootstrap，程序正確。

### 7.2【輕】【事實】E20 完整數字獨立重算一致
| 交互作用 | 獨立重算 | 提交值 | CI（提交值） |
|---|---|---|---|
| RAW VUS-PR | +.014205 | +.014205 | [.005950,.022590] |
| PCW VUS-PR | +.066629 | +.066629 | [.044040,.089819] |
| 三因子 VUS-PR | +.052424 | +.052424 | [.032618,.073131] |
| RAW AUC-PR | +.013468 | +.013468 | [.005368,.022192] |
| PCW AUC-PR | +.028829 | +.028829 | [.005768,.053542] |
| 三因子 AUC-PR | +.015361 | +.015361 | [−.005404,.036820] |

PCW 對近鄰數策略與聚合方式的交互作用在 VUS-PR 上有明確證據；AUC-PR 的三因子交互作用仍未確立，不能概括為所有排序指標均有相同機制。

### 7.3【中】【事實】E20 fail-closed 仍不完整
相同 arm 數字、不同 metadata 的重複列可能被去重掩蓋；`nunique()` 預設忽略 NaN；stratum、T、crop 一致性未驗證。封存的 `e20_all.csv` 有完整 289 條且唯一 ID，不撤回交互作用點估計；但主報告「fail-closed 完整」應改為「已完成清單覆蓋、group 與去重後各臂有限性檢查」。E21 已不依賴 E20 作主要選模，不需阻斷。

## 8. STAGE4_REPORT.md 的 R3 修正驗收

### 8.1 已完成的主要修正
E14b 限縮（:171）、E17 基礎率與組級相關（:106,172）、E15 Yahoo／WSD（:125–131）、聯集去重與整數 ceil（:143）、E20 factorial（:145–160）、M3 RAW 13 次（:194）、E19 限縮（:218–221）、638／630（:225）、外部 geometry × statistic（:245）、INCART 影響點（:248，主要採用）、MCM app1-01（:249）、INCART 事件數分布（:250）、false episodes 表（:252–262）、D1／D3／D5（`CONF4_DEVIATIONS.md:5,7,9`）、Long-Term AF（:312）。

### 8.2 仍存在的問題
| 嚴重度／證據 | 問題 | 位置 |
|---|---|---|
| 【中】【事實】 | §0 與 §10 的負結果摘要仍未完整列出 H2 | `:12,230,276` |
| 【中】【推論】 | 「增加近鄰數」應改為「固定數量與比例數量策略」，部分短序列近鄰數可能下降 | `:14,147,270` |
| 【中】【事實】 | E20 標示 fail-closed 完整，實際防護尚不足 | `:145` |
| 【中】【事實】 | R2 的 131 筆來源與 1,810 個分數對齊稽核尚未進入主報告摘要 | `:223–264` |
| 【中】【事實】 | 強基線、AB-join、test-only 與 AUC-PR 敏感度仍非完整主表 | `:239–246` |
| 【輕】【事實】 | 影響點敏感度尚未補充中位差 | `:248` |
| 【中】【推論】 | 部分句子仍將多資料契約差異過度集中解釋為異常型態差異 | `:17,31,37` |
| 【輕】【事實】 | 負結果編號順序為 1、2、3、7、4、5、6 | `:276–282` |

本次未完成 E5／E12／E13 時間證據、完整外部稽核細項及 `8bba8cc` 逐行 patch 歸因的全部獨立驗收。

### 8.3【中】【事實】PR Description 明顯落後於主報告
需修正：M1–M3 CI 含零（限定全體）、M3 從未觸發（PCW 為零、RAW 13 次）、selector oracle .047（約 .048）、RP 兩個交互作用方向一致（限定多事件 geometry × statistic）、R1／R2 全部採用（尚有剩餘限制）、E20 仍進行中（已完成）、E21 尚無任何數字（區分已執行 toy、已開始遠端計算、尚未曝光正式效能）、子代理 variant（區分要求設定與可驗證實際設定）。合併前必須同步。

## 9. 執行 e21a_analyze.py 前必須修正（E21-A2）

1. **A2-01 完整性與身分綁定**：驗證 series ID、凍結清單、manifest、crop、預期 T、n、必要 arm、code_sha；no_positive 必須有合法依據。
2. **A2-02 RR 有效性契約**：使用 isfinite，明確驗證 RR_reason、structural 及 n_ok；區分 RR 無效與評分臂本身無效。
3. **A2-03 退化與空集合處理**：全無有效 RR 時產生明確退化判決；缺少預期 split／stratum 或合法評估資料時 fail-closed。
4. **A2-04 凍結 τ 去重與平手規則**：保留現行 unique-policy 規則，補明代表值、完整平手優先序，以及原始候選對應。
5. **A2-05 補齊已承諾的反方診斷**：四種組級 Spearman、共同有效樣本與覆蓋率；不得修改主要統計量。
6. **A2-06 主要判決與診斷隔離**：先可靠寫入主要判決；次要分析不可使主要結果消失；非有限診斷使用 null，避免舊結果誤用。
7. **A2-07 遠端輸出與續跑證據**：在不揭露效能的情況下核對 router 版本、分片 N、預期 ID、重複 assignment 及輸出完整性。
8. **A2-08 合成回歸測試與具名提交**：對本輪發現的反例建立測試，將修正案與測試結果 commit，再執行正式 evaluator。

其中 A2-01、A2-02、A2-03、A2-06 是最重要的程式阻斷項目。

**不應在 E21-A2 變更**：PCW RR 主要統計量、Top-23、RR valid 數值門檻、structural c ≤ 10、fallback PCW-x30、DEV-A 組加權選 τ、DEV-B 主要比較、no-PROTO 四組名單、δ_min = +.015、傷害容許 −.010、Oracle Gap ≥ .01、gap closed ≥ 30%、bootstrap 10,000 次及 seed。E21-A2 應屬於盲態下的評估器完整性修正與規則消歧義，不要演變成新的方法搜尋。若遠端既有結果能通過版本及完整性驗證，就沒有理由全部重跑。

## 10. 可留到最終報告

- 【中】【推論】將 RR 定位為相對近鄰密度與聚合差異的路由統計量，不稱為已驗證的重複異常辨識器。
- 【中】【推論】將 toy 的 k3 遮蔽敘述降級為機制相容證據，保留 none、RAW RR 與 RR_pct 的反方結果。
- 【中】【事實】完整報告 fallback coverage、組加權選擇比例與 conditional 效能，但不得替換主要 estimand。
- 【中】【推論】說明 δ_min 與 harm margin 是探索性研究門檻，而非已驗證的實務效益或非劣效門檻。
- 【中】【事實】限縮 E20 fail-closed 宣稱，補充 AUC-PR 三因子交互作用未確立。
- 【中】【事實】補齊 R3 外部強基線、完整性稽核、時間證據與報告敏感度的剩餘缺項。
- 【中】【事實】同步 PR Description、H2、M3、E19、E20 完成狀態及 R4 審查結果。
- 【輕】【事實】修正 `k30_med` 命名、分片 hash 前 32 bits 的文件描述及報告編號。

## 11. 我對 E21 研究價值的判斷

我仍然支持繼續 E21。E15（發現交互作用）→ E19（跨表示敏感度，限縮範圍支持）→ E20（分解影響因素，VUS-PR 有支持）→ E21（將診斷現象轉化為自適應方法，尚待正式評估）的研究鏈條有邏輯。最重要的問題已經是：既然不同近鄰統計在不同序列上具有不同優勢，能否在不知道標籤的情況下可靠地選擇適當的方法？若 Level A 和 Level B 均成立，就能開始建立從實證診斷走向自適應方法貢獻的證據；若只有 Level A 成立，也是有效但範圍有限的研究發現；若最終是負結果，說明 RR 這個具體路由統計量不足以解決問題，而不是證明所有 label-free 路由策略都不可行。

## 12. 最終 Reviewer 判決

| 項目 | R4 判決 |
|---|---|
| Stage 4 整體研究 | `ACCEPT_WITH_QUALIFICATIONS` |
| E21-A1 研究設計 | `ACCEPT_WITH_CORRECTIONS` |
| E21-A1 Router 核心算法 | `SCOPED_ACCEPT` |
| E21-A1 Analyzer 完整性 | `REVISE_REQUIRED` |
| E21-A1 Toy 事前方向預期 | `SUPPORTED_N3_DIAGNOSTIC_ONLY` |
| 重複異常遮蔽因果機制 | `MECHANISM_NOT_IDENTIFIED` |
| E20 VUS-PR 交互作用點估計 | `INDEPENDENTLY_REPRODUCED` |
| E20 評估器完整性 | `PARTIALLY_RESOLVED` |
| E21 路由研究假說 | `WORTH_TESTING` |
| 現階段 evaluator 執行授權 | `REVISE_BEFORE_ANALYSIS` |

本次透過 GitHub 讀取指定 commit 的程式、R3 原文、E21-A1 修正案、toy 結果、資料清單、manifest、E20 資料及主報告，並以獨立合成資料測試核心分析函式。沒有登入遠端、沒有讀取 E21-A1 真實 RR 與各臂結果、沒有執行正式 evaluator、沒有重新 encode、沒有啟動 GPU、沒有修改 GitHub，也沒有發布 PR Review。遠端分片實際執行情況與主模型的結果盲態聲明，仍未得到獨立執行環境層級的確認。Python 測試屬核心函式及完整性條件的隔離測試，非完整 CLI 端到端測試。

**最終決策：先提交 E21-A2，保留現有研究設計與所有主要門檻。完成上述完整性、退化防護及合成測試後，再進行正式 E21 評估。沒有必要因本次審查重新開一輪方法探索。**
