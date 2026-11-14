# AUDIT77_A_CODE — PR #77 程式碼審查（research/independent_review_2026_11_14/）

範圍：`eread/`、`eframe/` 全部腳本，協定、修訂、凍結、附錄與結果文件，以及 MANIFEST。唯讀、僅本機 CPU；匯出目錄在自己的工作區 `tree/`，未寫入原 repo；未使用遠端算力與 GPU；未下載任何資料或標註；未碰 7201–7220。
分級：CONFIRMED_DEFECT（讀碼/重算確認的缺陷）、EVIDENCE_SUPPORTED（與證據一致、但未隔離或屬設計限制）、UNVERIFIED_HYPOTHESIS。

## 0. 結論（一句話）
程式本身沒有找到會改變 B6+P-only 增量或 DUAL_MAX 判定的缺陷。所有 200 個被引用數字都能重算（最大差 4.8e-4 < 0.0006）。可批評之處是**設計與揭露層級**：HOLD 不是盲測、GUARD/ALL11 的等權重在小基準上很脆弱、Amendment 1 的新判準偏鬆。**CONFIRMED_DEFECT 只有三項輕微的文件／紀錄問題，沒有任何一項影響結論。**

## 1. Token 變體（FINAL, PENULT, B9, B6, B3, B6RAW, ID1/3/6/12）
讀 `eread_score.py` L32–63：
- hook：`blocks[k-1]` 輸出 = x_k，k∈{3,6,9,11,12}；x_0 以 `blocks[0]` pre-hook 取得（L43–44）。ID<K> 從 `cap[12-K]` 重跑 `blocks[12-K:]`（L59–62），索引正確：ID1←x11、ID3←x9、ID6←x6、ID12←x0。
- CLS 於 `ln()` 內以 `[:,1:]` 去除（L49）；斷言形狀 (B,226,896)。B6RAW = `cap[6][:,1:]`，未過 ln_post，符合協定。
- 恆等注意力（L32–36）：`ln_1`→ 取 `in_proj_weight[2d:]`（V 投影，含 bias）→ `out_proj` → `ls_1` → 殘差 → `ln_2`→MLP→`ls_2`→殘差。pre-norm 順序、V 切片、out_proj 都對；對角 softmax 權重必為 1，故每個 token 只看自己，**數學上成立**。
- 我另以隨機權重 `nn.MultiheadAttention(896, 14, batch_first)` 在 CPU 重做 GC：恆等路徑對「僅對角遮罩」最大差 0.0；遮罩下注意力權重對角全為 1。記錄的 GA=GB=0、GC=2.4e-6（`results/run/gate.json`）一致。
- 不同臂共用參照？`out[k]` 為獨立 list；`block()`、`ln` 均非 in-place；`cap[*]` 從未被修改；B6RAW 是 `cap[6]` 的視圖但無人寫入。**未發現臂間互換或共享。**
- 限制：GB／GC 只對最後一個 block 驗證；x3/x6/x9 的 hook 位置由結構保證而非數值驗證（同一 lambda、同一公式）。EVIDENCE_SUPPORTED，風險低。

## 2. 記憶／讀出
- `scale_scores`（L65–70）直接呼叫封存的 `ms.medref / ms.pairdist / ms.ostat(Dt,V,"k3")`；V = `pc.vsets(n)` = {j : |i−j|>3}（p11_common L31）。候選 `B6|OEWK|P|TOP25|MEAN` 確實用 B6 token、OEWK k3、|i−j|>3。`ostat` 在 |V_i|<3 時 k=min(3,m)；重算 manifest：只有 2 條 A1 序列（n_win=9）的部分視窗受影響，其餘 |V_i|≥3。
- `readouts`（L75–94）：`topk(60, dim=1)` 作用在 [b, 行(列像素), 欄] 的第 1 維＝逐欄取最大 60 列的平均，軸向正確（我以排序暴力法驗證相等）。P 尺度分支 `fz = p2.double()` 只用 patch 尺度，LMP 才加入 L/M；雙線性 `F.interpolate(..., mode="bilinear")`（align_corners 預設 False）與封存 `ms.fuse`（mm_score L76）相同。
- MIN 縫合：`mn=inf` 起始、逐窗取 min；`acc/cnt` 為重疊平均；每個時間點至少被一個窗覆蓋（T=240+(n−1)·60）。我以暴力法驗證 MEAN、MIN 皆一致，且 MIN≤MEAN。
- ORIG：`orig_member` 把成員矩陣下移一格（cell 224→空集），等價於上游 `isin(idx+1)`；GE 以 4.8e-6 對上封存 ORIG。
- float32：分數以 float32 存（L132）。相對誤差 ≤6e-8；效果是造成 Amendment 1 的近似並列重排（見 §6），對 0.0x 量級的對比無影響。
- 限制（EVIDENCE_SUPPORTED，風險低）：GD（torch 讀出 vs `ms.fuse`，1e-9）只對前 3 條序列、僅 FINAL|LMP|TOP25|MEAN；P／MAX／MIN 讀出沒有對參考實作的閘門。我以玩具資料驗證了其算子（上段），並且 FINAL|OEWK|LMP 的 GE 通過，但候選用的 P 分支未被正式閘門覆蓋。另外 GE 容許 1e-5，M0 偏差 4.8e-6 遠大於 OEWK 的 3.7e-8，來源未說明（不影響結論）。

## 3. 切分與標籤隔離
- 雜湊排名規則：我獨立重算 `sha256(series)` 於各基準內排序、偶數 DEV／奇數 HOLD，與 `eread_split.csv` 492 列**零不符**（DEV 249 / HOLD 243）。DEV CSV 的序列集合 ＝ DEV 切分，HOLD CSV ＝ HOLD 切分（有標籤：245 / 243）。
- 程式只對所選切分開標籤（`eread_metrics.py` L59）。提交順序：HOLD 的 per-series CSV、統計與 parity 最早出現在 `f69c9fa`；`bea3e36`/`2818d48`/`53ff7f3` 三個提交的 DEV/HOLD 產物中沒有 HOLD 候選數字（我 grep 了 HOLD 結果值；命中的只是 `ref_*.csv` 內的無關子字串）。
- **封存前的程式檔案**：`eread_stats.py`、`eread_score.py`、`mm_*`、`p11_common.py`、split、manifest 從 `bea3e36` 到 HEAD 完全不變，雜湊與協定 §9 相符；只有 `eread_metrics.py` 因 Amendment 1 改動（雜湊 f2ef1328… 與修訂文相符）。
- 候選規則：`eread_stats.py` L33 `argmax` DEV TARGET VUS（160 格）、並列容許 1e-12、依 `n_dev` 排序＝協定 §6.1 一字不差。無額外濾條件。我獨立從 CSV 重選：B6|OEWK|P|TOP25|MEAN = 0.4925，第二名 B6RAW|OEWK|P|TOP25|MEAN = 0.4841（差 0.0084），格內無 NaN、無並列。重跑 `eread_stats.py`（含 `--cand`/`--dual`）所得 JSON 與已提交的 `DEV_with_DUAL_stats.json`、`HOLD_stats.json` 逐值相同（容差 1e-12，僅 csv 路徑字串與 candidate_source 不同）。
- **EVIDENCE_SUPPORTED（設計限制）：HOLD 不是盲測。** (i) 封存提交 `bea3e36` 內的 `ref_p11ma_per_series_arm.csv` 含全部 492 條序列的 FIXED/OEWK/ORIG/DIFF/CHRONOS 逐序列 VUS；我從中算出 HOLD TARGET 的現行 0.3726、DIFF 0.8031，這兩個數在封存時就已可見（候選臂不在其中，故不影響選擇）。(ii) 協定自承所有資料先前已暴露；候選的假說（B6 × OEWK × 僅 P 尺度）來自先前帶標籤的 E-LAYER／PXD／DX 回合。(iii) TARGET 本身由先前帶標籤的紀錄定義，涵蓋 HOLD 序列。(iv) A3/A4 為同一生成器的合成序列，雜湊切分讓 DEV/HOLD 成為同分佈重複，不是獨立來源。HOLD 勝利（+0.160 vs DEV +0.1305）因此只代表「選擇偏誤已排除」，不是泛化證據（文件已有類似揭露）。
- 我無法確認 kuo 上實際的執行順序，只能核對 commit 順序與內容。

## 4. 統計
- `contrast()`（eread_stats L13–21）：逐基準配對差（`dropna`）、每基準獨立 bootstrap（10,000，`default_rng([SEED, 基準索引, len(tag)])`）、對基準的 bootstrap 均值再取平均（等權重）、2.5/97.5 百分位；正確且分層。主資料 pivot 無 NaN（DIFF、CHRONOS 也無）。
- **CONFIRMED（輕微）：種子以 `len(tag)` 混入**，不同對比若標籤長度相同（如 GUARD 與 ALL11 的同名對比）共用同一重抽樣序列，CI 彼此相關而非獨立。無偏誤；我用不同種子（99、20,000 次）重做 HOLD 的 8 條主 CI，與文件差 ≤0.0005：CAND−INC T [0.1365,0.1862]、G [−0.0916,−0.0406]、A [−0.0464,−0.0035]；DUAL_MAX T [0.0794,0.1136]、G [−0.0179,−0.0019]、A [0.0021,0.0164]；CAND−FIXED T [0.142,0.200]、−ORIG T [0.192,0.250]。
- `regime_mean`：各臂各自對非 NaN 取平均（與配對 dropna 不同），但本資料無 NaN，故等價；E-FRAME 先 `concat(...).dropna()`，因此配對一致。
- DUAL 穩健 z：`rz(v)=(v−median)/(1.4826·MAD+1e-12)`，對**整條對齊後的全長向量**計算（`eread_metrics.py` L25–26、L45–46），不用標籤，正確。DUAL CSV 內兩個成分臂的 VUS/AP 與主 CSV 逐值相同（差 0.0）。
- **EVIDENCE_SUPPORTED：等權重讓 GUARD/ALL11 閘門脆弱。** HOLD 有 NAB_AdEx n=2、NAB_Art n=3、NAB_Traffic n=3、Tweets n=5，與 A2 n=50 等權；n=2 的 bootstrap 只有 3 個不同均值。DUAL_MAX HOLD 的 GUARD CI 下界 −0.018，距 −0.02 閘門僅 0.002。敏感度：只留 n≥8 的 5 個 GUARD 基準 → GUARD −0.0049 [−0.0189, +0.0081]（仍過但邊際 0.001）；ALL11（TARGET＋這 5 個）= +0.0236 [0.0127, 0.0341]；改為序列池化 → ALL +0.0408 [0.030, 0.053]、GUARD +0.0029 [−0.008, 0.014]。方向穩健，但 ALL11>0 閘門本質是「A3/A4 增益被稀釋」：留一基準 ALL11 在去掉 A3 或 A4 後 = +0.0009／+0.0007。
- HOLD 逐序列：候選相對現行在 A3 48 勝 2 負、A4 47 勝 3 負，TARGET 訊號非少數序列驅動。
- 現行「ALL11 排名第 1」：DEV 0.5504 對第二名 ID3 0.5494（差 0.001，屬雜訊級）；HOLD 0.5008 對 0.4984。
- Addendum A/B：`addA_stats.py`／`addB_stats.py` 重跑（需重建 kuo 目錄佈局，因 PRE 目錄要同時含 DEV 與 HOLD 的 DUAL CSV；原腳本在已提交佈局下無法直接執行，只是重現性問題）後 JSON 與已提交者完全相同。parity：Z2_DENSE_MEAN 對 DX-2 逐序列 dVUS=0（n=245/243），dAP ≤1.6e-7；Z2_DEPTH_MEAN 對 DUAL_MEAN 為 0。PXD-1 向量（T60_PONLY）不在 repo 中，只能驗證「給定向量之後」的統計，不能重算向量。
- E-FRAME `efr_stats.py`：以 `concat(var, base).dropna()` 以 (benchmark, series) 索引配對，正確；重跑後 `EFR_DEV_stats.json` 逐值相同；變體選擇＝DEV ALL11 較高者＝NOFRAME（0.5573 對 0.5482）。閘門 CI 下界 −0.0049 → FRAME_NO_GO 正確。

## 5. 重算清單（來自已提交 CSV，全部在 0.0006 以內）
我用自己的實作（不經 eread_stats）從 `results/dev|hold` 的 CSV 重算 98 + 21 個 E-READ 數字，另從 addendum／E-FRAME JSON 取 81 個，共 200 個；最大絕對差 **4.8e-4**（四捨五入），**無一不符**。涵蓋：
- DEV 凍結表：ORIG/FIXED/現行/CAND/DIFF/CHRONOS 的 TARGET/GUARD/ALL11 絕對值；CAND−INC +0.1305/−0.0744/−0.0372；DUAL_MAX/MEAN 各 Δ；DUAL ALL11 0.5636 / 0.5494；兩個還原 +0.0706／+0.0736；AP 0.1251／0.1004／+0.0248；DEV 帳目（MAX −0.009、MIN −0.003、雙 −0.016、P +0.060/−0.034、PENULT、ID1、ID3、B9、B6、B3、ID12 的 TARGET 與 GUARD）。
- HOLD：絕對值 ORIG 0.3125/0.4392/0.4161、FIXED 0.3630/0.4616/0.4437、現行 0.3726/0.5292/0.5008、CAND 0.5329/0.4634/0.4760、DIFF 0.8031/0.2489/0.3496、CHRONOS 0.8148/0.3384/0.4250；**CAND_LOCAL Δ +0.1602 / −0.0659 / −0.0247**；對 FIXED +0.170、對 ORIG +0.220；**兩個還原 +0.0906（特徵）、+0.0913（尺度）**；**DUAL_MAX Δ +0.0949 / −0.0096 / +0.0094**，絕對 0.4675/0.5196/0.5102；AP（CAND T +0.0313、G −0.0689；DUAL_MAX +0.0178/−0.0127/−0.0072）。
- 帳目 10 列（TARGET 與 GUARD）全部吻合；B6−B6RAW HOLD +0.0105/−0.0006、DEV +0.010/−0.007；E-LAYER 契約 B6RAW|M0|LMP vs FIXED：HOLD G −0.057、T +0.010；**差距閉合率 DEV 30.6%、HOLD 37.2%**（最佳格臂 vs 現行→DIFF）。
- 現行為 160 格 ALL11 排名第 1（DEV、HOLD 皆是）。DUAL_GUARD 逐基準：MSL −0.038、SMAP −0.022、NAB_Tweets −0.030。
- Addendum A/B HOLD：密度視角 z-mean +0.173(+0.103)/−0.020(+0.017)/+0.015(+0.033)；兩視角 +0.189(+0.100)/−0.024(+0.012)/+0.015(+0.028)；DIFF z-mean +0.386(+0.372)/−0.128(−0.131)/−0.034(−0.039)；CHRONOS +0.450(+0.406)/−0.156(−0.115)/−0.046(−0.020)；Z3−Z2dense ALL11 −0.0006/−0.0002、AP −0.005/−0.006、TARGET +0.016/+0.020；dense−depth AP ALL11 +0.042 [0.029,0.055]／+0.046 [0.033,0.058]；四個 T60 變體 HOLD ALL11 VUS −0.000…+0.015、AP −0.006…+0.033。
- E-FRAME（DEV）：NOFRAME −0.0035/+0.0092/+0.0069，PAD +0.0031/−0.0033/−0.0022；FIXED、ORIG、局部視角、DUAL_MAX、AP 各列與絕對值 0.5573/0.5504、逐基準 11 項全部吻合。
- MANIFEST.sha256：66 行**全數 OK**（`sha256sum -c`），樹中無未列檔案（僅我自己產生的 `.pyc`）；MANIFEST 不含自身（正常）。DEV/HOLD/E-FRAME CSV 與腳本雜湊亦與 EREAD_FREEZE／EFRAME_RESULT／協定 §9 記載一致。

## 6. Amendment 1（評估器對等性容許值）
我從 DEV CSV（以及 HOLD）與 `vlm4ts_o1_temporal_scale/paper11_ma_p0/out/p11ma_per_series_arm.csv`（與 repo 內 `ref_p11ma_per_series_arm.csv` 同雜湊）重算：

| 臂（DEV, n=245） | VUS>1e-6 的序列數／最大 | AP>1e-6 的序列數／最大 | 基準均值差 VUS／AP |
|---|---|---|---|
| FIXED | 4 ／ 1.91e-4 | 1 ／ 1.06e-6 | 3.8e-6 / 2.7e-7 |
| OEWK | 0 ／ 1.07e-7 | 2 ／ 2.63e-6 | 5.6e-9 / 6.6e-7 |
| ORIG | 2 ／ 2.03e-5 | 8 ／ 3.97e-3（A4-TS3） | 6.8e-6 / 7.9e-5 |
| DIFF | 0 ／ 0 | 0 ／ 0 | 0 / 0 |

與修訂文表格逐格相同。HOLD 同樣通過（最大基準均值差 ≤7.4e-6）。
- 理由**合理**：1e-6 的逐序列容許值與同協定中 GE 的 1e-5、以及 float32 儲存不相容；偏差集中在極少數近似並列重排的序列；關鍵的是現行臂 OEWK 在 DEV 上幾乎完全一致（最大 1.07e-7），所以「評估器＋對齊路徑」沒有隱藏差異。
- **EVIDENCE_SUPPORTED（修訂偏鬆）**：(i) DIFF 向量直接讀取全長基線、**不經** `eu.align_anomaly_vector`，因此「DIFF 完全一致」只證明評分公式相同，不證明對齊路徑；證明對齊路徑的其實是 OEWK/FIXED 的逐序列近乎零差。(ii) 基準均值 1e-4 的新判準對單一序列沒有約束力：ORIG 的一條 6 個標籤點的序列 AP 差達 3.97e-3，仍使均值差 7.9e-5（已達 1e-4 閾值的 79%）。(iii) 這個判準只用於 FIXED/OEWK/ORIG，候選臂沒有任何封存向量可比，其 float32 近似並列效應只能以此推測（推測量級 ≤1e-4，遠低於 0.03 的決策閾值；此為推測而非量測）。
- **CONFIRMED_DEFECT（文件，輕微）**：修訂文稱 DIFF「max |d| = 0」，`results/run/metrics_dev.log` 實際顯示 1.11e-16（>0，但 ≤1e-12 的新判準仍通過）；且修訂後的 **DEV parity 結果檔未提交**（`results/dev/` 沒有 `eread_evaluator_parity_DEV.json`，只有 TECH_STOP 的 log；HOLD 有）。我上表是自行重算的補件。
- 時序：修訂在 DEV 評估已完成且 TECH_STOP 之後、凍結之前提交（14:24→14:27）；修訂文宣稱只讀了對等臂，未見任何臂的結果。這一點只能信 commit 內容，無法獨立驗證。

## 7. 其他可能影響 B6+P-only 增量／DUAL_MAX 判定的因素
1. （EVIDENCE_SUPPORTED）**E-READ 只動「編碼器深度」與「讀出尺度」，固定視窗=240、1 px/點、單視角。** 因此它**無法**區分擁有者問題中的 (a) 短時窗、(b) 像素密度、(c) patch 有效時間跨度（P 尺度的時間跨度仍為 16 點）、(d) 額外視角數；只能對 (e) 尺度讀出差異（P vs L/M 池化：HOLD +0.070，與 B6 +0.069 大致可加）提供證據，並且以「深度」為上下文混合的代理變數。把 B6+P 的增益歸因到 (a)–(d) 任何一項，在這些資料裡沒有依據。DUAL_MAX 屬 (d)（兩視角）的一個零編碼成本版本。
2. （UNVERIFIED_HYPOTHESIS）`rz` 分母 `1.4826·MAD+1e-12`：若某條分數向量 MAD=0（多數點同值），z 值會膨脹 ~1e12 並完全主導 `np.maximum`／`mean`。repo 內沒有分數向量（963 MB 留在 kuo），我無法檢查；VUS 層面 DUAL_MAX 與現行 VUS 逐位相同的序列 HOLD 44/243、與 CAND 相同 33/243，與「由單一視角主導」相容但不是 MAD=0 的證據。建議在 kuo 上計算 MAD==0 的序列數。
3. （UNVERIFIED_HYPOTHESIS）E-FRAME：R0 閘門只比對每條序列第 0 個視窗；變體影像經 `rint(·*255)` 轉 uint8 再 /255。若快取的正式影像不是 k/255 格點則與變體有量化差；R0 = 0.0 暗示是格點，故風險低。GA/GB/GC 僅在前 3 條序列檢查。E-FRAME 結論（NO_GO，ALL11 下界 −0.005）不受影響。
4. （EVIDENCE_SUPPORTED）DUAL 凍結同時在 DEV 上於 {MAX, MEAN} 二選一（ALL11 0.5636 vs 0.5494），HOLD 的 DUAL_MEAN 對現行 ALL11 為 +0.0038（我未計算其 CI）；選擇已在 DEV 內完成，HOLD 單次評估，無再選擇偏誤。
5. 輕微：`addA/addB_*.py` 與結果 JSON 內路徑（`eread_out/…`）反映 kuo 佈局，已提交佈局不能直接重跑（重現性，非正確性）；`EFRAME_RESULT.md` 最後一個提交把影像大小由 8.4 GB 改為 7.8 GB（與協定其餘處無衝突）。

## 8. 我無法挑出錯誤的部分
token 變體與 hook 索引、恆等注意力數學、topk 軸向、MIN/MEAN 縫合、P 尺度為純 patch 尺度、OEWK k3/|i−j|>3 排除、候選選擇規則與封存規則一致、split 雜湊規則、HOLD 結果在凍結前不存在、`contrast()` 分層 bootstrap 與配對、DUAL 的穩健 z 無標籤且全長、MANIFEST、全部頭條數字、E-FRAME 配對與判定。

## 9. 範圍與限制（deviations）
- 沒有 GPU／遠端執行，也沒有重算 CLIP 編碼或分數向量（不在 repo）；§1–§2 是讀碼＋以隨機權重／合成資料做的 CPU 數值驗證，**不是**對真實 ViT-B-16-plus-240 權重的驗證。
- 上游 `VLM4TS`（`ms.fuse` 內的 `stitch_anomaly_maps`、`draw_image`、`align_anomaly_vector`）原始碼不在本次匯出的樹中，故這些函式僅依其被呼叫方式與 GD/GE/R0 閘門記錄判斷。
- 未逐篇閱讀 `audits/AUDIT_*.md` 與 README；INDEPENDENT_REVIEW、EREAD_*、EFRAME_*、附錄均已讀。
- CI 的重算：用自己的實作（不同種子）重做 8 條頭條 CI；其餘 CI 由重跑封存的 `eread_stats.py`/`addA/B_stats.py`/`efr_stats.py` 得到與已提交 JSON 逐值相同的結果，而非各自獨立重算。
