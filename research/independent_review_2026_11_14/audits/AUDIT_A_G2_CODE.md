# AUDIT A — G2 scorer / pipeline code audit (commit ef9785b, PR #76)

審查者:Track A(獨立)。唯讀 + 本機 CPU。未動用遠端算力、GPU、新資料;未碰 seeds 7201–7220;未寫入 repo(只用 `git archive` 匯出)。
所有數字皆由我在本機對 `g2/results/pilot_710{1..5}/{test_scores,cal_scores,scaled}.npz`、`test_labels.npy`、`contract.json`、`real_msl_p10/*` 重算(sklearn AP/AUROC),並與 `metrics.csv`/`synthetic_means.csv` 吻合(G2 AP 0.0568、AUROC 0.3175)。

## 0. 範圍宣告 / 限制
- 未能重跑 CLIP 編碼(無 GPU、無權重、repo 內未存 patch/B3 token),所以任何「B3 token 層級」的歸因只能是 EVIDENCE_SUPPORTED / UNVERIFIED。
- 渲染相關結論使用本機 matplotlib 重現 `draw_image` 的呼叫(上游 `draw_image.py` 取自 commit 0be0fc5 的 raw.githubusercontent;`vit4ts.py` 該 commit 下抓到的是 14 byte 的 404,未讀)。本機 matplotlib 版本 ≠ 遠端 3.10.7,像素數可能有 ±少數 px 差異,結構性結論(邊框存在)不受影響。
- 次要目錄(G1A / waveform / layer / real_probe / real_baselines)只做程式碼略讀(~20%),無重算。

## 1. 機制是否真的被實作(Q1)
| 項目 | 結論 |
|---|---|
| (a) target+guard 遮罩 | `encoder.py:115-146`:`lo=max(0,16c-16)`, `hi=min(240,16(c+1)+16)`,以 ref median 填滿。與協議一致;`context()` (243-249) 排除 c-1,c,c+1 欄,與遮罩範圍一致。未發現 off-by-one。fixture 的像素相等檢查(`fixture_evidence`)只在一個手工 fixture 上。 |
| (b) 參考檢索 | 描述子 = 遮罩影像 **final-layer token 對 15 列×左/右欄位平均後各自 L2 正規化再串接**(1792-D);歐氏距離;同欄 c;`_admit_greedy`(`scorer.py:84-98`)按距離、索引排序,貪婪要求窗口索引間距≥4(=240 樣本,不重疊)。預測 = 8 個鄰居 B3 向量的算術平均,分數 = 1−cos。實作與協議一致。 |
| (c) B3 morphology | `resblocks[2]` 輸出(去 CLS)→ affine-free LN(eps 1e-5)→ 以「任一 RGB<255 的像素數」為權重沿 15 列加權平均 → L2。**權重含座標軸邊框像素(見 F1)**。 |
| (d) 欄→逐點→縫合 | 欄中心 `16c+7.5`,`np.interp` 端點複製,步長 60 平均(`scorer.py:211-227`);cal 9 窗、test 21 窗、ref 117 窗;test 覆蓋 = 1440 = 全部樣本,標籤長度對齊。我用 `scorer._numeric_contextual/_numeric_concordance/_stitch*` 對 `scaled.npz` 重算,與存檔分數最大差 ≤5.6e-17,證明縫合/座標/標籤對齊與 numeric 臂一致。未發現轉置、軸或時間-欄索引錯誤。 |

## 2. 分數方向(Q2):不是 sign bug,是 fixture × B3 pooling 的性質
重算(5 seeds,每 seed 1440 點、96 正例=6 個被翻轉的 motif ×16):
- AUROC(per seed)G2 = .224/.339/.430/.213/.383,均 <0.5;平均 .3175。以「循環平移 score」做保自相關的 null(1000 次):AUROC null 95% 區間 [.405,.589],觀察值落在外,p≈0 →**真的反相,非雜訊**。AP .0568 在 null AP 的 2.5% 邊緣(null 均值 .0856 > 流行率 .0667,因為正例是連續 16 點的區塊;單看「AP<prevalence」證據力弱,AUROC 才是乾淨指標)。
- 取負號:AP .1492 / AUROC .6825(每 seed neg-AP: .298/.114/.079/.159/.096)。
- **所有 B3 欄式臂共享反相**(AUROC):`reference_b3_OEWK3_column` .242、`candidate_b0_context` .272、unmasked .294、G2 .318、permuted .319、linear-fill .329、`b3_random_context` .330、`b3_unconditional` .335。→ 與「遮罩/檢索/關聯」無關;連 unconditional 與隨機 bank 都反相。
- **剖面**(相對 motif 起點,z-score 平均,50 個 motif):`b3_unconditional`/`candidate`/`OEWK3_column` 在 motif 與 shoulder(≈[-24,+32])**下降約 −0.5~−0.8σ**,在背景(±0.4 regime 線)**上升約 +0.3σ**;`reference_b3_OEWK3`(full readout)、`numeric_contextual`、`DIFF` 在 motif 處上升。 沒有常數 lag:標籤平移 ±24 的 AP 最大只有 0.060(G2,+4)/0.067(OEWK3_column,−24,屬邊界效應),均≈流行率;`OEWK3` full 與 `DIFF` 的 AP 在 shift=0~+4 達峰(.227→.253 / .303),符合無 lag。
- **機制**:fixture 把 regime 偏移在 motif 前後 16 樣本錐形拉到 0(`fixtures.py:62-65, 94`),所以 motif+shoulder(48 樣本=40% 的 block)的線落在畫面**中線**,背景在 ±0.4。B3 欄向量(有位置嵌入、墨跡位置主導)與參考「平均形態」(兩個 regime 的混合)相比,中線最近、極端 regime 最遠。實測 `Spearman(score, |局部線高度−0.5|)`:`b3_unconditional` +0.50、`candidate` +0.44、`OEWK3_column` +0.71;對比 `OEWK3` full −0.24、`final_FIXED` −0.37、`DIFF` −0.38。→ 這些 B3 欄臂量的是**線的垂直位置**,而 fixture 讓位置與「是否在 motif」反相。
- **Fixture 本身:任何「與脈絡無關的形態新奇度偵測器」的 AP 上限 = 0.5**。12 個 motif/seed(6 翻轉、6 合法),合法與翻轉 motif 幅度/斜率/端點全同,只有符號與 regime 的關係不同。「任一 motif 樣本=1」的 oracle(對標籤)AP=0.500。`DIFF`、`final_FIXED`、`OEWK3 full` 的 motif 內部「翻轉 vs 合法」樣本 AUROC = .495/.509/.503(機率水準);它們的 AP .30/.24/.23 只反映偵測 motif 存在。pooled motif-level AUROC(60 motif,30 翻轉):G2 .423(置換 p=.30)、b3_unconditional .371(p=.085)、OEWK3_column .516 —**無任何臂能分辨翻轉與合法**(post-hoc csv 的 G2 .394 與我的 pooled .423 同方向,但 n 太小,不顯著)。
- 合法 motif 佔「正常點」:192 motif 樣本中 96 合法(=負類 1344 點的 7.1%),另有 384 個 shoulder 樣本(26.7%)為負類。

結論:反相是「B3 欄向量編碼垂直位置 + fixture 的錐形設計」的產物,非符號錯誤;但「連 b3_unconditional 都反相」同時也說明這個 AP 排名完全不是在測 context 條件機制。

## 3. B3-only OEWK full(AP .2271)vs column(AP .0419)(Q3)
兩者來自同一次 `legacy()` 呼叫(`legacy.py:22-61`)、相同 `patch_b3`(LN 過、`F.normalize`)、相同 117 窗 reference bank、相同 k=3(`kthvalue(3)` over windows,每個 query token 對每個參考窗取 225 個 ref token 的最大 cos,**位置無關**)、相同 stride-60 平均。差異(全部列出):
1. 尺度:full = (L[48px]+M[32px]+P)/3,L/M 經 `harmonic()` + `geometry(mask)`(`legacy.py:46,52`);column = **只有 P**(`legacy.py:47-49`)。
2. 列歸約:full = 2-D 圖 bilinear 上採樣到 240×240(align_corners=False)後,`stitch_anomaly_maps(…,4,.25)` →上游 `aggregate_anomaly_map` **每欄取前 25% 值的平均**(240 列取最大的 60 個,即近似 max over rows,含空白/邊框 token);column = **ink 加權列平均**(`legacy.py:49`)。
3. 插值:2-D bilinear(先插值再歸約)vs 1-D 線性在 `16c+7.5`(`legacy.py:59`)。
4. 權重含邊框像素(F1):column 的權重約 36%(合成)~90%(被裁切的 MSL)落在 top/bottom 邊框列 token(其距離≈0)。
5. `nan_to_num`(full) vs 無(column)——無實質差。
其餘(bank、k、正規化、縫合、覆蓋)相同。**單一最可能的主因 = (2)(+(4)):max-like 的列歸約會挑出「最新奇的 token」(motif 附近的空白/鄰近 token),而 ink 加權平均把一半權重放在不變的邊框 token + 線上「合法」token。** 證據:full 與 column 的剖面互為鏡像(上節),AUROC .717 vs .242,且 per-sample 分數與線高度的相關符號相反(−.24 vs +.71)。佐證反例:`final` token 的 full vs column(同一 bank)AP .0556 vs .0550、AUROC .431 vs .436,幾乎相同,所以「去掉 L/M」本身不會必然翻轉——效應是 B3 特有。因為 token 未存檔,**無法隔離**;此比較是**混雜的**(同時改了 ≥4 個因素),不能當作「ink 加權 readout」的乾淨消融。

## 4. 公平性(Q4)
- 切分:ref 7200 → 240 guard → cal 720 → 240 guard → test 1440,時間順序,獨立 RNG 流(`fixtures.py:30-33,150-164`);ref/cal 標籤斷言(`run.py:39`)。
- 標籤隔離:`score()` 與各 control 的簽名不接收標籤;`run.py` 先寫 `score_seal.json`(分數 sha)再算 metrics(79-84);Chronos 子程序只吃 `scaled.npz`。`labels` 變數雖在 `run.py` 作用域內,但從未傳入。未發現洩漏。(真實資料:test 窗選擇由固定規則,eligibility 讀 cal/ref 標籤——為預期行為。)
- 指標:AP/AUROC=sklearn 全 1440 點;VUS-PR = `generate_curve(...)[7]`(TSB-AD 回傳第 8 個元素=VUS_PR,window 來自 label-free `find_length_rank(test)`);F1/FPR 門檻=cal 720 點(僅 9 窗、高度自相關)的 99 分位 —**門檻極不穩**:G2 在 test 上警報率 9%–34%(seed 7103 達 33.9%),FPR 次要指標不宜解讀。
- 基線:`absolute_first_difference`(窗內 prepend 首樣本→每個窗首樣本=0;`scorer.py:320`)與 `DIFF`(整段 diff)只差 AP .3037 vs .3034;**無不公平優勢**——它的 AP .30 只是 motif 偵測(上限 .5)。`Chronos` 前 50 點被填成同一常數 `error[0]`(`chronos_control.py:17`)。覆蓋範圍:合成全部臂皆 1440 點;real_baselines 的 ViT/OEWK 臂用尾端線性外插(`run_real_baselines.py:86-90`)而數值基線是真分數,headline `AP_point` 的覆蓋不等(有提供 covered-only 欄)。
- 銀行大小:G2/numeric 用 117 窗(8 鄰居);OEWK/FIXED 用同一 117 窗;native 因 cal 只有 9 窗被排除(已揭露)。公平。
- `numeric_concordance` 作為「近 oracle 對照」其實不是:flank level = 左右 flank 平均的平均,而 test 的窗 240 涵蓋相反 regime 的兩個 block(成對翻轉設計),regime 訊號互相抵消;motif 對比用「前8−後8」,motif 與 16 欄網格不對齊時意義喪失。對齊 motif(offset ≤2 或 ≥14,20 個,8 翻轉)AUROC 仍 .479。因此「G2 vs concordance」的比較證據力很弱。
- ECDF 融合 `reference_OEWK_fusion`:分數超出 cal 最大值時飽和成 1.0(seed 7103 達 16% 的 test 點並列)——AP 受平手影響;小幅,但不是 ranking-faithful。

## 5. MSL_P-10(Q5)
- 上游 `preprocess.py:38-49`:對**整條序列**做 `scipy.detrend` + 全域 min-max,test 資料本身決定 min/max,因此**永遠不會裁切**(轉導式)。G2 `run.py:32-34`:用 ref 擬合趨勢與 min/range,外推到 test,`clip[0,1]`——這是 G2 為了「可部署」做的設計選擇,**與上游不同**。
- 實測:ref 去趨勢殘差範圍僅 [-0.00765, +0.00774](ptp=0.0154,趨勢斜率 1e-7,≈近常數),test 前 525 樣本未裁切,**自第 525 樣本起 915 個樣本全部 = 0.0 精確**(63.54%,全在下限;上限 0%)。標註事件 [498,628](131 點)橫跨 plateau 起點:104 個正例被裁切、27 個未裁切。
- 編碼器看到的:y=0 的水平線貼在畫面下緣、與下邊框重合;我本機重現 `draw_image` 後,該窗每欄的墨跡只剩 top(32px)/bottom(16px)邊框列(欄 7:100% 邊框)。21 個 test 窗中 12 個為完全相同的全零影像(`w==0` 全真)。分數在 plateau 區幾乎常數(G2 std .056,FIXED std .004)。
- FPR 63.1% ≈ 裁切比例:G2、`final_context`、`final_FIXED`、`numeric_contextual`、`b3_unconditional` 在被裁切樣本上 **P(alarm)=1.000**,未裁切樣本僅 .03–.12;負類中被裁切者佔全部負類的 62.0%,FPR 63.1%≈62.0%+未裁切誤報。→ FPR 就是裁切比例。
- 在未裁切的前 525 樣本內:G2 AUROC .890、`b3_FIXED` .850(正例僅 27 點,**僅供參考**);被裁切段內 G2 .409。整體 AP .1004 因此主要反映 plateau(並非 morphology)。
- 結論:63% 裁切是 reference-only 變換遇上近常數 ref(`ptp≈0.015`)的人工產物,`MSL_P-10` 作為「可部署」測試點是退化輸入(未排除/未報告 ref 近常數這種 eligibility)。RESULT.md 已揭露裁切率,但沒揭露「全部=0.0」與「ref 近常數」。

## 6. NO-GO 是否站得住(Q6)
**對「目前這個 G2 在這個 fixture 上」的 NO-GO:站得住,且對方向反轉穩健。** 取負號後 G2 AP .1492 仍低於 `numeric_joint_knn`(.1546)與 unmasked(.1629),所以不會通過「須同時贏過四個 +0.02」與「須贏過 unmasked/permuted」的閘門;`candidate` 與 `unconditional/random/permuted/unmasked` 彼此近乎相同(.0568 vs .0487/.0477/.0487/.0486)→ 沒有可歸因於「遮罩/context」的增益。
**但這個 NO-GO 不能延伸成「去除局部樣本再取 context 條件期望」這個想法無效。** 要成為人工產物需:(i) 實作中的 context 描述子(final token 對 15 列×整個左/右側平均)無法辨識本地 regime——240 窗含兩個相反 regime 的 block,左右側平均混合;(ii) 同欄檢索在 117 個參考窗裡,「同欄且 motif 相位對齊(±2 樣本)」的參考窗平均只有 8.1%(≈9.4 窗,再要同 regime 約減半;55 個 test motif 重算)→ 8 鄰居的平均期望形態是模糊/背景,翻轉與合法同樣「新奇」;(iii) 該 fixture 本身無法讓 context-free 偵測器超過 AP 0.5,且 6 個翻轉事件/seed 的 AP 變異極大,5 個 seeds 非獨立複製;(iv) 邊框像素污染 ink 權重。以上任何一項在更好的 fixture/描述子下改變,結論都可能改變。

## Findings(摘要,詳見結構化輸出)
- F1 CONFIRMED_DEFECT:ink 權重含座標軸邊框(`encoder.py:37-48`;`draw_image.py` 只移除 ticks)。
- F2 EVIDENCE_SUPPORTED:B3 欄式臂反相來自「線垂直位置 + 錐形 fixture」,非 sign bug。
- F3 CONFIRMED(fixture 性質):context-free 偵測器 AP 上限 0.5;無任何臂分辨翻轉/合法。
- F4 EVIDENCE_SUPPORTED:B3 full vs column 混雜,主因 = 列歸約(top-25% vs ink 平均)。
- F5 CONFIRMED_DEFECT(設計):MSL 全零 plateau、ref 近常數;FPR=裁切比例。
- F6 EVIDENCE_SUPPORTED:同欄檢索 + 相位錯位使 context 條件期望退化。
- F7 EVIDENCE_SUPPORTED:`numeric_concordance` 控制設計失效。
- F8 minor CONFIRMED:`absolute_first_difference` 窗首零、Chronos 前 50 點常數、ECDF 飽和、cal 門檻不穩、尾端外插覆蓋不等。
- F9 UNVERIFIED:`real_probe.py:73` 用 p11_20261109 的 `OEWK` 鍵,而 baselines 用 p11ma_20261109 的 `AP_k3_ovl`,二者是否同一分數未驗證。
