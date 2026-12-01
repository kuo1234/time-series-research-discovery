# #98 R2｜原始時頻訊號 × Frozen ViT4TS

承接 [#91 R2](https://github.com/kuo1234/time-series-research-discovery/issues/91) 與 [#98](https://github.com/kuo1234/time-series-research-discovery/issues/98)。起點 main `006768f3a4755e1f73277e050c13c026c4649181`。本輪用同一組配對對照區分「相對原方法的實用改進」「特定濾波器的效應」與「超過簡單融合的交互」。[實驗契約與追加決策](PROTOCOL.md)｜[文獻核對](LITERATURE.md)｜[重放](REPLAY.md)。

## 1. 結論

**獨立的數值路徑能補足完整 LMP，但未建立可論文化的 wavelet adapter。** 等權 `LMP_HAAR` 在 DEV 共存的弱定位／recall 及 Yahoo 排序有實用增量，長事件覆蓋和 NAB 有代價。A3 確有 Haar 相對同支援 FIR 的特定增益；同效應沒有在新配對頻率夾具重現，而且 A3/A4 的簡單 diff 已可達近似或更高的 VUS。這些結果支持一項有範圍的濾波器實證與可重放的融合基線，不足以把收益歸於新的 CLIP adapter。

## 2. 原始機制與歷史定位

- [E-CAUSE](../ecause_2026_11_14/ECAUSE_REPORT.md) 的局部收益主要連到 token 與讀出的時間支援；重畫增加像素本身未建立增量。[#77 E-READ](https://github.com/kuo1234/time-series-research-discovery/pull/77) 的 B6/P 結果顯示部分局部資訊已在 CLIP 中，L/M 池化與深度混合會影響讀出。本輪不把原 CLIP 當無頻率能力，也不以 P-only 替代完整 LMP。
- [#82](../clip_adaptation_necessity_2026_11_21/06_RESEARCH_DECISION.md) 未給出有鑑別力的訓練目標；[#83 Q-B](../qb_numeric_baseline_2026_11_21/QB_RESULT.md) 在所測非 Yahoo、沒有 ≤16 點事件的範圍中支持 vision。本輪分開測差分、matched filter bank、raw 子序列、原 LMP 和簡單融合。
- [#92 R6](../i91_r6_context_rarity_2026_11_25/reviews/R6_STEP1_REVIEW_ERRATUM_1.md) 的 phase／coverage 是描述性；[#93 R3](../i91_r3_anomaly_masking_2026_11_25/reviews/R3_REVIEW_ERRATUM_1.md)／[#95](https://github.com/kuo1234/time-series-research-discovery/pull/95) 顯示全域尺度遮蔽與 halo 排名效應要分開。短強事件可受 robust scale 救援，長事件仍有尺度／覆蓋代價；不能把這些結果解讀為 encoder 完全失去訊號。
- [#97 P0/P1（固定 `652cd67`）](https://github.com/kuo1234/time-series-research-discovery/blob/652cd67175e926cc6da7867aba9afd71e0940b5a/research/i96_r1_temporal_refinement_2026_11_27/reviews/p1/RESULTS.md) 顯示 P-only 全局＋tile 互補，但共同 reference 的 J−I WS local／VUS 為 −0.0018／−0.0002、強覆蓋 −0.0323。R1 guide 來自 OWN canvas。本輪直接用獨立 raw 分支且不共用 reference token；#95/#97 以固定 commit 唯讀引用。本輪未代行 Opus 驗收。
- [文獻](LITERATURE.md) 的最近先例：VETime 已做凍結視覺與時間對齊；PRISM 已做小波圖像＋凍結視覺；FE-CLIP 是**圖片中間 patch 的空間 DCT**，不能拿 layer12 line-plot token 代換原方法。RC-WMRAD 的直接膨脹差分與本輪遞迴 Haar 的濾波器不同。這些先例把新穎性限定到有證據的具體增量。

## 3. 設計與獨立尺度檢查

CLIP anchor 是原封存的 **OWN／FIXED membership／OEWK L/M/P**。新分支對原 x 全序列作不降採樣、帶正負的 recursive Haar details（寬 2/4/8/16/32）；每層遞迴用相鄰半窗均值之差。普通 FIR 是 unit-L2 線性 ramp 投影；膨脹差分只讀同窗兩端；三組固定相同支援、5 維與 window center `t+0.5`，首 band 相同。端點 replication，不作每點 L2 normalization；按 band 以同序列 median/MAD 尺度（必要時 RMS 或 unit fallback），然後取所有 `|i−j|≥240` 候選中的三個最近距離平均。這保留序列內幅度差，但不保證保留跨序列的絕對振幅。未使用事件標註、clean base 或 oracle 來決定尺度。`RAWZN32` 另用每窗局部 mean/RMS 處理，`DIFF1`/`ROLL32` 和 #95/96 NUM scores 為實用控制。ViT4TS 和數值分支同樣可見整條 raw series，但 point-neighbour 排除與 OEWK 的 window-disjoint 幾何不同。

固定等權 fusion 各用 #96 `robust_z`、同 timestamp，不重編 CLIP 或更動 LMP 讀出。`P_HAAR` 是讀出對照；`LMP_HAAR_SHIFT` 循環偏移 120 點，保留分數分布但含 wrap/OOD。

[尺度探針](results/scale_audit.csv) 使用六個既有 DEV base，另用同 generator 的其他 base N0/N1 估計固定參考尺度，不使用 held-out event 或 pristine：

- 對有正常動態範圍的條件，對 `detrend(x)` 再做 OWN 的 affine 部分，之後若**各自 self-scale**，profile 近乎逐值相同（最大差 `1.67e−12`）；`3*x+10` 不改 raw self-scale profile。raw 分支的效益不能歸因於「完全保留絕對振幅」。固定正常尺度下，WS 的 detrend range 是正常參考中位 range 的 **2.35–5.55×**，此時 OWN 會壓縮共同幅度。這是數值對照，未將固定參考分支當部署候選。
- 近常數測試中 OWN 會折疊至 0，自尺度數值路徑仍會把極小變動標準化；單脈衝的 detrend／OWN 亦可把捨入殘差當作微小非零 MAD，造成失真。此為明確限制；[解析度掃描](results/resolution_audit.json) 在實際 **1,895** 個 raw 條件、所有有尺度的主臂未發現會被 `64 ε × max(|median|,max deviation)` roundoff floor 改寫的 MAD 欄。這個 floor 只作敏感度檢查，未悄悄改主結果。

## 4. DEV：實用收益與守衛取捨

30 base × 53 條件，所有比較先配對至同條件；以下為 WS 水準。配對以 base 為單位；名目 1% 門檻取其他 29 bases 的 N0/N1，各臂分開，所有實測 FAR／episode 皆另列。

| WS | Weak local AP | Weak halo AP | Point AP | VUS-PR | Weak / joint recall | Strong coverage |
|---|---:|---:|---:|---:|---:|---:|
| BASE_LMP | .6943 | .9712 | .6863 | .6972 | .6824 | .9993 |
| BASE_P | .8308 | .9677 | .6859 | .7386 | .7852 | .9914 |
| NUM_knn1_m4 | .8836 | .8068 | .7085 | .7998 | .9778 | .7229 |
| HAAR | .8173 | .7721 | .5123 | .6531 | .9907 | .6337 |
| LMP_HAAR | .8805 | .8947 | .6295 | .7562 | 1.0000 | .8160 |
| LMP_DILATED | .9043 | .9231 | .6323 | .7471 | 1.0000 | .8371 |
| LMP_FIR | .8890 | .9062 | .6280 | .7487 | 1.0000 | .8250 |
| LMP_DIFF1 | .7324 | .8747 | .7053 | .8004 | .9907 | .9171 |

`LMP_HAAR−BASE_LMP`：weak local **+.1862 [.1392,.2312]**、VUS **+.0591 [.0344,.0837]**、weak recall +.3176；strong coverage **−.1833 [−.2076,−.1579]**、point AP −.0568、halo −.0765。SHIFT128 共存格的 weak local +.2451、strong coverage −.5145。Haar 對等支援 FIR／膨脹差分在 weak local 輸 .0125／.0339；等權融合後，VUS 高 .0075／.0092，弱定位仍低。`LMP_HAAR_SHIFT` VUS .3223；同位置正常／異常配對有用，固定偏移對照不構成單獨的交互因果證據。

BASE_LMP → LMP_HAAR 的 N0/N1/BEN_LVL/BEN_AMP 實測 point FAR 由 **1.43/0.74/4.64/3.08%** 到 **0.96/1.07/2.61/2.27%**；N0/N1 的 false episodes/1k 由 .278/.231 到 3.102/3.264，BEN_AMP **0.56 → 4.44**、BEN_LVL **0.88 → 3.56**。WS 非事件 point FAR 4.84% → 2.04%，false episodes/1k 反而 .068 → 2.133；原 evaluator 將碰到任一事件容差帶的 alarm run 視為非 false episode，即使該 run 橫跨大量背景。點誤報與警報片段是不同端點。[DEV 配對表](results/dev/paired.csv)（含 W、S、事件族、SAME/NEAR/FAR 與 2% 敏感度）、[臂水準](results/dev/levels.csv)、[逐條](results/dev/eval.csv.gz)。Bootstrap 條件於現有 leave-one-base-out 校準，不在每次重抽重估 threshold。

## 5. 新的頻率／burst／phase 配對

12 個獨立、已公開合成 base（N0/N1＋3 種局部介入）。事件與同支援正常 packet 的去均值 component RMS 相等；觀測 raw RMS 比 `0.960–1.052`、peak-to-peak `0.787–1.168`、slope RMS `0.844–1.181`，peak slope 仍可差較多 `0.595–1.386`。不是純頻率可辨識性或真實異常證據。[配對構造與測試](code/frequency_fixture.py)｜[匹配程度](results/frequency_combined/frequency_match_diagnostics.csv)。

| VUS-PR | BURST | FREQ | PHASE |
|---|---:|---:|---:|
| BASE_LMP | .5262 | .3120 | .3242 |
| DIFF1 | .2373 | .1455 | .1052 |
| HAAR | .2633 | .2837 | .2251 |
| DILATED | .2794 | .2990 | .2492 |
| FIR | .2666 | .2919 | .2317 |
| RAWZN32 | .2233 | .3214 | .2632 |
| LMP_HAAR | .3561 | .3323 | .2735 |
| LMP_DILATED | .3807 | .3394 | .2886 |

對 FREQ，`LMP_HAAR` 相對 LMP 的 VUS **+.0203 [−.0153,.0558]**、weak recall .2500 → .8333，N0/N1 FAR 約 1%；對 BURST，VUS −.1701 [−.3141,−.0300]，即使 weak recall .5000 → 1.0000。三族 recall 均升、各族 mean coverage 均降，VUS 全輸同支援 `LMP_DILATED`。以同 base 同時間段對 N0 正常 packet、各自序列的 rank 比較，FREQ 的 mean rank 差 LMP +.0453、Haar −.0092、融合 +.0190；Haar 的 BURST/PHASE rank 差 −.0664/+.0007。FREQ 裸 component 的 peak slope 比為 .713–.886；BURST 刻意改變能量集中／相干性。這些結果未建立 Haar 對純頻率異常的辨識優勢。[逐族配對](results/frequency_combined/paired.csv)／[相同位置正常對照](results/frequency_combined/paired_packet_summary.csv)。

## 6. REAL（已曝光）：Yahoo 增益大，NAB 有代價

`REAL` 是封存組名。Yahoo A3/A4 是合成 benchmark，各 100 條；NAB 45 條，有計分 positives 的 44 條（`ec2_cpu_utilization_c6585a` 無 scored positive）。共重放 245、評估 244；無合法獨立 normal 校準，沒有 REAL FAR。維持原行序、`Tc` prefix 及 #97 修正版 point AP/VUS；長度依原 annotation ID 在 prefix 匹配的**唯一 row 數**分類，buffer 各 fragment ±16 取聯集。兩個 Yahoo 組全有 ≤4 點切片，NAB 無此桶支援；這批資料沒有頻率異常族的獨立標註。

| VUS-PR | A3 | A4 | NAB | 三 benchmark 等權 |
|---|---:|---:|---:|---:|
| BASE_LMP | .3526 | .2206 | .4526 | .3419 |
| BASE_P | .4014 | .2873 | .4001 | .3629 |
| DIFF1 | .8780 | .6672 | .1313 | .5588 |
| HAAR | .8579 | .6578 | .2376 | .5844 |
| LMP_DILATED | .7522 | .6299 | .3387 | .5736 |
| LMP_FIR | .8132 | .6368 | .3429 | .5976 |
| LMP_HAAR | .8467 | .6518 | .3437 | .6141 |

融合相對完整 LMP：三 benchmark macro VUS **+.2721 [.2515,.2932]**、macro point AP +.1950，主要由 Yahoo 帶動；NAB VUS **−.1090 [−.1504,−.0718]**，>64 點事件的 masked AP **−.1279 [−.1694,−.0892]**。去掉 `art_` 後的 38 條有事件 NAB，VUS 約 −.093。融合相對 Haar-only macro VUS +.0296：Yahoo 下降小、NAB +.1061，保留部分長事件線索。Haar 相對等支援 FIR 的 VUS 增量主要見於 A3 **+.0347 [.0225,.0484]**，A4/NAB 的區間含零；等權融合的 Haar−FIR macro +.0164 [.0099,.0232]。不同指標沒有同一領先臂：`LMP_ROLL32` macro point AP .4938，高於 `LMP_HAAR` .4120。NAB 與事件長度有來源混雜。[REAL 配對表](results/real/paired.csv)／[逐序列](results/real/eval.csv.gz)。

主比較中數值分支在完整 T 做 filters、估尺度及選參考後才裁 Tc；LMP 的 OWN 可見整條 T，但 window bank 停在 Tc。這是參考可見性差異。[固定 prefix 敏感度](results/real_prefix/paired.csv)限制新數值分支只看 `[0,Tc)`，不改原 LMP 或歷史數值對照。Yahoo（無尾端）不變；NAB `LMP_HAAR−LMP` 的 VUS −.1090、>64 masked AP −.1282，主判斷不變。

## 7. 情境交互反證：停止本候選

為保護持續的 LMP 響應，事後只測一個固定 score plugin `GATED = z(LMP) + (1−局部高分佔比) max(z(local),0)`；用 61 點估支援，無訓練、無重編、無權重掃描。對照 `POS` 拿掉權重而保持同一正半軸處理，另作同函式 FIR 與固定錯位 Haar。由於可能壓抑長事件周邊的弱證據，所有共存端點均保留。

| GATED_HAAR − POS_HAAR | Weak local AP | VUS-PR | Weak recall | Strong coverage |
|---|---:|---:|---:|---:|
| DEV WS | −.1966 | −.0642 | −.1463 | +.0339 |
| 新 FREQ | −.0904 | −.0564 | −.4167 | — |
| 新 BURST | −.0326 | +.0812 | −.0833 | — |
| REAL macro | — | −.0819 | — | — |

WS VUS 差 CI [−.0832,−.0455]、strong coverage 差 CI [−.0019,+.0649]。NAB >64 masked AP 相對 POS 差 −.0185 [−.0505,+.0096]；WS FAR 2.10% → 2.87%、false episodes/1k 2.128 → 2.539。BURST 排序較正半軸對照回升，三族 VUS 仍輸同函式 `GATED_FIR`，未支持小波交互。**既有的等權實用結果保留；這個候選停止。** [DEV](results/interaction_dev/paired.csv)｜[頻率](results/interaction_frequency_combined/paired.csv)｜[REAL](results/interaction_real/paired.csv)。

## 8. 資產、版本與成本

- [來源核對](results/source_audit.json)：#97 P1 全 144 token NPZ（12.19 GB）、格點與 replay、576 歷史重放 arrays、1,590 DEV metadata/labels、同條件 #95 scores 及 245 REAL raw/prefix/label hashes。獨立使用一條 cache 的 global tokens 通過 BASE_LMP（逐值相同）／BASE_P（max `3.87e−8`）檢查。主比較後續僅讀封存分數，不使用 teacher cache。[評估平價](results/replay_audit.json)另驗證 9,540 DEV／1,464 REAL 封存 anchor 指標含 UPS 修正；20 項測試通過。
- 原 DEV／REAL 和情境反證均 **0 encode**。新頻率參照只編碼 **1,260 張**（60×21）、0 training；原 global LMP/P 共享 token，沒有 tile。新 cache 位於 `kuo:~/i98_r2/out/frequency_clip/tokens/`，float32、60 組約 1.016 GB；[plan、ledger、版本、渲染／token／score hash](results/frequency_clip/)。建 cache＋雙讀出含 I/O 約 **76.6 秒**、CUDA peak allocated/reserved **1.08/1.24 GB**、程序 RSS peak **3.24 GB**；歷史 encoder instrumentation 非同步，不把 enqueue 時間當 encode wall time。
- 首輪 12 workers 的 DEV／REAL 數值分數、融合與讀檔寫檔牆鐘約 **5.2／11.7 秒**，單 worker RSS peak 約 **130／117 MiB**；未把每 worker RSS 當整機總量、不含統計重放。檔案和覆核重放版本列在各 `results/*/manifest.json`。
- CONFIRM 沒有產生；YAHOO/NAB 與 DEV 皆已曝光，頻率夾具也已在本輪公開。較合理的優先方向是**先驗證固定獨立多尺度分支的 scoped 實用增量**：預先鎖定本輪 ordinary/FIR/Haar 與 diff 對照，再選一個非 Yahoo、有可信頻率／長事件註釋的未曝光來源，以長事件與 alarm episodes 量代價。未有這種證據前，不訓練更大的 adapter。

## 9. 後續追加（append-only；上方原文不改）

- [獨立重判 1](reviews/R2_INDEPENDENT_REJUDGE_1.md)、[P0 勘誤 1](reviews/R2_REVIEW_ERRATUM_1.md)、[P1 有限 adapter pilot](reviews/adapter_pilot/ADAPTER_PILOT_RESULTS.md)。
- **P1 勘誤（P2 期間追加）**：[P1_ERRATUM_P2](reviews/p2/erratum/P1_ERRATUM_P2.md)。guide 由 OWN canvas 序列計算，對 min-max 仿射不變（與 raw-x guide 只差去趨勢線與窗邊 padding，視野與 CLIP 相同），所以不是獨立 raw 分支，也不是尺度被壓縮的 guide。`AD-NUMONLY` 是含每序列常數 CLIP 中位 token 錨點的 guide-only 解碼器（0.14M 參數、隨機初始化），不是容量匹配的純數值對照。BURST 的 guide 增量（C3）對 bootstrap 次數與 RNG、訓練 seed、個別 base 都敏感（精確 sign-flip p=0.105），不穩健。名目 1% 門檻在 E1 的實測 FAR 偏離名目值；matched-FAR 只作 oracle 診斷。
- **P2（自審＋改良＋新 held-out 確認）**：[P2_PROTOCOL](reviews/p2/P2_PROTOCOL.md)、[P2_RESULTS](reviews/p2/P2_RESULTS.md)、[文獻重查](reviews/p2/LITERATURE_P2.md)。
  - P1 負遷移的主因：殘差 71%–95% 是 view 共模偏移，加上 FQT 長事件主導梯度。
  - 改用事件平衡目標＋共模移除／距離保持（A4）後，H1-WS（新 seed）的 weak local AP 相對 P1 +0.172 [+0.123, +0.213]，但相對原 ViT4TS 仍 −0.095 [−0.171, −0.006]：負遷移沒有完全修正。
  - H2-FREQ 上 VUS +0.142 [+0.085, +0.204]，且超過 `RK(LMP+NUM)`、`RK(LMP+GO_STFT)`。這是 synthetic-supervised 的 CLIP-only 增量，不是 guide 帶來的。
  - 時頻 guide 在 P2 下沒有增量（Morlet − 無 guide 在 H1-WS／FREQ／PHASE 皆為負），BURST 以 STFT 簡單融合最強。停止時頻 guide adapter 路線。

## 10. P3 追加（append-only）

- **P2 勘誤（P3 期間）**：[P2_ERRATUM_P3](reviews/p3/erratum_p2/P2_ERRATUM_P3.md)。D1 的 local AP 與正式 evaluator 的負樣本定義不同；D4 的 ~70% 是初始化時逐事件梯度範數份額；EB／GP 都是複合因子，EB×GP 的超加成只是統計交互，而且 seed 間不一致；停止 guide 只限已測的 Morlet／STFT 設定；P1 的 oracle_own 不是同一事件序列的 FP 預算（已補 #101 契約診斷）；H1 沒有 BEN，P2 的 benign 守衛沒有驗證；hash 與 key 已核對。
- **P3**：[P3_PROTOCOL](reviews/p3/P3_PROTOCOL.md)、[P3_RESULTS](reviews/p3/P3_RESULTS.md)、[文獻](reviews/p3/LITERATURE_P3.md)。
  - 讀出分解：P-scale 訓練的 adapter 傷害的是 L／M 池化尺度。
  - 改用可微 LMP 讀出訓練（R4，與封存 scorer 對等），並在 VAL 上選殘差縮放 α=0.75。在含 benign 與頻率外推的新 seed H3 上：WS 弱定位相對原 ViT4TS 為 −0.022 [−0.066, +0.019]，預登記的安全規則以小幅差距不成立；相對 P-scale 版 +0.084 [+0.052, +0.119]。
  - FREQ VUS +0.157、FREQX +0.155，勝過數值、STFT 與自建頻率融合；BURST 沒有增量。
  - 屬 synthetic-supervised，不宣稱新穎性。
