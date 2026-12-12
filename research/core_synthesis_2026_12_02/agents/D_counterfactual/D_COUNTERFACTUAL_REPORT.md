# D_counterfactual｜配對介入能否學習局部異常證據？

## 摘要

- **結論：配對介入很適合做歸因與診斷；DiD／context invariance 不是一般性的「局部證據」估計器。**
- DiD 是分數對兩種介入的**交互作用**，不等於弱事件的真實性、因果標籤或局部性。
- 加法注入只保證原始序列可配對；非線性打分、attention、kNN 鄰居切換與全域 min-max 都會產生 interaction。
- 玩具 Monte Carlo（480 個獨立測試 base；每事件族 120）重現 halo、共窗弱證據下降及 FAR 全域壓縮。
- 同視窗短 spike 的弱介入局部增量對比下降 **0.130**（95% base-bootstrap CI **[-0.163, -0.100]**）；頻率型下降 **0.102**。
- 已知可逆混合器下，配對 DiD 校正估得 `λ=0.22`（真值 0.22），消除玩具 halo；這是模型正確指定的上限，不是 ViT4TS 實證。
- 嚴格 context projection 反而把短 spike 弱-only AP 從 **0.205 降到 0.107**；relation oracle 在 contextual 反例 AP **1.00**，local-only 約 **0.55**。
- 短支援／local head、融合、干預式 metric 各有取捨；融合緩和但不消除污染，benign 全域振幅變化仍會誤報。
- 合成配對標籤是合成監督；若訓練／測試事件族重疊，不能宣稱真實資料的未見異常泛化。
- 建議先做 renderer/reference 固定的**分數歸因 + gated local head**，只對預先定義的 nuisance interaction 做一致性，不要施加全域不變性。

## 1. 問題與估計量

令 \(x_0\) 是同一個 event-free base；\(w,s\) 分別是弱、強介入。把 renderer、正常記憶、參考視窗與 readout 明寫為 \(R,M,\rho\)，分數為：

\[
S_t(w,s;x_0;R,M,\rho)
 = \operatorname{Stitch}_\rho\!\left[
   \operatorname{Score}\{R(x_0\oplus w\oplus s),M\}
   \right]_t .
\]

符號 \(x_0\oplus w\oplus s\) 指明確的生成介入；若兩事件加法注入，原始值可寫為 \(x_0+w+s\)。固定其他條件後，四個潛在分數記作 \(S_{00},S_{10},S_{01},S_{11}\)，第一位是弱事件、第二位是強事件是否存在。

\[
\tau_W(0)=S_{10}-S_{00},\qquad
\tau_W(1)=S_{11}-S_{01},
\]
\[
\operatorname{DiD}_W
=S_{11}-S_{01}-S_{10}+S_{00}
=\tau_W(1)-\tau_W(0).
\]

因此，\(S(W)-S(N0)\) 是「無強事件時加弱事件對分數的總影響」；\(S(WS)-S(S)\) 是「有強事件時加弱事件的總影響」；兩者之差是**分數尺度上的交互作用**。若 \(S\) 是時間圖，這是逐點或區域平均的量；不是單一全序列 AP，也不是局部證據的定義。

### 命題 1：DiD 何時等於零、何時才像局部證據

**假設 A。** 同一 base 的四個臂只改變指定介入；其餘隨機噪聲、renderer 擬合參數、正常記憶、參考視窗及閾值完全相同。四個臂皆可生成／觀察。  
**假設 B。** 分數可分解為 \(S_t(w,s)=a_t(x_0)+g_t(w)+h_t(s)\)，即弱、強分數貢獻可加。  
則 \(\operatorname{DiD}_W(t)=0\)。若再有**局部支援條件**：強事件不在 \(t\) 的模型 receptive field、attention、記憶建構或正規化範圍內，則 \(\tau_W(s;t)\) 才能解讀為該位置弱事件對分數的局部影響。

**證明。** 代入分解後，\(S_{11}-S_{01}=g_t(1)-g_t(0)=S_{10}-S_{00}\)，相減為零。局部支援條件排除了 \(s\) 對 \(t\) 的分數路徑，但仍只識別模型分數反應，不自動識別「異常語義」。□

加法輸入不是假設 B。反例：\(x=w+s\)、\(w=s=1\)、\(S(x)=x^2\)，則 \(S_{11}=4,S_{10}=S_{01}=1,S_{00}=0\)，DiD \(=2\)，儘管序列輸入完全加法。再如 \(S(x)=\min(x,1)\)，弱幅度 \(0.4\)、強幅度 \(0.8\)，則弱 marginal effect 從 \(0.4\) 變成 \(0\)，DiD \(=-0.4\)。若強事件遮蔽／clip 掉弱波形，這是可觀測分數的真 interaction，但被遮掉的原始弱證據不能靠一致性 loss 還原。

### 可識別性邊界

- **在合成固定介入內可識別：** 若四臂由同一 \(x_0\)、同一噪聲實現生成，四個分數潛在結果均可直接計算，以上是該 fixture 對指定模型的精確 score contrast。這不需要把時間點當獨立樣本；跨 base 推論應以 base 配對與 bootstrap。
- **不是自動可識別「局部證據」：** \(\tau_W(1;t)\) 包含弱事件對 attention 權重、上下文 token、normal memory、renderer 參數、全域 min-max 與 stitch 的所有路徑。欲稱為局部證據，至少須以同時間點、同 renderer 的介入排除這些路徑，並比較弱事件支援區與附近正常區的 marginal score。
- **attention：** \(h_i=\sum_j a_{ij}(x)v_j(x)\) 中，\(a_{ij}\) 也隨 \(s\) 改變；強 token 可改變同視窗所有 \(h_i\)。DiD 正好量到這種 interaction，但它不會告訴我們該 interaction 是有害 nuisance 還是有用關係訊號。
- **kNN 記憶：** \(S(q,M)=d(q,\operatorname{NN}_k(M,q))\) 在鄰居切換處非線性。若只改 query，估得 query-side effect；若事件也進 reference/memory，DiD 混入 reference-side 改變與交互作用。除非 query/reference 介入分別固定，否則無法把兩者當同一種「context」。
- **全域 min-max：** \(r_t=(d_t-m)/(M-m)\)。即使 \(d_t\) 本身不變，只要強事件提高全序列最大值 \(M\)，每個時間點的分數差都乘上新的全域尺度。對 plot renderer \(R(x)_t=(x_t-\min x)/(\max x-\min x)\)，通常 \(R(x_0+w+s)\ne R(x_0)+R(w)+R(s)\)；像素／patch 輸入的加法假設已失效。需固定 renderer 參數或另外分解 renderer effect。

## 2. Context invariance 的反例與安全條件

令 \(u\in\{0,1\}\) 是局部形狀，\(r\in\{0,1\}\) 是 regime；異常標籤為 \(Y=u\cdot r\)。局部形狀 \(u=1\) 只在 regime 1 才異常，regime 0 的相同形狀是正常。若要求預測 \(\hat S(u,r)=f(u)\) 對 \(r\) 完全不變，兩個局部形狀相同、標籤相反的樣本必須同分；在四個 \((u,r)\) 組合等權時，最好的 local-only ranking AP 為 \(0.5\)，而非關係分數的 1。亦即，讓 \(\tau_W(0)=\tau_W(1)\) 的 loss 會抹去真實的 regime-conditional 訊號。

相同風險出現在：只在特定季節／操作 regime 異常的波形、相位錯誤（需與週期上下文比較）、強事件改變周邊的正常性、或 level shift 後的新常態。反方向也成立：合法的全域振幅／level 變化，若部署目標是忽略它，local detector 會把整段新 level 判為異常；但若目標是偵測 change point，context normalization 又可能把真正目標當 nuisance。

### 命題 2：不變性 loss 的安全條件（充分、非必要）

若上下文 \(c\) 對目標標籤在給定局部證據 \(z\) 後是純 nuisance；真實標籤滿足 \(Y\perp c\mid z\)；模型混合 \(h=A z+B c\) 可逆且 \(A,B\) 在部署域穩定；被移除子空間與所有必要異常訊號正交；且 renderer/reference 不因介入改變，則以配對介入估計 \(B c\) 並從 \(h\) 還原 \(z\)，不會移除 \(z\) 的資訊。

若 \(A\) 不可逆、\(c\) 與事件特徵共線、\(c\) 改變 label semantics、強訊號令弱訊號遮蔽，或配對資料缺少相應 regime，該結論不成立。嚴格投影 context 方向尤其容易刪除與 context 共線的短弱事件；較安全的是保留局部與關係兩條 head，並只對事先定義為 nuisance 的類別加 consistency penalty。

## 3. Monte Carlo 玩具模擬

### 設計與可重現性

程式 [`simulate_counterfactual.py`](simulate_counterfactual.py) 從 AR(1) 一維序列取 8 點 patch，抽取均值、能量、粗糙度、峰度四個特徵，以獨立正常記憶 whitening；在 30/16/8 patch 支援、重疊視窗上做一層 softmax norm-pooling，kNN 正常記憶、多尺度分數平均與 overlap stitch。全域 branch 額外使用明寫的 context 壓縮／halo readout 和 per-sequence min-max。該 readout 是可調、可否證的玩具機制，不是 CLIP/ViT4TS 的擬合參數。

- 訓練 160 base；測試 480 個不同 base（每事件族 120）：短 spike、頻率型、長 level shift、訓練未出現的非對稱高峰度 burst。
- 弱／強間距 24／120／300 點對應 SAME／NEAR／FAR。測試條件以同 base 配對產生 N0、W、S、WS。
- 比較 global attention+kNN、local、配對 DiD 校正、context 投影不變性、以已見 W−N0 學得的加權 metric、短支援、global+short 固定 1:1 融合、robust common-mode centering。
- AP 先在每個 base 計算，再跨 base 平均；95% percentile CI 以 base 為抽樣單位（1,200 次 bootstrap）。benign FP 閾值由訓練 N0 patch score 的 q99.5 決定。
- contextual task 是明確的反例上界：相同 local shape 在兩個 regime 中只有一個標為異常；`factorized_relation` 使用已知 \(u\times r\) oracle，不能解讀為可直接部署的訓練結果。

程式會產生 AP、配對 interaction、halo、benign 與敏感度 CSV；摘要參數在 [`simulation_summary.json`](simulation_summary.json)。以 `python3 simulate_counterfactual.py` 可重跑。

### 核心結果

**弱事件 marginal 的局部性。** 主要量不是 WS 原始分數峰值，而是同一 base 的 \(\Delta_W(t)=S(W)-S(N0)\)、\(\Delta_{W|S}(t)=S(WS)-S(S)\)，再比較弱事件支援與附近 ring 的增量對比。全域模型的 `WS−W incremental local contrast`：

| 事件 | SAME | NEAR | FAR |
|---|---:|---:|---:|
| 短 spike | **−0.130** [-0.163, -0.100] (96/120 base 為負) | −0.030 [-0.040, -0.021] | −0.020 [-0.029, -0.011] |
| 頻率型 | **−0.102** [-0.118, -0.086] (110/120 負) | −0.036 [-0.043, -0.028] | −0.023 [-0.030, -0.017] |
| 長 shift | −0.010 [-0.015, -0.006] | −0.011 [-0.015, -0.007] | −0.009 [-0.012, -0.005] |

單位為玩具分數；CI、正負 base 數見 [`paired_increment_contrast.csv`](paired_increment_contrast.csv)。FAR 仍下降，因為全域 min-max，即使視窗不共享也會改變分數尺度。短支援/local/metric 在此特徵空間不受強事件影響，interaction 為數值零；配對校正 `did` 亦近零。這是模型可逆、lambda 正確指定的結果，不能外推為現實方法一定可逆。global SAME 短 spike 的弱點 DiD interaction 為 −0.140 [-0.175, -0.107]；`did` 約 \(1.6\times10^{-16}\)。

global S−N0 halo 平均在強事件 0–60 點為 +0.236 [+0.225,+0.248]，60–120 為 +0.033，120–240 為 −0.058，>240 為 −0.092；遠距負值是全域 min-max 壓縮，不是局部 event halo。見 [`halo_metrics.csv`](halo_metrics.csv)。

**AP 與局部證據不是同一結果。** 以下是每 base AP 平均（95% CI 完整見 [`ap_metrics.csv`](ap_metrics.csv)）；弱 WS AP 將強事件也算非弱類，不能單獨判斷弱 evidence：

| 弱事件 | 方法 | W-only AP | WS SAME AP | WS NEAR AP | WS FAR AP |
|---|---|---:|---:|---:|---:|
| 短 spike | global | .199 | .239 | .100 | .092 |
|  | local / DiD | .205 | .129 | .130 | .129 |
|  | strict invariant | .107 | .236 | .101 | .096 |
|  | fusion | .209 | .198 | .132 | .119 |
| 頻率型 | global | .243 | .272 | .131 | .130 |
|  | local / DiD | .219 | .166 | .165 | .168 |
|  | fusion | .243 | .253 | .169 | .164 |
| 長 shift | global | .302 | .298 | .210 | .189 |
|  | local / DiD | .202 | .182 | .182 | .182 |
|  | fusion | .267 | .265 | .213 | .198 |
| 未見 burst | global | .219 | .199 | .111 | .093 |
|  | local / DiD | .247 | .163 | .164 | .154 |

global SAME 的弱 AP 可因共窗抬高分數而上升（例如短 spike .199→.239），但同時 local marginal 對比下降；這是「hit／AP 看似變好，不代表弱事件本身更可分」的玩具示例。strict invariant 對 contextual task 及短弱訊號均有風險；此投影法的短 spike W-only AP .107，低於 local .205。

**候選方法取捨。**

- **(a) 配對 DiD 校正：** 僅用 160 個訓練 base 的 W/S/WS 對估 \(\hat\lambda=0.220000\)（真值 .22）。在這個可逆混合器裡精確恢復 local feature，因此 halo interaction 消失；但 W AP 與 local 完全相同，非新增訊號，只是去掉本玩具注入的污染。此估計靠同 base、同噪聲、完整配對以及正確機制形式。
- **(b) context invariance：** 對每個 view 投影掉 context 向量。它未保留短 spike、頻率型或未見 burst 的 W-only AP（上表），且 contextual relation toy 的 local-only AP=.550，而利用 \(u\times r\) 的 relation oracle AP=1.00。不能把所有 interaction 都當 nuisance。
- **(c) feature disentanglement：** context toy 支持保留 `local` 與 `relation` 兩個 head，而非只剩一個 invariant head；AP=1 是已知標籤規則的 oracle 上界，**不是**實際訓練結果。
- **(d) intervention metric learning：** 以訓練已見 spike/frequency/shift 的 W−N0 特徵差學 diagonal metric；測試 burst family 未參與訓練標籤，W-only AP=.247（local=.247），WS SAME/NEAR/FAR 為 .162/.159/.154。這裡只是證明它可因特徵重疊而泛化；不能證明對 feature-orthogonal OOD event 也有效。
- **(e) 短支援：** raw patch 特徵本身已是局部，故本 toy 的 short 與 local AP 幾乎相同；它不提供額外的短事件增益。真實 ViT token 若仍被長支援混合，結果可能不同。
- **(f) global+short 1:1 fusion：** SAME spike incremental contrast 損失由 global 的 −.129 減至 −.064；頻率型 −.101→−.050，仍未消除。融合保留較多長事件 AP（長 shift W .267，global .302、local .202），是可檢驗的折衷而非無損解。
- **(g) robust common-mode：** 能略降此玩具 benign amplitude 變化 FP，卻沒有穩定異常增益；若變化超過序列多數，median-centering 可能把真實長事件當新基線。

**Benign 全域變化。** 以訓練 N0 q99.5 閾值計算，測試 benign level step 的超閾值比例：global .41%、local/DiD 1.81%、fusion 1.39%；benign amplitude ×1.8：global .64%、local/DiD 25.94%、fusion 20.10%、robust 21.93%。見 [`benign_metrics.csv`](benign_metrics.csv)。global 的低 FP 來自此指定的全序列正規化，可能同時壓掉持續異常；不是普遍的 benign robustness。

**敏感度。** 短 spike SAME 的局部增量損失，在 attention mixing \(\alpha=0,.10,.22,.40\) 分別為 −.066、−.148、−.137、−.146；\(\alpha=0\) 仍非零，顯示全域 min-max 本身已足以產生 interaction。context-shrink 係數 0/.75/1.5/3 時為 −.152/−.144/−.137/−.128。變動不是單調或可跨模型移植的規律，僅說明 DiD 對正規化與 context 算子敏感；完整 CI 見 [`sensitivity_metrics.csv`](sensitivity_metrics.csv)。

## 4. 合成監督、資料契約與洩漏

`/Users/kuo/Desktop/code/tsrd-core/research/i96_r1_temporal_refinement_2026_11_27/code/vendor_i94/i94_fixture.py` 明言 label 由建構產生、scorer 不讀 label，並定義 SPIKE/BUMP/SHIFT/VAR、SAME/NEAR/FAR 與事件幅度／位置（`:5-18`）；`inject` 以同一 base 直接相加（`:191-200`），`build/conditions` 建立 N0/W/S/WS 成對條件（`:280-343`）。這是合成監督先例，不是真實異常標籤。

PR #103 的配對介入是**歸因**而非候選 loss 訓練：README 說資料是已曝光 DEV、6 base、沒有訓練（`i102.../README.md:7-10`）；S→N0、WS→W 是事件移除配對（`:34-36`）。其結果是共窗弱 hit .33→.92、局部對比 4.05→2.27；NEAR 對比 3.83，FAR 4.83（`:90-98`）。I1 固定 renderer 後，H1 的 query-context 項 +6.41 IQR，弱 SAME 局部對比由 W 4.05 降至 WS 2.27（`:100-141`；介入契約 `PROTOCOL_I1.md:17-30`）。這些是已有探索性事實，不驗證新的 adaptation method。

部署在真實資料時，如果訓練需要 W/S/WS 標籤，就必須承認使用合成異常監督與事件生成先驗；這未必不公平，但不能和完全無標籤／僅正常訓練混為一談。公平比較應用相同 base/訓練預算、獨立事件族與 seed、固定 renderer/reference，另報 base 級 CI。若訓練和測試都用同一種 spike／frequency／shift 形狀，增益可能只是生成器／事件族洩漏；「未見事件類型」須在 generator family、波形形狀與參數範圍都留出，而非只換 seed。

實作資料契約至少要記錄：base id、`do(W)`/`do(S)` 定義、事件 span/type/amplitude、同一噪聲 namespace、renderer fit/apply 規則、query/reference 是否一同改變、memory 更新規則、分數 stitch 與閾值。若 renderer 使用各臂自己的 min/max，就不能把四臂 score interaction 當純模型 context。禁止以真實未標記序列反造「確定」的 N0 counterfactual；可用合成 base 做方法先驗，但結果須與真實無標籤部署分開。

## 5. 結論與建議研究形式

**已驗證事實（既有證據）**：`/Users/kuo/Desktop/code/tsrd-i102/research/i102_temporal_evidence_attribution_2026_12_01/README.md:7-10,34-36,90-141` 的 #103 固定 renderer 介入將 query context 識別為主要 halo 項，並觀察到 SAME 弱事件 raw hit 增、local contrast 降。它證明在該曝光 DEV fixture 和 cache 上存在 score interaction，不是 adaptation 的外部效度。

**合理推論（本報告推導 + 玩具）**：若污染是可觀測、可逆的 nuisance mixing，配對估算「context response」可以還原局部特徵；若上下文改變 anomaly semantics，強制 DiD=0 或 context-invariance 會移除有用訊號。單一總分 loss 無法同時表示這兩類情形。

**未驗證假說**：ViT4TS 的實際 token、reference、renderer 中是否存在可穩定估計的可逆 context operator；此 toy 沒有 CLIP/ViT4TS encoding、真實 kNN 記憶或 adapter 訓練，不能回答這點。

建議下一步不是直接訓練全域 invariance adapter，而是：

1. 先在固定 renderer／reference 的既有配對 cache 做 score-side **context response 分解**：逐時間比較 \(\Delta_W(t)\) 在弱 span 與正常 ring 的變化，另列 query、reference、renderer、interaction；禁止以 weak hit 取代 local AP/margin。
2. 若局部 residual 可跨 base 預測，再做**雙 head / gated fusion**：local head 保留短弱證據，context/relation head 保留 regime-dependent 與長事件訊號；只在有明確 nuisance 定義、配對支持的 context 上加 DiD consistency。可先融合短支援數值分數，避免立即改 backbone。
3. 以獨立 base 和事件族做留一族測試，並配對 bootstrap；預先要求 SAME/NEAR 的弱 local AP/margin 改善、強事件 halo FP 下降，同時頻率型、長事件、contextual anomaly、benign change 與未見族不劣化。若只提高 WS hit/AP、但 \(\Delta_W\) 的局部 margin 不升，判定失敗。
4. 發現 renderer/reference 非可逆或事件進入 support 外時，輸出不確定性／不校正，而不是強制「去 context」。

本輪按 brief 未讀取 CONFIRM、未新增 CLIP encode、未訓練 adapter；以上新方法仍屬未驗證。模擬沒有理由要求新 encode。若後續要驗證真實 token 對策，先用已曝光 cache 重放並報清楚 DEV/H1/H2/H3 曝光狀態，再由主研究者凍結 protocol 決定是否需要額外 encode。
