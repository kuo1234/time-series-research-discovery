# S3_THEO — 重疊視窗融合：理論與模擬

摘要（結論分級）
- 【事實】實際執行模型：`openai/gpt-6-luna`（GPT-6 Luna）；session 未提供可驗證的 variant 欄位，故不能宣稱是 `xhigh`。
- 【事實】讀取 6 個 DEV base 的逐 view 快取及事件標籤；未執行 CLIP encode，encode 次數為 0。
- 【事實】DEV 的含事件視窗在非事件欄也呈現較高分數；SHIFT128 的 halo 較 spike 寬，詳 §4。此為已曝光資料的探索結果。
- 【推論】事件內覆蓋、鄰近 halo、弱事件遮蔽可能由同一視窗 context 變項共同造成，但不是數學上不可分離的三難。
- 【事實】固定 seed toy 顯示，視窗內逐列 robust-z 可把長事件的中心訊號正規化掉；未正規化融合則保有覆蓋但 halo/FAR 較高。
- 【推論】在重疊且相關的 view 上，未校準的 mean、max、Fisher 都不是普遍最佳；必須對完整融合器的正常尾端及依賴結構校準。
- 【假說】優先驗證「正常尾端校準的 sparse＋consensus 雙通道」與「狀態條件式 conformal residual」；兩者均不需新增 CLIP encode。
- 可重放：`s3_theo_replay.py`；數值：`s3_theo_results.json`、`dev_view_diagnostics.csv`；輸入／輸出 SHA256 與套件版本：`s3_theo_manifest.json`。

## 1. 範圍、資料與可重放性

【事實】共用 brief §1 所述幾何為 \(T=1440\)、視窗長 \(W=240\)、stride \(d=60\)、21 views；`i96_core.py` 的時間對應為 view \(v\) 的 local pixel \(u\) 對應序列點 \(t=s_v+u\)，其分數經欄／列聚合後，對覆蓋同一點的 views 取平均 stitch。分析選用快取鍵 `self|OEWK|LMP_OEWK|{COND}`，shape 為 \(21\times240\)，並以 `input_meta` 的半開區間 `[start,end)` 事件標籤定位。

【事實】未讀取任何 Stage 1／Stage 2 結論報告；DEV 分析僅供模型探索，不是確認集。程式只依賴 Python 標準庫與 NumPy（Python 3.14.6、NumPy 2.5.3），不使用 torch。toy seed namespace 為 `S3:TOY:THEO`，seed 起點 202712050101；view toy 每個融合器用獨立 500 個 null replicas 設 1% pooled point-FAR 門檻，每 scenario 測 400 次；另有 base-scale toy 每組 250 次、context toy 500 train／500 null／500 anomaly replicas。

【事實】重播命令：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 s3_theo_replay.py
```

輸入檔雜湊、程式與輸出雜湊均記於 `s3_theo_manifest.json`；該 manifest 記錄 12 個輸入（6 NPZ＋6 JSON）。可在指定資料仍可讀取的環境重算 CSV／JSON。

## 2. 數學模型：view×time 分數矩陣

令 view \(v\) 的起點為 \(s_v\)，其時間支撐集 \(W_v=[s_v,s_v+W)\)。令
\[
\mathcal V_t=\{v:t\in W_v\},\qquad n_t=|\mathcal V_t|.
\]
view-local 原始分數矩陣為 \(Y_{vu}\)，stitch 的點分數為
\[
Z_t=\frac{1}{n_t}\sum_{v\in\mathcal V_t}Y_{v,t-s_v}.
\]
這忠實表示多 view 平均的最後一步；實際 ViT4TS 的前置 token 距離、top-row 聚合與插值，可視為 \(Y\) 的生成器及局部平滑核。

用一個可檢驗、但不宣稱是 ViT4TS 唯一機制的生成模型表示分數：
\[
Y_{vu}=\mu_{v,u}(C)+\epsilon_{vu}
+\sum_e a_{ve}(u;C,q_{ve})\,\mathbf 1\{s_v+u\in E_e\}
+\sum_e \gamma_{ve}q_{ve}h_{ve}(u)
+\eta_{vu}.
\]

- \(C\) 是可觀察或可從正常歷史估出的條件（view 相對位置、週期／狀態、尺度等）；\(\mu_{v,u}(C)\) 是正常均值。
- \(\epsilon\) 在重疊 views 間通常相關；\(\eta\) 可含 token／欄聚合的局部平滑誤差。
- \(E_e=[a_e,b_e)\) 是事件區間；\(q_{ve}=|W_v\cap E_e|/W\) 是 view 的事件佔比。
- \(a_{ve}\) 是「事件點本身」的分數增量，允許依事件佔比／上下文改變；\(h_{ve}\) 是 view 內傳播的 context profile。最簡單的全欄 spill 模型是 \(h_{ve}(u)=1\)。
- \(\gamma q\) 項表達：view 只要含事件，視窗內即使落在事件外的欄也可能被拉高。這是待驗假說，不是由架構描述直接保證。

對單一事件 \(E\)，stitch 的條件期望增量為
\[
\Delta_t
=\mathbb E[Z_t\mid E]-\mathbb E[Z_t\mid 0]
=\frac1{n_t}\sum_{v\in\mathcal V_t}
\left[a_{vE}(t-s_v;C,q_{vE})\mathbf1\{t\in E\}
+\gamma_{vE}q_{vE}h_{vE}(t-s_v)\right].
\]

### 2.1 長事件內部覆蓋

事件內點的第一項是直接局部證據；第二項是 context spill。若長事件使不少包含它的 views 都有較大的 \(q\)，內部點可能在許多 views 同時升高；也可能因 \(a(q)\) 下降而被抑制。事件長度本身不保證整段覆蓋：coverage 是 \(\Delta_t\) 超過門檻的比例，且受列內相對位置、context、noise covariance、融合閾值共同決定。

【推論】若每個點只有 \(k_t\) 個 view 帶有局部事件訊號 \(a\)，其餘 \(n_t-k_t\) 個 view 是零均值，等權平均增量為 \(a k_t/n_t\)，變異數為 \(n_t^{-2}\mathbf1^\top\Sigma_t\mathbf1\)。獨立同方差時 SNR 約 \(a k_t/(\sigma\sqrt{n_t})\)；高度相關時平均不能以 \(\sqrt{n_t}\) 降噪。這是「稀釋」的明確條件：有效訊號只落在少數 views，且全平均納入許多不含訊號的 views。

### 2.2 Halo 與弱事件被遮蔽

事件外點 \(t\notin E\) 沒有直接項；若它與事件一起落在某些 view 中，則仍有 \(\gamma qh\) 的增量。因該 view 的支撐範圍是 \(W_v\)，此 context halo 可由事件外擴至包含該事件的視窗所覆蓋位置；其尺度可遠大於事件本身。若無 view-global/context 項且分數核只有局部支撐，halo 則只會來自欄插值／聚合平滑，通常窄得多。

弱事件降低可見度的來源至少有四個，不應混為一談：

1. **表示／參考污染**：強事件或其佔比改變 \(a_{vE}\)，或改變距離參考分布，讓弱事件的 query 分數下降。
2. **跨欄 spill**：強事件把相鄰甚至整個 view 的背景分數抬高，弱事件不再形成局部對比；弱事件與強事件距離小時尤其可能共用這些 view。
3. **融合稀釋／極值競爭**：mean 對少數 view 的弱增量平均；max 可能只留下強事件的高峰；閾值上的弱事件 recall 下降。
4. **序列內正規化與門檻**：強事件改變整條分數序列的 median／MAD，或讓 score 尾部更厚，令弱事件的標準化幅度／固定門檻位置改變。

【推論】三者**不本質綁定**。例如令 \(a(q)=a_0\)、\(\gamma>0\)，可有 halo 而保留內部覆蓋；令 \(\gamma=0\)、\(a(q)=a_0(1-\kappa q)\)，可有長事件內部衰減而沒有 view-global halo；若只有少數 views 有訊號，平均也能稀釋而完全沒有 halo。因此「coverage 下降、halo 上升、weak recall 下降」同時發生不是不可避免定律，而是生成、融合與門檻的交互結果。若實際系統中它們隨 \(q\) 一起改變，才支持共同 context 機制。

## 3. 融合、標準化與決策規則

### 3.1 各融合方式的性質

- **等權平均**：在 views 可交換、訊號廣泛且方向一致、正常雜訊未過度相關時穩定。對稀疏 view 訊號以 \(k/n\) 稀釋；對長事件若許多 views 有正向一致訊號則可能提高覆蓋。
- **max**：保留任一 view 的尖峰，適合稀疏局部證據；但 null 下有多重比較，若各 view 尾端機率為 \(p\)，獨立近似的點 FAR 為 \(1-(1-p)^{n_t}\approx n_tp\)。重疊讓 views 相關，實際值不同，故必須校準完整 max 融合器；未校準 max 容易增加點誤報／episodes，且 view 級 halo 也會被保留。
- **正常尾端機率合併**：按 view／位置／狀態用正常資料估 \(\hat p_{vt}=P_0(Y_{vt}\ge y_{vt}\mid C)\)，再合併（例如 max-\(p\)、Fisher 或 Stouffer）。不能把重疊 views 當獨立；需用正常樣本估依賴／effective rank，或直接對「整個合併分數」做外層正常校準。弱而一致的多 view 訊號可累積證據；若有大量不相關 views、尺度映射失準或共變異估錯，也會受罰。
- **加權**：若 H0/H1 為同 covariance 的 Gaussian、指定一個已知正向事件模板 \(\delta\)，且正常向量 \(Y_t\sim(\mu_t,\Sigma_t)\)，最佳線性 Neyman–Pearson 權重為 \(w\propto\Sigma_t^{-1}\delta\)。只有正常資料時，\(\Sigma_t\)／各 view 可靠度可估，\(\delta\)（事件方向、稀疏度、持續時間）通常不能由正常資料識別；單純按正常變異倒數加權不保證提升異常力。
- **每序列 robust-z 後平均**：若元件分數為 \(s\)，轉換 \(z(s)=(s-\mathrm{med}(s))/(1.4826\,\mathrm{MAD}(s))\)，再等權融合。這使量綱可比，但「每個分數序列的座標系」會被事件本身改變。它與上述逐 view z 不同；X／Y 的 LMP、NUM branch 是各自每序列正規化，toy 的 `mean_robust_z` 則是逐 view 正規化，不能視為 X／Y 的精確重現。

令事件佔整條序列比例為 \(\rho\)。均值／標準差正規化下，單一常數位移 \(A\) 的 mixture variance 為 \(\sigma_0^2+\rho(1-\rho)A^2\)；事件的中心化振幅同時受 median/mean 移動與尺度膨脹影響。MAD 的精確變化依分布而異，但當 \(\rho\) 接近一半，兩個族群的混合可能把 MAD 拉大；\(\rho>1/2\) 後，median 可能轉到事件族群，事件自身中心化分數趨近零，正常點反而成為離群點。少於一半的極稀有 spike 通常較不改 median/MAD，但仍可能大幅改變最大值、尾端校準或 downstream threshold。

【事實】在程式的 1D 位移 toy（\(A=3\)，250 replicas），事件長度 32／128／384／720／900／1200 時，median robust-scale ratio 分別為 1.027／1.118／1.569／2.228／1.983／1.273；事件中位 robust-z 為 2.915／2.579／1.615／0.676／0.412／0.198。這是「全序列標準化不保證對長位移穩健」的反例，不是對真實方法的效果預測。

### 3.2 1% FAR 與 matched-FP

【事實】合法的 1% 門檻必須對每個候選完整執行 pipeline，再用其他 base 的 N0/N1 pooled score 取 1% 尾端；各候選門檻數值可以不同。這保證的是 pooled 正常樣本上的設定目標，不保證每個 held base、每個正常 regime 或事件周圍的實際 FAR 都恰為 1%。串列相關、base heterogeneity、有限 calibration 樣本、test/calibration shift 都會造成差異。

Matched-FP 是另一個問題：在相同**實際** false point rate 或 false episode rate 下比 recall／coverage。不同方法 PR/ROC 曲線可能交叉，故按各自 pooled 1% threshold 的排名與按相同實際 FP 的排名可以不同。若候選在 held-out normal 上出現不同 FAR，只看 anomaly recall 會把「多報警」誤當成「較會偵測」。反過來，若要匹配 event 外 FP，必須使用事件標籤；這是 label-aware 診斷，不可拿來替代合法門檻或作候選選擇。

【事實】toy 將正常 base 分成 score-scale 0.65／1.0／1.75 三組，各 250 個序列；raw mean 用 pooled 正常 99th percentile 時，各組 FAR 是 0.00002／0.00097／0.02919，而 robust-z mean 是 0.00991／0.00968／0.00990。scale=1.75 組在 pooled threshold 下 raw recall=0.195、robust-z recall=0.088，看似 raw 較好；若以同組 normal 另取 1% 門檻作 matched-FP 診斷，兩者 recall 變成 0.076／0.085，排序反轉。這是基底異質時 nominal pooled FAR 與實際工作點不同的具體例子。

**可操作診斷（正式與診斷表分開）**

1. 正式表：outer leave-one-base-out；每方法完整重跑後 pooled N0/N1 取 1% threshold，照契約回報每 base 的 FAR、episodes/1k 及事件指標。
2. 另列各 base 的 realized point FAR／episode rate 分布，以及每 base threshold 下的敏感度；不以 label-aware matched 門檻取代正式結果。
3. matched-FP 僅列診斷：以獨立 held-out 正常控制集，分別匹配 point-FP 與 episode-FP，畫 recall／coverage 對 FP 曲線；不要只比較單一閾值。
4. 將「弱事件局部 AP／recall」、「長事件 inner64」、「halo 外 point FAR」同表呈現，因 ROC/PR 交叉與空間型誤報會改變結論。

### 3.3 近似最佳偵測／定位

【推論】沒有異常先驗或損失函數，無法定義一個普遍最佳規則。若正常條件分布與某一點異常模板 \(\delta\) 已知，\(r_t=Y_t-\mu_t\) 的白化匹配分數
\[
T_t(\delta)=\frac{\delta^\top\Sigma_t^{-1}r_t}
{\sqrt{\delta^\top\Sigma_t^{-1}\delta}}
\]
是固定模板的近似最佳單側線性分數。若異常是未知區間 \(I\) 的持續位移，可用 whitened scan
\[
T(I)=\frac{\mathbf1^\top\Sigma_I^{-1}r_I}
{\sqrt{\mathbf1^\top\Sigma_I^{-1}\mathbf1}},
\qquad \max_{I\in\mathcal I}T(I),
\]
並對「搜尋所有位置／長度後的最大值」用正常資料校正；不校正搜尋多重性會放大 FAR。未知稀疏度時可並列 max/top-k sparse channel 與 dense mean/scan channel，再校準完整 joint score，而不是預先假定只該用平均或最大值。

可 label-free 估計的量：正常條件尾端 CDF、各 view／相對位置的尺度、重疊 view covariance／有效維度、時間相關、view 覆蓋數與插值支持、可觀察的週期／狀態條件分布；應用 cross-fit 或 outer-base 校準，避免用同一段資料既 fit tail 又報 FAR。不可只靠正常資料識別的量：異常方向 \(\delta\)、異常長度／稀疏先驗、哪些良性 regime change 在語義上應豁免。後者必須明確列假設或引入額外監督。

## 4. DEV 快取：模型結構檢驗（事後探索）

【事實】使用 6 bases 的 `self|OEWK|LMP_OEWK`；每個 view 內以 N0、N1 同 view 同 local column 分數的逐格平均作參照，差值再 stitch。下表「robust SD」分母是兩個正常條件分數合併後的單一 robust spread；不是標準誤、信賴區間或顯著性檢定。`hit-view off` 是含該事件的 views 中、排除所有標記事件欄後的分數差；`clean-view off` 是不含該事件的 views 中同樣的差。Halo 按距離最近一個同類事件的點計算。所有摘要都已曝光，不作確認性主張。

| 強事件類型（事件紀錄數） | view 最大佔比 \(q\) 中位數 | 事件欄差 | hit-view 非事件欄差 | clean-view 非事件欄差 | stitch halo 1–32 | 33–120 | 121–239 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SPIKE4（54） | .0167 | +11.13 | +3.82 | −1.75 | +6.29 | +1.53 | −.98 |
| SHIFT128（54） | .5333 | +7.87 | +5.76 | −.10 | +7.58 | +3.73 | +1.00 |

單位均為上述 pooled N0/N1 robust SD。以 6 base 方向計，強事件 hit-view off-event 差為 6/6 正、clean-view 差為 0/6 正；weak 事件合併後事件欄中位差 +4.37 SD、hit-view off-event +1.26 SD、clean-view −0.17 SD，halo 1–32／33–120／121–239 中位數 +2.62／+.78／+.13 SD。程式輸出 192 個 base-condition-event rows（108 strong、84 weak），包括各 view 的 occupancy 與逐事件統計。

【推論】含事件 view 的非事件欄抬升、SHIFT128 的遠端 halo 比 spike 寬，與 \(q\)-dependent view context spill 假說一致；長事件也有更高 view 佔比（約 .53 對 spike .017），符合模型的幾何預測。

【事實／限制】這些數值不是精確配對反事實：N0/N1 與異常條件不是同一底層隨機序列；同一 base 有多個條件與重複距離，不是 192 個獨立樣本；未控制季節相位、分數異方差及定位差異。因此只能說資料結構與模型相容，不能證明 view-context 因果，也不能據此選定融合方法。

## 5. 大量 toy 模擬、數字與反例

### 5.1 重疊 view 融合

【事實】每個 toy 正常分數矩陣包含 view 隨機偏移、跨 view 共用的平滑時間雜訊、view-local noise。事件在每個相交 view 的直接增量設為 \(A(1-.75q)\)，同 view 全欄再加 \(\gamma Aq\)（\(\gamma=.16\)）；弱事件若和強事件共 view 另乘 occupancy mask。這些是刻意設計的生成假設，用來讓模型可證偽，不是 ViT 分數的估計參數。

比較四個方法：`mean_raw`、每 view 的 `mean_robust_z`、`max_robust_z`、各 view robust-z 轉正常經驗尾端機率後的平均 Fisher 證據 `tail_fisher_cal`；四者各自以獨立 null 組取 pooled 1% point threshold。每 scenario 400 個獨立 toy；下表信賴帶是 400 次 replicate mean 的 Monte Carlo 95% CI（mean ± 1.96 SE），不是 base bootstrap。

**長 SHIFT128（強事件，取最具判別力的例子）**

| 融合器 | 強事件 coverage | inner64 coverage | 事件 ±8 外 FAR | false episodes/1k |
|---|---:|---:|---:|---:|
| mean_raw | .840 [.834,.846] | .821 [.813,.829] | .0109 | 9.09 |
| mean_robust_z | .050 [.048,.052] | .020 [.018,.022] | .0091 | 7.69 |
| max_robust_z | .121 [.117,.125] | .033 [.030,.035] | .0081 | 7.10 |
| tail_fisher_cal | .064 [.061,.066] | .021 [.019,.023] | .0089 | 7.60 |

【事實】這組參數刻意令長事件在 view 中佔很大比例；逐 view robust-z 的 median／scale 會把 view 內的長 plateau 當成基準，故事件中心幾乎全失。未標準化平均則保住覆蓋，代價是事件周圍 spill 使事件 ±8 外 FAR 約 1.09%、episodes 較多。這是機制反例，不代表在真實快取一定會有如此大的差異。

**WS_FAR（弱 SPIKE4 + 強 SHIFT128，固定同一 pooled null threshold）**

| 融合器 | 弱 AP | 弱 recall | 強 coverage | inner64 | 事件 ±8 外 FAR |
|---|---:|---:|---:|---:|---:|
| mean_raw | .0075 [.0070,.0080] | .065 [.051,.079] | .823 [.817,.830] | .822 [.814,.830] | .0114 |
| mean_robust_z | .0284 [.0235,.0333] | .059 [.047,.071] | .038 [.036,.039] | .021 [.019,.023] | .0085 |
| tail_fisher_cal | .0283 [.0236,.0330] | .064 [.051,.077] | .045 [.043,.047] | .021 [.019,.023] | .0083 |

【推論】沒有融合器同時支配弱 AP、弱 recall、強覆蓋、halo FAR；本 toy 中 raw mean 對強長 shift 極有利，但弱 AP 較差且 FAR 稍高，tail fusion 弱 AP 較佳卻沒有恢復長事件中心。弱 SPIKE 單獨時四方法 recall 約 .067–.077、弱 AP 約 .032–.035，差距小且區間有重疊；不支持「max 或尾端合併一定提升弱異常」的廣泛結論。各結果只適用於本 toy 的事件幅度、相關性、\(\gamma\)、正規化軸與門檻。

**反例解讀**：`mean_robust_z` 是「逐 view」z；此處特別能展示 \(q\) 與 view robust location/scale 的交互作用，不等於方法 X/Y 對 LMP、NUM 分支各自 stitched series robust-z 的逐位元實作。需要在實際候選上獨立記錄每個 branch 的 median、MAD、事件比例與正規化前後分數。

### 5.2 Pooled threshold 與 matched-FP 的 toy

【事實】三個 score-scale group 的數字見 §3.2。尺度穩健化在 pooled FAR 下顯著改善低尺度 base 的 operating point；而高尺度 base 的 raw recall 在 pooled threshold 下表面勝出，matched-base FP 後反而略低。這說明應同時回報合法 pooled 門檻及 held-base realized FAR，不能用一個「都設 1%」假設所有 base 都有相同實際工作點。

### 5.3 Contextual anomaly 與良性 regime change

【事實】context toy 的正常狀態每 40 點切換，\(x_t=\pm1+\epsilon_t\)、\(\epsilon\sim N(0,.35^2)\)，狀態條件均值由 500 個正常序列估計。異常區間 `[700,732)` 將期望狀態值翻到另一狀態。它保留全域 \(+1/-1\) 邊際分布，但在當前週期狀態下不合理。以正常 1% 點門檻：

| 分數 | anomaly AP | anomaly recall |
|---|---:|---:|
| 無條件 global marginal novelty | .0218 | .0097 |
| 狀態條件 residual | .9982 | .999 |

【推論】若只看無條件振幅／邊際新穎度，context swap 幾乎不可見；若週期／狀態可由正常歷史可靠估計，條件 residual 能把同一值視為不同證據。此 toy 使用已知週期相位，真實系統要另測狀態估計錯誤與 drift。

【事實／不可能性反例】另建兩個世界：同一條觀察序列在 \(t=720\) 後 level +2，一世界標「良性 regime change」、另一世界標「異常 shift」。兩世界觀察序列 SHA256 相同但標籤不同。任何只依觀察序列的 label-free scorer 必輸出相同結果；因此沒有通用演算法可在不加語義／狀態假設下，把觀察上完全相同的良性改變與異常完全分開。適應器可以在持續變化後降低分數，但也可能把真正持續異常吸收為新基準。

## 6. 建議的 2 個候選（均為【假說】，非已驗證）

### A. Null-calibrated sparse＋consensus view fusion（優先）

對每點覆蓋的 view 分數先按 view id、local position 與可估正常狀態轉成尾端分數 \(z_{vt}\)，再算：
\[
A_t=\max_{v\in\mathcal V_t}z_{vt},\qquad
C_t=\text{trimmed-mean}_{v\in\mathcal V_t}z_{vt}.
\]
分別以正常資料轉成 \(p^A_t,p^C_t\)，令 \(S_t=-\log\min(p^A_t,p^C_t)\)，再以正常資料校準「兩通道取較強者」的 null tail \(\hat p^{joint}_t=P_0(S'_t\ge S_t\mid C_t)\)，並對完整 pipeline 作 outer-base 1% 校準。這讓「少數 view 很強」與「多 view 一致中等」有兩條 OR 路徑，同時用完整 null 校正兩通道的多重比較及依賴；無須重 encode。

- **可證偽預測**：在 matched point-FP 下，弱事件只污染少數 view 時，弱 AP／recall 應優於純 consensus；長 SHIFT 的多 view coherent evidence 下，inner64 應優於純 max；良性正常上的 episodes 不應高於同 FP 控制。
- **失效條件**：overlap 使有效 view 數很低、joint tail 樣本太少、跨 base null shift、strong halo 同時令多 views consensus 升高；此法不能只靠正常資料判斷「一致高分」是異常還是良性新 regime。
- **Label-free 估計量**：各 view／位置正常 CDF、可用 view 數、\((A,C)\) 正常聯合尾端與跨 view／時間依賴；都由其他 base N0/N1 cross-fit。不可把 DEV 異常標籤用來設權重。

### B. 狀態條件 conformal residual ＋慢變 regime 通道

以零 encode 原始序列或既有時間分數為輸入，由正常歷史估週期相位／狀態條件預測分布，計算條件殘差尾端；並保留獨立的慢變 level／variance change channel。只有當新 regime 持續、內部自洽且被允許的狀態模型解釋時，才緩慢更新基準；更新期間仍保存 change score，不把它靜默歸零。

- **可證偽預測**：在全域邊際相同但違反週期／狀態的 toy，條件 residual 的 AP／recall 應高於無條件 score；在已由過去資料預期的良性狀態切換，假 episodes 應下降。
- **失效條件**：狀態不可觀測、週期／狀態漂移、normal training 未涵蓋新 regime、真異常持續到被更新吸收；觀察上等同的 benign/anomalous shift 無法僅靠 scorer 區分。
- **Label-free 估計量**：只由正常歷史 cross-fit 的狀態條件 CDF、預測殘差 covariance、change-point 持續性與自適應時間常數；需預先凍結自適應政策並用獨立正常資料校準。

## 7. 結論分級與下一步診斷

- 【事實】`i96_core.py` 明確定義 view-local score 向 \(T\) 的對應與 overlap mean stitch；幾何本身就使同一時間點有多個分數來源。
- 【事實】指定 DEV 的事件含量 view 在事件外欄分數偏高；長 SHIFT128 halo 比短 spike 延伸更遠，但證據僅探索性。
- 【事實】固定 toy 中逐 view robust-z 對長 plateau 產生嚴重中心覆蓋反例；跨 scale pooled calibration 也造成 raw method 的 base FAR 極不均。
- 【推論】造成困境的三個結果（inner coverage、halo、weak masking）可分離；融合前應先分解 direct local、view row/context、跨 view residual 三種證據，再討論校準融合。
- 【推論】近似最佳作法不是某個固定平均，而是對候選異常模板的 whitened matched filter／多尺度 scan；未知模板時採 sparse＋dense 多通道，最後以正常資料校準整個搜尋／融合過程。
- 【假說】候選 A 優先作無 encode 消融；候選 B 專門測 contextual anomaly 與 benign regime，二者都必須用全條件同 pipeline、DEV 不再當確認。

建議最低限度診斷輸出：每 base/view 的 occupancy \(q\)、event 與 off-event 欄分數分布、view-row mean 與 local residual 的分解、robust-z 前後 median/MAD、每點有效 view 數與相關性、各 base 正常 FAR／episode、point-FP 與 episode-FP matched 曲線。所有候選先按正常資料與判準凍結，再另用未曝光確認資料作正式判決。
