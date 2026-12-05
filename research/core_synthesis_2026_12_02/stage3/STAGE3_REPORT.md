# Stage 3 研究報告：證據支撐、工作點與「合成資料上的增量不轉移到真實異常」

日期：2026-12-05｜分支：`research/stage3-2026-12-05`（自 PR #104 HEAD `ec5890b` 分出；凍結 commit `1d2bb18`，encode 前已 push）｜PR #99／#101／#103 與 Stage 1／2 既有檔案未修改
主模型：Claude Code（OpenCode 執行環境，claude-opus-5-5）。子代理：`openai/gpt-6-luna`（要求 variant xhigh；各代理皆回報執行環境未揭露 variant，無法自行核實）；反方審查 `openai/gpt-6.2-sol`（要求 high，同樣無法核實 variant）。
分級：【事實】已驗證並附來源；【推論】多項證據支持但無單一介入識別；【假說】未驗證。**DEV6、CONF2 上的結果全部是已曝光資料的事後探索；唯一的獨立確認是凍結後才 encode／評估的 CONF3，且 CONF3 有已揭露的來源重疊（`CONF3_DEVIATIONS.md` E2）。**

---

## 0. 一頁結論

1. **【事實】Stage 3 的預先登記主假說未支持。** 主候選 OAEF（ViT4TS context＋窄支撐數值證據的事件條件化 view 排除與分支校準融合）在以真實正常段建構的 CONF3_SEMI（6 base）上，相對原始 ViT4TS：VUS +.106 [.029,.164]（5/1）通過，但弱局部 AP +.116 [−.003,.218]、point FAR +.002、強覆蓋 −.092、false episodes +1.60/1k（6/6 增加）未過 → **H1 未支持**。在 29 條 UCR 真實異常上 VUS −.131 [−.214,−.057]（7/20）→ **H5 未支持**。相對數值-only 控制 VUS −.102（0/6）→ **H3 未支持**。
2. **【事實】達到登記判準的只有兩項次要假說**：H2（OAEF 相對 Stage 2 最佳方法：強覆蓋 +.247、inner64 +.730（6/0）；弱 AP −.037 與 episodes −.916 只過點估計門檻）；H4（純 ViT4TS 讀出替換 `GT_READOUT`，無數值通道：point FAR −.023 [−.035,−.012]，6/6 下降；弱 AP +.043 CI 跨 0；代價是 inner64 .868→.720、弱召回 .500→.417）。
3. **【事實】在指定 UCR 裁切上，原始 ViT4TS 的平均排序最好**（VUS .617、local AP .783、episodes .168；BASE_P .604 與其差 CI 跨 0）；所有含數值通道的融合 VUS／local AP 點估計都較低（Stage 2 VIEWEX .422、ZFUSE_NUM .420、OAEF .486、數值-only .271）。OAEF 的事件召回較高（.793 vs .414）但排序較差。
4. **【事實】Stage 2 失效的拆解（CONF2，已曝光，事後；S3_DIAG）**：WS inner64 從 LMP-only 到 Stage 2 主候選的淨損失 −.325（0/9）中，對該因子格的 Shapley 分配約為 numeric 融合 70%、view exclusion 32%（含交互作用，不是因果比例）；以 pooled 尾端校準取代每序列 robust-z 可回收 +.155（8/1）；估計遮罩對事件 ±8 的 recall .223（事件本體 .229）。NEAR／SAME 的弱 AP 增量主要來自 **NUM fallback**（+.253／+.130），單獨排除 view 反而 −.063／−.066，同基數隨機排除的 CI 跨 0 → 不能把 Stage 2 的弱事件增量歸因於移除 attention 污染。
5. **【事實＋推論】ViT4TS 的長事件覆蓋與 halo 在 stitched 分數層面高度混疊。** CONF2 S-only SHIFT128：stitched LMP 的事件中心 64 點平均為 2.52（以同 base 正常 q99−median 為單位），事件外 9–32 點為 2.07–2.26、邊緣 1–8 點 3.75–3.90；含長事件的 view 中非事件欄也大幅升高。這解釋了**已測**的分數層 halo 抑制為何同時削減中心覆蓋；但逐 view grid 中長事件欄仍有小幅正對比（S3_DIAG +.025～+.042），S3_THEO 也給出可分離的反例——所以不是不可分離的定理。
6. **【事實】工作點改變結論。** CONF2 WS 在 label-aware matched point FAR .01 下，原始 ViT4TS 強覆蓋 .785、inner64 .339、弱召回 .009（合法 1% 門檻下其實測 point FAR 是 .048）；相對含 level 通道的融合，其覆蓋優勢消失；但相對 ZFUSE_NUM／VIEWEX 其覆蓋仍較高，且在相同 false-episode 預算下 Stage 2 候選的覆蓋缺口仍大（VIEWEX inner64 −.645，0/9）。可說「原始覆蓋優勢部分由工作點解釋，部分對照可反轉」。
7. **【事實，開發期】在 DEV6／CONF2 合成族群上，加入一個持續水準通道（`lvl`）可補回 SHIFT128 覆蓋**：所有含 `lvl` 的實際融合（包括等權 robust-z 的 ZFUSE3）在 CONF2 達 coverage／inner64 1.000／1.000；但只用 `lvl` 定遮罩、不融合其分數則為 .946／.811，且 episodes 仍高於原始 ViT4TS（OAEF .649、OAEF_GT_DENSE .399 vs .154）。不含 ViT 的數值-only 控制在 CONF2 的 VUS（.785）高於 OAEF（.762）。在 CONF3_SEMI 上，含 `lvl` 的 OAEF／ZFUSE3 強覆蓋（.872／.854）反而低於原始 ViT4TS（.964）。
8. **主模型判決**：本輪沒有找到在新資料上全面保留原始 ViT4TS 能力又帶來增量的方法。可站住的研究成果是**預先登記的負結果＋實證診斷**：(i) Stage 2 失效的定量拆解與弱事件增量的真正來源；(ii) 合法門檻 vs matched-FP（point／episode）對方法排序的影響；(iii) 在合成族群上「打破取捨」的數值證據，在真實正常段與 UCR 真實異常上不轉移，原始 ViT4TS 的排序與低 episodes 反而最穩；(iv) 一個在半合成資料上降低鄰域誤報、但以中心覆蓋與弱召回為代價的讀出修正（GT），其在真實資料上的效果未確立。
9. **資源**：新 CLIP forward 9,975／12,000（CONF2 重 encode 5,103，243/243 layer-12 token 與 Stage 2 逐位相同；CONF3 4,872）；ledger 記錄的 forward 計時合計 51 秒；0 訓練。剩餘 2,025 forward 未使用。

---

## 1. 本輪流程

| 步驟 | 內容 | 結果位置 |
|---|---|---|
| 1 | 以相同 seed 與 render gate 重新 encode CONF2，保存 raw、影像、layer 3/6/9/12 token、OEWK L/M/P 距離格與逐 view 向量 | 遠端 `~/core2612/S3_MAIN/conf2/`；`harness/s3_encode.py` |
| 2 | 共同 harness：重現 Stage 2 DEV6 Block D 表；與 CONF2 記錄摘要差 ≤4.4e−16（浮點容差） | `harness/s3_eval.py`、`test_parity_*.py` |
| 3 | 平行代理：S3_LIT（2 輪）、S3_THEO（盲測理論）、S3_DIAG（Stage 2 診斷）、S3_INNOV（盲測方法發明）、S3_DATA（確認資料生成）、S3_REVIEW（反方審查） | `agents/S3_*`、`reviews/` |
| 4 | 主模型方法開發（DEV6、CONF2，已曝光） | `agents/S3_MAIN/` |
| 5 | 凍結候選與判準 → push → encode CONF3 → 以凍結程式評估 | `PREREG_S3_CONF3.md`、`FREEZE_S3.json`、`results/conf3_*` |
| 6 | 事後分析、反方審查、修正 | 本檔 §6、§7、`CONF3_DEVIATIONS.md` |

獨立性：S3_THEO 與 S3_INNOV 被要求不讀先前報告。S3_THEO 得到與主模型相近的方向（先分解逐 view 證據、sparse＋consensus 雙通道），但它的雙通道是跨 covering view，與 OAEF 的 ctx／數值分支不同，不算對同一方法的獨立驗證。S3_INNOV 測 8 類想法後結論為「所測設定中沒有候選同時達成三項目標」，它沒有測水準通道或 OAEF。

## 2. Stage 2 失效原因的自主診斷（CONF2／DEV6，事後）

### 2.1 長異常退步：六個候選解釋

| 候選解釋 | 判定 | 證據 |
|---|---|---|
| Numeric 分支稀釋 LMP | **主要**【事實】 | Shapley（特定因子格的淨 Δ 分配）numeric fusion −.229 [−.297,−.167]（0/9） |
| 遮罩無法涵蓋完整長異常 | **成立**【事實】 | CONF2 遮罩對事件 ±8 recall .223、本體 .229（DEV6 本體 .807）；遮罩外事件點 81.5% 無存活 view |
| View Exclusion 移除必要 context | **成立，次要**【事實】 | ViewEx Shapley −.104 [−.173,−.036]（3/6）；ORACLE 遮罩 inner64 .660（label-aware，非上界） |
| Per-series robust-z 改變尺度 | **成立**【事實】 | LMP 的 MAD 在 S 條件為同 base N0 的 1.50 倍（NUM .80）；pooled 尾端 − robust-z：inner64 +.155（8/1） |
| 各方法實際 FAR 不同 | **成立，且改變部分結論**【事實】 | 見 §0.6 |
| 長短異常用同一評分與融合 | **成立**【推論】 | LMP 是當時唯一的長事件證據，且其長事件證據與 halo 在 stitched 層面混疊（§0.5）；等權融合稀釋只有單一通道有證據的事件 |

### 2.2 短弱異常增量的來源（S3_DIAG §C，CONF2 WS 弱 AP paired Δ，9 base）

| 位置 | 只排除 view 再 stitch | NUM fallback | 重估 robust-z | 同基數隨機排除 |
|---|---:|---:|---:|---:|
| FAR | +.041（8/1） | +.010 | +.022 | −.021 |
| NEAR | **−.063**（1/8） | **+.253**（9/0） | +.022 | +.019（CI 跨 0） |
| SAME | **−.066**（3/6） | **+.130**（8/1） | +.004 | +.013（CI 跨 0） |

fallback 同時提高弱事件分數、壓低 halo，也提高乾淨負樣本分數；只有遠離強事件時，單純排除 view 才有小幅正效果。sham 的 CI 跨 0 不是「零增量」的證明。

### 2.3 長短異常需要不同證據

【事實】含 spike 的 view 事件欄明顯高於非事件欄（例 11.4 vs 4.7 IQR）；含 SHIFT128 的 view 事件欄只略高（10.2 vs 8.9）。S3_THEO（以 N0/N1 pooled robust spread 為單位）：hit-view 非事件欄 +3.82／+5.76，clean-view 不升。
【推論】短異常在 ViT4TS 中主要是欄層級證據，長 level 異常主要是 view 層級整窗升高；等權平均要求兩通道同意，與 dense vs sparse 替代假設的取捨同型。

### 2.4 Contextual anomaly

【事實，CONF3 描述性】`CTXFLAT64`（振幅消失、數值在正常範圍）：原始 ViT4TS 弱 AP .879、GT .838、OAEF .631、數值-only .314；`CTXPHASE96`：所有方法 .22–.37，OAEF 召回 .333 < 數值-only .500。兩類合併 OAEF − 數值-only +.188（6/0），主要來自 CTXFLAT64；兩類中 OAEF 都低於原始 ViT4TS。
【推論】ViT4TS 對「形狀／振幅不合上下文」的異常提供數值通道沒有的證據；讓數值證據主導會損失它。S3_THEO 的不可能性反例（觀測完全相同、標籤不同時任何 label-free 分數必然相同）只適用於沒有額外資訊的構造。

## 3. 文獻與新穎性（S3_LIT 兩輪）

- 第一輪：視覺 TSAD（VETime、VisualTimeAnomaly、*ViTs*、VAN-AD）、重疊推論平均（Coulaud et al. 2026）、tile mismatch（Buglakova）、MMA mask/rescore、FlowFuse、NCL、ReFi-TS、Anlu 等；一般性的 overlap 聚合、context、memory、融合新穎性風險**高**。
- 第二輪（本輪機制）：min-baseline／excess 分解**高**（group testing 解碼性質不可移植）；事件條件化 view 排除**中至高**（MMA DAF 最近）；經驗尾端校準**高**（M²AD 已在 TSAD 做依賴下 p-value 融合）；dense/sparse 分支取最大**高**（SKAT-O、Futschik omnibus、Cauchy combination）。
- 依審查的措辭：「事件條件化 view 排除」（非因果 explaining-away）、「covering-view min-baseline 聚合」（非 group-testing 保證）、「分支各自經驗校準後取最大」（最終 max 未再校準；TailCal 有 ties，不是有效 p-value）。`s3_method.py` 檔頭註解把排除描述成兩種 attribution 皆排除整個 view，實際 GT 只在 min-baseline 項排除、excess 仍用全部 view（凍結檔不修改，於此更正）。
- 【推論】方法元件層面沒有可守的新穎性。可討論的是固定 ViT4TS 契約下的實證：工作點對排序的影響、Stage 2 增量來源，以及合成→真實的不轉移；路徑層級（renderer／query／reference／stitch）仍需配對介入，本輪的逐 view 剖面只是關聯。

## 4. 方法與理論動機（OAEF 與 GT）

- **模型**：`S_v(c) = μ + a(t_c)·1[t_c∈E] + γ_v·1[v∩E≠∅] + ε`。stitch 平均在事件外距離 d 的點得到 `γ·k_t/n_t`，halo 範圍約為視窗長 W=240。
- **GT（covering-view min-baseline 聚合）**：`b_v = q25_c S_v(c)`，`ctx(t) = min_{v∋t} b_v + mean_{v∋t}(S_v(t) − b_v)`（未遮罩時等於 `LMP − (mean b_v − min b_v)`）。在上述加法模型且有乾淨 baseline 時，halo 範圍約由 W 縮到 stride d=60（本模型下推導的幾何性質；實際讀出還有 excess、reference 污染與邊端單側 coverage）。
- **事件條件化 view 排除**：以窄支撐通道（`num`：NUM_knn1_m4 每序列 robust-z；`lvl`：17 點中值濾波後的水準偏離）在正常 99.9% 尾端以上定事件 E（±8）。`stitch` 版：E 外以不與 E 相交的 view 重新平均，無可用 view 時填正常中位數；`gt` 版：只在 min-baseline 項排除相交 view；E 內恢復原讀出。
- **支撐匹配校準**：寬支撐 context 通道只做跨序列 pooled 正常尾端轉換（避免被事件／halo 膨脹的 MAD）；窄支撐通道先每序列標準化。
- **分支校準後取最大**：dense（probit Stouffer）與 sparse（max）各自轉成正常尾端分數後取大者；操作點由 outer-LOBO 正常資料決定。

### 4.1 開發期證據（已曝光，事後選擇）

CONF2 WS（9 base，合法 outer-LOBO 1%）：

| 方法 | 弱 AP | 弱召回 | 強覆蓋 | inner64 | point FAR | ep/1k | VUS |
|---|---:|---:|---:|---:|---:|---:|---:|
| BASE_LMP（原始 ViT4TS） | .361 | .361 | .986 | .946 | .048 | .154 | .525 |
| ZFUSE_NUM | .544 | .472 | .733 | .323 | .013 | .739 | .621 |
| PRESERVE_VIEWEX（Stage 2） | .646 | .491 | .708 | .342 | .007 | .939 | .603 |
| GT 讀出（無數值；`explore3` 的 raw GT） | .449 | .167 | .946 | .809 | .027 | .186 | .527 |
| 數值-only（NUM＋lvl） | .681 | .620 | 1.000 | 1.000 | .011 | 1.055 | .785 |
| ZFUSE3（含 lvl 的等權 robust-z） | .623 | .574 | 1.000 | 1.000 | .010 | .701 | .729 |
| OAEF（stitch＋排除＋omni） | .729 | .528 | 1.000 | 1.000 | .011 | .649 | .762 |
| OAEF_GT_DENSE | .671 | .491 | 1.000 | 1.000 | .008 | .399 | .742 |

- 【事實】halo 距離剖面（CONF2 S-only SHIFT128，合法門檻超門檻率）：17–32 點 BASE_LMP .851、GT .316、stitch＋排除 0；61–120 點 .090 → .043 → 0；但 GT 在 121–240 點 .032 略高於 BASE .028（`halo_profile.py`）。
- 【事實】matched-FP（CONF2 WS，label-aware）：二分搜尋的 episode 匹配只是近似（實測 BASE .251、OAEF_GT_DENSE .199、數值-only .212）；在此預算附近 OAEF_GT_DENSE 弱召回 .528、數值-only .444、BASE .426（實測 FAR .058）。在 point FAR .01 下數值-only 弱召回最高（.639，episodes 1.22）。
- 【事實】`ea_ablate.py` 的 EAP（P views 為 context）在 fit 與 score 的 fallback 值不一致，只能當探索性粗對照。

## 5. 預先登記確認（CONF3）

凍結：`PREREG_S3_CONF3.md`（sha `0a0d21d4…`）、`FREEZE_S3.json`、commit `1d2bb18` 在 encode 前 push；資料生成時間早於凍結，屬 Brief 例外 E1。偏差／例外：D1（UCR 彙整 bug）、E2（來源重疊）、E3（防護缺口），見 `CONF3_DEVIATIONS.md`。S3_REVIEW 從快取重算 H1.1、H1.3、H3.2、H4.1、H5.1，與存檔逐位相同。

### 5.1 CONF3_SEMI（6 base：Seagate 同一 CSV 的 2 通道、UCR train 正常段 4 條；WS 平均）

| 方法 | 弱 AP | 弱召回 | 強覆蓋 | inner64 | point FAR | ep/1k | VUS |
|---|---:|---:|---:|---:|---:|---:|---:|
| BASE_LMP | .563 | .500 | .964 | .868 | .062 | .376 | .528 |
| BASE_P | .702 | .542 | .881 | .583 | .046 | .502 | .565 |
| NUM_knn1_m4 | .649 | .194 | .524 | .033 | .023 | 2.517 | .536 |
| GT_READOUT | .607 | .417 | .920 | .720 | .038 | .338 | .545 |
| OAEF | .679 | .667 | .872 | .889 | .064 | 1.977 | .634 |
| OAEF_GT | .732 | .542 | .971 | .890 | .058 | 1.910 | .639 |
| OAEF_GT_DENSE | .698 | .542 | .958 | .840 | .050 | 2.054 | .667 |
| 數值-only | .726 | .611 | .891 | .944 | .046 | 2.739 | .736 |
| ZFUSE3 | .771 | .694 | .854 | .630 | .043 | 2.498 | .728 |
| PRESERVE_VIEWEX | .717 | .792 | .625 | .158 | .052 | 2.894 | .622 |

| 假說 | 結果 | 關鍵數字（paired Δ [95% CI]，正／負 base） |
|---|---|---|
| **H1** OAEF vs 原始 ViT4TS（主） | **未支持** | VUS +.106 [.029,.164]（5/1）✓；弱 AP +.116 [−.003,.218] ✗；FAR +.002（1/5；Seagate s_242 單一 base +.132）✗；強覆蓋 −.092 ✗；inner64 均值 +.021 但 CI 遠超 NI 界線 ✗；episodes +1.60（6/6 增加）✗；正常／良性合併 FAR −.013 ✓ |
| H2 OAEF vs Stage 2 VIEWEX | 達登記判準 | 覆蓋 +.247（5/1）、inner64 +.730（6/0）；弱 AP −.037 [−.161,.082]、episodes −.916 [−3.17,.64] 只過點估計門檻；弱召回 .667 vs .792 |
| H3 OAEF vs 數值-only | **未支持** | VUS −.102 [−.150,−.057]（0/6）✗；episodes −.762 [−1.53,−.14] 與 contextual 弱 AP +.188（6/0）可報 |
| **H4** GT 讀出 vs 原始 ViT4TS | 達登記判準 | FAR −.023 [−.035,−.012]（6/6 下降）、弱 AP +.043 [−.010,.094]（5/1）、覆蓋 −.044、episodes −.039；代價：inner64 .868→.720（S-only .656）、弱召回 .500→.417。matched point FAR .01 下兩者覆蓋相近（.748 vs .726） |

n=6 的 percentile CI 只描述這 6 個 base；即使視為獨立，6/6 的雙側 sign test p=.031、5/6 為 .219；多個次要比較沒有聯合誤差控制。

### 5.2 CONF3_UCR（29 條 UCR 裁切；含已揭露的來源重疊）

| 方法 | VUS-PR | local AP | 事件召回 | point FAR | ep/1k |
|---|---:|---:|---:|---:|---:|
| BASE_LMP | .617 | .783 | .414 | .038 | .168 |
| BASE_P | .604 | .764 | .483 | .035 | .479 |
| GT_READOUT | .591 | .769 | .379 | .035 | .263 |
| OAEF | .486 | .652 | .793 | .018 | .670 |
| OAEF_GT | .481 | .682 | .759 | .016 | .623 |
| PRESERVE_VIEWEX | .422 | .612 | .690 | .015 | .814 |
| ZFUSE_NUM | .420 | .611 | .690 | .014 | .790 |
| 數值-only | .271 | .435 | .621 | .015 | .910 |

- H5（OAEF vs 原始 ViT4TS，VUS）**未支持**：−.131 [−.214,−.057]（7 正／20 負／2 平）；把共用來源的兩對合併處理後 −.123 [−.211,−.046]（S3_REVIEW 事後敏感度）。
- OAEF 事件召回 +.379 [.172,.586]、point FAR −.020（CI 跨 0）、episodes +.503 [.216,.838]；相對數值-only VUS +.215、local AP +.217。
- GT_READOUT vs BASE：VUS −.026 [−.063,.018]（7/18）；沒有預登記的等效界線，**不能稱近中性或已轉移**。
- 「false episodes」以 gap≤8 合併、碰到事件容忍帶的整串不算 false；smear 型分數可以高 point FAR 但少 episodes，報 episodes 時須帶此定義。

## 6. 事後分析（CONF3 已曝光，非確認）

- **H1 的失敗在兩個 Seagate base 最嚴重**：其選段沒有標註意義上的正常保證（以 CSV 列順序當時序），原始 ViT4TS 在其 N0 的 FAR 已達 .073；OAEF 在 Seagate WS 強覆蓋 .617、episodes 5.44。在 4 個 UCR-train base 上，OAEF 強覆蓋 1.000、弱 AP .726 vs .559、VUS .716 vs .584、FAR .026 vs .031，但 episodes 仍 .246 vs .014。這是事後分層，不改 H1 判定。
- **UCR 損失的大例集中在 ECG／生理訊號**（例 mit14157 VUS .99→.30、ECG4 .99→.37、InternalBleeding14 .91→.47）。【假說】m=4 discord 與水準偏離在正常心跳間變異上觸發、淹沒形狀排序；本輪沒有預定的訊號類別比較或來源分群，未證實「準週期」是原因。
- **ViT 錨定變體**（數值證據只用於定義被解釋事件，或只在其 99.9% 尾端以上才加入）：UCR VUS .586–.595（BASE .617）；EA_GT_CTX 與 VIT_ANCHOR 的 FAR 約 .019（BASE .038），GT_ANCHOR 未降（.036）；CONF3_SEMI WS 弱 AP .577–.588、VUS .532–.553，接近 BASE 而低於 OAEF。【推論】在本輪測過的三個錨定變體中，沒有一個同時保有合成事件增益與真實異常排序；這不是兩者互斥的證明。由於任何再選擇都需要新的確認且有調參之虞，本輪停止方法修訂。

## 7. 子代理與反方審查的採用

| 代理 | 主要結論 | 主模型的處理 |
|---|---|---|
| S3_THEO（盲） | 三種失效可分離但會共同出現；逐 view robust-z 可讓長 plateau 中心消失；sparse＋consensus；良性／異常 shift 不可分反例 | 方向相近（非同法驗證）；可分離反例用來降級 §0.5 的措辭 |
| S3_INNOV（盲） | 8 類想法；最佳 `LMP_NUM_MED5_W10`（CONF2 弱 AP .451、覆蓋 .891、inner64 .626）；所測設定中無候選同時達三目標 | 佐證 LMP＋NUM 空間內的困難；未測 level／OAEF |
| S3_DIAG | §2.1–2.2 | 採用；修正遮罩 recall 分母 |
| S3_LIT | 元件新穎性高風險；措辭降級 | 採用（§3） |
| S3_DATA | Seagate＋UCR 生成，label-free 候選抽樣；揭露一次 `head -5` 看到 Seagate label 欄 | 採用；補記 E1、E2 與標註介入裁切 |
| S3_REVIEW（Sol） | 重算一致；H3 應判未支持；來源重疊；多項過度宣稱；GT 有覆蓋代價且 UCR 未證明轉移；最穩健定位是「有預登記負結果的實證診斷」 | **全部採用**，據此改寫本報告 §0、§2、§4–§6、§8 |

## 8. 主模型最終判決

1. **真正的研究瓶頸**：(a) 原始 ViT4TS 的長事件證據在 stitched 分數上與 halo 高度混疊，任何只在該分數上的 halo 抑制都會付覆蓋代價；(b) 補上窄支撐數值證據在合成族群上能補回特定事件（SHIFT128）的覆蓋與弱事件偵測，但在真實正常段增加 episodes、在 UCR 真實異常上降低排序；(c) 異質真實序列的跨序列校準失準（Seagate N0 FAR .073），所有方法皆然。
2. **值得保留的既有優點**：原始 ViT4TS 在指定 UCR 裁切上的平均排序與低 episodes、對振幅／形狀上下文異常的證據（CTXFLAT64 .879）。
3. **需要修正的假說**：「ViT4TS 長事件辨識能力好」——部分由較高的實測工作點解釋；「Stage 2 弱事件增量來自移除 attention 污染」——在強事件附近主要是 NUM fallback；「數值融合是強且安全的簡單基線」——合成族群強，真實 UCR 上排序較差；「合成 DEV／CONF2 足以決定方法排序」——本輪在新資料上排序反轉。
4. **新方法**：OAEF 在合成族群上表現好，並在 CONF3_SEMI 上達到相對 Stage 2 方法的登記判準（H2），但相對原始 ViT4TS 的主假說（H1、H5）與相對數值-only 的 H3 都未支持。GT 讀出只在半合成資料上以覆蓋與弱召回換得 FAR 下降。
5. **論文核心建議**：最穩健的定位是**有預先登記負結果的實證診斷**——Stage 2 失效的定量拆解、工作點（point／episode）對結論的影響、合成→真實的不轉移，以及 ViT4TS 在真實異常上的排序穩定性。不宣稱新偵測器勝過原始 ViT4TS，也不宣稱已識別 attention 以外的路徑或一般化機制。

## 9. 後續建議

1. **真實資料優先**：以 UCR 其餘未用序列（需按原始記錄／衍生版本分組，避免本輪的來源重疊）與 TSB-AD 作為開發與確認主體；合成族群只作機制實驗。本輪的 29 條 UCR 與 6 個 SEMI base 現為已曝光資料。
2. **證據可靠度**：研究每序列、label-free 的數值通道可靠度（例如其在正常段的尾端膨脹、週期結構），決定是否使用數值證據；需在新的真實資料上凍結確認。
3. **跨序列校準**：異質真實資料上 1% 門檻的實測 FAR 偏離是共同問題，與 #101 的 calibration shift 相連。
4. **機制實驗**：若要支持 halo 的路徑主張，需要固定 renderer／query／reference／stitch 的配對介入（Stage 2 Block M 已對 attention 做過），本輪的逐 view 剖面不足以識別。
5. **防護**：補齊 encode／pack／evaluate 的封存鏈驗證（完整 NPZ／manifest sha、commit、token parity 不符即停），見 E3。
6. 不建議：繼續在 DEV／CONF2 型合成族群上調融合規則；以數值融合作為 ViT4TS 的預設 plug-in。

## 10. 可重現性

| 內容 | 位置 |
|---|---|
| 共同 harness、parity 測試 | `harness/s3_eval.py`、`test_parity_dev6.py`、`test_parity_conf2.py` |
| 凍結方法（OAEF-1.0）與測試 | `harness/s3_method.py`、`test_s3_method.py`（與探索實作逐值相同、標籤注入不變） |
| encode／cache | `harness/s3_encode.py`（conf2／cases 模式）、`harness/pack_cache.py` |
| 確認評估 | `harness/run_conf3_eval.py`；`results/conf3_semi/`（conditions、summary、paired、criteria、matched_fp、thresholds、manifest）；`results/conf3_ucr/`（conditions、paired、criteria、thresholds、manifest；**無** summary／matched-FP，排序可由 conditions 重算）；`results/smoke_conf2/` 為評估程式在已曝光 CONF2 上的 smoke test（非證據） |
| 凍結與偏差 | `PREREG_S3_CONF3.md`、`FREEZE_S3.json`、commit `1d2bb18`、`CONF3_DEVIATIONS.md` |
| 開發期與事後探索 | `agents/S3_MAIN/` |
| 子代理與審查 | `agents/S3_{THEO,INNOV,DIAG,LIT,DATA}/`、`reviews/S3_REVIEW_R1.md` |
| ledger | `ledger/stage3_ledger.jsonl`（475 批、9,975 forward；遠端 `~/core2612/S3_LEDGER/`） |
| 大型檔 | 遠端 `~/core2612/S3_MAIN/{conf2,conf3_semi,conf3_ucr}/`、`~/core2612/S3_DATA/`、`~/core2612/S3_DIAG/`（S3_DIAG 的 58 MB grid CSV 以雜湊指標存放） |

重播（本機，無 torch）：`python3 harness/test_parity_conf2.py`；`python3 harness/run_conf3_eval.py semi`；`python3 harness/run_conf3_eval.py ucr`（需先由遠端 `pack_cache.py` 取得 `cache/*.npz`）。

## 11. 限制與自審

- CONF3_SEMI 只有 6 個 base；Seagate 2 個 base 來自同一 CSV 的相同列段；SEMI 與 UCR、UCR 內部有已揭露的來源重疊（E2）。UCR 以標註決定納入與裁切（事件完整、兩端 ≥120 點），不代表完整 UCR 或連續上線情境；無抗混疊降採樣。
- 全部候選選擇（lvl、中值寬 17、gate 99.9%、q25、omni）在已曝光 DEV6／CONF2 上做；CONF3 是唯一確認，主假說未通過。
- 所有分數都是整段離線 self-reference（全序列 detrend／MAD、同序列非重疊視窗），不是只用歷史的線上偵測；合法門檻保證的是校準池上的實測 FAR，不是每個 held base。
- matched-FP 的 point 匹配有 ties，episode 匹配用二分搜尋、不保證精確。
- 未測 #99 adapter 作為 context 來源。
