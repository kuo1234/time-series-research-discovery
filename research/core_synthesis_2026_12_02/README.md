# ViT4TS 共同研究核心探索：視窗情境（context）是雙面通道

日期：2026-12-02｜分支：`research/core-synthesis-2026-12-02`（起點 main `3d2465b`）｜狀態：Draft，不 merge

- PR #99、#101、#103 只讀取，沒有修改、合併或改寫。
- 本輪：**0 新 CLIP encode、0 adapter／backbone 訓練、CONFIRM 未解封**。只重放既有 token、score cache 與 checkpoint，另加 CPU 模擬。
- 子代理一律使用 `openai/gpt-6-luna`，variant `xhigh`（OpenCode 已配置的 GPT-6 Luna XHigh），共 11 個任務。主模型負責整合、勘誤與判決。
- 所有數字都來自已曝光的 DEV／held-out 資料，屬**探索性**證據。

證據分級：
- **【事實】**：已驗證，附來源。
- **【推論】**：合理推論，有多項證據支持，但沒有單一介入識別。
- **【假說】**：未驗證。

---

## 0. 主模型結論（一頁版）

**共同研究核心**：ViT4TS 的視窗內 self-attention context 是一條**雙面通道**。

- **有利的一面**：讓長事件內部、頻率型事件被偵測到。這些位置的局部像素看起來正常。
- **有害的一面**：同一條通道不記錄證據「屬於哪裡」，因此把強事件的證據寫進同視窗的正常 token，造成 halo，並壓低共存弱事件的局部可分性。
- **對策的極限**：任何只抑制 context 的做法（TILE、記憶增強、局部殘差、context 不變性）都會同時切掉長事件內部的偵測。adapter 則會進一步放大這條通道。

R1–R6 及 #99、#101、#103 的取捨，都可以由這個機制統一解釋。

| 判決 | 方向 |
|---|---|
| **主推** | ① 情境洩漏的歸因與「洩漏—覆蓋糾纏」分析（論文主軸，證據最完整）；② 情境歸屬（context attribution）方法：只讓 context 留在證據所屬的事件段內（需 encode 驗證，附條件） |
| **保留為範圍性副線** | ③ 頻率型 adapter（必須在 adapter 自身尺度報 halo 放大） |
| **不建議** | ChatGPT 原構想（DiD／context 不變性訓練）作為主方法；context-matched memory 作為主方法；training-free token 投影；readout／CWD 類變體；序列層級 τ(c)；Morlet／STFT guide |

---

## 1. R1–R6 的共同問題與研究證據

完整回顧：[agents/A_history/A_HISTORY_REVIEW.md](agents/A_history/A_HISTORY_REVIEW.md)。

**共同現象**：每一個改善 A 類異常的介入，都在 B 類付出代價。

| 介入 | 得到 | 付出 | 來源 |
|---|---|---|---|
| 縮短 token 時間支援（tile、E-CAUSE U） | 短點 AP +0.450 | 長事件 −0.101～−0.247 coverage | E-CAUSE、#97 |
| P-only 讀出（去掉 L/M） | WS weak local +0.137 | NAB −0.052、頻率族下降 | #97、#99 diagA |
| 數值融合（`|diff|`、NUM） | Yahoo、WS | NAB、長事件 | #95、#99 rejudge |
| P3 adapter（readout-aligned） | FREQ/FREQX VUS +0.157/+0.155 | WS 弱事件不劣規則未過；事件外 FAR 4.1%→7.1% | #99 P3 |
| 每序列 τ(c)／TMS | N/BEN/W FAR | WS weak recall −0.570 | #101 |
| 上游 sliding threshold | WS weak recall 0.818 | strong coverage 0.546 | #101 |

**分層失效圖**【事實＋推論】。這是 A 的整合，不是單一因果：
- A. patch 時間支援；
- B. 查詢側（query）視窗內 context；
- C. 全域 renderer 壓縮（方向與 halo 相反）；
- D. memory、readout 與門檻轉移；
- E. 簡單基線很強。

本輪新增的證據把 B 確立為**連結 #99 與 #103 的共同機制**（§4）。

---

## 2. 各子代理獨立提出的方向

各代理先獨立工作，Round 1 不互相提供結論。

| 代理 | 任務 | 主要主張 | 報告 |
|---|---|---|---|
| A | 全歷史回顧 | 多層失效圖；論文宜採「受控分析＋適用邊界」 | [A](agents/A_history/A_HISTORY_REVIEW.md) |
| B | CLIP／attention 機制 | 跨 patch token 位移只能經 self-attention 傳遞；位移以方向為主；4 種 training-free 投影全部失敗；提 identity-attention factorial | [B](agents/B_attention/B_ATTENTION_REPORT.md) |
| C | adapter 訓練 | 事件外誤報集中在強事件 17–32 點（+30.8 pp）；提 hard-negative＋排序蒸餾 | [C](agents/C_adapter/C_ADAPTER_REPORT.md) |
| D | 反事實數學與模擬 | DiD 是分數交互作用，不是局部證據；context 不變性會刪掉 contextual anomaly | [D](agents/D_counterfactual/D_COUNTERFACTUAL_REPORT.md) |
| E | 文獻 | 元件層先例密集；可守差異在歸因協議 | [E](agents/E_literature/E_LITERATURE_REPORT.md) |
| E2 | 定向新穎性 | **BoundarySupport**（arXiv 2608.23299）幾乎就是 context-matched memory | [E2](agents/E2_novelty/E2_NOVELTY_REPORT.md)、[補充](agents/E2_novelty/E2_NOVELTY_ADDENDUM.md) |
| F | 替代方向 | 雙頭（LMP＋預測創新局部頭）；局部殘差錨點相對 P-only 無增量 | [F](agents/F_alternatives/F_ALTERNATIVES_REPORT.md) |
| G | 反方審查 | 7 個候選逐一攻擊與判決 | [G](agents/G_reviewer/G_REVIEW.md) |
| H1 | adapter × I1 重放 | 分解重放；主模型勘誤後確立 adapter 放大 Q | [H1](agents/H1_replay/REPORT.md) |
| H2 | context-matched memory | halo 下降，但 SHIFT128 內部 coverage 下降 | [H2](agents/H2_ctxmem/H2_CTXMEM_REPORT.md) |
| H3 | context 去耦合的 oracle 上界 | 完美去耦合能大幅消除 halo、保住強覆蓋，但弱召回回到 W-only 水準；以 LMP 自身高分區做遮罩會失去大部分空間（見 §10） | [H3](agents/H3_headroom/H3_HEADROOM_REPORT.md) |

---

## 3. 文獻與新穎性

詳見 E、E2、E2 補充稿與 `sources.csv`。

| 方向 | 最接近先例 | 新穎性風險 |
|---|---|---|
| context-matched／near-defect normal memory | **BoundarySupport**（Chae et al., arXiv 2608.23299，2026-08；主模型已親自核實存在與摘要） | **高**：同一方法鏈已在影像 AD 出現 |
| mask-and-rescore／兩段式重評 | MMA Dynamic Anomaly Filtering（`rejudge`） | 高（算子）；中（若主張 ViT4TS 歸因） |
| attention 修改 | AnomalyCLIP DPAM、SCLIP、ClearCLIP、NACLIP、ProxyCLIP、α-entmax | 高（算子） |
| hard-negative／排序蒸餾 adapter | CFA、AnoMix、SimpleNet、CAP | 高（元件） |
| 反事實 TSAD | Anlu（reference-conditioned counterfactual supervision） | 高（若泛稱「首次反事實」） |
| 同位置跨 tile 不一致 | Buglakova tile-mismatch | 高（若只做 dispersion） |
| 視覺式 TSAD 的 context／mixed | VETime、VISTA、VAN-AD | 廣義高；精確問題中 |
| **同 timestamp × covering view × 共窗事件的固定 renderer 歸因協議** | 有限查核未見完全相同設計 | **中**（最可守） |

**主模型判斷**：任何「新算子」層級的主張都有直接先例。可辯護的貢獻落在三處：
- 問題識別；
- 洩漏—覆蓋糾纏的實證與理論；
- 時間序列特有的反例（BoundarySupport 原則在長事件上失效，見 §4.4）。

---

## 4. 數學推導、模擬、實驗與反例

### 4.1 query context 由 self-attention 傳遞【事實＋架構推論】

- I1 固定 renderer：H1 halo +5.03 IQR = renderer −1.34 ＋ **query +6.41** ＋ reference +0.08 ＋ 交互 −0.12。（#103）
- B 的觀察：H1 token 的像素未變，方向仍偏移 27.35°；70.4% 的最近 reference 配對改變；norm 只下降 1.26%。
- 架構推論：patch embedding、LayerNorm、MLP 都是逐 token 運算，**跨 patch 路徑只有 self-attention**。
- 尚未拆開：哪一層、哪個 head，以及移除 attention 後效能如何。E-READ 末段 identity attention 反而有輕微傷害。

### 4.2 adapter 放大 query context：#99 與 #103 共享同一機制【事實】

C 的觀察：P3 C1 事件外 FAR +2.94 pp（12/12 base），集中在強事件附近。

| 距強事件 | C1 − BASE |
|---|---|
| 17–32 點 | **+30.8 pp** |
| 33–60 點 | +15.7 pp |
| 不與強事件共享視窗 | 只有 +0.48 pp |

H1 重放（主模型勘誤後）：

- H1 原摘要寫「adapter 降低 Q」，只在 BASE-N0-IQR 單位下成立。
- adapter 把正常分數 IQR 縮成 BASE 的 0.57–0.60（P1 為 0.14）。
- 改用門檻實際依據的**各臂自有 N0-IQR**後，H1 區的 Q 如下：

| 臂 | H1 區 Q（BASE＝6.41） | 正負 base |
|---|---|---|
| P1 | +9.97 [+5.5, +14.4] | 6/6 正 |
| P2 A4 | +3.05～+3.36 | 6/6 正 |
| P3 R4／C1 | +3.12～+3.38 | 6/6 正 |

- 尺度無關的比值「Q／弱事件局部對比」也是 6/6 上升；LOBO halo 超門檻率 6/6 上升。

**含意**：#99 殘留的 WS 代價，就是 #103 的 halo 機制，相對正常變異被放大約 1.5 倍。adapter 在被 context 污染的 token 上學習，把它學到的「異常方向」也套用到被 context 推移的正常 token 上。

### 4.3 理論：DiD／context 不變性不是局部證據估計器【事實（數學）＋玩具】

完整推導見 D。

- **命題 1**：只有在分數可加、而且支援是局部時，DiD = S(WS) − S(S) − S(W) + S(N0) 才等於 0，並可解讀為局部證據。
  - 加法注入本身不保證這件事。反例：S(x) = x²；clip；全域 min-max。
- **contextual 反例**：令 Y = u·r（局部形狀 u 只在 regime r 才算異常）。
  - 任何對 r 不變的分數，AP 上界只有 0.5，而關係分數可達 1.0。
  - 玩具中嚴格投影掉 context，弱 spike AP 從 0.205 降到 0.107。
- **命題 2**（充分條件）：只有當 context 是純 nuisance（Y ⊥ c | z）、混合可逆、且移除的子空間與異常訊號正交時，去 context 才安全。

### 4.4 洩漏與覆蓋糾纏：三個獨立反例【事實＋推論】

**觀察**：凡是降低 halo 的介入，都同時傷害長事件內部的 coverage。

| 介入 | halo | SHIFT128 內部／長事件 coverage | 來源 |
|---|---|---|---|
| TILE（短 context） | H1 uplift 0.69（BASE_P 3.27） | 中心 64 點 coverage **0.058**（BASE_P 0.914） | H2 表、#97 |
| context-matched memory（XTYPE-P） | H1 −0.465 IQR（6/6）；相對等容量隨機記憶 −0.442 | 中心 coverage **−0.141**（5/6） | H2 |
| 局部殘差＋LMP 錨點 | WS 事件外 FAR −2.51 pp | SHIFT128 coverage **−0.415**（0/6 正） | F |
| identity attention（末 3 層，Yahoo） | — | VUS −0.028 | E-READ |

**機制推論**：
- OEWK 是跨位置 min matching，不看絕對高度。長 level shift 內部的局部像素是「一條平線」，和正常相同，只能靠 context 偵測。
- halo token 同樣是「正常像素＋強事件 context」。兩者在 token 空間中都是「被 context 推移的局部正常 patch」。
- context 本身不攜帶證據**屬於哪個位置**，所以「去 context」與「加入 context 正常樣本」都分不開兩者。

**時間序列特有反例**：BoundarySupport 在影像有效，因為缺陷是局部的。在時間序列中，長事件內部「局部正常、情境異常」，同一原則會把真異常也解釋掉。H2 的 RAND 對照排除了「只是記憶變大」的解釋。

### 4.5 其他已驗證的負結果

- **training-free token 修正**（B）：VIEW_CENTER、VIEW_CENTER_HALF、PATCH_PC16、VIEWPC8 都沒有在 WS 上同時改善排序與弱事件操作點。VIEW_CENTER 的 weak local AP −0.366。
- **context 位移的結構**：只是中度低秩（共模能量 23%，前 8 個奇異方向 62%）。跨事件類型的位移有共享成分（cosine 0.445，打亂對照 0.162）。
- **簡單對照很強**（同 LOBO）：

| 方法 | WS weak local AP | weak recall | strong coverage |
|---|---|---|---|
| ZFUSE | 0.892 | 1.000 | 0.904 |
| TILE_P | 0.858 | 0.889 | 0.640 |
| BASE_LMP | 0.624 | 0.625 | 1.000 |

  `NUM_knn1_m4`（#97）的 WS weak local AP 為 0.884。新方法至少要勝過 ZFUSE，並保住 LMP 的長事件覆蓋。

---

## 5. 主模型對各候選的交叉審查

整合 G 的審查與實際證據，不以多數決判定。

| 候選 | 解決什麼 | 支持證據 | 反對證據 | 與先例差異 | 勝簡單法？ | 保留 ViT4TS？ | 判決 |
|---|---|---|---|---|---|---|---|
| **K6 歸因＋糾纏分析** | 解釋 R1–R6 的取捨來源 | I1、B、H1 勘誤、H2、C 分層 | n=6 DEV；缺獨立 base；attention 層級未拆 | 固定 renderer 的 covering-view 歸因（中風險）；BoundarySupport 的 TS 反例 | 不需要（分析型） | — | **主軸** |
| **K4′ 情境歸屬方法** | 只讓 context 留在證據所屬的事件段 | 理論上能分開 halo 與長事件內部（§4.4）；I1 c̃ 為上界 | proposal 品質未知；MMA 先例；需 encode | 不是「移除事件」而是「限制 context 流向」；以局部證據劃界 | 未知（等 H3 上界） | 設計上保留事件內 context | **附條件繼續**（先 0-encode 上界，再小型 encode） |
| K3 identity-attention factorial | 確認 attention 因果 | 架構推論、B 幾何 | E-READ 末層手術有害 | 機制用途，非方法 | — | — | **附條件**（機制 pilot，與 K4′ 共用 forward） |
| K1 context-matched memory | halo | H2 halo −0.465 | SHIFT128 −0.141；弱 recall −0.042；BoundarySupport 先例 | 幾乎無 | 否（遠不如 TILE／ZFUSE） | 否 | **降級為反例**（論文中當作糾纏證據） |
| K2 halo-aware adapter | adapter 的 halo | C 分層定位 | adapter 放大 Q；元件全有先例 | 弱 | 未知 | 有風險 | **降級為對照** |
| K5 雙頭 | 定位與偵測分工 | 保留 LMP 原輸出 | 不壓 LMP 就不會減少 halo；局部殘差無增量 | 弱 | 未證明 | 是 | **降級**（K4′ 的評估框架可吸收） |
| K7 ChatGPT 反事實去耦合 | 弱事件證據 | — | 命題 1、contextual 反例；需要乾淨雙胞胎；Anlu 先例 | 弱 | 否 | 否 | **淘汰主方法**（保留為反例／消融） |
| 頻率 adapter（#99 P3） | 頻率型 | FREQ/FREQX +0.15，勝 3 種簡單控制 | 合成監督；放大 halo | 中低 | FREQ 是 | WS 未過 | **範圍性副線** |

---

## 6. 最值得繼續的方向

### 方向 1（主軸）：視覺式 TSAD 的視窗情境洩漏——歸因、糾纏與適配交互

暫名：*Context Is a Double-Edged Channel in Vision-based Time-Series Anomaly Detection*。

**預期貢獻**：
1. 固定 renderer 的 query／reference／renderer／readout 分解協議與評估規約（弱事件 hit 必須並列局部對比；adapter 必須在自身尺度報 halo）。
2. 架構與幾何證據：query context 經 self-attention 傳遞，位移以方向為主。
3. **洩漏—覆蓋糾纏定理與三個實證反例**；BoundarySupport 原則在時間序列失效。
4. adapter 放大情境洩漏，統一解釋 #99 的取捨。

**目前缺口**：
- 只有 6 個 DEV base；
- attention 的層級尚未拆開；
- 沒有新生成器確認。

### 方向 2（方法，附條件）：情境歸屬（Context Attribution）

【假說】只在「局部證據支持的事件段」內允許 context，阻斷事件外 token 讀取事件 token。這樣 halo 消失，長事件內部仍保有 context。

做法分兩階段：
1. 第一階段：LMP 提出候選區域；局部證據（TILE／P／數值）界定邊界。
2. 第二階段：在 attention 中做非對稱遮罩，事件外 token 不能注意事件 token（CLS 路徑也要處理），重新打分事件外位置。

與 MMA 的差異：不修補輸入、不改 renderer，只限制 context 的流向。這需要以 H3 上界和 K3 機制結果決定是否值得做。

### 方向 3（副線）：頻率型 adapter

保留 #99 P3 的 FREQ 增量作為範圍性結果。條件：
- 一律在 adapter 自身尺度報告 Q 放大與 halo 超門檻率；
- 不宣稱是安全替代；
- 真實頻率異常資料不足，不宣稱可泛化。

---

## 7. 建議架構與最小驗證實驗（需另行授權，本輪未執行）

| 代號 | 內容 | encode | GPU | 預先判定 |
|---|---|---|---|---|
| **V0**（0 encode，進行中） | H3：I1 c̃ 的 oracle 組合（事件內保留原分數、事件外用 c̃），以及 label-free 偵測範圍版本 | 0 | 0 | 若 oracle 在弱局部指標上不勝 ZFUSE／TILE／NUM_knn1_m4，或代價明顯，方向 2 停止 |
| **V1**（K3＋K4′ 共用 forward） | I1 的 108 對 c/c̃，一次 forward 分叉出 FINAL／ID1／ID3／ID6／ID12，加上非對稱事件遮罩（gold mask、proposal mask、隨機 sham mask） | 4,536 | ≈0.25 h | 機制：ID3 讓 H1 Q 減半，且 ≥5/6 base。方法：proposal mask 的 WS weak local AP 不劣於 ZFUSE，halo FAR 下降，SHIFT128 中心 coverage 下降 ≤5 pp，N/BEN FAR 不升 |
| **V2**（確認） | 全新生成器的 12 base × 10 條件 × 21 views（不重用 DEV／H1–H3 seed） | 2,520 | ≤0.5 h | 只有 V1 通過才執行；預先凍結判定規則 |
| V3（副線，選用） | C 提案的 R4／R5／R6／R7 adapter 2×2 | 2,772＋訓練 | ≈1.5 h | 以各臂自有尺度的 Q 與 halo FAR 為共同主終點 |

---

## 8. 不建議繼續的方向及原因

- **K7 DiD／context 不變性訓練**：命題 1 與 contextual 反例；需要不可得的乾淨雙胞胎；Anlu 先例。
- **K1 context-matched memory 作主方法**：BoundarySupport 先例；長事件 coverage 下降；效應遠小於 TILE。
- **training-free 投影**（view 共模、正常 PCA）：B 的 4 種做法全部失敗。
- **readout 類**（CWD、overlap min／median、挑 view）：#103 已被 ZFUSE／TILE 支配；H1 區只有 30% 的點有乾淨 view 可用。
- **序列層級 τ(c)**：#101 判定 NOT_IDENTIFIED；問題是局部的。
- **Morlet／STFT guide、Haar gate**：#99 P2 為負；增量多來自差分。
- **大範圍 attention 手術或 adapter 掃參**：E-READ 與 H1 是反證。

---

## 9. 主模型最終研究決策

1. **論文主軸採方向 1**：以情境洩漏的歸因與「洩漏—覆蓋糾纏」作為共同研究核心，統整 R1–R6、#99、#101、#103。這是目前唯一有完整實證、理論與反例支持的核心。誠實定位為分析與機制貢獻，不宣稱新 detector。
2. **方法線只保留方向 2**，而且以 V0 → V1 → V2 的門檻推進。V0 不通過就停止。V1 需要 Owner 授權 4,536 張 encode（約 0.25 GPU-h）。
3. **淘汰 ChatGPT 原構想作為主方法**，只保留為反例與消融。
4. **頻率 adapter 降為副線**，報告規約必須改為自身尺度。
5. **需要 Owner 決定**：是否授權 V1 encode；以及論文是否接受「分析＋一個附條件方法」的定位。

## 程序與偏差紀錄

- **F 的程序偏差**：初版程式匯入 `i94_fixture.py`，該檔含保留 split 的 seed 宣告。只建立了 DEV base，沒有呼叫或存取 CONFIRM。交付版已移除這個匯入，並在報告中揭露。
- **H1 尺度誤讀**：原摘要以 BASE 尺度宣稱 Q 下降，主模型指出後由 H1 append 勘誤 1。
- **E2 範圍偏差**：E2 初稿沒有審查指定的候選，經追問後補充 addendum，找到 BoundarySupport。
- **H2 donor 選擇**：XTYPE 臂會讀取 query 的強事件類型，G 指出這屬標籤資訊；但 H2 的主要結論是負向，所以不會因此膨脹正向主張。
- 大型 token、score 留在遠端 `~/core2612/<agent>/`。repo 只保存程式、摘要 CSV 與雜湊。

---

## 10. 追加：H3 oracle 上界結果與決策更新（2026-12-02，append）

來源：[agents/H3_headroom/H3_HEADROOM_REPORT.md](agents/H3_headroom/H3_HEADROOM_REPORT.md)。6 個 DEV base、108 個 S/WS 條件；0 encode。

各臂定義：
- **OR_FULL**：用真實強事件範圍 ±8 作遮罩。遮罩內保留原分數，遮罩外用 I1 的 c̃（固定 renderer、移除強事件）分數。屬 label 知情的上界。
- **OR_DET**：遮罩由 BASE_LMP 的 LOBO 99.9% 超標段 ±8 決定，屬 label-free。

| WS（LOBO 1%） | 弱局部 AP | 弱召回 | 強覆蓋 | 事件外 far_point | VUS-PR |
|---|---|---|---|---|---|
| BASE_LMP | .624 | .667 | 1.000 | .056 | .574 |
| ZFUSE | .837 | .986 | .922 | .050 | .669 |
| JOINT_P | .893 | .889 | .776 | .019 | .703 |
| TILE_P | .858 | .847 | .629 | .009 | .689 |
| NUM_knn1_m4 | .815 | 1.000 | .632 | .007 | .681 |
| **OR_FULL（LMP，m=8）** | **1.000** | **.417** | **1.000** | **.004** | **.790** |
| OR_DET（LMP，m=8） | .716 | .500 | .969 | .045 | .602 |

**主模型解讀**：

1. **【事實】空間存在，而且很大。** 完美 context 去耦合是唯一同時具備「強覆蓋 1.000」與「事件外誤報 0.004」的臂。VUS 0.790 高於所有簡單對照（最佳 JOINT 0.703）。這支持方向 2 的價值上限。
2. **【推論】弱召回被另一層限制。** OR_FULL 的弱召回只有 .417，低於 LMP 的 .667。
   - 去掉 context 後，弱事件回到它自身的偵測靈敏度，而 LMP 在 WS 的弱命中原本含 halo 加分（#103 W-only 的 weak hit 為 0.33）。
   - 也就是說，context 去耦合解決的是「洩漏」，不是「patch 時間支援不足」。兩者是**可分離的兩層失效**，需要各自的對策（例如去耦合後再與短支援通道融合）。
   - H3 追加分析正在核對 W-only 弱召回，以確認這一點。
3. **【事實】以 LMP 自身高分區做遮罩會失去大部分空間。** 遮罩 precision 只有 .46，VUS 降到 .602，事件外誤報 .045。原因是 LMP 的高分區本身就包含 halo。這與 §4.4 的糾纏結論一致，也表示**事件邊界必須由局部證據決定**。H3 正在測試「LMP 段修剪到局部證據最外側超標點」的 label-free 遮罩（0 encode）。
4. **【事實】結果對遮罩邊界很敏感。** VUS 在 m=0／8／16／32 時為 .953／.790／.682／.598；方法必須預先固定邊界規則。

**決策更新**：

- 方向 2 的 V0 閘門改為兩項：
  - (a) 局部證據劃界的 label-free 遮罩，要保住 OR_FULL 相對最佳簡單對照的大部分增益（VUS、事件外誤報、強覆蓋）；
  - (b) 加入短支援通道後，弱召回不劣於 ZFUSE。
- 只有兩項都成立，才申請 V1 encode。
- 論文主軸（方向 1）新增一個可驗證的主張：「洩漏」與「時間支援」是兩層獨立失效。

### 10.1 追加：局部證據劃界（label-free）

來源：[agents/H3_headroom/H3_ADDENDUM_LOCAL_BOUNDARY.md](agents/H3_headroom/H3_ADDENDUM_LOCAL_BOUNDARY.md)。

**DET_TRIM×NUM_knn1_m4（m=0）的做法**：
- 先取 BASE_LMP 的 LOBO 99.9% 超標段；
- 把每段修剪到段內 NUM_knn1_m4 的最外側 99.9% 超標點；
- 沒有局部支持的段不遮罩。
- 所有門檻只用正常資料決定。

| WS | DET_TRIM×NUM m=0 | OR_FULL m=8 | ZFUSE | JOINT_P | BASE_LMP |
|---|---|---|---|---|---|
| VUS-PR | **.787** | .790 | .669 | .703 | .574 |
| far | **.010** | .004 | .050 | .019 | .056 |
| 弱局部 AP | **.967** | 1.000 | .837 | .893 | .624 |
| 強覆蓋 | .888 | 1.000 | .922 | .776 | 1.000 |
| SHIFT128 內部 64 點 | .740 | ≈1.0 | — | — | 1.0 |
| 弱召回 | .500 | .417 | .986 | .889 | .667 |

配對差：
- 相對 BASE_LMP：VUS +.213 [+.132,+.298]；far −.046；強覆蓋 −.112 [−.234,−.026]。
- 遮罩 precision：WS .805、S .988。
- 無 c̃ 的 36 個正常／W／BEN 條件中，只有 6 個誤觸發。

**主模型解讀**：

1. **【事實】label-free、局部證據劃界的遮罩保住了 oracle 幾乎全部的排序與 halo 增益**（VUS .787 對 .790），明顯勝過所有簡單對照。這通過了 §10 閘門 (a) 的「偵測」部分。
2. **【限制】這仍不是可部署方法。** 遮罩外的修補使用 I1 的完美 c̃。可部署版本需要非對稱 attention 遮罩或重繪修補，必須以 V1 的 encode 驗證；修補誤差的代價未知。
3. **【事實】代價**：強覆蓋 −.11，SHIFT128 內部 .74，主因是 m=0 的遮罩 recall 只有 .63。弱召回 .500 停留在 W-only 水準（W-only BASE_LMP .500；TILE／NUM 為 1.000），與「洩漏、支援兩層可分離」一致。
4. 閘門 (b)（加短支援通道後弱召回是否不劣於 ZFUSE）正在由 H3 計算，0 encode。

### 10.2 追加：去耦合＋短支援融合（閘門 b）

來源：[agents/H3_headroom/H3_ADDENDUM_FUSION.md](agents/H3_headroom/H3_ADDENDUM_FUSION.md)。

**融合規則**：與 #97／#103 ZFUSE 完全相同。每條序列以 median 與 1.4826×MAD 做 robust-z，再取兩分支等權平均；只把 LMP 換成 DET_TRIM 去耦合分數。所有臂都以 other-five N0/N1 重新校準 1% 門檻。

| WS | 弱局部 AP | 弱召回 | 強覆蓋 | SHIFT 內部 64 點 | far | VUS-PR |
|---|---|---|---|---|---|---|
| **FZ_TRIM_TILE** | **.952** | **1.000** | .891 | .735 | **.025** | **.801** |
| FZ_TRIM_NUM | .957 | 1.000 | .864 | .670 | .017 | .793 |
| FZ_OR_TILE（oracle 遮罩上界） | .968 | 1.000 | .999 | .995 | .022 | .798 |
| ZFUSE | .837 | 1.000 | .940 | .800 | .056 | .669 |
| BASE_LMP | .624 | .625 | 1.000 | 1.000 | .055 | .574 |

FZ_TRIM_TILE − ZFUSE 的配對差：

| 指標 | 差 [95% CI] | 正／負 base |
|---|---|---|
| 弱召回 | 0 | — |
| far | −.032 [−.044, −.019] | 0／6 |
| VUS | +.132 [+.072, +.195] | 6／0 |
| 強覆蓋 | −.049 [−.180, +.051] | 2／3 |

N0、N1、BEN、W 的 FAR 與 ZFUSE 相同。

**判定**：
- 閘門 (a) 與 (b) 在 DEV 上都以描述性證據通過。
- **剩下唯一的 oracle 成分是「遮罩外的完美修補（I1 c̃）」**，正是 V1 要用可部署機制取代的部分。
- 代價：SHIFT128 內部覆蓋 .735 對 ZFUSE .800，強覆蓋 CI 含 0。
- 限制：6 個已曝光 DEV base，同一批資料同時用於發現與評估，多重比較未校正。

---

## 11. 主模型最終決策（更新版，取代 §9 第 2 點）

1. **論文主軸不變**，暫名「視窗情境是雙面通道」，並新增兩項經驗證的主張：
   - (i) 洩漏與時間支援是兩層可分離的失效；
   - (ii) 以局部證據劃界的情境歸屬，可在不犧牲弱召回的前提下，拿回 oracle 幾乎全部的 halo 與排序增益。
2. **方法線升級為「附條件主推」**，暫名 **Locally-Bounded Context Attribution（LBCA）**。
   - **第一階段**：以 LMP 高分段提出候選，並修剪到局部證據（NUM_knn1_m4 或 TILE）的最外側超標點；門檻只用正常資料。
   - **第二階段**：對遮罩外位置做情境去耦合重打分。可部署候選有兩種，必須在 V1 比較：
     - (a) **非對稱事件遮罩 attention**：遮罩外 token 在所有層都不能注意遮罩內 token；CLS 路徑同樣處理。
     - (b) **固定 renderer 的線性內插重繪**：MMA 式，作為強對照。
   - **第三階段**：與 TILE 做 ZFUSE 同式融合。
   - 成本約為 ViT4TS 的 6 倍 encode（global＋4 tile＋最多 1 次遮罩重編），ZFUSE 為 5 倍。
   - 新穎性：「mask-and-rescore」（MMA）與 attention 遮罩算子都有先例。可主張的是**以局部證據劃界、只限制 context 流向的情境歸屬，以及它對洩漏—覆蓋糾纏的解法**。屬中等風險，需要在論文中正面比較 MMA 式修補。
3. **V1（建議授權）**：

   | 項目 | 內容 |
   |---|---|
   | 資料 | 同 6 DEV base 的 144 條件 × 21 views |
   | 臂 | FINAL；ID1、ID3、ID6、ID12（機制）；proposal 遮罩 attention（方法）；gold 遮罩 attention（上界）；隨機 sham 遮罩；線性內插重繪 |
   | 規模 | 一次 forward 分叉，**約 7,000 張以內，≤0.5 GPU-h** |
   | 判定（事前凍結） | 可部署 FZ_LBCA_TILE 相對 ZFUSE：WS far 下降且 CI 上界 < 0；VUS CI 下界 > 0；弱召回差 ≥ −0.05；強覆蓋差 ≥ −0.05；SHIFT128 內部差 ≥ −0.10；N/BEN FAR 不升；sham 遮罩不得有同等效果 |
   | 結果處理 | 任一項失敗，方法線停止，論文回到方向 1 的純分析定位 |

4. **V2**：V1 通過後，在全新生成器的 12 個 base（2,520 張）凍結確認，不重用任何已曝光 seed。
5. ChatGPT 原構想維持淘汰為主方法；K1 context-matched memory 維持降級為糾纏反例。

---

## 12. Stage 2（2026-12-03～04，Reviewer 授權後；append）

完整報告：[`stage2/STAGE2_REPORT.md`](stage2/STAGE2_REPORT.md)；勘誤：[`stage2/ERRATA_STAGE1.md`](stage2/ERRATA_STAGE1.md)；Reviewer 原文：[`stage2/REVIEW_PR104_2026-12-03.md`](stage2/REVIEW_PR104_2026-12-03.md)。本節取代 §9、§11 中與下列結論衝突的判決。

- **勘誤**：§10–§11 的 LBCA 結果只是 oracle-assisted headroom；N/BEN/W 等於 ZFUSE 是分支契約，不是 no-harm 證據；洩漏—覆蓋糾纏是已測介入的經驗取捨，不是定理（共 13 條）。
- **【事實】attention 路徑（DEV 設定）**：六個已曝光合成 DEV base、36 個 S 條件，以 oracle raster footprint 對 c/c̃ 成對施作全 12 層 `key_block`，像素不變 token 的平均餘弦距離縮減 71.8% [70.1%,73.6%]，固定 reference 的 H1 LMP 配對效應縮減 86.0% [84.6%,87.4%]；在 137 個可放置 view 上，事件位置阻擋的縮減大於位移對照（Δρ=.957）。層段與 CLS 結果只作敏感度描述。
- **【事實】Block D（6 DEV base）**：影像內插重繪與 attention 遮罩修補都未證實在 WS weak local AP 上優於 0-encode 的 view exclusion（`NOT_DEMONSTRATED`）；內插在次要指標的優勢只作探索。
- **【事實】view exclusion（以估計遮罩排除相交 query view，不增加 encode 或訓練）**：WS weak AP 在 pilot DEV +.0455（探索性）、CONF2 次要 H2 +.102（9/9 base），但 H2 因 episodes 與 S-only 強覆蓋守門未過而整體不支持（2/4）。
- **【事實】長事件覆蓋保留規則**：24 個未用於本輪選臂的合成 DEV base 上 22/22；新生成機制 9 個 base 上唯一主要假說 H1 **未重現**（20/22，WS inner64 +.045、強覆蓋 +.019 未達最小增量；遮罩 recall .361 是可能解釋，未經介入確認）。
- **判決**：論文主軸＝機制與歸因；方法層面相對原 ViT4TS 的弱定位、VUS、point FAR 改善屬次要結果，並伴隨長事件覆蓋與 episodes 代價；對生成機制穩健的事件範圍推斷是下一個未解問題。CONF2 未做 matched-FP、未保存逐 view 分數；contextual 與真實資料未測。
- 計算：8,884／9,520 forward（含第一次失敗的 smoke；重跑與額度調整見 [`stage2/PILOT_DEVIATIONS.md`](stage2/PILOT_DEVIATIONS.md)）、0.452／4 GPU-device-hours、0 訓練。本輪 CONF2 與未使用的 Stage 1 CONFIRM 保留集是不同資料。

---

## 13. Stage 3（2026-12-05；自主創新與研究突破，append）

完整報告：[`stage3/STAGE3_REPORT.md`](stage3/STAGE3_REPORT.md)｜索引：[`stage3/README.md`](stage3/README.md)｜預先登記：[`stage3/PREREG_S3_CONF3.md`](stage3/PREREG_S3_CONF3.md)（凍結 commit `1d2bb18`，encode 前 push）｜偏差與例外：[`stage3/CONF3_DEVIATIONS.md`](stage3/CONF3_DEVIATIONS.md)｜反方審查：[`stage3/reviews/S3_REVIEW_R1.md`](stage3/reviews/S3_REVIEW_R1.md)。本節不改寫 §0–§12 的歷史紀錄；與下列結論衝突處以本節為準。

- **【事實】預先登記主假說未支持。** 主候選 OAEF（ViT4TS context＋窄支撐數值證據的事件條件化 view 排除與分支校準融合，0 額外 encode）在以真實正常段建構的 CONF3_SEMI（6 base）上相對原始 ViT4TS：VUS +.106 [.029,.164] 通過，但弱 AP CI 下界 −.003、point FAR 未降、強覆蓋 −.092、episodes +1.60/1k（6/6 增加）→ H1 未支持；29 條 UCR 真實異常 VUS −.131 [−.214,−.057] → H5 未支持；相對數值-only VUS −.102（0/6）→ H3 未支持。
- **【事實】達登記判準的次要假說**：H2（相對 Stage 2 最佳方法強覆蓋 +.247、inner64 +.730）；H4（純讀出替換 GT：point FAR −.023，6/6 下降；代價 inner64 .868→.720、弱召回 .500→.417；UCR 未證明轉移）。
- **【事實】在指定 UCR 裁切上，原始 ViT4TS 的平均排序最好**（VUS .617、local AP .783）；所有含數值通道的融合（含 Stage 2 方法）排序較差。
- **【事實】Stage 2 失效拆解（CONF2，事後）**：長事件 inner64 淨損失 −.325 的 Shapley 分配約 numeric 融合 70%、view exclusion 32%；pooled 尾端校準取代每序列 robust-z 回收 +.155；遮罩對事件 ±8 recall .223。NEAR／SAME 的弱事件增量主要來自 NUM fallback（+.253／+.130），單獨排除 view 為 −.063／−.066 → 不能歸因於移除 attention 污染。
- **【事實＋推論】** stitched LMP 中 SHIFT128 中心與其 9–32 點 halo 的平均水準相近（2.52 vs 2.07–2.26），解釋了已測 halo 抑制為何削減覆蓋；但逐 view grid 仍有小幅正對比，不是不可分離定理。matched-FP 下原始 ViT4TS 的覆蓋優勢部分由其較高工作點解釋。
- **判決**：本輪沒有找到在新資料上全面保留原始 ViT4TS 能力又帶來增量的方法。最穩健的論文定位是「有預先登記負結果的實證診斷」：Stage 2 失效拆解、工作點對結論的影響、合成→真實的不轉移、ViT4TS 在真實異常上的排序穩定性。CONF3 有已揭露的來源重疊（E2），H5 在敏感度分析下不變。
- **計算**：9,975／12,000 新 forward（CONF2 重 encode 5,103，243/243 token 與 Stage 2 逐位相同；CONF3 4,872），ledger forward 計時 51 秒，0 訓練；剩 2,025 未用。

---

## 14. Stage 4（2026-12-06～07；真實資料驅動研究，append）

完整報告：[`stage4/STAGE4_REPORT.md`](stage4/STAGE4_REPORT.md)｜索引：[`stage4/README.md`](stage4/README.md)｜預先登記：[`stage4/PREREG_S4.md`](stage4/PREREG_S4.md)（commit `485bf77`）、修正案 [`stage4/PREREG_S4_A1.md`](stage4/PREREG_S4_A1.md)（`a7b7908`）｜偏差：[`stage4/CONF4_DEVIATIONS.md`](stage4/CONF4_DEVIATIONS.md)｜反方審查：[`stage4/reviews/`](stage4/reviews/)（R1–R4）。本節不改寫 §0–§13；衝突處以本節為準。

- **【事實】Stage 3「UCR 上原始 ViT4TS 排序最好」不能外推**；完整長度與較強週期 discord 對照下排序改變。裁切、清單及基線差異未被分離。
- **【事實】開發資料**：PCW（每 patch 位置置中＋ZCA 白化，再做 OEWK）在指定 UCR-linked 開發資料改善排序（DEV-A 18 組 +.226 [.153,.306]；DEV-B 13 組 +.185，排除歷史選模的 4 組後 +.166；同資料正式 harness +.211），但多事件序列 PCW-k3 有害（185 組 −.085）。E20 多事件 PCW `o30−k3` 勘誤為 **+.063303**；比例聚合有 MuSc／RareCLIP 先例，不能主張新算子。
- **【事實】外部確認（INCART 12 筆／10 病患、MCM 50 條／8 domain）**：H1 −.043 [−.128,+.039]、H2 +.120 [−.026,+.290]、H4 −.078 [−.124,−.028] 與 A1 H6–H8 均未達；只有次要 H3（PCW 管線對 MatrixProfile）達標，不能歸因於 PCW。INCART 前綴條件使 75→12 筆，改變估計母體。
- **【事實】E21 已完成且為負結果**：RR 路由退化為固定 PCW-x30，沒有增量。**E22 排序主要結果亦為負**；原 P2 對角 rho 同時更換參考與白化統計來源。事後分解見 [`stage4/agents/S4_MAIN/E22B_REPORT.md`](stage4/agents/S4_MAIN/E22B_REPORT.md)，不作因果識別。
- **【事實】S4_BENCH 已完成**：官方 TSB-AD whole-series 比較池中 Eva 350、10 個方法的 PCW_x30 系列等權 VUS-PR 為 .6508；全 DEV 600 IDs 的 group macro 為 .6282，兩估計量不可互換，也不是對所有零樣本方法的普遍排名。FIXED 是 median-reference 記憶；OEWK 是跨窗近鄰統計。
- **操作點限制**：S4_BENCH 使用指定 `_tr_` 前綴校準，92 條可連 audit 的 Eva 記錄中至少 20 條／16 組前綴有異常。S4_CALIB 的 conformal FAR 誤差 .0178 不如 no-alarm 對照 .0075；no-alarm 召回為 0。操作點不能只按 FAR 誤差排名。
- **判決**：不是新偵測器；較穩健的定位是帶預登記外部檢驗的離線視覺 TSAD 實證診斷。WinCLIP+、Choose Wisely、Disk Aware Discord Discovery 與一般 MoE／gating 均有先例。下一步是來源互斥、事前依型態分層的外部重驗。
- **計算**：確認 run 99,686 forwards／92,273 GPU 秒；S4_BENCH 已完成 600 IDs（UCR 250＋Eva 350）；E20 遠端 45,412 forwards；主方法 0 訓練。

---

## 15. Stage 5：R5 審查修訂摘要（2026-12-08）

完整逐項回應：[`stage5/R5_RESPONSE.md`](stage5/R5_RESPONSE.md)。以下數字均為 DEV 開發分析，不作確認性結論。

- **P1**：M4−PCW_x30 +.048594 [.024048,.072719]；UCR −.173220 [−.276405,−.080760]，分層守衛未通過。預登記的「訓練排除 UCR」敏感度，在 repo 與遠端 `~/core2612/S5_P1/` 未找到程式、結果或執行記錄；列為未交付，不能聲稱已完成。
- **P2**：M5b−PCW_x30 +.045409 [.026864,.063421]，但 UCR −.08451 [−.15344,−.01770] 未過 −.05 守衛，故停止於 DEV-A，未評 DEV-B。P1/P2 q99.5 操作點以真實標籤排除異常前綴，是「有標註清理校準」，不是無標註部署校準。
- **P3**：DEV-B `R−PCW_x30` +.084040 [.050352,.117095] 是**整套 pipeline 對指定 PCW_x30 anchor**，不是 router 自身增量；NONUCR −.051921 低於 −.05，依規則 **FAIL**。P3 使用的兩階段 OOF 未隔離整條管線，保留為有偏開發篩選。
- **P4**：依 [`PREREG_S5_P4.md`](stage5/PREREG_S5_P4.md) 修正案 A1（commit `4619a73`）標示非巢狀篩選限制、nested cross-fitting、凍結目標、外部判決與 score-receipt 解封要求；開發數字已曝光，INCART 外部標籤尚未解封。
