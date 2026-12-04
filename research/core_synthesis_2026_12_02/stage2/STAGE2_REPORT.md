# Stage 2 整合報告：視窗 context 洩漏的路徑、代價與免 encode 的路由修正

日期：2026-12-03～04｜分支：`research/core-synthesis-2026-12-02`（PR #104，Draft，不 merge）｜#99／#101／#103 未修改
授權：[`REVIEW_PR104_2026-12-03.md`](REVIEW_PR104_2026-12-03.md)｜共用規則：[`STAGE2_BRIEF.md`](STAGE2_BRIEF.md)｜第一階段勘誤：[`ERRATA_STAGE1.md`](ERRATA_STAGE1.md)

工作代理 `openai/gpt-6-luna#xhigh`；獨立審查 `openai/gpt-6.2-sol#high`（Owner 追加同意）；主模型負責分工、整合與判決。分級：【事實】已驗證並附來源；【推論】多項證據支持但無單一介入識別；【假說】未驗證。

---

## 0. 一頁結論

1. **【事實】attention 是 halo 的傳遞路徑，而且是事件特異的。** 在 36 個 S 條件上，對 c 與 c̃ 成對地阻擋「事件外 token 讀取事件 token」（全 12 層）：像素逐位元不變的事件外 token 有 **72%** 的 c−c̃ 差距消失（ρ=.718 [.701,.736]，6/6 base），H1 halo 的 query 分數效應消除 **86%**（R=.860 [.846,.874]）；阻擋同數量、非事件位置的 key 則沒有效果（ρ_DISP=−.068；特異性差 .957 [.900,1.03]）。只擋前 6 層或後 6 層各只得 .34／.25，洩漏分布在多層。（§3.4）
2. **【事實】halo 的傷害有兩條通道**：(a) 強事件附近的誤報與弱事件被壓低；(b) halo 抬高整條 LMP 序列的穩健尺度（scaled-MAD 為無 halo 時的 1.5–1.65 倍），連帶壓低事件內的 z 值。（§3.2）
3. **【事實】簡單的局部數值證據融合（`ZFUSE_NUM`＝LMP＋NUM_knn1_m4）就能拿回第一階段大部分的 oracle headroom**，但會稀釋長事件內部。第一階段宣稱的「LBCA 相對 ZFUSE VUS +.132」，大部分只要把局部分支從 TILE 換成 NUM 就能得到。（§3.1）
4. **【事實】在局部證據界定的 LMP 段內保留 LMP（`STITCHED_PRESERVE_DET_TRIM_NUM`，0 encode、0 訓練）** 解決稀釋：在 24 個未用於規則開發的合成 DEV base 上，預先登記的 22/22 判準通過（相對 `ZFUSE_NUM`：WS 強覆蓋 +.102、SHIFT inner64 +.239、VUS +.022，24/0 base）。（§3.3）
5. **【事實】影像層級或 attention 層級的修補，在弱事件局部排序上沒有勝過 0-encode 的 view exclusion**（pilot Block D，兩臂 `NOT_DEMONSTRATED`；內插重繪 −.005，±.02 內等價；attention 遮罩 −.058，較差）。**證實路徑 ≠ 證實修補方法**。（§3.5）
6. **【事實】新生成機制上的凍結確認（CONF2，9 個全新 base、三個 i94 沒有的過程族）結果分歧**：
   - **H1 主假說未重現（20/22）**：`STITCHED_PRESERVE_DET_TRIM_NUM` 相對 `ZFUSE_NUM` 的長事件覆蓋增益縮小（inner64 +.045、強覆蓋 +.019，未達 +.10／+.03），其餘 20 項安全與不劣判準全部通過。原因已定位：遮罩邊界依賴 NUM 在事件兩端都超標；在重尾／漂移／隨機波動的新生成器上 NUM 只在少數點超標，S 條件遮罩 recall 只有 .36（precision .94），保留機制幾乎沒作用。
   - **H2 view exclusion 對弱事件定位的增量重現且更大**：weak local AP +.102 [+.052,+.156]，**9/9 base**（DEV 為 +.046）；point FAR −.006。但 episodes +.20、S 強覆蓋 −.057 未過守門，所以 H2 整體判「不支持」。
   - **H3 相對原 ViT4TS 支持（3/3）**：weak AP +.183、VUS +.100、point FAR −.035；代價是強覆蓋 −.235、inner64 −.578、episodes +.59。
7. **主模型判決**：可確認的研究核心是**機制與歸因**——attention 路徑（§3.4）與「排除含強事件的 view 能穩定改善弱事件定位」（DEV＋CONF2）。可確認的方法增量是**弱事件定位與 point FAR**；**長事件覆蓋的保留在新生成器上沒有重現**，洩漏—覆蓋取捨在不同生成機制下仍存在，關鍵未解問題是「不依賴特定局部分數、對生成機制穩健的事件範圍推斷」。
8. **代價與限制**：所有結果都是合成資料；NUM 融合族的 false-alarm episodes 較多；BEN_LVL 仍是遮罩規則的反例；FREQ、contextual 只做描述；沒有真實資料驗證；CONF2 未保存逐 view 分數，無法事後診斷。（§6）

---

## 1. 勘誤（第一階段）

13 條勘誤見 [`ERRATA_STAGE1.md`](ERRATA_STAGE1.md)。最重要的三條：
- **E4/E7/E8**：H3 的 LBCA 結果是 **oracle-assisted headroom**，不是 deployable pass。N/BEN/W 與 ZFUSE 相同是「無 c̃ 就不修補」的**分支契約**，不是 no-harm 證據；c̃ 修補同時移除遮罩外殘留的強事件本體。S2B 以數字核實：`analyze_fusion.py:169–185, 204–219` 依 `kind in ("S","WS")` 分支；DET_TRIM 在 36 個無 c̃ 條件中 6 個觸發。
- **E3**：洩漏—覆蓋糾纏是**已測介入的經驗取捨**，不是定理。Stage 2 的 §3.3 正好給出一個不付代價（相對同成本對照）的反例。
- **E9**：H3 本機 raw 0/108 不符的根因是 macOS NumPy 2.5.3 的 `chisquare`／`standard_t` 浮點差（max|Δ|≈1e-14）；遠端正確環境 raw 144/144、render 144/144、tile 144/144、I1 c̃ 108/108 全數逐位元相符（S2C）。

## 2. 研究路線：獨立提出、互相反駁、依證據判決

| 路線 | 代理 | 結果 | 判決 |
|---|---|---|---|
| 0-encode 路由（score gating、view exclusion、遮罩規則） | S2B | `ZFUSE_NUM` 很強；view exclusion 提升弱定位 | **保留，成為主方法族** |
| 時間狀態／change-point 分段、一步預測創新、告警／定位分離 | S2E | CP 分數 WS weak AP .186、far .123；BEN_LVL／BEN_AMP 誤報；預測創新 0/6 base 勝 NUM，長事件 score collapse | **負結果**（Sol R1 ACCEPT） |
| token 層 router、LOBO c̃ 修正器（選擇性反事實監督） | S2F | halo vs 長事件內部 AUC .694（tile 增量 CI 跨 0）；修正器無弱事件增益、inner64 −.007 | **負結果**；`SELECTIVE_COUNTERFACTUAL_ADAPTATION` 以 token 修正器形式測試，未成功 |
| attention 遮罩修補（LBCA-attn）、內插重繪（LBCA-render） | S2C／S2P | 機制成立；修補不勝路由 | 機制保留；修補不作主方法 |
| 文獻／官方程式查核 | S2D | 見 §5 | — |

## 3. 主要實驗

### 3.1 共同評估 harness 與 `ZFUSE_NUM`（0 encode）

- 【事實】S2B harness 對 144 條件走同一 label-free 路徑（打亂或移除條件型別、注入標籤／c̃ 不改輸出），outer-LOBO 門檻（Sol R1 修正後：gate 與 tau 只用其餘五 base 的完整候選輸出，擾動 held base 100 倍門檻不變）；與 H3 共享 evaluator 的聚合平均重現 224 格最大差 0.0。
- 【事實】WS（6 DEV base）：`ZFUSE` VUS .669、far .056、weak AP .837；`ZFUSE_NUM` .781／.023／.888，但強覆蓋 .830、inner64 .559、episodes 1.10/1k。來源：`agents/S2B_routing/v2/metric_summary.csv`。

### 3.2 halo 造成的尺度膨脹與遮罩內保留（followup1）

- 【事實】oracle 2×2（gold 遮罩）：TILE 融合下 SHIFT inner64 的提升主要來自「遮罩內保留 LMP」（Shapley 主效應 S/WS +.926/+.883），尺度重算為 +.055/+.099；NUM 融合下尺度效應占 17–22%。
- 【事實】原 LMP 的 scaled-MAD 相對 gold-遮罩外 c̃ 替換後：S 中位 1.657（P10–P90 1.287–1.927）、WS 1.539。
- 【事實】同遮罩 c̃ score-splice 相對最佳 0-encode 路由：VUS +.002 [−.017,+.019]、weak AP +.021；Sol R2 指出這是特定 score-splice 參照，不是影像修補上界——因此需要 §3.5 的實際修補 pilot。

### 3.3 24-base 預先指定重現（followup2，0 encode）

- 設計：Part A 在 6 DEV base 上做 {view exclusion}×{scale-safe}×{遮罩內保留} 2×2×2 拆解，選出唯一 stitched-only 主候選（**此選擇在已曝光 6 base 上做，屬 selection，已揭露**）；寫下 22 項判準並記 sha 後，才讀取另外 24 個 Stage A DEV base（#97 已用過，未用於本輪規則開發）。
- 【事實】主候選 vs `ZFUSE_NUM`（WS）：強覆蓋 +.102 [+.075,+.132]（24/0）、inner64 +.239 [+.163,+.323]（21/0）、VUS +.022 [+.014,+.031]（24/0）、weak AP +.007 [−.000,+.016]、far +.002 [+.001,+.003]、episodes −.005；S-only 強覆蓋 +.105、inner64 +.262。**22/22 通過**；Sol R2 獨立重算 1,272 個分數雜湊與判準一致。兩個次要臂（scale-safe）各 18/22，失敗在 FAR／episodes。
- 【事實】24 base 上相對原 ViT4TS（`BASE_LMP`）：WS weak AP .875 vs .574、weak recall .990 vs .646、far .018 vs .057、VUS .819 vs .594；代價：強覆蓋 .899 vs 1.000、inner64 .729 vs 1.000、episodes .815 vs .063/1k。
- 【事實】scope：新增弱事件 BUMP16、VAR64 與強事件 BUMP64 上，主候選相對 `ZFUSE_NUM` 無損（weak AP 差 ≈0，覆蓋 ↑）。

### 3.4 Pilot Block M：attention 路徑（encode）

- 設計（`PREREG_V1P.md` §2、§8.4）：36 個 S 條件；K＝c 與 I1 c̃ 像素有差的 patch 欄；O＝c 與 c̃ 像素逐位元相同的 patch；每個介入同時作用於 c 與 c̃（同 view、同 K），以配對差排除「遮罩本身改變分數」的混淆（Sol R2 的反例）。2,139 forward。
- 【事實】三項預先判準全部通過（`pilot_results/PILOT_V1P_RESULTS.md`）：

| 臂 | ρ（token 配對移除） | R（H1 分數配對移除，LMP） |
|---|---:|---:|
| **KB_ALL**（全 12 層，CLS 雙向擋） | **.718** [.701,.736] | **.860** [.846,.874] |
| KB_CLSOPEN（CLS 不擋） | .698 | .831 |
| KB_EARLY（層 1–6） | .339 | .564 |
| KB_LATE（層 7–12） | .250 | .433 |
| DISP（擋同數量非事件 key） | −.068 | .265 |
| ID3（末 3 層 identity） | .003 | .369 |

- 【推論】洩漏不是單一層完成：前後半段單獨阻擋都只消除一部分（層段結果只作敏感度描述，後續層可重寫）；CLS 間接路徑很小（.718 vs .698）；非事件特異地移除 context（ID3）不會讓事件外 token 回到無事件狀態。

### 3.5 Pilot Block D：可部署修補 vs 0-encode 路由（encode）

- 設計（`PREREG_V1P.md` §3、§8.5）：144 條件同一 label-free 遮罩（DET_TRIM_NUM，fold 專屬 gate）；五臂只差「遮罩外 LMP 的來源」；單一主終點 WS weak local AP，主比較 vs `D_VIEWEX`，逐步 Holm。1,352 forward；sham 未觸發。
- 【事實】判定：`D_INTERP` −.005 [−.014,+.002]（p=.906，±.02 內等價）；`D_KB` −.058 [−.095,−.027]（較差）。兩臂 `NOT_DEMONSTRATED`，均無安全失敗。
- 【事實】絕對值（WS）：

| 方法 | weak AP | 強覆蓋 | inner64 | far | episodes/1k | VUS |
|---|---:|---:|---:|---:|---:|---:|
| BASE_LMP | .624 | 1.000 | 1.000 | .055 | .068 | .574 |
| ZFUSE | .837 | .940 | .800 | .056 | .367 | .669 |
| ZFUSE_NUM | .888 | .830 | .559 | .023 | 1.100 | .781 |
| D_NONE（主候選） | .891 | .907 | .740 | .025 | 1.080 | .792 |
| D_VIEWEX | .936 | .906 | .751 | .020 | 1.418 | .799 |
| D_KB | .878 | .892 | .715 | .022 | 1.206 | .791 |
| D_INTERP | .931 | .916 | .762 | .018 | 1.109 | .812 |
| ORACLE_GOLD | .960 | .946 | .824 | .013 | 1.042 | .823 |

- 【事實，次要／探索】`D_VIEWEX − D_NONE` weak AP +.046 [+.015,+.084]（5/1），但 episodes +.34；`D_INTERP − D_VIEWEX` VUS +.013 [+.003,+.023]、episodes −.31 [−.41,−.20]（6/6 較少）。內插重繪在主終點上與 view exclusion 等價，但在次要的 episodes 上較好；這不是預先登記的主結果，只列為後續方向。
- 【推論】attention 遮罩是好的**機制探針**，卻是差的**修補算子**：阻擋後事件外 token 的統計改變（softmax 重新正規化），讓附近弱事件的證據也受損。

### 3.6 新生成機制上的凍結確認（CONF2）

- 設計（`PREREG_CONFIRM.md`，pilot 判讀後、生成資料前定稿並推送）：9 個全新 base（seed `202701010001–009`；`ARMA21_T`、`DUALDRIFT`、`SMOOTH_SV` 各 3），27 條件，事件位置隨機化；5,103 forward；outer-LOBO（其餘 8 base 校準）。結果：`confirm_results/CONFIRM_RESULTS.md`。
- 【事實】這是比 DEV 更難的設定：原 ViT4TS 的 WS weak AP .361（DEV .624）、weak recall .361；NUM_knn1_m4 的 weak recall 只有 .130、inner64 .012。
- 【事實】絕對值（WS，9 base 平均）：

| 方法 | weak AP | weak recall | 強覆蓋 | inner64 | far | episodes/1k | VUS |
|---|---:|---:|---:|---:|---:|---:|---:|
| BASE_LMP（原 ViT4TS） | .361 | .361 | .986 | .946 | .048 | .154 | .525 |
| BASE_P | .471 | .241 | .886 | .620 | .020 | .135 | .551 |
| NUM_knn1_m4 | .546 | .130 | .543 | .012 | .007 | 1.125 | .480 |
| ZFUSE_NUM | .544 | .472 | .733 | .323 | .013 | .739 | .621 |
| STITCHED_PRESERVE（主候選） | .544 | .472 | .751 | .368 | .013 | .739 | .625 |
| PRESERVE_VIEWEX | **.646** | **.491** | .708 | .342 | **.007** | .939 | .603 |
| SCALE_SAFE_VIEWEX | .498 | .259 | .795 | .528 | .029 | .502 | .596 |

- 【事實】**H1（主）未重現，20/22**：WS inner64 +.045 [+.003,+.113]、強覆蓋 +.019 [+.001,+.049]（只有 3/9 base 有差，其餘 6 base 與 `ZFUSE_NUM` 逐值相同）；其餘 20 項通過。
- 【事實】遮罩診斷：S 條件 gate 觸發 100%、遮罩成形 94%，但平均只有 21 點，event±8 precision .944、**recall .361**（DEV 約 .63）。W／BEN_AMP／N0 不觸發；N1 有 3/9 觸發（每次約 2 點）。
- 【事實】**H2（次）**：`PRESERVE_VIEWEX − STITCHED_PRESERVE` weak AP **+.102 [+.052,+.156]（9/0）**、far −.006 [−.009,−.003]；但 episodes +.199 [+.045,+.354]、S 強覆蓋 −.057 [−.093,−.023] 未過守門 → 判「不支持」（2/4）。
- 【事實】**H3（次）**：主候選 − BASE_LMP：weak AP +.183 [+.068,+.290]、VUS +.100 [+.034,+.169]、far −.035 [−.049,−.023]，3/3 通過；代價：WS 強覆蓋 −.235、inner64 −.578、episodes +.585。
- 【事實】scope（只描述）：相對 BASE_LMP，主候選在 VAR64 weak recall .444 vs 0、FREQ96 .111 vs 0、BUMP16 .667 vs .222；BUMP16 weak AP 反而較低（.527 vs .683）；三者 episodes 均較多。
- 【推論】DEV 上的「遮罩內保留」依賴 NUM 在事件兩端都夠強；這個前提隨生成機制而變，所以覆蓋增益不具外推性。相反地，view exclusion 只依賴「哪些 view 含強事件」，在新生成器上弱定位增益更大（+.102），與 Block M 的 attention 路徑結論一致。
- 【限制】CONF2 管線只保存指標，未保存逐 view 分數或 token；在剩餘額度內無法事後診斷或測試替代的邊界規則。

## 4. 負結果與反例（照實列出）

- 時間狀態分段（CP）無法區分 SHIFT 與良性永久 level step（BEN_LVL）；任何只看 raw 的確定性規則在 raw 相同、標籤不同時必然輸出相同（S2E）。
- 一步預測創新：持續事件第一步後即被預測，長事件內部分數消失（自適應尺度 inner64 .013）。
- token 層 c̃ 修正器：c̃ 目標同時改變長事件內部（位移 .769）多於 halo（.609），學到的不是「只去污染」的方向。
- scale-safe 正規化單獨使用：覆蓋大增但 FAR +.042、episodes +.37（24 base），次要臂 18/22。
- attention 遮罩修補：弱定位 −.058。
- 所有 NUM 融合族的 false-alarm episodes 約為原 ViT4TS 的 10 倍以上（point FAR 卻更低）：NUM 產生零碎短誤報。

## 5. 最接近文獻與新穎性（S2D，全文＋官方程式層級，有限範圍）

- mask-and-rescore／修補後重評：**MMA** 官方 `PatchDetector.rejudge` 已實作 → 修補算子無新穎性；本研究的 pilot 反而顯示修補在 ViT4TS 上不必要。
- 近缺陷 normal memory：**BoundarySupport**（arXiv 2608.23299）幾乎就是第一階段 H2；其「pixel-preserved」不等於 embedding 不變（本研究 Block M 正好量化了這件事）。
- attention 改造：DPAM、SCLIP、ClearCLIP/GEM、NACLIP、ProxyCLIP → 不主張新 attention 算子；只主張在 ViT4TS 上的配對 c/c̃ 路徑識別。
- 高範數 token／registers（Darcet et al.）：已在 Block M 中只作描述，不據 token norm 推論 registers。
- 視覺式 TSAD 的 context：VETime、VISTA、VAN-AD；反事實 TSAD：Anlu。
- **可守的差異（中等風險）**：(i) 同 timestamp × covering view × 共窗事件的固定 renderer 歸因協議＋成對 c/c̃ attention 路徑識別；(ii) halo 經由 per-series 穩健尺度傳遞的第二通道；(iii) 證實路徑後仍顯示「修補不必要、0-encode 讀出路由即足夠」的反直覺結果。不宣稱世界首創。

## 6. 主模型自審

- **已曝光與 selection**：6 DEV base 用於所有規則開發與 pilot；24 base 重現的主候選是在 6 base 上從 8 格中挑出（已揭露）；24 base 本身曾被 #97 使用。唯一真正的新資料是 CONF2。
- **只有合成資料**：沒有真實資料或半合成驗證；FREQ、contextual 只在 CONF2 做 scope 描述。
- **操作點取捨未消失**：相對原 ViT4TS，弱定位與 point FAR 大幅改善，但長事件覆蓋與 false-alarm episodes 付出代價；不能稱全面優越。
- **Block D 只證明「未證實」**：6 base、單一主終點；內插重繪在次要指標上的好處未經確認。
- **程序偏差**：pilot 執行中有三項工程偏差（遠端部署路徑、smoke 序列化失敗後重跑、M 分析器鍵白名單），均記於 `PILOT_DEVIATIONS.md`，未改科學定義或判準；第一次 smoke 54 forward 照算。
- **保留資訊**：CONFIRM 未生成、未讀取、未解封；但 F／H3 曾看到 `i94_fixture.py` 的保留 seed 宣告（E10）。CONF2 使用全新 seed 與生成機制。
- **確認的解讀**：H1 是唯一的主要確認假說，判定為「未重現」，不得以 H2／H3 或 scope 結果補救。H2 的弱定位增量雖 9/9 base 一致，但它是次要假說且守門未過；論文中應寫成「弱定位增量在新生成機制上重現，但伴隨 episodes 與強覆蓋代價」。
- **工程教訓**：確認管線應保存逐 view 分數，否則失敗時無法診斷；本輪 CONF2 因此無法事後拆解。

## 7. 論文定位建議

暫名：*Context Leakage in Vision-based Time-Series Anomaly Detection: An Attention Path, a Scale Channel, and Encode-Free Context Attribution*。
1. 問題與協議：固定 renderer 的 query／reference／renderer 分解（第一階段）＋成對 c/c̃ attention 路徑識別（§3.4）。
2. 兩條傷害通道：局部 halo 與 per-series 尺度膨脹（§3.2）。
3. 方法：context 歸屬式讀出——排除含強事件的 view（0 encode、0 訓練，成本等於原 ViT4TS、ZFUSE 的 1/5），在 DEV 與新生成機制上都改善弱事件定位與 point FAR；「局部證據界定的 LMP 保留」只在 DEV 系列有效、新生成器上未重現，誠實列為未解問題（事件範圍推斷）。
4. 反直覺的負結果：路徑已證實，但影像／attention 修補不勝讀出路由（§3.5）。
5. 誠實的代價與範圍（§6），包括新生成機制上主假說未重現（§3.6）。

## 8. 資源與 ledger

- Canonical ledger：`ledger/canonical_stage2.jsonl`（遠端 `~/core2612/S2_LEDGER/` 鏡像）；查詢 `python3 ledger/ledger_status.py`。
- 總計 **8,884／9,520 forward**：歷史 182、smoke 108（含失敗重跑）、M 2,139、D_main 1,352、D_sham 0、CONF2 5,103；GPU-device-hours 0.452／4（含失敗 smoke 的保守 0.25 預留；實際 encode GPU 時間遠小於此）。剩餘 636 未使用。
- 0 訓練；CONFIRM 未使用。

## 9. 可重放程式索引

| 內容 | 位置 |
|---|---|
| 共同 harness、0-encode 候選、v2 修正 | `agents/S2B_routing/s2_harness.py`、`v2/` |
| 尺度／融合、24-base 重現 | `agents/S2B_routing/followup1/`、`followup2/` |
| fork encoder、parity、ledger、pilot runner／worker、M 分析 | `agents/S2C_forkenc/`、`ledger/` |
| Block D 評分與判定 | `agents/S2B_routing/pilot_d/` |
| Pilot 預先登記、bundle、結果、偏差 | `PREREG_V1P.md`、`FREEZE_BUNDLE_V1P.json`、`pilot_results/`、`PILOT_DEVIATIONS.md` |
| 新生成機制與確認 | `agents/S2H_confirm/`、`PREREG_CONFIRM.md`、`confirm_results/` |
| 審查 | `reviews/SOL_R1–R3_REVIEW.md` |

## 10. 建議的下一步（需 Owner／Reviewer 決定）

1. **對生成機制穩健的事件範圍推斷**：CONF2 顯示現行遮罩邊界依賴 NUM 兩端超標而失效（recall .36）。候選方向：只用 LMP 本身的 hysteresis／多尺度邊界、或多個局部分數的聯集，再以 view exclusion 處理 halo；先在已曝光資料上 0-encode 開發，再用新 seed 確認。
2. **matched-FP 操作點分析**：CONF2 中候選的 point FAR（.007–.013）遠低於原 ViT4TS（.048），1% 正常校準門檻下的覆蓋比較並不在同一誤報水準；未來確認應同時保存逐 view 分數並報 label-aware matched-FP 診斷。
3. **真實或半合成資料**：本輪全部是合成資料；建議下一輪以合法可用的真實正常序列注入事件做半合成驗證。
4. **論文**：以「機制＋歸因＋context 歸屬讀出」為主軸撰寫；方法增量限於弱事件定位與 point FAR，並正面報告長事件覆蓋與 episodes 的代價。
