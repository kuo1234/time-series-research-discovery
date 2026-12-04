# Stage 2 整合報告：視窗 context 洩漏的路徑、代價與免 encode 的路由修正

日期：2026-12-03～04｜分支：`research/core-synthesis-2026-12-02`（PR #104，Draft，不 merge）｜#99／#101／#103 未修改
授權：[`REVIEW_PR104_2026-12-03.md`](REVIEW_PR104_2026-12-03.md)｜共用規則：[`STAGE2_BRIEF.md`](STAGE2_BRIEF.md)｜第一階段勘誤：[`ERRATA_STAGE1.md`](ERRATA_STAGE1.md)

工作代理 `openai/gpt-6-luna#xhigh`；獨立審查 `openai/gpt-6.2-sol#high`（Owner 追加同意）；主模型負責分工、整合與判決。分級：【事實】已驗證並附來源；【推論】多項證據支持但無單一介入識別；【假說】未驗證。

---

## 0. 一頁結論

1. **【事實】在本設定中，attention 是 halo 的傳遞路徑，且具空間特異性。** 在六個已曝光的合成 DEV base、36 個 S 條件（SPIKE4／SHIFT128）中，以 oracle raster footprint 對 c/c̃ 成對施作全 12 層 `key_block`：像素不變 token 的平均餘弦距離縮減 **71.8%** [70.1%,73.6%]（6/6 base），固定 reference 的 H1 LMP 配對效應縮減 **86.0%** [84.6%,87.4%]；在 137 個可放置 view 上，事件位置阻擋的縮減大於位移對照（Δρ=.957 [.900,1.032]）。前、後半段單獨阻擋與 CLS 開放（ρ .339、.250、.698）只作介入敏感度描述，未定位自然傳遞的層、head 或 CLS 貢獻。（§3.4）
2. **【事實＋推論】halo 的傷害有兩條通道**：(a) 強事件附近的誤報與弱事件被壓低；(b) 尺度通道——六個 DEV base 的 gold-mask score-splice 診斷中，原始 LMP 相對遮罩外換入 c̃ 的 LMP，scaled-MAD 中位比為 S 1.657、WS 1.539，支持 halo 抬高序列穩健尺度、壓低事件內 z 值的解釋（分母是混合序列，不是已知「只去 halo」的序列）。（§3.2）
3. **【事實】簡單的局部數值證據融合（`ZFUSE_NUM`＝LMP＋NUM_knn1_m4）是強對照**：相對 `ZFUSE` 的 WS VUS +.112，與第一階段特定 oracle-assisted 修補的 +.132（`FZ_TRIM_TILE − ZFUSE`）量級相近，但會稀釋長事件內部，覆蓋取捨仍在。（§3.1）
4. **【事實】在局部證據界定的 LMP 段內保留 LMP（`STITCHED_PRESERVE_DET_TRIM_NUM`，0 encode、0 訓練）** 解決稀釋：在 24 個未用於本輪選臂的合成 DEV base 上，預先登記的 22/22 判準通過（相對 `ZFUSE_NUM`：WS 強覆蓋 +.102（24 正／0 負）、SHIFT128 inner64 +.239（21／0）、VUS-PR +.022（24／0）；WS FAR 小幅上升 +.002 但在容差內，weak AP 差的 CI 跨零）。（§3.3）
5. **【事實】六個 DEV base 的 Block D 中，影像或 attention 層級的修補未證實在 WS weak local AP 上優於 0-encode 的 view exclusion**：`D_INTERP` −.0054（90% CI 落在 ±.02 內）、`D_KB` −.0584；兩臂無安全失敗、未觸發 sham。內插在次要指標（VUS +.0128、episodes −.309/1k）上的優勢只作探索性報告。**證實路徑 ≠ 證實修補方法**；「未證實」不等於「修補無效」。（§3.5）
6. **【事實】新生成機制上的凍結確認（CONF2，9 個全新 base、三個 i94 沒有的過程族）結果分歧**：
   - **H1（唯一主要假說）未重現（20/22）**：`STITCHED_PRESERVE_DET_TRIM_NUM` 相對 `ZFUSE_NUM` 的 WS inner64 +.045、強覆蓋 +.019，各只有 3/9 base 為正、6/9 為零，未達預定最小增量（+.10／+.03）；其餘 20 項安全與不劣判準全部通過。遮罩以 LMP 超標段內的首末 NUM 超標點定邊界，S 條件 event±8 recall 只有 .361（precision .944）；短遮罩是覆蓋增益偏小的**可能解釋**，未以替代邊界介入確認。CONF2 同時更換過程族並隨機化事件位置，跨批差異不能單獨歸因於過程族。
   - **H2（次要）整體不支持（2/4）**：以估計遮罩排除相交 query view（無存活 view 時用 NUM fallback）相對 stitched-only 主候選，WS weak local AP +.102 [+.052,+.156]（9/9 base；pilot DEV 為 +.0455，探索性），WS point FAR −.006（8/9 下降）；但 WS episodes +.199 與 S-only 強覆蓋 −.057 未過守門。
   - **H3（次要）支持（3/3）**：**未加 view exclusion 的**主候選相對 BASE_LMP，weak AP +.183、VUS +.100、point FAR −.035；代價是強覆蓋 −.235、inner64 −.578、episodes +.585（各臂在自己的 1% 正常校準門檻下比較，實測 FAR 不同；CONF2 未做 matched-FP）。
7. **主模型判決**：證據最強的研究核心是**機制與歸因**——DEV 設定中的 attention 路徑（§3.4），以及 view exclusion 對弱事件定位的訊號在 DEV（探索性）與 CONF2（次要假說，9/9 base）方向一致。方法層面，唯一主要確認假說（長事件覆蓋保留）在新生成機制上**未重現**；相對原 ViT4TS 的弱定位、VUS 與 point FAR 改善屬次要結果，並伴隨長事件覆蓋與 episodes 代價。關鍵未解問題是「對生成機制穩健的事件範圍推斷」。
8. **代價與限制**：所有結果都是合成資料；NUM 融合族的 false-alarm episodes 較多（CONF2 約為 BASE_LMP 的 3.3–6.1 倍）；BEN_LVL 仍是遮罩規則的反例；BUMP16／VAR64／FREQ96 只做 W-only 描述，contextual 與多事件邊界未測；沒有真實或半合成驗證；CONF2 未做 matched-FP、未保存逐 view 分數。（§6）

---

## 1. 勘誤（第一階段）

13 條勘誤見 [`ERRATA_STAGE1.md`](ERRATA_STAGE1.md)。最重要的三條：
- **E4/E7/E8**：H3 的 LBCA 結果是 **oracle-assisted headroom**，不是 deployable pass。N/BEN/W 與 ZFUSE 相同是「無 c̃ 就不修補」的**分支契約**，不是 no-harm 證據；c̃ 修補同時移除遮罩外殘留的強事件本體。S2B 以數字核實：`analyze_fusion.py:169–185, 204–219` 依 `kind in ("S","WS")` 分支；DET_TRIM 在 36 個無 c̃ 條件中 6 個觸發。
- **E3**：洩漏—覆蓋糾纏是**已測介入的經驗取捨**，不是定理。Stage 2 §3.3 在 DEV 系列上找到相對同成本對照代價較小的規則，但 §3.6 顯示它在新生成機制上未重現，取捨仍在。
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

- 【事實】oracle 2×2（gold 遮罩）：TILE 融合下 SHIFT inner64 的提升主要來自「遮罩內保留 LMP」（Shapley 主效應 S/WS +.926/+.883），尺度重算為 +.055/+.099；NUM 分支的 **S-only** 尺度重算占強覆蓋／inner64 差的 17%／22%（特定 2×2 的描述性分解）。
- 【事實】原 LMP 的 scaled-MAD 相對 gold-遮罩外 c̃ 替換後：S 中位 1.657（P10–P90 1.287–1.927）、WS 1.539。
- 【事實】同遮罩 c̃ score-splice 相對指定的 `SCALE_SAFE_VIEWEX_DET_TRIM_NUM` 路由：VUS +.002 [−.017,+.019]、weak AP +.021；Sol R2 指出這是特定 score-splice 參照，不是影像修補上界——因此需要 §3.5 的實際修補 pilot。

### 3.3 24-base 預先指定重現（followup2，0 encode）

- 設計：Part A 在 6 DEV base 上做 {view exclusion}×{scale-safe}×{遮罩內保留} 2×2×2 拆解，選出唯一 stitched-only 主候選（**此選擇在已曝光 6 base 上做，屬 selection，已揭露**）；寫下 22 項判準並記 sha 後，才讀取另外 24 個 Stage A DEV base（#97 已用過，未用於本輪規則開發）。
- 【事實】主候選 vs `ZFUSE_NUM`（WS）：強覆蓋 +.102 [+.075,+.132]（24/0）、inner64 +.239 [+.163,+.323]（21/0）、VUS +.022 [+.014,+.031]（24/0）、weak AP +.007 [−.00005,+.016]（CI 跨零）、far +.0022 [+.0013,+.0031]（上升但在容差內）、episodes −.005；S-only 強覆蓋 +.105、inner64 +.262。**22/22 通過**；Sol R2 獨立重算 1,272 個分數雜湊與判準一致。兩個次要臂（scale-safe）各 18/22，失敗在 FAR／episodes。
- 【事實】24 base 上相對原 ViT4TS（`BASE_LMP`）：WS weak AP .875 vs .574、weak recall .990 vs .646、far .018 vs .057、VUS .819 vs .594；代價：強覆蓋 .899 vs 1.000、inner64 .729 vs 1.000、episodes .815 vs .063/1k。
- 【事實】scope（描述性）：新增弱事件 BUMP16、VAR64 與強事件 BUMP64 上，主候選相對 `ZFUSE_NUM` 的 weak AP 差接近零、覆蓋增加，FAR 亦略增。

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

- 【事實】ρ＝1 − Δ_arm／Δ_FINAL，Δ 為像素不變 token 的平均 (1−cos) 距離（不是「回復的 token 比例」）；R 為固定 ref=c 的 H1 LMP 配對效應縮減。K 由真實 c/c̃ 的 raster 差界定（oracle footprint）。DISP 並非沒有效果（ρ −.068 [−.120,−.033]、R .265）；空間特異判準是在 137 個可放置 view 上的同子集比較。
- 【描述】前、後半段單獨阻擋及 CLS 開放時的 ρ 分別為 .339、.250、.698，屬介入敏感度描述；未定位自然傳遞的層、head 或 CLS 貢獻。ID3 的 ρ≈0。結論限於本 DEV 設定與 `key_block` 介入。

### 3.5 Pilot Block D：可部署修補 vs 0-encode 路由（encode）

- 設計（`PREREG_V1P.md` §3、§8.5）：144 條件同一 label-free 遮罩（DET_TRIM_NUM，fold 專屬 gate）；五臂只差「遮罩外 LMP 的來源」；單一主終點 WS weak local AP，主比較 vs `D_VIEWEX`，逐步 Holm。1,352 forward；sham 未觸發。
- 【事實】判定：`D_INTERP` −.0054（p=.906；另行檢查的 90% CI 落在 ±.02 等效界內）；`D_KB` −.0584 [−.095,−.027]。兩臂 `NOT_DEMONSTRATED`，均無安全失敗，未觸發條件式 sham。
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

- 【事實，次要／探索】`D_VIEWEX − D_NONE` WS weak AP +.0455 [+.0154,+.0839]（5/1），point FAR −.0055 [−.0115,+.0001]，但 episodes +.34；`D_INTERP − D_VIEWEX` VUS +.013 [+.003,+.023]、episodes −.31 [−.41,−.20]（6/6 較少）。內插重繪在主終點上與 view exclusion 等價，但在次要的 episodes 上較好；這不是預先登記的主結果，只列為後續方向。DEV held-label matched-FP 診斷中，內插與 view exclusion 的 episodes 為 1.360／1.418，差距小於合法操作點的 −.309。
- 【假說】attention 遮罩是好的**機制探針**，卻不是好的**修補算子**；`D_KB` 弱定位下降的原因（例如 softmax 重新正規化）未作機制分離。

### 3.6 新生成機制上的凍結確認（CONF2）

- 設計（`PREREG_CONFIRM.md`，pilot 判讀後、生成資料前定稿並推送）：9 個全新 base（seed `202701010001–009`；`ARMA21_T`、`DUALDRIFT`、`SMOOTH_SV` 各 3），每 base 27 條件（24 核心＋3 描述性 scope），共 243 條件，事件位置隨機化；5,103 forward；outer-LOBO（其餘 8 base 校準）。結果：`confirm_results/CONFIRM_RESULTS.md`。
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

- 【事實】**H1（主）未重現，20/22**：WS inner64 +.045 [+.003,+.113]、強覆蓋 +.019 [+.001,+.049]（各 3/9 base 為正、6/9 base 的配對差為零）；其餘 20 項通過。
- 【事實】遮罩診斷：S 條件 gate 觸發 100%、遮罩成形 94%，但平均只有 21 點，event±8 precision .944、**recall .361**（DEV 約 .63）。W／BEN_AMP／N0 不觸發；N1 有 3/9 形成遮罩（7、4、7 點）；BEN_LVL 有 1/9 觸發 gate、0/9 形成遮罩。
- 【事實】**H2（次）**：`PRESERVE_VIEWEX − STITCHED_PRESERVE` weak AP **+.102 [+.052,+.156]（9/0）**、far −.006 [−.009,−.003]；但 episodes +.199 [+.045,+.354]、S 強覆蓋 −.057 [−.093,−.023] 未過守門 → 判「不支持」（2/4）。
- 【事實】**H3（次）**：主候選 − BASE_LMP：weak AP +.183 [+.068,+.290]、VUS +.100 [+.034,+.169]、far −.035 [−.049,−.023]，3/3 通過；代價：WS 強覆蓋 −.235、inner64 −.578、episodes +.585。
- 【事實】scope（只描述）：相對 BASE_LMP，主候選在 VAR64 weak recall .444 vs 0、FREQ96 .111 vs 0、BUMP16 .667 vs .222；BUMP16 weak AP 反而較低（.527 vs .683）；三者 episodes 均較多。
- 【推論】遮罩以 LMP 超標段內首末 NUM 超標點定邊界；在 CONF2 上遮罩短（recall .361），是覆蓋增益偏小的可能解釋，未經替代邊界介入確認。view exclusion 依據估計遮罩排除相交的 query view，它不知道哪些 view 真含事件，也不是對 Block M 路徑的第二次介入；其弱定位訊號在 CONF2 方向與 DEV 一致。
- 【限制】CONF2 保存了指標、遮罩診斷與執行雜湊，但未保存逐 view 分數或 token；未做 matched-FP（覆蓋／episodes 比較在各臂自己的 1% 正常校準門檻下進行，WS 實測 FAR 主臂 .0135、BASE_LMP .0482）。

## 4. 負結果與反例（照實列出）

- 時間狀態分段（CP）無法區分 SHIFT 與良性永久 level step（BEN_LVL）；任何只看 raw 的確定性規則在 raw 相同、標籤不同時必然輸出相同（S2E）。
- 一步預測創新：持續事件第一步後即被預測，長事件內部分數消失（自適應尺度 inner64 .013）。
- token 層 c̃ 修正器：c̃ 目標同時改變長事件內部（位移 .769）多於 halo（.609），學到的不是「只去污染」的方向。
- scale-safe 正規化單獨使用（24-base DEV）：相對 `ZFUSE_NUM` 覆蓋大增，但 WS FAR +.0423、episodes +.376/1k，次要臂 18/22。
- attention 遮罩修補（DEV）：弱定位 −.0584。
- 長事件覆蓋保留規則：DEV 22/22，新生成機制 20/22（未重現）。
- 在 CONF2 的 WS 1% 正常校準操作點，NUM 融合臂的 point FAR 低於 BASE_LMP，但 episodes 約為其 3.3–6.1 倍；倍數隨資料與方法而變。

## 5. 最接近文獻與新穎性（S2D，全文＋官方程式層級，有限範圍）

- mask-and-rescore／修補後重評：**MMA** 官方 `PatchDetector.rejudge` 已實作 → 修補算子無新穎性；本研究的 DEV pilot 未證實修補優於 0-encode 路由。
- 近缺陷 normal memory：**BoundarySupport**（arXiv 2608.23299）是相近的影像 normal-memory 先例；第一階段 H2 使用同 base 的異條件 donor、真實 type／position，renderer 亦不同，只作機制對照。BoundarySupport 的「pixel-preserved」不等於 embedding 不變；Block M 的 pixel-preserved token 結果限於本 ViT4TS 實驗。
- attention 改造：DPAM、SCLIP、ClearCLIP/GEM、NACLIP、ProxyCLIP → 不主張新 attention 算子；只主張在 ViT4TS 上的配對 c/c̃ 路徑識別。
- 高範數 token／registers（Darcet et al.）：已在 Block M 中只作描述，不據 token norm 推論 registers。
- 視覺式 TSAD 的 context：VETime、VISTA、VAN-AD；反事實 TSAD：Anlu。
- **可守的差異（中等風險）**：(i) 同 timestamp × covering view × 共窗事件的固定 renderer 歸因協議＋成對 c/c̃ attention 路徑識別；(ii) halo 經由 per-series 穩健尺度傳遞的第二通道；(iii) 路徑已證實，但 DEV pilot 中影像／attention 修補未證實優於 0-encode 讀出路由。不宣稱世界首創。

## 6. 主模型自審

- **已曝光與 selection**：6 DEV base 用於所有規則開發與 pilot；24 base 重現的主候選是在 6 base 上從 8 格中挑出（已揭露）；24 base 本身曾被 #97 使用。唯一真正的新資料是 CONF2。
- **只有合成資料**：沒有真實資料或半合成驗證；BUMP16／VAR64／FREQ96 只在 CONF2 做 W-only 描述；contextual 異常與多事件邊界未測（BEN 不等同 contextual）。
- **操作點取捨未消失**：相對原 ViT4TS，弱定位與 point FAR 大幅改善，但長事件覆蓋與 false-alarm episodes 付出代價；不能稱全面優越。
- **Block D 只證明「未證實」**：6 base、單一主終點；內插重繪在次要指標上的好處未經確認。
- **程序偏差**（`PILOT_DEVIATIONS.md`、`CONFIRM_DEVIATIONS.md`）：pilot 包含遠端路徑／ledger 相容修正；第一次 smoke 在寫 manifest 時失敗，已看過部分 token archive、未讀 M／D 結果，54 forwards 照計；Owner 授權序列化修正、bundle 重建與完整重跑，smoke phase cap 由 60 調至 108。M 輸出及 D 判決已存在後，才修正分析器接受六個 N0 baseline 鍵；M 效果分析在修正後完成，統計與判準未改。CONF2 啟動前補齊 prereg 原文與 provenance manifest，無研究定義偏差。24-base 可獨立重現的是最終 runner；第一輪 runner／輸出已覆寫，無法比較兩輪。
- **保留資訊**：CONFIRM 未生成、未讀取、未解封；但 F／H3 曾看到 `i94_fixture.py` 的保留 seed 宣告（E10）。CONF2 使用全新 seed 與生成機制。
- **確認的解讀**：H1 是唯一的主要確認假說，判定為「未重現」，不得以 H2／H3 或 scope 結果補救。H2 的弱定位增量雖 9/9 base 一致，但它是次要假說且守門未過；論文中應寫成「弱定位增量在新生成機制上重現，但伴隨 episodes 與強覆蓋代價」。
- **工程教訓**：確認管線應保存逐 view 分數，否則失敗時無法診斷；本輪 CONF2 因此無法事後拆解。

## 7. 論文定位建議

暫名：*Context Leakage in Vision-based Time-Series Anomaly Detection: An Attention Path, a Scale Channel, and Encode-Free Context Attribution*。
1. 問題與協議：固定 renderer 的 query／reference／renderer 分解（第一階段）＋成對 c/c̃ attention 路徑識別（§3.4）。
2. 兩條傷害通道：局部 halo 與 per-series 尺度膨脹（§3.2）。
3. 方法：context 歸屬式讀出——以估計遮罩排除相交的 query view（不增加 encode 或訓練；全域 encode 數與原 ViT4TS 相同，為 ZFUSE 的 1/5）；弱事件定位訊號在 DEV（探索性）與 CONF2（次要假說）方向一致，但伴隨 episodes 與強覆蓋代價。「局部證據界定的 LMP 保留」在 DEV 系列通過、新生成機制上未重現，列為未解問題（事件範圍推斷）。
4. 負結果：路徑已證實，但 DEV pilot 中影像／attention 修補未證實優於讀出路由（§3.5）。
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
| 審查 | `reviews/SOL_R1–R3_REVIEW.md`、`reviews/SOL_FINAL_REVIEW.md`（終稿意見已套用） |

## 10. 建議的下一步（需 Owner／Reviewer 決定）

1. **對生成機制穩健的事件範圍推斷**：CONF2 顯示現行遮罩邊界依賴 NUM 兩端超標而失效（recall .36）。候選方向：只用 LMP 本身的 hysteresis／多尺度邊界、或多個局部分數的聯集，再以 view exclusion 處理 halo；先在已曝光資料上 0-encode 開發，再用新 seed 確認。
2. **matched-FP 操作點分析**：CONF2 中候選的 point FAR（.007–.013）遠低於原 ViT4TS（.048），1% 正常校準門檻下的覆蓋比較並不在同一誤報水準；未來確認應同時保存逐 view 分數並報 label-aware matched-FP 診斷。
3. **真實或半合成資料**：本輪全部是合成資料；建議下一輪以合法可用的真實正常序列注入事件做半合成驗證。
4. **論文**：以「機制＋歸因＋context 歸屬讀出」為主軸撰寫；方法增量限於弱事件定位與 point FAR，並正面報告長事件覆蓋與 episodes 的代價。
