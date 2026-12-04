# SOL_FINAL｜Stage 2 終稿獨立審查（`74aca72`）

## 摘要
- 24-base 合成 DEV 主臂 22/22；CONF2 唯一主要假說 H1 為 20/22、未重現。兩項判決與來源一致。
- Block M 三項門檻均通過；結論限於 36 個 DEV S 條件的成對 `key_block`。72% 是平均 token 差距的縮減比例；位移對照也有分數效應，層段／CLS 結果只作描述。
- Block D 兩臂未證實 WS 弱定位增量；內插在該主終點符合 ±.02 等效界，且次要 episodes／VUS 有利。兩份摘要不宜寫成修補無效或不必要。
- View exclusion 的弱 AP 訊號在 CONF2 再現，但 H2 整體不支持（2/4）；H3 支持（3/3）亦屬次要，且比較的是無 view exclusion 的主臂。
- 數值須更正：DEV inner64 為 21 正／0 負；CONF2 N1 遮罩在觸發時平均 6 點；CONF2 共 243 條件；NUM 融合族的 episodes 並非都高出 10 倍。
- 補明 CONF2 未做 matched-FP、未保存逐 view 分數、contextual 未測，以及 pilot 的重跑授權、額度調整與事後分析器修正時點。

下文 `整合報告` 指 [`STAGE2_REPORT.md`](../STAGE2_REPORT.md)，`README` 指[主 README](../../README.md) §12；行號均為 `74aca72`。核對已保存的逐條件／配對／判決表與執行紀錄。

## 一、數值或分母與來源不符

| 位置 | 報告值 | 來源值 | 建議替換文字 |
|---|---|---|---|
| 整合報告 L15 | `+.102、+.239、+.022，24/0 base` 未分指標 | [24-base 配對表 L1007–L1011](../agents/S2B_routing/followup2/part_b/paired_deltas.csv#L1007)：強覆蓋 24/0、SHIFT128 inner64 **21/0**、VUS-PR 24/0；整合報告 L59 已正確分列。 | 「WS 強覆蓋 +.102（24 正／0 負）、SHIFT128 inner64 +.239（21／0）、VUS-PR +.022（24／0）。」 |
| 整合報告 L96、README L412 | pilot 弱 AP `+.046` | [D 配對表 L582](../pilot_results/D_decision_v1p/paired_deltas.csv#L582) 的 `D_NONE − D_VIEWEX` 為 `−0.0454998101`；反向宜寫 `+.0455`，避免用四位小數再捨入。 | 「六個 pilot DEV base 上，`D_VIEWEX − D_NONE` 的 WS weak local AP 為 +.0455 [+.0154,+.0839]（5 正／1 負，探索性）。」 |
| 整合報告 L101 | 9 base、`27 條件`，未標分母 | [CONF2 預先登記 L7–L9](../PREREG_CONFIRM.md#L7)、[結果 L4](../confirm_results/CONFIRM_RESULTS.md#L4)：27 **條件／base**，全批 **243**。 | 「9 個新 base，每 base 27 條件（24 核心＋3 描述性 scope），共 243 條件、5,103 forwards。」 |
| 整合報告 L116 | N1 `3/9` 觸發，「每次約 2 點」 | [CONF2 JSON L193834–L193841](../confirm_results/CONFIRM_RESULTS.json#L193834) 的 2.0 含六個零；三筆非空是 [7](../confirm_results/CONFIRM_RESULTS.json#L185112)、[4](../confirm_results/CONFIRM_RESULTS.json#L186084)、[7](../confirm_results/CONFIRM_RESULTS.json#L191916) 點。BEN_LVL 另有 1/9 gate 觸發，沒有成形遮罩。 | 「N1 有 3/9 形成遮罩，分別 7、4、7 點（觸發者平均 6 點；全組平均 2 點）。BEN_LVL 有 1/9 觸發 gate，0/9 形成遮罩。」 |
| 整合報告 L128、L130 | `SCALE_SAFE_ONLY` episodes `+.37`；「所有 NUM 融合族約為原 ViT4TS 的 10 倍以上」 | [24-base 次要判準 L6–L7、L28–L29](../agents/S2B_routing/followup2/part_b/secondary_decisions_erratum2.csv#L6)：單獨使用是 `+.37616`；`+.37375` 是另加 preserve 臂。[CONF2 絕對表 L534、L594、L614、L634、L654](../confirm_results/absolute_metric_summary.csv#L534)：BASE_LMP `.15432`，主臂／ZFUSE_NUM `.73945`（4.8 倍）、PRESERVE_VIEWEX `.93879`（6.1 倍）、SCALE_SAFE_VIEWEX `.50154`（3.3 倍）。 | L128：「24-base DEV 上，`SCALE_SAFE_ONLY` 的 WS FAR +.0423、episodes +.376/1k，相對 `ZFUSE_NUM`。」L130：「在 CONF2 的 WS 1% 正常校準操作點，表列 NUM 融合臂的 point FAR 低於 BASE_LMP，但 episodes 約為其 3.3–6.1 倍；倍數隨資料與方法而變。」 |

## 二、超出證據的結論

### 1. Block M：差距縮減、空間對照與層級歸因（整合報告 L12、L21、L63–L77、L136、L139、L154–L155；README L410、L414）

[`PREREG_V1P.md` L25–L49](../PREREG_V1P.md#L25)、[M 判決 CSV](../pilot_results/M_analysis_v1p/m_decision_table.csv) 與 [pilot 結果 L14–L35](../pilot_results/PILOT_V1P_RESULTS.md#L14)：ρ 量的是 `1 − Δ_arm/Δ_FINAL`，Δ 是像素不變 token 的 `1−cos` 距離，非回復 token 的比例。R 量的是固定 `ref=c` 的 H1 區 LMP 配對效應縮減。DISP 不是「無效」：ρ=−.0678（95% CI [−.1198,−.0325]），R=.2645；空間特異判準是 **137 個可放置 view 上的同子集比較**，不能拿整體 `.718 − (−.068)` 解讀 `.957`。CLS 開放與層段介入均只作描述，不能定位自然傳遞在哪一層／head，或估計 CLS 的獨立貢獻。K 由真實 c/c̃ 的 raster 差界定，是 oracle footprint。

**替換（兩份摘要及機制主張）：**「在六個已曝光的合成 DEV base、36 個 S 條件（SPIKE4／SHIFT128）中，以 oracle raster footprint 對 c/c̃ 成對施作全 12 層 `key_block`，像素不變 token 的平均餘弦距離縮減 71.8%（95% CI [70.1%,73.6%]），固定 reference 的 H1 LMP 配對效應縮減 86.0% [84.6%,87.4%]。在 137 個可放置 view 上，事件位置阻擋的 token 距離縮減大於位移對照（Δρ=.957 [.900,1.032]）。三項預先判準均通過，支持本設定中經由 attention 傳遞的路徑。」**L77 替換：**「前、後半段單獨阻擋及 CLS 開放時的 ρ 分別為 .339、.250、.698，屬介入敏感度描述；未定位自然傳遞的層、head 或 CLS 貢獻。」

### 2. Block D：「未證實」被寫成修補沒有用途（整合報告 L16、L40、L82、L96–L97、L134、L139、L158；README L411）

[Pilot 結果 L37–L53](../pilot_results/PILOT_V1P_RESULTS.md#L37)、[Holm 表](../pilot_results/D_decision_v1p/holm_primary.csv) 與 [D 配對表 L360–L368](../pilot_results/D_decision_v1p/paired_deltas.csv#L360) 支持特定比較：同一遮罩／融合族下，兩臂未證實相對 `D_VIEWEX` 的主終點正增量。內插的等效結論基於另行檢查的 **90% CI**；不能以主判定表的區間代替。內插在合法 LOBO 操作點的 episodes 與 VUS 有探索性優勢。兩臂均未觸發條件式 sham。分數結果並未辨識「softmax 重新正規化」是否造成弱定位下降。

**替換：**「六個 DEV base 的 Block D 中，針對 WS weak local AP，`D_INTERP`（−.0054；90% CI 落在 ±.02 內）與 `D_KB`（−.0584）均未證實優於 `D_VIEWEX`；兩臂無預設安全失敗，未觸發條件式 sham。內插在次要指標的 VUS +.0128、episodes −.309/1k 只作探索性報告。`D_KB` 的弱定位下降原因未作機制分離。」

### 3. View exclusion、H2／H3 與確認用語（整合報告 L17–L21、L117–L120、L145、L157、L184；README L412、L414）

[`PREREG_CONFIRM.md` L14–L25](../PREREG_CONFIRM.md#L14)、[H2/H3 判決 L101–L117](../confirm_results/CONFIRM_RESULTS.md#L101)：H2 是相對 **stitched-only** 的次要比較；弱 AP 9/9 改善，但 FAR 是 8/9 下降、1/9 上升。pilot 的同臂 FAR 差為 −.00550 [−.01152,+.00012]（反向讀 [D 配對表 L573](../pilot_results/D_decision_v1p/paired_deltas.csv#L573)），不足以稱兩批均已確立 FAR 改善。`D_VIEWEX` 排除的是與**估計遮罩 ±16** 相交的 query views，沒有剩餘 view 時用 NUM fallback（[評分契約 L53–L65](../PREREG_V1P.md#L53)）；它不知哪些 view 真含事件，也不是對 Block M attention 路徑的第二次介入。次要 H3 的 3/3 屬 **未加 view exclusion 的主候選 vs BASE_LMP**，VUS 增量不可歸給 view exclusion；L157 的成本也只宜說新增 encode／全域 encode 數，不等於實測端到端成本。

**替換（含 README L412、L414）：**「以估計遮罩排除相交 query views，並在無存活 view 的可及點使用 NUM fallback，不增加 encode 或訓練。在六個 pilot DEV base 上，WS weak AP 探索性增加 +.0455；CONF2 次要 H2 的同一對比為 +.102 [+.052,+.156]（9/9），WS point FAR −.006，但 WS episodes 與 S-only 強覆蓋未過守門，H2 整體不支持（2/4）。另一次要比較 H3 中，無 view exclusion 的主臂相對 BASE_LMP 通過 weak AP、VUS-PR、point FAR 三項，並有覆蓋與 episodes 代價。唯一主要確認 H1 未重現。」

### 4. 長事件覆蓋：DEV 容差、CONF2 遮罩診斷與失敗原因（整合報告 L15、L18、L30、L59–L61、L115–L120、L157、L181；README L413）

DEV 22/22 代表聯合判準通過；同成本的 WS FAR **增加** +.00215 [+.00128,+.00313]，在容差內但有代價；weak AP 的 CI 下界 `−.00004545`，也不宜以 `−.000` 掩蓋跨零。[DEV 配對表 L1004–L1013](../agents/S2B_routing/followup2/part_b/paired_deltas.csv#L1004)、[DEV scope 表 L56–L64](../agents/S2B_routing/followup2/S2B_FOLLOWUP2.md#L56) 同樣不支持「無損」。CONF2 的兩項 WS 覆蓋差未達最小增量，仍為正；「其餘 6 個 base 逐值相同」的直接證據只及這兩個 **base 平均指標的配對差為零**（[結果 L25–L26](../confirm_results/CONFIRM_RESULTS.md#L25)）。遮罩低 recall 是診斷線索，不是已隔離的失敗原因。實作取每個 LMP 超標段內的首末 NUM 超標點，中間可低於門檻，一個超標點也可成形；不要求真事件兩端都超標（[`trim_lmp_runs` L78–L96](../../agents/H3_headroom/analyze_local_boundary.py#L78)）。

**替換：**「主臂相對 `ZFUSE_NUM` 在 24 個未用於本輪選臂的合成 DEV base 上通過 22/22；覆蓋與 VUS 改善，WS FAR 小幅上升但在預設容差內，weak AP 差的 CI 跨零。描述性 DEV scope 的 AP 差接近零，覆蓋增加，FAR 亦略增。CONF2 為 20/22：WS inner64 +.045、強覆蓋 +.019，兩項各有 3/9 base 為正、6/9 為零，均未達預定最小增量。遮罩以 LMP 超標段內的首末 NUM 超標點定邊界，S 條件 event±8 recall=.361；短遮罩是覆蓋增益偏小的可能解釋，未以替代邊界介入確認。CONF2 同時更換過程族並隨機化事件位置，跨批差異不能單獨歸因於過程族。」

### 5. Halo 尺度與 oracle 參照（整合報告 L13–L14、L52–L54、L139、L156；README L414）

[Followup1 L38–L64、L191–L201](../agents/S2B_routing/followup1/S2B_FOLLOWUP1.md#L38) 的分母是 gold 遮罩外換成 c̃ 的混合 LMP，而非已知「只去 halo」的同一序列；17–22% 是 **S-only** 的兩個覆蓋指標、特定 2×2 的描述性分解。Stage 1 的 `+.132` 是 `FZ_TRIM_TILE − ZFUSE`（[審查 L17](../REVIEW_PR104_2026-12-03.md#L17)）；[`ZFUSE_NUM − ZFUSE` 的 WS VUS 約 +.112](../agents/S2B_routing/v2/metric_summary.csv#L1875) 是同尺度基線參照下的相近量級，不能用來分解所有 oracle 增益。L54 的比較對象是指定的 `SCALE_SAFE_VIEWEX_DET_TRIM_NUM`，證據未選出通用的「最佳」路由。

**替換：**「六個 DEV base 的 gold-mask score-splice 診斷中，原始 LMP 相對遮罩外換入 c̃ 的 LMP，scaled-MAD 中位比為 S 1.657、WS 1.539；特定 2×2 中，NUM 分支的 S-only 尺度重算占強覆蓋／inner64 差的 17%／22%，支持尺度通道的解釋。`ZFUSE_NUM` 相對 `ZFUSE` 的 WS VUS +.112，接近 Stage 1 特定 oracle-assisted 修補的 +.132，但覆蓋取捨仍在。同遮罩 c̃ splice 相對指定的 SCALE_SAFE view-exclusion 路由，VUS +.002 [−.017,+.019]、weak AP +.021。」

### 6. BoundarySupport 的比較（整合報告 L135；README L409）

「幾乎就是第一階段 H2」遺漏 [Stage 1 勘誤 E2](../ERRATA_STAGE1.md#L14) 的 donor、真實標籤與 renderer 差異；[S2D 原報告 L33、L47–L58](../agents/S2D_lit/S2D_LITERATURE_REPORT.md#L33) 支持方法相關性，沒有重現其效果。

**替換：**「BoundarySupport 是相近的影像 normal-memory 先例。第一階段 H2 使用同 base 的異條件 donor 與真實 type／position，renderer 亦不同，只作機制對照。Block M 的 pixel-preserved token 結果限於本 ViT4TS 實驗。」

## 三、重要遺漏與限制

### 7. CONF2 的固定操作點、保存內容與未測範圍（整合報告 L22、L119–L121、L144–L150、L182；README L413–L415）

[CONF2 結果 L14–L20、L1249–L1261](../confirm_results/CONFIRM_RESULTS.md#L14) 保留衍生指標、遮罩診斷及 provenance；缺逐 view 分數／token 陣列限制的是不重編即可做的 view 層級事後拆解，現有遮罩診斷仍可用。L182 提到未來做 matched-FP，卻未在結果限制明說 **CONF2 未做**。主臂和 BASE_LMP 的 WS 實測 FAR 為 .01348 vs .04816，因此覆蓋／episodes 取捨是在各臂的正常校準操作點觀察到的，不能推成同一實測 FAR 下的代價。DEV 並非未做：[pilot 的 held-label matched-FP 表](../pilot_results/D_score_v1p/matched_fp_summary.csv#L62) 中，內插與 view exclusion 的 FAR 約 .01966/.01968，episodes 1.360/1.418，差距比合法 LOBO 操作點的 −.309 小；僅為診斷。CONF2 的 scope 只有 W-only BUMP16／VAR64／FREQ96（[預先登記 L9、L24](../PREREG_CONFIRM.md#L9)）；contextual 未測，BEN 不等同 contextual 異常。

**替換（整合報告限制及 README §12 補一句）：**「CONF2 未做 matched-FP。覆蓋與 episodes 比較採各臂的 outer-LOBO 1% 正常校準門檻，WS 實測 FAR 不相同（主臂 .0135，BASE_LMP .0482）。保存了指標、遮罩診斷與執行雜湊，未保留可供事後拆解的逐 view 分數或 token 陣列。BUMP16／VAR64／FREQ96 僅作 W-only 描述；contextual 異常及多事件邊界未測，沒有真實或半合成驗證。DEV 的 held-label matched-FP 另表為診斷。」

### 8. 偏差與重跑的揭露不完整（整合報告 L58–L59、L143、L147；README L415）

L147 已列三類 pilot 工程偏差；仍缺首次 smoke 已看過部分 token archive、Owner 授權重跑與 **60→108** phase cap／bundle 重建，以及 M 鍵白名單修正時 M 原始輸出和 D 判決已存在（[pilot 偏差 L11–L36](../PILOT_DEVIATIONS.md#L11)）。CONF2 的 prereg 原文部署與開跑前 manifest 補強有[工程紀錄 L3–L5](../CONFIRM_DEVIATIONS.md#L3)，可一併連結。24-base 最終 runner 的 1,272 雜湊已重現，但第一次 runner／完整輸出被覆寫，不能稽核兩次差異（[Followup2 勘誤 L95–L103](../agents/S2B_routing/followup2/S2B_FOLLOWUP2.md#L95)）。

**替換：**「Pilot 包含遠端路徑／ledger 相容修正；第一次 smoke 在寫 manifest 時失敗，已看過部分 token archive、未讀 M／D 結果，54 forwards 照計。Owner 隨後授權序列化修正、bundle 重建與完整重跑，smoke phase cap 由 60 調至 108。M 輸出及 D 判決已存在後，才修正分析器接受六個 N0 baseline 鍵；M 效果分析在修正後完成，統計與判準未改。CONF2 啟動前補齊原 prereg 與 provenance manifest，無研究定義偏差。24-base 可獨立重現的是最終 runner；第一輪 runner／完整輸出已覆寫，無法比較兩輪。」README 用量句可加：「含第一次失敗的 smoke；重跑與額度調整見 [`PILOT_DEVIATIONS.md`](../PILOT_DEVIATIONS.md)。本輪 CONF2 與未使用的 Stage 1 CONFIRM 保留集為不同資料。」
