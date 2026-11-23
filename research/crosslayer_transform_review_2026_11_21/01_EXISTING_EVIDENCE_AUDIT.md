# 01 — EXISTING_EVIDENCE_AUDIT：Frozen CLIP 跨層研究的既有證據盤點

日期：2026-11-21。審查基準：`main` @ `ce7dcf7`；PR #76 @ `ef9785b`、PR #77 @ `ef74fb0`、PR #78 @ `3a68735`、PR #80 @ `f235b9f`、PR #68 @ `d97dac5`。
本文件只引用 repo 內已提交的結果檔、Issue/PR 本文與 Reviewer 留言；每個數字後標出處。本次新做的 CLP-0 診斷另見 `clp0/CLP0_RESULT.md`。

分級：**已確認**＝有事前封存或可重算的提交結果；**機制解釋（未驗證）**＝與資料一致但未隔離；**已否決**＝事前規則判 NO-GO；
**特定配置失敗**＝只否決該固定實作，方向本身未排除。

## 1. 架構事實（Gate 0 稽核）

| 項目 | 事實 | 出處 |
|---|---|---|
| Backbone | open_clip `ViT-B-16-plus-240 / laion400m_e31`，width 896，12 blocks，patch 16，輸入 240×240、**未做 CLIP 正規化**（上游直接送 [0,1] 影像） | 上游 `clip_vision.py` L79–88、`0be0fc5`；本次本機重讀 |
| 原生 token 網格 | 15×15＝225 個 patch token；無位置編碼內插 | PR #77 `INDEPENDENT_REVIEW.md` §2 末段 |
| Final token 定義 | 最後一個 block 經 `ln_post` 的**未投影** patch token（不是論文說的 penultimate） | `ERRATA_2026-11-04_Ea_Eb.md` E-b |
| B3/B6/B9 定義 | `resblocks[L-1]` 輸出的殘差流，未經 `ln_post`；PR #76 起另有 shared-LN（套同一 `ln_post`）與 unit-LN 版本 | PR #76 `layer_probe/RESULT.md`；ERRATA E-b |
| 尺度 | 原始 token 平均範數 B3 4.93 → B6 7.60 → B9 13.08 → B12 22.34；`ln_post` 後 28.28 | PR #76 `layer_probe/RESULT.md` |
| LN 混淆大小 | B6 − B6RAW（M0、正式讀出）TARGET +0.0105 [0.005, 0.016]、GUARD −0.0006：**很小** | PR #77 `EREAD_RESULT.md` §3 |
| 時間對齊 | 240 點 × 1 px/pt；每個 token 欄涵蓋 16 點；15 欄 × 15 列；列沒有時間意義（是 y 值範圍） | AUDIT_B；E-CAUSE §4 |
| L/M/P 語義 | L/M 是 P 的確定性 3×3／2×2 空間池化（kernel 48/32 px），不是另一個 encoder 層 | 上游 `multi_scale_aggregation`；PR #76 `PROTOCOL.md` Gate 0 第 6 點 |
| 讀出 | 每欄取最高 60 列平均（不是 0.25 quantile），step 60 px 縫合、重疊平均 | ERRATA E-a |
| OEWK | 同序列其他窗口為記憶（transductive）、排除重疊窗口、k=3 | PR #68 MA-P0；Paper11-C |
| 可重用 cache | **真實資料沒有 B3/B6/B9/Final 成對 token cache**：E-READ 只留分數向量（963 MB）與逐尺度 map（550 MB）；PXD-1 的 token 已刪（`del tok`）；E-LAYER 只留縫合分數。唯一的多層 token 是 PR #76 waveform probe（100 張合成影像，kuo 上 1.05 GB）與 layer probe（4 張 A3 影像，已提交 39 MB） | PR #80 `REPO_CONTRACT_AUDIT.md` E1–E7；PR #77 AUDIT_B L108 |
| kuo 可達性 | 2026-11-21 本次嘗試 SSH 逾時；kuo 上檔案是否仍在**未驗證** | 本次 |

**結論：** 任何對真實資料跨層殘差的測試都需要新的 frozen forward（不是訓練），E-READ 一次掛 hook 前向 24,057 窗約 29 分鐘（1,752.6 s，GB10）。

## 2. 已確認的事實

| # | 事實 | 數值 | 出處 | 限定 |
|---|---|---|---|---|
| F1 | 淺層對**已知配對**擾動的反應較局部 | width 1：受影響欄反應質量 B3 0.989 vs Final 0.437 | PR #76 `waveform_probe/RESULT.md` | oracle 配對，不是異常分數；半高寬 16.00 是 token 欄格點下限，不應引用（PR #77 F8） |
| F2 | 單 patch 編輯的質量留在原 token 的比例隨深度下降 | B3 0.868、B6 0.395、B9 0.260、Final 0.212 | PR #77 §5.1 | 標籤無關探針 |
| F3 | B6 局部視角在 Yahoo A3+A4 有大幅增益，但其他族群受損 | `B6\|OEWK\|P` HOLD：TARGET **+0.160** [0.136, 0.186]、GUARD −0.066、ALL11 **−0.025** | PR #77 `EREAD_RESULT.md` §2 | TARGET 是在已讀標籤上定義（PR #78 §1 更正 2）；A1/A2 上 +0.001 [−0.028, +0.020]（更正 3） |
| F4 | B6 與 Final 分數融合是真實但小的增量 | `DUAL_MAX` ALL11 VUS **+0.009** [0.002, 0.017]；逐點 AP ALL11 −0.007 [−0.015, +0.001] | 同上 | 融合規則與上一輪 DX-2 相同，不是新方法；GUARD 閘門餘裕 0.002 |
| F5 | B6 增益需要「B6 特徵」與「僅 P 尺度」兩者，大致可加 | 還原 B6→Final +0.091；P→LMP +0.091（HOLD TARGET） | 同上 | — |
| F6 | 末段注意力手術無效 | ID1 −0.012、ID3 −0.028（TARGET）；ID12（無任何注意力）TARGET +0.079、GUARD −0.155 | PR #77 §5.1 | 局部性主要在 block 4–6 之間流失 |
| F7 | 讀出算子不是瓶頸 | 列最大值 −0.005；重疊最小值 +0.004（GUARD −0.052） | 同上 | — |
| F8 | 點異常增益主因是 patch 有效時間跨度（16→4 點/token），不是像素密度 | 跨度 +0.450 [0.429, 0.472]；密度 −0.012 | PR #78 §3.2 | 合成 fixture；Reviewer：U−C 混入畫布占用與位置編碼，降級為「非純因果」 |
| F9 | 深度（B6）與跨度是可疊加的獨立因子 | B6−Final：標準窗 +0.069、tile +0.106 | PR #78 §3.6 | 同上 |
| F10 | 簡單數值方法在大多數事件類型勝過 ViT 候選 | 14 類中 10 類被數值 kNN 取代、3 類無法區分，只有 REV4（精確 AP）未取代 | PR #78 §3.7 | 數值對照為逐類別事後挑最佳 |
| F11 | Yahoo TARGET 上 DIFF/Chronos 遠勝所有 CLIP 臂 | HOLD TARGET：DIFF 0.803、Chronos 0.815、最佳 CLIP 0.533 | PR #77 §2 | 現行 ⊕ DIFF 在 ALL11 為負（路由問題） |
| F12 | 跨層分歧不能定位可救回事件 | R_D6 序列內 AUROC 0.455，R_RAND 0.509；R_B6 0.965、R_SC 0.974 | PR #80 `F0_RESULT.md` | YAHOO_ONLY_SCOPE；回溯 oracle 診斷 |
| F13 | OEWK 的增量來自標準成分 | OEWK−FIXED +0.0681；R0 原型→逐窗 +0.0323、R2 排除重疊 +0.0295 | PR #68 MA-P0 | — |
| F14 | 逐序列 token 置中（C）的效果依族群反向 | M-G1：NAB +0.081、A3 −0.031；Paper11-C：(OEWK+C)−OEWK P1 +0.0174 [−0.0037, +0.0408] INCONCLUSIVE，Yahoo A1–A4 HARM | PR #66 | 與本次 CLP-0 的 Fc 事後觀察相關（見 §5） |
| F15 | E-CTX：注意力造成長距離 token 漂移，但未增加 patch 層級誤報 | E1 Δ_feat 0.0421、E2 ΔFAR −0.0010 | `E_CTX_RESULT.md` | 觀察 4 的「B6 較局部」受 LN 混淆（E-b），後由 F3/F6 部分釐清 |

## 3. 尚未驗證的機制解釋

| 解釋 | 目前證據 | 缺口 |
|---|---|---|
| 「深層注意力把局部資訊混掉，所以 Final 少了局部證據」 | F2 支持「反應被擴散」；但 CLP-0 Q1 顯示同位置 Final 可線性重建 B6 置中變異的 84%（合成 fixture） | 「擴散」不等於「不可解碼」。真實資料上的可解碼性未量測 |
| 「B6 的 Yahoo 增益是局部異常辨識力」 | F3 是 VUS 增益；AP 增益只有 +0.031（TARGET） | 可能是 token 跨度/分數定位效應，不是辨識力（PR #78 §3.5：容忍指標下高幅尖峰增益接近 0） |
| 「跨層差異含有單層沒有的異常資訊」 | 無直接證據。G1A 的 4-D 合成 NCE 沒有勝過 joint kNN 與 MLP predictor | 對確定性 backbone，後層是前層的函數；新增的只能是「可分性」，不是「資訊量」（見 03 §0） |
| 「Final 的長期上下文 + B6 的局部細節互補」 | F4 的 +0.009 一致；PR #77 Addendum B：兩個局部視角大致冗餘 | 互補的來源（尺度、深度、或分數校準）未拆開 |

## 4. 已否決（事前規則或 Reviewer 接受的 NO-GO）

| 方法 | 判定 | 出處 | 不可以怎樣重複 |
|---|---|---|---|
| E-LAYER：B6 直接取代 Final（M0、LMP） | `STAGE_B_HARM`，B6 NO-GO | PR #55 | 只換層＋M0＋LMP |
| G1A：joint-vs-shuffled NCE 相容性分數（含 ridge/MLP predictor 對照） | `NO_DEMONSTRATED_INCREMENT_OVER_STANDARD_JOINT_MODELS`（NCE−joint kNN +0.007 < +0.02；NCE−MLP −0.0016） | PR #76 `G1A_RESULT.md` | 再調 NCE、換 critic 架構 |
| G2：遮蔽情境 B3 逐點評分器 | `ACCEPT_G2_NO_GO`（AP 0.057 < 所有對照） | PR #76 Reviewer 第三輪 | 換 k8、mask fill、LN、取負號 |
| 末段注意力手術（恆等/self-self） | NO-GO | PR #77 §4 #5 | — |
| 讀出算子（列最大、重疊最小、ink 權重） | NO-GO | PR #77 §4 #6 | — |
| 移除渲染邊框 | `FRAME_NO_GO` | PR #77 E-FRAME | — |
| 現行 ⊕ DIFF／Chronos 無路由混合 | NO-GO | PR #77 §4 #8；E-HYB | — |
| tile + B6 + P 候選臂作為新方法 | `NOVELTY_INSUFFICIENT_NO_GO` | PR #78 | 換倍率、換 tile 長度 |
| 跨層分歧 router（#79 selective zoom） | `F0_H1_FAIL / NO_CROSSLAYER_ROUTING_ADVANTAGE`，方法線 STOP | PR #80 F0 | 換分歧定義、換門檻 |
| Memory 聚合延伸（MA-P0） | `MEMORY_AGGREGATION_EXTENSION_STOP` | PR #68 Reviewer 第十三輪 | — |
| PPM/PXE、CPD | NO-GO（已封存） | PR #62、#64 | — |

## 5. 已做／部分做／未做 對照（針對本次任務的四個候選）

| 候選元件 | 狀態 | 已有的最近實驗 | 本次新增 |
|---|---|---|---|
| 跨層線性/MLP 預測殘差（A 的核心） | **部分做過** | G1A 的 `Ridge predictor`、`MLP predictor` 臂：4-D 合成特徵（不是 CLIP token），linear relation AUROC 0.988、nonlinear 0.975（MLP） | **CLP-0**：真實 CLIP token（合成波形），Ridge(Final→B6)；`MECHANISM_NOT_IDENTIFIABLE`（D3） |
| 跨層殘差的逐位置記憶 kNN | **未做** | — | CLP-0 Q3 以 reference-only 同位置 kNN 近似；正式 OEWK 未做 |
| Shared/Private 分解（B） | **未做（但代數上等同 A 的線性版）** | M-G1 的 whitening/centering 是同層幾何變換，不是跨層 | CLP-0 的 PCA_res 與 RP 是 B 的容量配對對照 |
| KAN 作 g（C） | **未做** | — | 文獻：無支持理由（見 02） |
| 窗內 15 欄序列模型（D） | **未做** | G2 用的是遮蔽情境檢索，不是序列模型；E-CTX 量過欄間漂移 | 文獻：無支持理由（見 02） |
| 多層分數融合 | **已做** | E-READ DUAL_MAX、Addendum B Z3_MEAN | 不可再做 |
| 跨層分歧作為分數或 router | **已做** | #79 F0 | 不可再做 |
| 逐位置/逐序列置中 | **已做（真實資料）** | M-G1、Paper11-C（INCONCLUSIVE，族群相依） | CLP-0 中 Fc 是事後最強短事件臂，與 F14 呼應 |

## 6. 不能重複的清單（本次所有候選都必須避開）

1. 任何「B6 取代 Final」或「B3/B6/Final 分數加權/取 max/取 mean」→ E-LAYER、E-READ、DX-2 已做。
2. 任何「跨層分歧 = 異常分數」或「跨層分歧 = 路由」→ #79 F0 已否決。
3. 任何 NCE／密度比相容性分數 → G1A 已否決。
4. 任何遮蔽情境檢索 → G2 已否決。
5. 在 PR #78 fixture 上重新掃 tile 倍率、跨度 → E-CAUSE 已做。
6. 用 Yahoo A3/A4、NAB、NASA、SMD、TELCO、MSL_P-10、UCR、WSD 作「確認」→ 全部已暴露（PR #77 F11）。
7. 動用保留種子 G2 7201–7220、F1 8301–8310/8401–8410。

## 7. 仍可進一步研究的部分

1. **真實資料上的跨層可解碼性帳目**（R² 與殘差可分性的分離）：從未在真實 CLIP token 上量過；需要 frozen forward，見 05 的 CLP-1。
2. **中長形狀事件（16–64 點）上的殘差**：CLP-0 事後觀察（AUROC 對 B6 家族 +0.035/+0.038）。這是假說，而且與 E-CAUSE R_MID/R_LONG 上 B6 視角已優於現行的結果混在一起，需要先排除「只是 B6」。
3. **E-READ 帳目寫成論文分析章**（Reviewer 已接受為 scoped diagnostic）。
