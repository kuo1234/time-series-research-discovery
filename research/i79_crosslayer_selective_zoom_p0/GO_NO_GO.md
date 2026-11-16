# GO_NO_GO — Issue #79 P0 判定

日期：2026-11-16。審查立場：獨立、懷疑。本輪 0 encode、0 GPU、0 新標籤、0 新來源。所有數值為 EXPLORATORY／POST-HOC（見 README）。本文件已依獨立紅隊審查（`audits/RED_TEAM_REVIEW.md`）修訂，處理紀錄見 §7。

## 1. 判定

**`P0_PRIOR_ART_SUBSUMED`**（對象：選擇性 Zoom 作為方法／骨架）

附帶敘述（不是另立標籤）：**跨層分歧作為 router 訊號＝`ROUTING_SIGNAL_UNTESTED`**。它在本 repo 與本次檢索中都沒有在 location 層級測過；series 層級只有中等的必要條件共變。最便宜的否證試驗是 CANDIDATE_RESCUE_PROTOCOL 的 F0（零 encode、CPU、已讀資料），**本輪未執行，需 owner 另行授權**。

- 方法層級：不建 router、不實作選擇性 fine bank、不開 GPU、不開新來源。
- 這個判定包含價值判斷：我認為即使 router 訊號成立，選擇性 Zoom 作為「方法」的增量也受結構所限（§3）。這一點可被 F0 的結果部分修正，但不會被 F0 推翻成方法新穎性。

## 2. 為何不是另外三個標籤

| 標籤 | 不選的理由 |
|---|---|
| `P0_GO_BOUNDED_PILOT` | 方法骨架已被外部先例（ViCrop、QueryDet、VLM4TS Stage 2、Lu & Zhang 2026；CS3F 為設定上的類比）與本 repo 自己的 G2-D0/P1、H4/H5、S2 佔據；G2-D0 自述 coarse top-K→重跑「本身幾乎沒有方法貢獻」（`g2/G2_D0_FEASIBILITY.md` L96）。#79 相對這些舊實驗唯一的新變因是 router 訊號，所以值得做的只有「router 訊號的否證」，那是診斷，不是方法 pilot。 |
| `P0_NO_IDENTIFIABLE_ROUTING_SIGNAL` | 需要 location 層級證據；我只有 series 層級篩檢，且它顯示深度效應與 Zoom 效應有中等正共變（同 benchmark 內 Spearman 0.35／0.32，控制 INC 後 0.32／0.23；`T2`、`T2b`）。宣告「無訊號」會超出證據。 |
| `P0_DATA_OR_BUDGET_BLOCKED` | F0 所需的逐層分數與 T60 向量依文件存在於 kuo（未驗證仍在）；計算量小。資料不是主要瓶頸。 |

## 3. 證據鏈

1. **骨架已被覆蓋（外部）**：ViCrop 2502.17422（training-free 內部訊號→裁切→重編碼→合併）、QueryDet 2103.09136（稀疏高解析＋coarse 保底）、VLM4TS 2506.06836 Stage 2（對 Stage 1 候選以較大時間尺度重繪驗證，機制不同：不是更高 px/pt、不是同一 CLIP 重算）、Lu & Zhang 2026（固定 ρ 粗篩）。PABEE 2006.04152 以層間一致性決定是否追加計算（深度方向、需訓練）。詳見 PRIOR_ART_COLLISION。
2. **骨架已被覆蓋（repo 內部，且已停止）**：G2-D0/P0/P1/FC、H4/H5、S2 都是 final 層 coarse 訊號 → 選擇性 fine。S2 的範圍要說清楚：它只測**已被 coarse 標出的 K=10 候選**是否值得細看（A3 pilot 20 條、w28），結論是 coarse 置信 AUC 0.683 但轉不成收益（只細看一半 0.430 vs 隨機一半 0.429 vs 全細看 0.523），**沒有測 coarse 漏判的救回**；#79 正好針對漏判，所以 S2 不能直接否定 #79，只能說明「選擇性細看」在已標出候選上沒有收益。
3. **唯一未被佔據的元件**：「各層 transductive robust 校準後的淺層高／深層低偏離差」作為空間 ROI 重繪 router。兩個文獻子代理與紅隊的有限檢索都標 *none found within this search*；屬訊號替換層級的弱新穎性，且有檢索盲區。
4. **Zoom 的效益幾乎由資料族決定**（ROUTER_SIGNAL_AUDIT §3.1）：Zoom 融合在 A3 98/100、A2 86/100、A4 81/100 的序列有益；在 SMAP 34/53、MSL 13/27 與小樣本 NAB 各組多數序列有害。location router 必須先勝過族群判別，而 repo 先前沒有找到 label-free 族群判別（E-HYB `E_HYB_A_RESULT.md` L30、L39；PAPER11-SCALE-P0 `PAPER11_SCALE_P0_RESULT.md` L15、L101–103）。
5. **在合成 fixture 上，router 分數本身已拿走大部分偵測增益**（ROUTER_SIGNAL_AUDIT §4，E-CAUSE CONFIRM，POST-HOC）：±8 事件層級下，Zoom 相對單次 coarse B6 只有 4 點形狀事件 EVT +0.038 [+0.012, +0.066]（及 B6 tile 在低幅尖峰 +0.048）為正；APT 全部為負；Zoom 的優勢在 exact AP（定位）。這是 fixture、reference-only 記憶的結果，不能外推到真實資料。
6. **深度訊號是否比「讀出更局部」更專一，沒有證據**（ROUTER_SIGNAL_AUDIT §3.3）：控制 INC 後，尺度差與 Zoom 增益的共變（0.445／0.323）不低於深度差（0.316／0.230）。由於共用項只能部分移除，這只用來要求 F0 必須包含尺度差對照，不作為否定證據。
7. **選擇性的可部署版本有結構缺口**（ROUTER_SIGNAL_AUDIT §2）：選擇性 bank（ρ ≤ 20% 時 Yahoo 序列全部少於 8 個選中 tile）、校準母體被選擇過、ROI 定位粒度（FWHM 20–30 點 vs 60 點 ROI）。
8. **計算節省在絕對值上很小**：fine-everywhere（1 版）只比 coarse 多約 6% 影像（25,533 vs 24,057）；ρ = 10% 選擇性為 1.115× coarse，若每序列補 16 個參考 tile 為 1.337×，dual-everywhere 2.061×；E-READ 的 encode 只佔逐序列計時總和 16.9%（`T5`、`T5b`）。

已撤回的草稿論點（紅隊指出，見 §7）：以逐序列 oracle 包絡比較「Zoom router 上限 vs DIFF／Chronos／B6 router 上限」——oracle 增益隨逐序列差異的離散度上升，不是 router 天花板，且 VUS 排序在 DEV／HOLD 間反轉；「深度共變弱於尺度共變」——比較不對等。

## 4. 最可能推翻我的情況
- series 層級的資料族效應可能掩蓋了強烈的**序列內**定位訊號：同一序列中 Zoom 只在少數 tile 有用，而 D6 恰好指向那些 tile。§3 無法排除這點，這正是 F0 的主指標（miss-pool 內序列內 tile AUROC）要測的。
- 草稿的 Zoom 視角是 final 層 T60、fine-everywhere、全 bank；E-CAUSE 顯示 B6 tile 比 FINAL tile 更強，選擇性 B6 tile 可能改變 §3 第 5 點。
- 文獻檢索未用引用圖，可能漏掉 2026 年把 VLM4TS 與局部重繪結合的工作；若漏掉的正是「跨層分歧 router」，新穎性將歸零。

## 5. Owner 決策點
1. **是否授權 F0**（零 encode、CPU、kuo、已讀資料、一次性、分鐘級）。建議：只有當「多深度訊號能否預測局部再編碼的可救回性」本身值得作為論文的診斷／機制章節時才做；若目標是方法貢獻，不建議投入（§3 第 1、2、4、8 點）。F0 授權前須先在 kuo 驗證輸入檔仍存在。
2. 若不授權：#79 以 `P0_PRIOR_ART_SUBSUMED` 收束，PR 保持 Draft 作為紀錄。
3. 不論哪一個：不動用 Microsoft Cloud Monitoring／PSM 等未開來源，不使用 G2 保留種子 7201–7220，F1 只有在 F0 的 H1 通過後才可提出。

## 6. 範圍、偏離與限制
- 未執行 benchmark、encode 或新標籤讀取；只重彙整已提交 CSV（其數值來自已讀標籤）。E-READ HOLD 不是盲測；`T60_PONLY` 與 DX-2 融合規則是先前在標籤可見下從八變體中選出的。
- 子代理偏離：TS 側文獻 CGAD 僅摘要、MADRID 僅片段、CrossAD／CAAD 等僅片段、未查官方程式碼、未用引用圖；視覺側 AWAD／TunCLIP 僅摘要、Qiu et al. 未取得、多篇舊作的層組合來自背景知識、全文為關鍵字定位閱讀；repo 稽核未連 kuo（遠端檔案存在性未驗證），上游 VLM4TS 讀出行為為二手轉述，第一次稽核因服務中斷未交付、以縮小範圍續跑完成；紅隊因 bundle 缺部分 CSV，T2 的三列與 T4 的 CI 只能核對抄寫，未能獨立重算（我在完整資料上重算過，腳本含 parity 斷言），外部文獻只做了 3 次搜尋。
- 沒有修改 PR #76–#78 或任何封存檔。

## 7. 紅隊審查處理紀錄
| 紅隊項目 | 處理 |
|---|---|
| oracle 包絡不是 router 天花板；DEV/HOLD VUS 排序反轉 | **接受**。新增 `T1b`（平均差、SD、oracle 增益），ROUTER §3.2 改寫為「不得作為判定依據」，GO 移除該論點，更正排序敘述。 |
| 深度 vs 尺度共變比較不對等（共用 −INC） | **接受**。新增 `T2b`（−INC 安慰劑、控制 INC 的 rank-partial），撤回「深度不如尺度」，只保留「無證據顯示深度更專一」。 |
| S2 引用範圍過寬 | **接受**。改述 S2 的候選範圍、w28、A3 pilot 20 條，並引用 S2 修正文件（NAB 精確天花板 +0.080）。 |
| 不應另立 `H1_ZERO_ENCODE_DIAGNOSTIC_ELIGIBLE` 標籤 | **接受**。改為 `P0_PRIOR_ART_SUBSUMED` ＋ 敘述 `ROUTING_SIGNAL_UNTESTED`，並註明含價值判斷。 |
| F0 outcome 循環（R_INC／R_UNC）、尺度不一致、條件 4 對 D6 不利、基準應為免費的 INC+B6 | **接受**。改用 miss-pool、S_c=`Z2_DEPTH_MEAN`、S_f=`Z3_MEAN`、事件歸屬 argmax tile、主指標改為序列內 tile AUROC、harmful 改描述性、移除 R_UNC、加入 R_SC、R_D6rank、R_D9、格網平移 30、Holm、合併單一主檢定。 |
| 門檻 0 無篩選力 | **接受**。加入「非 Yahoo rescuable ≥ 30，否則 `YAHOO_ONLY_SCOPE`」。 |
| 授權前驗證 kuo 檔案 | **接受**，列為 F0 第一步。 |
| 小樣本標註、牆鐘口徑、P→LMP 符號、E-HYB/SCALE-P0 行號、CS3F 降為類比、VLM4TS Stage 2 機制差異、全文禁用 normal-only | **接受並修改**。 |
| 補 VETime adaptive windows、FiSeCLIP／OOD 中間層融合等先例 | **部分接受**：列入 PRIOR_ART_COLLISION 的未驗證清單；本輪未讀全文，不作碰撞判定。 |
| 把正常斜率匹配脈衝負例的零 encode 版提前 | **不採納於 F0**：真實已讀資料沒有可 label-free 構造的「已知正常尖銳脈衝」；保留在 F1。 |
