# S5_HIST｜ViT4TS 歷史證據綜整與可否證研究問題

日期：2026-12-08  
範圍：重新檢視 R1–R6 與 Stage 1–4 的主要正、負及待定結果；提出機制問題與後續最小檢驗。  
交付：本報告、逐列矩陣 `S5_HIST_EXPERIMENT_MATRIX.csv`、產生矩陣的唯讀腳本 `build_s5_hist_inventory.py`。

## 摘要

- **【事實】沒有已檢視的單一改動，在異常時間尺度、資料族與合法操作點上全面優於 ViT4TS／強數值基線。** R1–R6 與 Stage 1–3 主要先在合成或已曝光資料上找到局部現象；Stage 4 的真實開發資料顯示 PCW 對 UCR-linked 有大幅排序增益（DEV-A +.226），對多事件序列則有害（−.085），外部 INCART／MCM 預登記主假說未通過。
- **【事實】context 兼具長事件辨識價值與共窗位置污染風險。** 固定 renderer 的合成反事實分解中，query-side 分量為 +6.41 N0-IQR；attention key-block 減少像素不變 token 位移 71.8%。兩者支持受限的路徑機制，卻沒有證明一個已可部署的 context 修補，也沒有真實資料的 halo 效益證據。
- **【推論】目前最重要的失效不是一種「異常分數不夠好」，而是至少四層互相混淆：時間支援、跨位置 context 歸屬、自參照／近鄰組成、以及校準與告警工作點。** 壓制其中一層可能同時刪除長事件或弱事件證據；同一 VUS/AP 增量也可能對應較差 recall、coverage 或 false episodes。
- **【事實】已有訓練結果不支持「所有可訓練法無效」：** normal-only refinement decoder 有 anomaly erasure；合成監督 P3 adapter 在真實 DEV-A 整體 ΔVUS +.0062、CI 跨零；跨序列 InfoNCE 投影在 DEV-B 整體落後 PCW。這些否定的是特定目標、資料契約與實作，沒有測試 event attribution 式 PEFT/LoRA。
- **【假說】值得繼續的方向是讓局部證據決定 context 的歸屬，並分開測量「跨位置洩漏」與「局部時間支援不足」；次要機制問題是重複異常如何改變近鄰與 covariance、PCW 效果是否由事件形態／長度調節、以及乾淨前綴是否真能提供獨立參照。** 這些都是待測主張，不是本報告的新實驗結果。
- 本輪**未新增 encode、訓練、模型評分或統計重算**。S4_ROBUST、S4_CALIB、S4_MUSC、S4_INTERNAL、E22 與 S4_BENCH 的本地材料仍有明確待定狀態；不拿 interim 或 pilot 代替正式結論。

## 1. 範圍、證據等級與資料契約

### 1.1 工作範圍

**【事實】** Stage 4 歷史索引有 103 列：O1 54、MM_E 26、Stage2 23。交付 CSV 保留這 103 列原始索引資料，另加 63 列跨階段重點與待測方案摘要，合計 166 列。新增摘要列以 `R*`、`S*` 或 `TRAIN-*` 開頭；它們是便於比較的整理列，來源索引原列仍可由 `HIST-*` ID 追查。某些摘要列刻意綜合同一研究族的多臂結果，已在名稱或 audit note 標為綜合，不取代原始列。

**【事實】** Stage 1 原始目錄在目前資料樹未見；相關結論依根 README、Stage 2 勘誤、Stage 1 歷史實驗紀錄與審查交叉還原。這降低了原始脈絡可直接逐檔重查的程度，但不妨礙依既有可追溯結果做本次限縮整理。

本輪只讀既有材料，沒有修改 Stage 1–4 來源檔。本機 `S4_BENCH` 報告／runner 有既存工作樹變更；未覆寫或整理它們。遵守 Stage 5 brief：不寫入本工作區、不解封 Stage 1 CONFIRM、不新 encode、不訓練。

### 1.2 證據等級

此處的等級衡量「對列明問題的證據直接程度」，**不代表正面結果排名**：

- **P0｜沒有結果**：尚未執行、結果未同步，或只有設計／預登記。不可解讀成正或負。
- **P1｜在限定協定內有可判讀結果**：預登記對比、直接介入、或有明確 paired CI；結論只對該資料、估計量及操作點成立。P1 可以是負結果。
- **P2｜探索／敏感度／pilot／事後關聯／interim**：可提供線索或否定具體實作，但不能升格為新確認或因果結論。

【事實】原始索引的狀態分布為：`CONFIRMED_WITHIN_SCOPE` 9、`REPRODUCTION` 5、`NEGATIVE_STOP` 20、`HARM` 6、`EXPLORATORY` 28、`INCONCLUSIVE` 8、`AUDIT_ONLY` 20、`NOT_RUN` 7。不同研究的 CI 可能以 base、source group、序列或資料族為單位；CSV 保留原指標與 cluster unit，不跨研究合併平均。

### 1.3 資料來源不能以「真實／合成」二分

Stage 4 provenance 稽核指出 UCR 與 TSB-AD-U 有 45 個跨表來源連通群、共 238 條序列相連；不能把兩套清單當成獨立來源數。標註型態亦不等於自然異常來源。

| 資料 | 本綜整採用的保守說法 |
|---|---|
| Yahoo A3/A4 | **合成異常 benchmark**；不能稱自然感測器異常。A1 與 A2–A4 的來源類型也不同。 |
| UCR Anomaly Archive | 真實／人工修改／來源未明混合；整體多數異常據原始來源為人工構造，但不能替每個序列判真偽。 |
| TSB-AD-U | 混合來源 benchmark；原生 timestamp、cadence 和逐序列標籤語意不全，需依來源 manifest 分層。 |
| NAB | 同時含 artificialWithAnomaly 與 realAdExchange 等子集；不能用一個「NAB 真實」標籤概括。 |
| CONF2、Stage 1–2 fixtures | 合成機制資料；適合隔離機制，不是自然異常泛化證據。 |
| CONF3_SEMI | 真實正常背景加合成事件；屬半合成檢驗，不是真實異常標籤確認。 |
| INCART | 真實 ECG 訊號，正類由臨床 beat annotation／研究規則轉換而來；不等同原生點異常標籤。 |
| MCM | 真實運維 KPI／專家標註，但僅排序評估，且來源數有限。 |

【事實】Stage 5 brief 規定：DEV-A 可供訓練與 group-wise 選擇；DEV-B 已曝光，且 4 個 PROTO groups 曾進入選模，只能做一次性開發檢驗；INCART、MCM 已解封，不能再當新確認；Stage 1 CONFIRM 仍封存。任何方法效益的確認仍需 S5_DATA 準備來源互斥、未曝光資料。

## 2. R1–R6 與 Stage 1–4 證據地圖

### 2.1 R1–R6：保留現象，收窄方法主張

| 路線 | 【事實】已觀察結果 | 【推論】目前可接受的結論／邊界 |
|---|---|---|
| **R1 時間精緻化** | E-CAUSE 在合成控制中，zoom-tile 對高幅 1–4 點事件 point AP +.450（30/30 base 同向）；單純縮窗 −.134，固定跨度的像素密度控制無增益。A3 上 w28 對 w240 raw AP +.2451，但 NAB Art／AdEx 分別 −.0984／−.1633；長事件 NAB 的 LMP VUS .453、P-only .400、tile .275。正常資料訓練的 JSTU decoder 出現異常 erasure；AUG-JSTU 在 A3/A4/NAB 的 VUS 增量為 +.102、+.026、−.010。 | 時間支援可能限制短事件定位，但畫布、memory、視窗數與成本常與 span 同變。短尺度結果不能外推為全域改短窗；normal reconstruction 亦可能把未見異常拉回正常 token。 |
| **R2 頻率／adapter** | #99 P3 R4@.75 在同生成器新 seed 的 FREQ/FREQX VUS +.157/+.155；WS weak-local AP Δ −.022，95% CI [−.066,+.019]，安全界未過，事件外 FAR 4.1%→7.1%。P3 真實 DEV-A transfer 的 LMP VUS Δ +.0062 [−.0069,+.0187]，UCR top-1 Δ −.0556 [−.1667,0]。 | 保留「特定頻率異常可能有增量」為假說；停止把合成排序增益稱為真實頻率異常或安全替代。DEV-A 整體 transfer 未支持，不等於排除所有訓練式 adapter。 |
| **R3 尺度／遮蔽** | 30 個合成 base 的 oracle scale 對 SPIKE4／REV16 可回復約 98%／90% 弱異常損失；robust quantile 只在部分合成格改善。 | 支持全序列正規化可能造成特定尺度損失，不支持自然資料 preprocessing 改進；renderer 的全域壓縮與 query halo 方向相反，不能混為一因。 |
| **R4 記憶／context** | 6 個已曝光合成 base 的 XTYPE-P context donor 使 H1 halo 降 0.465 N0-IQR（6/6），但 weak recall −.042、SHIFT128 中心 coverage −.141；非完整 BoundarySupport 復現。 | 參照內容會改變局部分數，但目前介入可能以丟棄長事件證據換 halo 改善，也未有自然資料效益。 |
| **R5 重疊 patch** | stride 8/4 合成 weak AP 約 +.009/−.003、weak recall 約 +.032/+ .033、VUS 約 +.011/+ .009。沒有 A3/A4/NAB 真實資料結果。 | 小幅效果與 position interpolation、token 數、coverage 同時改變；不足以聲稱「更密 token 就有更高時間解析度」。 |
| **R6 phase／校準** | normal-only synthetic phase 差異在 stitch 後大致抵消，邊緣結果受單一 regime-switch generator 主導。R6B scalar `τ(c)` 在 18 組臂／α／estimand 全為 `NOT_IDENTIFIED`。 | phase 量測不能直接預測 AP/VUS；不再 sweep 目前 scalar τ。不能由此推論所有前綴校準或序列層級方法均不可能。 |

R1–R6 的核心不是「某路線正／負」二選一，而是各路線改變了不同物件：時間支援、query context、renderer、正常統計量、參照候選或操作門檻。需以相同資料、memory、score scale 與門檻契約作配對消融。

### 2.2 Stage 1–4：機制訊號不等於可部署方法

| 階段 | 【事實】主要證據 | 限縮判決 |
|---|---|---|
| **Stage 1** | 合成固定 renderer 分解：H1 halo +5.03 N0-IQR，其中 query +6.41、renderer −1.34、reference +.08、interaction −.12（6 base）。Adapter 重放以各臂自有 N0-IQR 計，P1/P2/P3 的相對 halo Q 均增加（6/6）；共用 BASE 尺度下絕對 Q 卻可下降。Context memory 降 halo但長事件 coverage 下降；oracle mask 是上界。 | 支持合成 fixture 中 query-side context 與 adapter 相對 halo 的關聯。不要稱 token 傳遞量、純 attention 因果、自然資料 halo，或部署修補成功。 |
| **Stage 2** | 6 個 synthetic base 的全層 attention key-block 使像素不變 token 位移縮減 71.8% [70.1,73.6]、固定 reference 的 H1 LMP effect 縮減 86.0% [84.6,87.4]。然而預登記主要 CONF2 H1 未達最小增量；次要 view-exclusion weak AP +.102，但 episodes 增加、S-only coverage 降低，整體安全 gate 未過。 | attention 是已測設定中的一條路徑；不是可部署修補。合成正結果未轉成新生成機制上的長事件安全增益。 |
| **Stage 3** | OAEF 在半合成 CONF3_SEMI 的 H1 未支持：雖 VUS +.106 [.029,.164]，但 weak AP CI 下界 −.003、point FAR 未降、strong coverage −.092、episodes +1.60/1k。29 條 UCR 序列 OAEF−LMP VUS −.131 [−.214,−.057]；recall/FAR 較好但 false episodes 更多。 | 排序、操作點與告警事件是不同 estimand；H2 長事件 coverage 次要結果不能挽救 H1，也不能外推 UCR。 |
| **Stage 4** | PCW-k3−RAW-k3 在 DEV-A UCR-linked +.226 [.153,.306]，DEV-B +.185 [.119,.255]；MULTI −.085 [−.108,−.063]。E20 顯示 PCW MULTI 的 o30−k3 +.063 [.030,.099]、x30−o30 +.028 [.008,.048]；UCR 方向大幅反轉。外部 PCW 主假說 INCART −.043 [−.128,+.039]、MCM −.078 [−.124,−.028] 未通過。 | 幾何 × 近鄰算子 × 資料族有強交互作用；不能把 PCW 宣稱為一般 ECG／TSAD 改善。E20 的鄰居數分解是操作證據，不是「異常副本互相解釋」的直接身份追蹤。 |

Stage 3 的 UCR cohort、Stage 4 的 UCR-linked 切分並非可任意互換的同一估計量：序列清單、裁切、對照與群組不同。Stage 4 外部 INCART/MCM 又已曝光，不再提供 Stage 5 的新確認。

### 2.3 目前待定，不能補寫結論

- **S4_ROBUST：** pilot 20 序列不支持短 pilot 的 Σ-trimming 改善，但報告仍明確表示 289 條全清單與 group bootstrap 待填；pilot 不是 H_R 主判決。
- **S4_CALIB：** 170 序列、110 common groups 的首輪結果有 26 cache misses 待修補。Conformal 表面 FAR error .0117，但 α=.005 全部零報警、α=.01 只有 20.6% 序列具拒絕解析度；不可當 final 方法排序。
- **S4_MUSC：** status 文件所載為 0/289 scored、0 新增 forward，沒有結果／CI。
- **S4_INTERNAL：** 本地可查到預登記與 runner，未見結果報告／CSV；不據缺檔推斷遠端執行或效果。
- **E22 prefix memory：** 凍結設計和 runner，未見輸出；不推測獨立前綴參照是否有效。
- **S4_BENCH：** 目前取閱材料未見 final report／complete-case CI；Stage 4 工作樹有未提交檔案，本任務保留原樣。

## 3. 失效機制分類

以下把直接觀測與解釋分開；分類是為設計研究，不是證明所有方法都受同一因果機制控制。

1. **時間支援不足（短事件被 token／畫布稀釋）。**  
   **【事實】** E-CAUSE 有受控合成效應；Yahoo 短點與 NAB 長事件的 window-scale 方向相反。  
   **【推論】** 短點弱異常需要局部時間支援，但縮窗／tile 會削弱長時間上下文、改變 memory 與成本。

2. **跨位置 context 缺少證據歸屬。**  
   **【事實】** I1 query counterfactual 項大於 reference 項；Stage 2 key-block 能抑制 token 位移。  
   **【推論】** context 可能同時把強事件證據帶到共窗正常位置，並讓局部正常 patch 得以辨識長事件。單純 context invariance、view exclusion 或局部化可能兩者一起刪除。

3. **自參照候選組成與統計量污染是不同假說。**  
   **【事實】** E20 同資料內改變近鄰數與聚合方式，效應依 UCR／MULTI 反轉；S4_ROBUST 專門分辨 Σ 污染與 reference contamination，完整結果未見。  
   **【假說】** 重複異常窗可能進入彼此的近鄰，使 k3 自我解釋；另有異常參與 covariance／位置均值估計而壓低差異的可能。任何一種都不能只靠總分差推定。

4. **異常族群／持續時間與表示幾何不匹配。**  
   **【事實】** UCR-linked PCW 正、MULTI PCW-k3 負；MULTI 內 event median length 與 PCW-x30−k3 的探索性相關 rho 約 +.539，事件數相關接近零。  
   **【推論】** PCW 是否有效可能依事件形態、重複性、持續時間或 cadence 而異；現有關聯仍受資料來源與標註差異混淆。

5. **分數尺度、校準和告警事件造成表面矛盾。**  
   **【事實】** adapter 的 Q 方向會因使用 BASE 尺度或各臂自有尺度改變；Stage 3/4 亦出現排序、recall、FAR、episodes 不同方向。  
   **【推論】** 報一個 VUS/AP 或固定閾值 recall，不能代表完整部署價值。跨臂須以合法前綴在各自分數尺度校準，並同報點級及事件級指標。

6. **訓練目標／資訊契約不匹配。**  
   **【事實】** normal-only decoder 有異常 erasure；合成 adapter 的頻率增益未轉移；跨序列 InfoNCE 投影落後每序列 PCW；診斷性 ridge/router 沒有方法效益。  
   **【推論】** 「學得更正常的表示」不等於學得有異常選擇性的 context；跨序列不變性亦可能移除每序列有用幾何。應檢驗任務目標、reference 合約及異常歸屬，而不是先擴大 backbone 微調範圍。

## 4. 可訓練方案逐項審視

| 方案 | 既有實證 | 判決與安全邊界 |
|---|---|---|
| **R1 STU/JSTU refinement decoder（約 4M 參數）** | normal-only JSTU 相對 BASE_P 的 weak AP −.023 [−.039,−.007]；增強版 DEV VUS 有小幅正值但 strong coverage −.044；案例顯示異常 token 被預測回正常附近。 | 停止目前「以正常重建細化 tile token」目標。這否定此實作，不否定具監督事件歸屬的 temporal head。 |
| **#99 P1/P2/P3 adapter** | P1/P2 的 guide／gate 效應受長事件梯度、差分及生成器限制；P3 R4@.75 約 255k 參數，FREQ/FREQX synthetic VUS +.157/+.155，但 WS safety CI 未過、FAR 上升；P3 transfer 到 DEV-A 整體 CI 跨零。 | 不再只以合成頻率分數決定 adapter；如重啟，須在 adapter 自身尺度報 halo，並用來源分組資料同報弱事件、長事件與 benign FAR。 |
| **S4_LEARN 跨序列 InfoNCE projection** | 896→256 線性投影，DEV-A 398 序列訓練 15 epochs；DEV-B 50 groups 的 L2-PW−PW12 VUS −.0883 [−.1477,−.0383]，UCR 約零、nonUCR 明顯負。 | 停止此一重疊視窗／空間對齊正樣本與投影設定；資訊契約不同，不能解讀為所有 self-supervision 或 representation learning 無效。 |
| **S2F ridge/logistic context router** | 6 個 synthetic base 的 halo／長事件分類 AUC .694；加 tile 增量 CI 跨零，token correction 未改善 weak AP、inner64 −.007。 | 只作診斷性 fit，不是部署增益；停止以目前 feature/labels 揀 router。 |
| **S4_PATCH_TEXT／WinCLIP 直接投影** | 凍結 text tower 的 direct projection pilot 融合−RAW-x30 VUS −.3700 [−.4732,−.2696]；global prompt proxy 也負向。 | 只否定未訓練 direct mapping，不否定 learned alignment head；若測 learned head，需獨立 chart-task 配對資料、sham 和來源 holdout，且不得在 pilot 同組改 prompt 再稱 zero-shot。 |
| **未測：LoRA／attention PEFT、event-conditioned temporal head、局部證據 gate** | 尚無結果。歷史的 context suppression、late fusion、normal reconstruction、合成監督各有明確代價。 | **【假說】**最值得測的是固定 LMP anchor、只訓少量 Q/K/V 或 temporal gate 的「局部證據歸屬」；訓練組內必須同時有 halo hard-negative、短弱事件、長事件與 benign controls。只增 VUS、未通過其他守衛即停止。 |

【事實】Stage 5 brief 解除凍結 CLIP／免訓練限制，但訓練、選模與早停限定 DEV-A，建議 group-wise nested CV；DEV-B 只可一次性開發驗證，且不是未曝光確認。**本報告只提出訓練設計，不構成執行或額外 GPU 授權。**

## 5. 高潛力、可否證的機制研究問題

### Q1｜Context 能否「歸屬」事件，而非一律保留或刪除？

- **已有依據【事實】**：I1 query-side effect 與 key-block 介入來自合成 fixture；目前沒有自然資料效果證據。View exclusion、局部投影及 context memory 的負結果顯示全域抑制可能傷長事件。
- **假說【假說】**：只限制「局部證據支持區域之外」的 query 讀取事件區域，會比全域 context suppression 降低事件外 halo，同時保留長事件內部的情境訊號。
- **可否證預測**：在相同 query/reference、分數尺度與 mask 面積下，evidence-bounded attention 的 halo/FAR 必須低於 unrestricted attention；事件內長事件 coverage 與弱事件 local contrast 不可超過預設非劣界。位置打亂的 sham mask 不應達到同等效果。若只有 gold mask 有效、proposal mask 無效，則方法主張失敗。
- **最小檢驗**：先凍結 renderer、候選區域規則與指標，做 `full / evidence-bounded / all-context-block / area-matched sham` 小型 factorial；用來源 group 配對，報 halo、weak-local AP/recall、long inner coverage、normal FAR、false episodes。attention 介入需要模型 forward；**本輪未執行**。通過機制 gate 後，才在 DEV-A group-wise nested CV 測少量 LoRA／gate，與 matched-parameter MLP adapter 比較。
- **停止條件**：proposal mask 不勝 all-context-block/固定強 baseline；任一長事件或 benign guard 超界；sham 同等有效；或效應只在 synthetic generator 出現。

### Q2｜PCW 多事件傷害主要由異常副本互相成為近鄰，還是 whitening covariance 受污染？

- **已有依據【事實】**：E20 MULTI 的近鄰數效應大於固定近鄰數下改平均方式；UCR 分層的方向相反。S4_ROBUST 的完整 Σ/reference 2×2 尚待結果。
- **假說【假說】**：MULTI 中重複、長異常視窗進入彼此近鄰時，k3 會自我解釋；若主要原因是此機制，固定 covariance 只增加／移除異常近鄰，應改變異常距離與排序。若 Σ 污染主導，固定 reference 清單而只重估乾淨 covariance 應有較大效果。
- **可否證預測**：在事件長度、事件數、source group、reference 數及分數校準固定的條件下，labelled event-to-event top-k neighbor proportion 應預測 PCW-k3 損失；直接替換 event-reference windows 後效果應按比例恢復。若只 trimming Σ 有效果而 reference identity 無關，則近鄰自我解釋說不成立。
- **最小檢驗**：不新增 encode，從已存 tokens 做 CPU 2×2 replay（原／去污染 Σ × 原／事件窗排除 reference），記錄每個 query 的 top-k reference 身分與 point score；先完成 S4_ROBUST 原預登記全量判決，再以既定 source group bootstrap 做診斷。機制成立仍需來源互斥資料重驗。
- **停止條件**：事件窗近鄰身份與排序變化無一致關係，或 Σ/reference 效果無法在固定 memory 與 score contract 下分離；不以單一 VUS 提升宣稱機制已證明。

### Q3｜PCW 的正負反轉由事件形態、持續時間或重複性中的哪一項調節？

- **已有依據【事實】**：UCR-linked PCW 正、MULTI-k3 負、INCART/MCM 主假說未通過；MULTI 中事件 median length 的探索性相關約 rho=.54，而 event count 關聯近零。
- **假說【假說】**：PCW 的收益／損失不是「單事件／多事件」二元差別，而是形態距離、異常重複比例、時間長度相對視窗、週期/相位差與資料來源共同調節。
- **可否證預測**：若控制 source family、序列長度、異常比例與對照臂後，event duration／repetition 不再與 PCW−RAW 差值關聯，則「長事件自我解釋」不是可泛化的效應修飾因子；若跨 group/新來源可預先預測方向，才支持分層選擇研究。
- **最小檢驗**：既有 DEV-A token/score 上做 CPU、group-level、預先列變項的異質性分析（duration、repeat windows、morphology、source）；明列探索與多重比較，不從同資料調方法。其後以來源互斥新資料前瞻重驗。合成 duration×repeat 2×2 僅作機制隔離，不作主要效益證據。
- **停止條件**：關聯只見於已曝光 UCR/MULTI cohort、被單一來源家族驅動，或沒有可重現的 group-level interaction。

### Q4｜乾淨訓練前綴能否成為獨立正常參照，且其收益是否受污染與長度限制？

- **已有依據【事實】**：E22 以 SELF/PREFIX reference 和 RAW/PCW 統計量做 2×2，但無結果；S4_POP pilot 有 train-end parser／purity 偏差，外部 bank 在 MULTI 為 −.0271，UCR 更負；S4_CALIB interim 的 conformal 解析度不足且缺 cache。
- **假說【假說】**：足夠長、可稽核乾淨且與測試段近似平穩的 prefix，能降低「query 同時污染記憶與分數」；但在多事件／漂移資料或短前綴上不一定優於 self-reference。
- **可否證預測**：在 prefix purity 與長度事前固定後，PREFIX 相對 SELF 應降低正常 test FAR／事件外 halo，且不降低 UCR/MULTI 的合法 event recall 或長事件 coverage。污染比例增加或 regime shift 後效應應衰減；若 prefix 不同但結果同，獨立參照假說不成立。
- **最小檢驗**：先用不讀結果的 parser audit 凍結 prefix purity、最小視窗數、同序列時間界；完成 E22 原設計的分組配對分析，不另選 arm。若仍可重啟，再在新來源做 SELF/PREFIX × RAW/PCW factorial，並以正常前綴校準操作點。
- **停止條件**：clean-prefix eligibility 太低、污染／未來資訊不可排除、效應僅由少數群組驅動，或 FAR 改善以 recall/coverage/episodes 明顯惡化換得。

## 6. 建議後續順序（本輪只設計）

1. **先清點待定狀態，不增加模型計算。** 取得 S4_ROBUST／S4_CALIB／E22 的既有執行結果與 hash；若沒有完成，就保留 P0/interim，不由摘要猜測。待 S4_BENCH owner 更新後再替換狀態，尊重其未提交工作。
2. **最小化可行 CPU 機制檢驗。** Q2 的鄰居身份 2×2 和 Q3 的既有分數異質性描述可在現有 cache/CSV 完成；先寫清楚這是同 cohort 探索，不是新確認。需另行授權／確認本階段可做後才執行。
3. **先預登記 Q1，不先訓大模型。** 對照簡單、效應可判偽、可按 group 成本切分；先用小型 attention factorial 判定 context ownership 是否可辨識。attention forward 與 PEFT 訓練均不在本輪。
4. **僅在方法 gate 通過後測小型可訓練 PEFT。** 固定 ViT4TS/LMP anchor；DEV-A 內 group-wise nested CV；比較 LoRA/小型 temporal gate 與同參數 adapter、P-only、LMP、NUM 和固定 late fusion。三 seed 之外不以合成 seed 選方法；每 fold 做自身前綴校準。早停和選模不可看 DEV-B／INCART／MCM。
5. **確認需全新來源。** S5_DATA 預先建立來源互斥資料、分層（單形態 UCR-like／MULTI／NONUCR）、正常校準段與註冊指標。至少同報 official/lab VUS-PR、AUC-PR、合法操作點 recall/FAR、false episodes、弱局部定位、長事件 inner coverage 及計算成本。

## 7. 總結判決

**【事實】** 歷史結果已否定多個具體實作的通用效益，並支持若干限定機制：短時間支援會影響短事件、合成 halo 中有 query-side context 路徑、PCW 與近鄰算子及資料族交互、分數排序與操作點可能分離。

**【推論】** 不宜再把研究收斂成「找一個更好的距離／白化／融合超參數」。高潛力機制問題是：模型能否保留對長事件有用的 context，同時將 context 證據歸屬於支持它的事件區域；而近鄰自我解釋、統計量污染、時間解析度及門檻偏差應各自識別。

**【假說】** 若訓練式 PEFT 能在來源 group holdout 中學出這種局部證據歸屬，並同時降低 halo、保留弱事件局部對比／長事件 coverage 與正常操作點，它才是值得進一步發展的 ViT4TS 方法貢獻。任一核心守衛失敗，應回到機制診斷定位，不以整體 VUS 的單一正值掩蓋取捨。

## 主要來源

- Stage 5 規則與資料切分：`stage5/STAGE5_BRIEF.md`；資料 provenance／DEV-A/B group split：`stage4/agents/S4_DATA/S4_DATA_REPORT.md`。
- 累積歷史與勘誤：`README.md`、`stage2/STAGE2_REPORT.md`、`stage2/ERRATA_STAGE1.md`、`stage3/STAGE3_REPORT.md`、`stage4/STAGE4_REPORT.md`。
- R1–R6／Stage 1–3 重審：`stage4/agents/S4_HIST_R/S4_HIST_R_REPORT.md`；103 列索引：`stage4/agents/S4_HIST_O1/historical_experiment_inventory.csv`。
- R1 decoder／tile／JOINT：`research/i96_r1_temporal_refinement_2026_11_27/RESULTS.md` 與其 reviewer errata。
- P3 adapter transfer：`stage4/agents/S4_ADAPT/S4_ADAPT_REPORT.md`；InfoNCE：`stage4/agents/S4_LEARN/S4_LEARN_REPORT.md`。
- PCW、E20 與 pending 狀態：`stage4/STAGE4_REPORT.md`、`stage4/agents/S4_ROBUST/S4_ROBUST_REPORT.md`、`stage4/agents/S4_CALIB/report_zh-TW.md`、`stage4/agents/S4_MUSC/S4_MUSC_STATUS.md`、`stage4/agents/S4_MAIN/MAIN_LOG.md`。
- 逐實驗、來源、結果、CI、證據層級、trainability 與 scope/falsifier：同目錄 `S5_HIST_EXPERIMENT_MATRIX.csv`。CSV 由 `build_s5_hist_inventory.py` 讀取既有索引並寫入本 Stage 5 目錄，沒有模型運算。
