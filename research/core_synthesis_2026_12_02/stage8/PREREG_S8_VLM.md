# PREREG S8 VLM：G0 錯誤台帳與 G1 凍結候選 keep/reject 可行性試驗

**狀態：v1 定稿（2026-12-11，主模型依 Owner 授權定稿）。** 本體沿用代理草案；與末尾「定稿修改」衝突時，以定稿修改為準。寫於任何真實 DEV 的 G0 數字、任何 VLM 呼叫之前。

**範圍：** Stage 8 獨立探索支線。這份草案不修改 Stage 7 P1–P3 prereg、不作 P3 gate、不讀取或使用 EDB，也不改動先前的 `G0_PROTOCOL_INVALID` 判定。

## 0. Freeze receipt（執行前必填，否則不得呼叫）

本文件固定方法與停止規則；下列資料識別資訊目前刻意未填，因為本工作只准用合成資料：

| 欄位 | 凍結時必須附上的內容 |
|---|---|
| 候選來源 | PCW_x30/H0 score artifact 清單、P5 pool 版本、讀出程式 commit |
| DEV manifest | sequence ID、source/device `group_id`、可用觀測區間、採樣率與 label hash |
| G1 packet manifest | 64 個 packet ID、D/C 分割、空候選 packet 標記及每包候選清單 hash |
| Calibration manifest | calibration group IDs、原始 reference/normalization 依據及其 hash |
| Prompt / renderer | `packet_contract.py`、system prompt、圖表程式與 image hash |
| Runtime | vLLM 版本、model revision、resolved environment lock、server config |
| Owner approval | Stage 8 owner 的 freeze 日期、簽核與可用資源時段 |

不得以看過模型輸出後補填上述欄位。G1 呼叫只可在 freeze receipt 完成、Stage 7 Phase 1 全池 encode 完成且 kuo 資源守衛通過後開始。

## 1. 問題與假說

> 在固定 PCW_x30/H0 候選上，加入同一候選與觀測範圍的驗證，能否在限制真事件錯刪的前提下，降低自然錯誤候選；圖像 VLM 是否超過同證據的數值 verifier 與 text-only LLM？

本輪是 feasibility/falsification，不是新資料上的確認性實驗，也不預設 VLM 有效或形成新穎方法。

預先假說：

1. **H1（系統效用）**：V1 相對 B0 在固定候選範圍內減少有實質數量的 unmatched FP candidates，且 unique-event recall 損失不超過預設 margin。
2. **H2（VLM 增量）**：V1 的效用高於同數值輸入的 B1 與 B2。V1−B2 是加入圖像表示的增量；V1−B1 是相對便宜 raw-numeric verifier 的增量。
3. **H3（全圖對照）**：V0 與 V1 的差異是兩種整體輸入設計的對比，不單獨解讀為圖像或數值證據的純因果效果。

若 B1 或 B2 已達成與 V1 相當的效用，停止 VLM-specific 主張；可另評估保留較便宜的有效元件。

## 2. 資料、單位與分割

- 候選分數沿用 P5 pool 已保存的 PCW_x30/H0，不重跑 PCW，不用 Stage 7 輸出，也不使用 EDB。
- packet 是一條完整凍結序列，或在檢視標籤前已固定、並含範圍內全部候選的完整片段。不得依 ground-truth event 中心挑 crop。跨片段事件依事前凍結的完整性規則處理；未能完整判定的事件標為不適用並列出。
- 目標 feasibility pool：64 個自然比例 packets，來自約 40 個相對獨立的 source/device groups（容許 30–50 組）。以固定 seed 對 manifest 做 label-free 選取；不作病例–對照平衡，不因是否有正例而換樣本。
- 先依 group 分割：**D=48 development/evaluation packets**、**C=16 calibration packets**，source/device group 不重疊。目標為 D 約 30 組、C 約 10 組。若低於 30 個總 groups、D 低於 20 組或 C 低於 10 組，結果標 `INCONCLUSIVE/INSUFFICIENT_SUPPORT`，不以相依序列補足獨立樣本數。
- 空候選序列保留在 manifest 與統計分母；本輪沒有候選外 discovery，空包沿用空輸出、不呼叫模型。
- D/C 都屬已曝光 DEV 探索資料。本輪不具有 G3 確認性效力；D 的 prompt、renderer、method、model 和閾值均在看到任何模型回應前凍結。

## 3. 凍結候選與共同觀測契約

候選 selector 是 `stage8/agents/S8_VLM/g0_ledger.py::select_fixed_candidates`，與 W2-Q / HEADROOM-A1 的 `fixed_candidate_budget` 規則一致：

- point score 以 240 點窗平均；stride 60；末端補一個完整窗；
- 每序列候選預算 `ceil(1% × window_count)`，至少 1；
- score 由高到低、同分 start 小者優先；greedy NMS start 距離 120 點；
- selector 不讀 labels。labels 只於候選、prompt 與模型輸出全部凍結後用於事件級評估。

第一輪為 offline full-sequence feasibility。所有 arm 使用同一 packet、時間範圍權限與候選集合；不聲稱線上效能。B1/B2/V1 的數值 verifier reference 固定為候選前後各 240 點、排除候選本體後可用的 flank samples；不再檢索額外 reference。B1 可讀完整 raw packet，但其事前固定統計只使用該 local context；B2/V1 取得相同統計的文字摘要。V0/V1 的 global image 覆蓋全序列，V1 另有 local crop。B0 是已凍結的 PCW_x30/H0 輸出，不額外取得 verifier evidence。輸入資訊量不同會如實標示，不把權限相同誤稱為內容相同。

V1  renderer 建議凍結為：

- global overview：全序列固定 1024×512 PNG，候選位置以不含標籤資訊的 ID marker 標出；
- 每個候選一張 local crop：`[start−240, end+240)`，邊界 clip 到合法範圍，固定 512×256 PNG；寫入實際 crop span 與解析度；
- 同一候選的數值證據以相同 local span 計算；嚴禁用 GT 重新裁圖或重新縮放。

若既有 renderer 或 data adapter 無法提供以上相同索引與範圍，先停在 freeze review，不能臨時改圖後繼續。

## 4. 五個固定 arms

| Arm | 每包內容與決策 | 模型呼叫 |
|---|---|---:|
| **B0** | PCW_x30/H0 原候選；原樣保留 | 0 |
| **B1** | 同一候選；確定性 raw-numeric verifier，輸出 keep/reject | 0 |
| **B2** | candidate table + 固定 numeric evidence JSON；text-only，同一 VLM backend | 1 |
| **V0** | candidate table + 全序列 global chart；沒有 B2 numeric evidence | 1 |
| **V1** | B2 同一 numeric evidence + global chart + 每候選固定 local crop | 1 |

V0 是 **VLM4TS-style restricted verifier**，只允許 keep/reject；不是原生完整 VLM4TS，也不能代表其自由新增/修邊能力。原生 discovery/refinement 不在此呼叫預算內。

### B1 數值 verifier（固定算法草案）

對候選 `[s,e)`，使用 `[s−240,e+240)` 內候選左右兩側 raw samples 作 local reference（邊界處只用可用側）；逐 channel 計算 reference median 與 `1.4826 × MAD`。若 MAD=0，以 `IQR/1.349` 代替；若仍為 0 或有效 reference 少於 30 點，該 channel 不參與。候選異常統計量為所有有效 channel/sample 的最大絕對 robust-z：

`S(candidate) = max_{t∈[s,e), c valid} |x[t,c] − median(reference_c)| / scale(reference_c)`.

沒有有效 channel 時 B1 預設 KEEP。Calibration C 上以 source-group 等權計算，選擇能最大化 unmatched candidate FP rejection 的 threshold `τ`，但須同時滿足 calibration 的 unique-event recall loss ≤2 percentage points 且不刪除任何 baseline-hit event（`R_del=0`）；若沒有可行 threshold，凍結 B1 為全 KEEP。若多個 threshold 並列，選最保守、reject 較少的 threshold。不得以 D 結果調整 τ。

B2/V1 的 numeric evidence 僅提供同一算法的事前定義摘要：candidate/reference median、MAD/IQR、最大 robust-z、候選缺值比例及 evidence ID。固定 rounding 為 3 位小數；不得包含 labels、事件邊界或 rare-mode/reference-contamination 人工診斷標籤。此 B1 是受控的低成本基線，不宣稱代表所有數值方法。

## 5. VLM request、輸出與失敗處理

- 預定模型：`Qwen/Qwen3.5-9B`，revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`；vLLM `0.35.0`。若目標架構 smoke 不通過，不可偷偷換模型或 revision；標記技術阻擋並另行審批。
- temperature 0、top_p 1、seed 20261211、max output 192 tokens；system prompt、request schema 由 `packet_contract.py` 固定。
- 僅輸出每個原候選的 `KEEP` 或 `REJECT`。不得新增、延伸、縮短、移動候選；不得輸出 confidence 或自由理由作決策。Evidence-insufficient 預設 KEEP。
- 一個 request 處理該 packet 的全部候選。expected candidate ID 必須完整且唯一；JSON 無法解析、漏/重/未知 ID、未知 action、timeout 或 API error，整包 fallback 為全部 KEEP。記錄失敗原因；不重試。
- 空候選 packet 沿用空輸出、不呼叫。每一次已送出的 API request（包含失敗）都計入上限；prompt 測試不使用模型，不額外呼叫。
- request 不得包含 label、event/GT 邊界、錯誤類型、oracle 或人工挑例 metadata；`packet_contract.py` 的 whitelist 與 forbidden-field 測試是執行前檢查。

## 6. 呼叫預算與執行順序

| 項目 | 計算 | 上限 |
|---|---:|---:|
| Unique packets × B2/V0/V1 | 64 × 3 | 192 |
| 預先固定的重複子集 × B2/V0/V1 | 8 × 3 | 24 |
| **總上限** | `(64+8)×3` | **216** |

8 個 repeat IDs 由 `seeded_repeat_ids` 在第一次呼叫前依 packet ID 的固定 SHA-256 順序選取；不看 labels 或模型輸出。重複是同 prompt、同圖像、同 model revision 的輸出穩定性檢查，不增加獨立樣本數。B0/B1 無模型呼叫；任何空包仍計入 packet 數但不呼叫，因此實際總 calls 可低於 216。超出此表的模型、prompt 或 retry 均需新提案與授權。

## 7. 終點與成功門檻提案

### 主要評估量（D 組 primary，C 只用於凍結 B1）

1. **Unique-event recall**：每個真事件若至少一個 KEEP 候選與其重疊即捕獲；重複候選不重複計 TP。
2. **`R_del`**：`P(C_arm(g)=0 | C_B0(g)=1, g 真事件)`，以事件為分母並同報原始刪除/基線命中事件數、source-group 等權估計。
3. **Unmatched FP candidates**：候選區間不與任何真事件重疊者；報每包原始 FP 數與 group-equal 平均。另報 matched candidate 的 boundary excess，但純 filter 不會修邊。
4. 失敗/fallback 比例、各 source-group paired effects、各事件長度、空候選比例及每 request 延遲/token/image-token/GPU/CPU 成本。

### 預先提出的實質門檻

- **召回 margin：`δR = 0.02`（2 個百分點 absolute unique-event recall）。** 這是本案要保護既有可偵測事件的嚴格研究目標，不是通用 TSAD 標準。相對只刪 1% 事件以上的設定，它避免小型探索把明顯召回退化說成可接受。
- **實質 FP 改善：** 在 D 上同時達到 unmatched FP 相對減少 ≥20%，且累計至少少 6 個 unmatched FP candidates（48 D packets 上相當於 ≥0.125 個/packet）。兩條都要達到，避免小分母的漂亮百分比或極小絕對差被稱為實用收益。
- **風險指標：** 除 `δR` 外，必報 `R_del`。若 D 的 `R_del` 點估計 >5%，或任何 source-group/預先標記高嚴重度事件被全數刪掉，停止目前配置。`R_del` 的 interval 上界未能低於 5% 時，只能是 `INCONCLUSIVE`，不可寫成風險受控。
- **VLM-specific feasibility：** V1 必須同時優於 B1 和 B2；對兩者的 group-equal FP reduction 下限都須 >0，且 unique-event recall difference 的 95% CI 下限不得低於 `−δR`。V1−B2 才是本設計的 image-addition 對比。若 V1 只比 B0 好、但不優於 B1/B2，不主張 VLM-specific 增量。

這些是擴大研究前的 feasibility 門檻，不是部署安全保證。由於 D 的來源組數預期約 30，216 次呼叫不可能證明 2% 等級風險；例如少數獨立群且零刪除也不會自動得到很小的 `R_del` 上界。即使所有點估計達標，只要群聚區間仍寬，就標 `INCONCLUSIVE`，另立較大、獨立 G3 prereg，不能宣稱 non-inferiority 已成立。

## 8. 統計與多重比較

- D 的所有 arm 以相同 packet/source 配對。先在 group 內平均，再取 group 等權平均；主要差值使用 10,000 次 group-cluster bootstrap、seed 20261212，報雙側 95% percentile CI。non-inferiority 使用 recall difference 的 CI 下限；FP superiority 使用 FP reduction 的 CI 下限；`R_del` 風險界線使用其 CI 上限。packet、event、crop、repeat 均不是獨立 group。
- 先報 effect、區間、每組原始支援數，不以單一 p 值決策。主要對比按固定順序：V1−B0 的 recall/FP；V1−B1 與 V1−B2 的 FP 差及召回差；V0−B0/V1−V0 次要描述。
- `R_del` 報 group 等權點估計、原始 numerator/denominator 與 group bootstrap CI；若基線命中真事件分佈於少於 10 個 groups，或 denominator 為 0，標 `NOT_ESTIMABLE`。不把獨立 Bernoulli 的 exact interval 假裝成可處理群聚的風險保證。
- Repeat response agreement 只報 exact action agreement、變動 candidate IDs 和方向，不併入 primary sample count，也不重跑到一致。

## 9. 停止與判讀

以下任一成立即 `STOP_CURRENT_CONFIGURATION`：

1. D 沒有至少 6 個可移除 unmatched candidates，或 B1 已能達到相同 FP/recall 目標；
2. V1 不同時優於 B1 與 B2，或 FP 改善未同時達到 20% 與 6 個；
3. unique-event recall loss 超過 `δR`、`R_del` 點估計 >5%，或明確錯刪高嚴重度 baseline-hit event；
4. 技術失敗/fallback 超過獨立 D packets 的 10%，或 prompt/image/資料 contract 被破壞；
5. 主要錯誤不在觀測可得範圍、解析度不足，或數值方法已解決主要困難。

若方向性點估計有利但群聚區間寬、calibration 支援不足、候選 pool 不足或 `R_del` 不可估，結果為 `INCONCLUSIVE`，不是通過也不是等價。通過 feasibility 只授權重新提案更大 G2/G3 設計；不自動授權讀 EDB、改 S7、改模型、增加 prompt、開始服務或投稿主張。

## 10. 本草案不能支持的結論

- 不代表 `experiments/vlm4ts_g0/` 舊 G0 被修復，也不推翻其 `G0_PROTOCOL_INVALID`。
- 不代表 VLM 能找回完全沒有候選的事件；本輪純 keep/reject，候選外 recall 不會增加。
- 不代表 216 calls 足以證明風險控制、穩定重現、統計等價或跨來源泛化。
- 不代表任何 Stage 7 結論；不作 P3 gate、不碰 EDB。
- 目前只有合成 fixtures，故本文件的數值門檻是待 owner 凍結的研究提案，不是由真實 baseline 負擔估出的既定運維標準。

## 定稿修改（主模型，2026-12-11；早於任何真實 DEV 的 G0 數字與任何 VLM 呼叫）
1. **執行順序與資訊隔離**：
   - (a) 先以不看標籤的固定 seed 選出 G1 的 64 個 packet、D／C 分組與 8 個重複 ID，凍結 manifest 並 commit；
   - (b) 再在 P5 全池（511 條／381 組）上跑 G0；
   - (c) G0 通過停止條件後，才開始 G1 的呼叫。
   - G0 的結果**不得**改變 packet manifest、臂、prompt、renderer 或任何門檻。
2. **G0 的定義**：沿用 `agents/S8_VLM/g0_ledger.py` 與 HEADROOM-A1 第 7 點的事件級橋接，現任偵測器是 HEADROOM 的 H0（PCW_x30）。屬於描述性分析，用到標籤，不可部署。必報：
   - 候選總數、unmatched FP 候選數與比例（全體、各層、組等權）；
   - 邊界過寬（off-event ≥ .50）的命中候選比例；
   - 誤報距離最近事件在 240 點以內或以外的比例；
   - 整段保留或刪除的 oracle filter 可移除的 FP 數（不刪任何命中事件）；
   - 候選之外的真事件數；
   - 事件在全局圖中渲染寬度 < 2 px 的比例。
3. **G0 的停止條件**（以全體組等權計，任一成立就 `STOP_NO_FP_ROOM`，不進 G1）：
   - unmatched FP 候選占所有候選 < 20%；
   - 或者，以 D 集 48 個 packet 的規模換算，oracle 可移除的 FP 候選 < 6 個。
   其餘的 G0 量只用於解讀，不構成閘門。
4. **packet 與 token 上限**：單次請求的總 token 數（含圖片 token）必須 ≤ `max-model-len`。packet 的切分規則在 manifest 階段寫定，並在不看標籤的情況下驗證，例如每個 packet 是事前固定、最多含 N 個候選的連續片段。若某個 packet 超過上限，就依同一規則切分，不得刪除候選；切分後實際呼叫數若會超過 216，先停下回報，不准擴大預算。
5. **門檻**：照草案 §7，不改。δR = 2 個百分點；FP 相對減少 ≥ 20% 且至少少 6 個；`R_del` 的點估計 ≤ 5%；V1 必須同時勝過 B1 與 B2。
6. **kuo 上的服務**（取代 `agents/S8_VLM/VLLM_SERVICE_PLAN.md` 的相應部分）：
   - 模型 `Qwen/Qwen3.5-9B`，revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`；vLLM 0.35.0，放在獨立的 venv。
   - **`--gpu-memory-utilization 0.30`**（統一記憶體，約 36 GB），不是 0.80；`--max-num-seqs 1`。服務占用的比例要計入 kuo 的 GPU 比例總和（≤ 0.95），並登記在共用的 slot ledger 上（使用 slot 6–9）。
   - **不提權**：不使用 sudo、system systemd、防火牆規則或 root 擁有的檔案。以使用者層級的程序執行；只綁定 `192.168.65.11:8000`；使用 API key（存在使用者自己 mode 0600 的檔案，不進 repo、不進 log）；用自簽憑證開 TLS（vLLM 的 `--ssl-certfile`／`--ssl-keyfile`）。
   - 若需要防火牆的來源 IP 限制，列出所需的指令，由 Owner 決定是否手動執行；在那之前，於報告中揭露「沒有主機防火牆」這項限制。
   - 只在 Stage 7 Phase 1 的全池 encode 完成之後啟動。每批 G1 呼叫結束後就停止服務，並確認端口關閉、記憶體歸還。
7. 所有資料只在實驗室內部的主機之間傳遞，不送到任何外部服務。

## 修正案 S8-A1：改打召回（G0′ → G1′）（2026-12-11；Owner 決定；**寫於看到 G0 = `STOP_NO_FP_ROOM` 與 HEADROOM 結果之後**，早於任何 G0′ 數字與任何 VLM 呼叫）
**揭露**：這是看過 G0 之後的新設計。原 G1（keep／reject 刪誤報）依預登記不執行。G0′／G1′ 都屬於已曝光 DEV 上的探索。

**1. 問題**：在 1% 預算下，H0 的候選約 90% 都打在真事件上，但事件命中率只有約 48%。G1′ 要測的是：在**固定警報數**之下，VLM 能不能從第二層候選中挑出被漏掉的事件，提高召回。

**2. 候選與任務**
- **第一層**：H0（PCW_x30）的 1% 預算候選，也就是現在的警報，每條序列 k 個。
- **第二層**：同一個 selector 改用 5% 預算（同樣是 240 點視窗、60 stride、120 點 NMS）選出、但不在第一層的候選。
- **任務**：驗證器從第一層與第二層的聯集中，選出**恰好 k 個**作為最終警報。警報數不變，所以「重新排序」不會增加警報負擔。
- 仍沿用已凍結的 64 個 packet manifest（完整序列）與 D／C 分組；候選清單改為上述聯集，並在不看標籤的情況下重新產生並凍結。

**3. G0′（不呼叫 VLM；用到標籤，屬描述性分析；P5 全池，組等權）**必報：
- (a) H0 漏失的事件中，有多少比例與第二層候選重疊（**可觸及的漏失**），以及換算到 D 集 48 個 packet 的事件數；
- (b) 第二層候選的事件命中比例；
- (c) **oracle 重排**：用標籤從聯集中挑 k 個，使命中的唯一事件數最大，相對 H0 的唯一事件召回增量；
- (d) **B1′ 數值重排**：用 B1 的 robust-z 統計量（定義同本檔 §4，τ 不需要）對聯集排序取前 k 個，相對 H0 的召回增量；
- (e) 可觸及漏失事件的類型與長度分布。

**4. G0′ 的停止條件**（任一成立就停，不進 G1′）
- `STOP_NO_RECALL_ROOM`：oracle 重排的召回增量 < **+.03**（絕對值，組等權）；
- `STOP_TOO_FEW`：換算到 D 集，可觸及的漏失事件 < **6** 個；
- `STOP_NUMERIC_SUFFICIENT`：B1′ 已拿到 oracle 增量的 **≥ 80%**。這時 VLM 不必要，B1′ 可以另外評估是否作為元件。

**5. G1′（只在 G0′ 通過後；最多 216 次呼叫）**
- 臂：
  - B0：H0 的前 k 個；
  - B1′：數值重排；
  - B2：純文字，用同一個 VLM backend 加數值證據；
  - V0：全圖；
  - V1：全圖＋各候選的局部圖＋數值證據。
  - 模型、溫度、失敗 fallback（整包退回 B0）、呼叫上限與 repeat 都照本檔 §5–§6。
- **輸出**：恰好 k 個候選 ID。格式錯誤、數量不對或有未知 ID 時，整包 fallback 為 B0。
- **主要終點**（D 集；組等權；組級 bootstrap 10,000 次，seed 20261213）：唯一事件召回相對 B0 的增量。
- **成功條件**（全部成立）：
  - V1 − B0 ≥ **+.03**，且 CI 下界 > 0；
  - V1 同時勝過 B1′ 與 B2：召回增量差的 CI 下界都 > 0；
  - **R_del′**：B0 命中的事件被 V1 丟掉的比例，點估計 ≤ **5%**。
  - 其餘解讀規則照 §7–§9，包括群聚區間寬時判為 `INCONCLUSIVE`。
- **token**：聯集的候選數比第一層多，所以 V1 的局部圖會變多。token 的處理方式（例如提高 `max-model-len`，或限制局部圖的數量與解析度），要在 G1′ 凍結時、任何呼叫之前寫定；呼叫上限 216 不變，不得刪除候選。

## 修正案 S8-A2：G1′ 的執行細節凍結（2026-12-11；依 `agents/S8_VLM/G1P_FREEZE_PROPOSAL.md`；早於任何 G1′ 呼叫）
1. **輸入**：manifest v2（SHA `1dcb6650…`），64 個 packet、832 個聯集候選，每個 packet 最多 34 個候選，k 最大為 7。
2. **token**：`max-model-len` 32768。全局圖 1024×512；V1 每個候選一張 **512×256** 的局部圖，所有 packet 相同。processor 實測的最大請求是 9,211 token（含 192 的輸出保留），64/64 都放得下，沒有刪除候選，也沒有切分 packet。processor 收據為 `G1P_PROCESSOR_PROFILE.json`。
3. **prompt 與 schema**：照提案 §3 的固定 system prompt；回應以 packet 專屬的 JSON schema 約束為恰好 k 個、不重複、已知的 ID。parser 另外獨立檢查。任何解析失敗、數量不對、有未知 ID、逾時或 API 錯誤，**整包** fallback 為 B0，不重試。實作與測試在 `g1prime_contract.py`。
   - 揭露：prompt 寫明「證據不足時回傳 B0 的 ID」，這是保守的預設，可能讓 VLM 偏向維持 B0；這是事先選定的設計，不依結果調整。
4. **主機與記憶體**：
   - 服務只在 **kuo** 上執行，`--gpu-memory-utilization 0.30`，統一記憶體約 36 GB，足以放下 BF16 權重約 18 GB 與 32768 長度的狀態約 1.1 GB。
   - 先在 kuo 上用合成圖做一次 smoke，確認圖片輸入與 `response_format` 的 JSON schema 約束都正常運作，才開始 G1′。smoke 失敗就停下回報，不得換模型或 revision。
   - 提案 §4 對 A6000 的估計（0.50）只適用於 lab／lab2，不適用於 kuo。
5. **時機**：Stage 7 Phase 1 的全池 encode 完成之後（Owner 決定），呼叫上限 216。

## 修正案 S8-A3：G1′ 改在 lab2 本機執行（2026-12-11 約 20:50；Owner 約 23:00 會斷網，希望 G1′ 在半夜前開跑；早於任何 G1′ 呼叫）
- **原因**：kuo 要等 Stage 7 encode 完成（預估約 02:00）才能啟動服務。lab2 上的 Phase 2 encoder 完成後，A6000 就空出來了。
- **改為**：服務與客戶端都在 **lab2** 上，vLLM **只綁定 `127.0.0.1`**，不開任何內網端口（所以不需要防火牆，也不需要 TLS）。
  - `--gpu-memory-utilization` 從 **0.50** 開始（依 `G1P_FREEZE_PROPOSAL.md` §4 對 A6000 的估計）；載入失敗時只准往上調，最高 0.80，每次調整都記錄。
  - 其餘不變：模型與 revision、vLLM 版本、`max-model-len` 32768、解析度、prompt、schema、fallback、呼叫上限 216、所有判準。
  - G1′ 的所有臂都在同一台主機、同一個服務上執行，不混用主機。
- **啟動條件**（由伺服器上的腳本自動判定，失敗就停，不重試）：
  - (a) 我們自己的 Phase 2 encoder 已經結束；
  - (b) 可用 RAM ≥ 6 GiB，而且 GPU 上沒有其他使用者的大型程序，也就是加上服務之後的總用量 ≤ 0.95；
  - (c) 用合成圖做一次 smoke，確認圖片輸入與 JSON schema 約束都正常。
  任一條件不成立就停下並記錄，不改變任何設定。
- G1′ 的分析照 §8 與 S8-A1 第 5 點，由腳本在呼叫結束後自動執行；主模型與 Owner 回來後再審閱。

## 修正案 S8-A4：G1′ 改用 Qwen4-35B-A3B-FP8，服務在 kuo、主程式在 lab2（2026-12-12；Owner 決定；**早於任何 G1′ 呼叫**；S8-A3 作廢，從未實施，0 次呼叫）
1. **模型**：`Qwen/Qwen4-35B-A3B-FP8`，revision **`4d35041fcd017a5608bd83bb65388757919d029c`**，使用 Owner 在 kuo 上既有的 snapshot（只讀）。架構是 `Qwen4MoeForConditionalGeneration`（35B 總參數、每 token 啟用約 3B、FP8），可以看圖。取代 S8-A2 的 Qwen3.5-9B。
2. **執行環境**：kuo 上 Owner 既有、支援 Qwen4 的 vLLM 映像。映像的 digest、vLLM 版本與啟動參數，都在第一次呼叫前記入收據。
3. **已完成的 smoke**（2026-12-12 09:40，只用合成資料）：
   - 圖片輸入可以處理；exact-k 的 JSON schema 有效；
   - 載入到 API 就緒 190 秒；生成 31 token／秒；
   - 記憶體峰值：容器 52.5 GiB、GPU 40.1 GiB；關閉後完全歸還。
4. **token**：用 Qwen4 的 processor 重算（lab2，只用 CPU），64 個 packet 都放得下，最大請求 9,222 token；`max-model-len` 32768；全局圖 1024×512，局部圖 512×256，不變。
5. **架構**（Owner 指定）：
   - 服務在 **kuo**，綁定內網 `192.168.65.11` 的固定端口，使用 API key（存在使用者自己 mode 0600 的檔案，不進 repo、不進 log）與自簽 TLS；
   - 主程式在 **lab2**，透過內網呼叫；
   - 沒有主機防火牆，這項限制在報告中揭露。
6. **不變的部分**：prompt、schema 與 parser（`g1prime_contract.py`）、temperature 0、top-p 1、seed 20261211、`max_tokens` 192、整包退回 B0 的 fallback、不重試、呼叫上限 216、所有臂、所有判準（S8-A1 第 5 點）。若這個模型的 chat template 有「思考模式」，就固定關閉，並記錄設定。
7. **資源**：與 kuo 上的 ALIGN、W2-R 分析、S7 的重新 encode 共用資源守衛（可用 RAM ≥ 6 GiB、GPU 比例總和 ≤ 0.95）。服務只在 G1′ 呼叫期間開著，結束後立刻關閉。

## 修正案 S8-A5：G1′ 報告的追加項目（2026-12-12；依 PR 留言 R12b（`stage5/reviews/S5_REVIEW_R12b_STAGE8_HEADROOM.md`）；**早於任何 G1′ 呼叫與結果**；只增加描述性報告，臂、判準與主要終點都不變）
1. 每個臂相對 B0，分開報告：**新增命中的事件數、原本命中但被丟掉的事件數、淨召回**。組等權（主要）與 pooled 兩種聚合都要報，分層為 UCR、MULTI、NONUCR。
2. `R_del′` 的分母限定為 B0 已命中的真事件，同時報原始的分子與分母，以及受影響的組數。觀察到 0 次錯刪時，報告要寫明「不代表母體風險為 0」。
3. 措辭：
   - V1 − B2 是「加入圖像證據的整套效果」，不是等資訊條件下的純視覺優勢；
   - V1 − V0 同時增加了局部圖與數值證據；
   - 通過只代表探索性的可行性，**不**代表方法優勢或論文新意。
4. G0′ 的 oracle 增量要同時報組等權（+.0874）與 pooled（+.0238），並註明它是「固定候選聯集、固定 k、唯一事件召回」下標籤知情的最佳化，不是普遍的上限。
5. 不論 G1′ 的結果如何，都**不**把 VLM 加入 S7 的 EDB 路徑（不寫 S7-EDB-A8）。VLM 若要做確認性驗證，要另立凍結、血緣可核查的外部資料契約。
