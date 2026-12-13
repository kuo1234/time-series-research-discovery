# S2E_state｜時間狀態、預測創新與情境歸屬

## 摘要
- 執行模型：`openai/gpt-6-luna`，variant `xhigh`；**0 ViT forward、0 encode、0 訓練**。
- **【推論】**halo 與長事件內部可嘗試用「是否屬於同一個推斷出的時間狀態段」區分；局部 innovation 單獨不能回答事件歸屬。
- **【事實】**6 個已曝光 DEV base × 24 條件 CPU 重放；候選為一階預測創新（固定／自適應尺度）及 change-point 狀態分數。
- **【事實】**預測創新弱局部 AP：WS .480/.494，低於 NUM `.815`、TILE `.858`、ZFUSE `.837`、ZFUSE_NUM `.888`、JOINT `.892`；0/6 base 勝過 NUM。
- **【事實】**CP 狀態分數 WS 弱局部 AP .186、event-outside FAR .123；SHIFT128 inner64 coverage .514，不能抵消 FAR 與定位損失。
- **【事實】**固定／自適應尺度 innovation 的 WS 弱召回為 1.000/.986，但 weak-local AP 僅 .480/.494、false episodes 10.716/5.748 per 1k；兩者 SHIFT128 inner64 只 .066/.013，呈現持續事件 score collapse。
- **【事實】**CP gate 對 S SHIFT128 的 mask recall .665、precision .357；BEN_LVL／BEN_AMP 點 FAR .087／.117，顯示永久階躍／尺度變化不是可忽略反例。
- **【推論】**現有 replay 沒有方法增量；較有價值的是「LMP episode 告警不被覆寫 + raw local channel 定位」的任務拆分，但 local 頭仍輸給 NUM/TILE。
- 所有控制、LOBO 門檻、CI、位置分層、point／episode 指標與 gate 診斷見下方 CSV；本地 raw 非 bit-exact，數字僅探索性。
- 建議：**不申請 encode**；若日後重啟，只值得測「狀態段約束 context 流向」的單一可部署 fork，並把 BEN／contextual／尺度反例設為硬門檻。

## 1. 候選及辨識邏輯

| 候選 | 機制假說；為何可能分開 halo／長事件內部 | 最小判別實驗 | 主要反例與本輪狀態 | 若 encode pilot |
|---|---|---|---|---|
| **C1：raw change-point state ownership** | 用序列層級變點將時間分段；強事件附近「正常像素＋context」的 halo 若仍在原正常 regime，應在事件段外；長 SHIFT 內部雖局部平坦，卻在同一個 level-shift segment。限制跨段 context、保留段內 context，資訊來自時間連續性而非 ViT token 幾何。這直接回應 README §4.4 的局部 token 糾纏，但要求狀態邊界可從 raw 估計。 | 先在既有 cache 上固定一種 label-free segmenter，所有 N0/N1/BEN/W/S/WS 均同路由；以 0.1% LOBO gate 比對 CP span mask、NUM/TILE span mask及 sham；再用固定 renderer 的遮罩外重打分，完整報 point／episode 與 S-only 長事件。CPU `CP_STATE` 是狀態分數／mask 可行性測試，**不是** masked-attention 成功測試。 | BEN_LVL 是永久 step，結構上也形成 regime；BEN_AMP、季節相位、趨勢／RWS 漂移會製造假變點。若 contextual anomaly 依賴跨 regime 關係，硬切 context 會刪除有用訊號。CP_STATE 長 SHIFT coverage 較好但 halo／正常 FAR 大。 | raw 分段本身 **0**。若做一個全域 view masked-rescore fork，最多 `6×24×21=3,024` 次新 forward；加入 sham 再最多 3,024。若 4 個 tile 也 fork，另增 12,096，需縮小設計；本輪未執行。 |
| **C2：one-step forecast innovation** | 正常動態下一步的預測殘差提供 raw local evidence；可與 ViT context 分離。halo 對應的原始鄰近點可能可預測，而局部 spike／事件邊緣不可預測。 | 已做 causal AR(8) increments、固定與滾動尺度兩臂；對同一批 DEV raw 重算，與 NUM_knn1_m4、TILE、LMP 系列作 LOBO 及 base-bootstrap 配對；再按事件長度、BEN 和 score-collapse 檢驗。 | 持續 SHIFT 在第一步後可被模型預測，innovation 只亮邊界；滾動尺度會把 BEN_AMP／事件適應成新常態；固定尺度會因尺度轉移產生大量告警。創新本身不提供長事件 membership。兩尺度臂都未勝 NUM。 | 不依賴 ViT，**0**；若與既有 LMP/TILE 融合仍可用快取，不需 encode。 |
| **C3：分離 episode 告警與事件內定位（雙頭／不合併）** | LMP 完整保留「是否有事件 episode／長事件」；raw innovation 或 segment membership 只提局部位置、不以低分取消 LMP 告警。因此可避免用一個 point threshold 迫使局部頭同時承擔長事件 coverage。halo 與內部不靠同一 token 分數分辨：前者由 local channel abstain，後者仍由 episode/state head 解釋。 | 以固定 BASE_LMP episode score 不變，分開報 LMP event recall/episodes 與 local head weak-local AP/recall；與 trivial LMP span localization、NUM、TILE、ZFUSE 對照。若再合成單一分數，必須另行評估而不得宣稱保留 LMP。 | 任務拆分不會憑空增加弱局部證據；innovation/CP 的 local AP 仍差。若 LMP episode 本身被 halo 擴張，局部頭 abstain 也不能說明 halo 的語義。不同 label 但逐點相同 raw trace 的 BEN／異常資料，任何確定性 raw-only detector 必須輸出相同結果。 | 純雙頭及 raw 局部頭 **0**；若加 C1 attention 遮罩，採 C1 上限。 |

## 2. CPU 重放契約與可重現性

- **【事實】**程式 `replay_state.py` 唯讀 `/Users/kuo/Desktop/code/tsrd-i102/.../results/factorial/*.npz` 的 6 個明列 DEV base 視覺 score map；raw 由 H3 的 DEV-only `analyze_local_boundary.py` 本機重生。未讀 CONFIRM、未讀遠端 token、未呼叫 renderer/CLIP。
- **【事實】**每條件候選分數全 pipeline 跑過 144 條件，不用事件類別、c̃ cache 是否存在或 label 決定路由。比較臂：`BASE_LMP`、`ZFUSE`、`ZFUSE_NUM`、`TILE_P`、`NUM_knn1_m4`、`JOINT_P`；所有臂各自以 held-out base 以外五個 DEV base 的 pooled N0/N1 完整分數校準 1% FAR，另以同五 base 正常分數校準 0.1% gate。
- **【事實】**候選：`AR_INNOV_FIXED`（AR(8) increment 預測殘差／warm-up robust scale）、`AR_INNOV_ADAPT`（前 128 個殘差 rolling scale）、`CP_STATE`（raw level 上 min-segment=16、BIC 型 binary segmentation，segment 相鄰均值差／初始 robust level scale）。AR 用前 256 點初始化，每 16 點以之前 256 increments 更新；因果式。CP 使用全序列、非因果式。
- **【事實】**條件先等權平均至 base；base 為重抽樣單位，10,000 次 paired percentile bootstrap，seed `2026120307`。完整資料列包含 WS 的 SAME/NEAR/FAR、N0/N1、BEN_LVL/BEN_AMP、W-only、S-only 與 gate mask precision/recall。
- **【事實】**所有 VI score maps 保持既有快取；本次 NUM 重算分數 hash 與 H3 `local_boundary_numeric_score_hashes.csv` **144/144 相同**。但本地重生 raw 不等於封存來源 raw；H3 `raw_input_parity.csv` 已記錄 108/108 exact-match=False。故 raw innovation／CP 結論只作探索，score parity 不取代 raw parity。
- **【事實】**runtime：Python 3.14.6、NumPy 2.5.3、SciPy 1.18.1、pandas 3.1.1、scikit-learn 1.9.1；輸入／輸出 SHA-256 與參數見 `run_manifest.json`。最小測試：`python3 -m unittest -v research/core_synthesis_2026_12_02/stage2/agents/S2E_state/test_replay_state.py`（3 passed）。

## 3. 結果

### WS（LOBO 1%）：所有強對照與候選

數值是跨 6 base、base 內條件等權平均；完整 95% CI、paired CI 與正／負 base 數見 `metric_summary.csv`／`paired_deltas.csv`。

| Arm | Weak local AP | 弱召回 | 聯合召回 | 強覆蓋 | SHIFT128 inner64 | FAR（±8 外） | FA episodes/1k | VUS-PR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BASE_LMP | .624 | .625 | .625 | 1.000 | 1.000 | .055 | .068 | .574 |
| ZFUSE | .837 | 1.000 | 1.000 | .940 | .800 | .056 | .367 | .669 |
| ZFUSE_NUM | .888 | 1.000 | 1.000 | .830 | .559 | .023 | 1.100 | .781 |
| TILE_P | .858 | .889 | .889 | .638 | .053 | .010 | .212 | .689 |
| NUM_knn1_m4 | .815 | 1.000 | 1.000 | .659 | .277 | .013 | 1.273 | .681 |
| JOINT_P | **.892** | .889 | .889 | .761 | .269 | .019 | .125 | .702 |
| AR_INNOV_FIXED | .480 | 1.000 | 1.000 | .565 | .066 | .040 | 10.716 | .376 |
| AR_INNOV_ADAPT | .494 | .986 | .986 | .542 | .013 | .011 | 5.748 | .361 |
| CP_STATE | .186 | .319 | .319 | .832 | .514 | **.123** | .222 | .264 |

**【事實】**C2 對每個簡單局部對照都沒有增量：固定尺度 vs NUM 的 WS weak AP 差 −.335 [−.425, −.221]，0/6 正、6/6 負 base；自適應尺度差 −.321 [−.416, −.207]，0/6 正。兩者弱事件 hit 高但 weak-local ranking 弱，false episodes 分別 10.716／5.748 per 1k；自適應尺度使長 SHIFT 內部覆蓋降至 .013（fixed .066），是持續事件 score collapse，而非安全改善。

**【事實】**C1 的 CP_STATE 對強事件內部有局部訊號，但沒有定位優勢：相對 ZFUSE_NUM，WS weak AP 差 −.702 [−.801, −.605]（0/6 正）；far 差 +.100 [+.050, +.149]（6/6 FAR 更高）；強覆蓋差 +.002 [−.153, +.159]；SHIFT128 inner64 差 −.046 [−.442, +.384]（3/3 正負）。相對 TILE_P，它的強覆蓋 +.194 [+.084, +.299]（5/1），inner64 +.461 [+.206, +.717]（5/1），但 far 同時 +.113 [+.062, +.162]（6/0），weak AP 差 −.672 [−.773, −.584]。這是長事件與 halo/背景取捨，不是新方法勝出。

### SAME／NEAR／FAR 分層

下列每格為 `weak-local AP / weak recall / strong coverage / SHIFT inner64 / far / VUS`；episode 數與所有 baseline 的 CI 在 CSV。

| Arm | SAME | NEAR | FAR |
|---|---|---|---|
| BASE_LMP | .540/.917/1.000/1.000/.046/.595 | .532/.542/1.000/1.000/.055/.598 | .798/.417/1.000/1.000/.064/.527 |
| ZFUSE | .762/1.000/.976/.908/.057/.648 | .783/1.000/.940/.783/.064/.692 | .968/1.000/.903/.711/.048/.667 |
| ZFUSE_NUM | .918/1.000/.886/.698/.033/.805 | .857/1.000/.855/.611/.018/.795 | .889/1.000/.749/.370/.018/.743 |
| TILE_P | .780/.875/.660/.039/.014/.669 | .849/.875/.618/.046/.007/.699 | .945/.917/.637/.076/.009/.698 |
| NUM_knn1_m4 | .837/1.000/.667/.302/.013/.690 | .815/1.000/.645/.250/.013/.697 | .792/1.000/.664/.279/.013/.655 |
| JOINT_P | .838/.917/.784/.283/.026/.681 | .869/.875/.766/.327/.014/.719 | .970/.875/.734/.197/.016/.707 |
| AR_INNOV_FIXED | .456/1.000/.575/.072/.038/.397 | .458/1.000/.568/.094/.038/.385 | .527/1.000/.551/.031/.044/.346 |
| AR_INNOV_ADAPT | .477/1.000/.548/.003/.011/.371 | .454/.958/.542/.035/.011/.359 | .550/1.000/.535/.003/.011/.352 |
| CP_STATE | .218/.458/.734/.201/.074/.284 | .122/.167/.868/.635/.097/.251 | .218/.333/.896/.706/.198/.259 |

**【事實】**CP_STATE 的強覆蓋與 inner64 主要由 SHIFT128 撐起，但遠距 FAR 仍高；預測 innovation 的 weak AP 在 SAME/NEAR 沒有超越 NUM/TILE。位置分層沒有顯示局部候選可以取代既有融合。

### S-only、W-only、正常／良性條件

| Arm | S strong AP | S strong coverage | S SHIFT inner64 | S FAR | W weak AP / recall | W FAR / ep | N0 FAR / ep | N1 FAR / ep | BEN_LVL FAR / ep | BEN_AMP FAR / ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BASE_LMP | .953 | 1.000 | 1.000 | .044 | .968/.333 | .073/.405 | .063/.926 | .000/.000 | .080/1.273 | .075/.926 |
| ZFUSE | .930 | .969 | .899 | .059 | .957/1.000 | .009/.231 | .005/.463 | .015/.810 | .030/1.157 | .011/.463 |
| ZFUSE_NUM | .940 | .864 | .617 | .025 | .891/1.000 | .011/.984 | .011/1.157 | .011/1.273 | .035/2.431 | .020/1.389 |
| TILE_P | .883 | .640 | .058 | .008 | .844/1.000 | .018/1.562 | .010/1.389 | .014/1.273 | .034/2.431 | .034/2.199 |
| NUM_knn1_m4 | .862 | .660 | .277 | .014 | .812/1.000 | .013/1.562 | .014/1.620 | .015/2.083 | .023/2.546 | .039/3.125 |
| JOINT_P | .920 | .759 | .257 | .014 | .893/.917 | .018/1.042 | .014/1.620 | .010/1.042 | .025/1.157 | .033/1.968 |
| AR_INNOV_FIXED | .688 | .570 | .069 | .037 | .545/1.000 | .016/8.912 | .010/8.102 | .011/8.218 | .028/10.185 | .090/19.676 |
| AR_INNOV_ADAPT | .693 | .547 | .015 | .012 | .555/1.000 | .010/6.887 | .011/8.102 | .011/8.218 | .016/7.870 | .015/9.838 |
| CP_STATE | .383 | .832 | .514 | .136 | .208/.167 | .015/.231 | .017/.347 | .019/.116 | .087/1.042 | .117/1.389 |

欄位 `N/BEN = point FAR / false episodes per 1k`。表內 BASE_LMP 的 S strong AP 為 .953；其餘全部數字亦可在 `metric_summary.csv` 找到 base-bootstrap CI。**【事實】**BEN_LVL 與 BEN_AMP 對 CP_STATE 分別造成 FAR .087/.117；把「有變點」直接當成「異常狀態」不能通過良性 step／scale 控制。fixed innovation 的 BEN_AMP FAR .090、episodes 19.676/1k；adaptive 尺度降到 FAR .015，卻仍有 9.838 episodes/1k，並把 SHIFT128 inner64 覆蓋壓至 .015。

### Gate／mask 診斷（0.1% LOBO，僅診斷）

| Arm／組別 | 點觸發率 | 任一條件觸發比例 | mask precision / recall |
|---|---:|---:|---:|
| CP_STATE N0 / N1 | .005 / .019 | 各 .167 | 無事件，precision/recall=0 |
| CP_STATE BEN_LVL / BEN_AMP | .053 / .091 | 各 .500 | 無事件，precision/recall=0 |
| CP_STATE W / S / WS | .008 / .159 / .148 | .250 / 1.000 / 1.000 | W .057/.081；S .201/.832；WS .231/.522 |
| CP_STATE S SHIFT128 | .226 | 1.000 | strong-only .357/.665 |
| CP_STATE S SPIKE4 | .092 | 1.000 | strong-only .044/1.000 |

**【推論】**segmentation 有能力把一部分長 level shift 覆蓋成同一狀態段；但 spike 的 mask 幾乎全是假陽性面積，而 SHIFT128 mask 也包含大量事件外區域。這不能直接證成「halo 在段外、長事件在段內」的可部署 attention routing。完整 baseline/candidate 的每個 BEN 條件 trigger、mask diagnostics 及 CI 在 `trigger_by_condition.csv`、`trigger_diagnostics.csv`、`trigger_summary.csv`。

## 4. 反例、辨識界限與排序

1. **BEN_LVL（良性永久 level step）**：持久均值變化和 SHIFT 的狀態邊界形狀相似。若 label-free 原始序列完全相同、只改語義標籤，任何確定性 raw-only segmentation/innovation 方法輸出必相同；必須允許 abstain 或使用外部操作狀態，而非承諾普遍判別。
2. **BEN_AMP／scale confound**：固定尺度誤報；自適應尺度把改變吸收為新常態。須同列分布轉移與事件內 score collapse，不能只看 FAR。
3. **Contextual anomaly**：跨-regime 關係可能就是異常定義；跨段 attention 不必然有害。segment boundary 是歸屬候選，不是 context 一律隔離的授權。
4. **長事件 score collapse**：一步 residual 只亮變點；若更新後預測器快速適應，長事件內部不再驚訝。本輪 `AR_INNOV_ADAPT` 正好呈現這個負結果；若要維持 episode，需保留原 LMP 事件頭而非由 innovation 取代。
5. **自然非平穩與未見動態**：SEAS phase、趨勢、RWS 隨機游走會被 mean-change detector 分段；6-base LOBO 不能保證對新 regime 校準。

**誠實排序：**
1. **雙頭 task split（LMP alert 不覆寫 + raw local location）**：概念上有用的評估／輸出契約，不是本輪通過的方法；local AP 仍輸給 NUM/TILE/ZFUSE。
2. **raw change-point state membership**：對「段內長事件 vs 段外 halo」提出真正不同的資訊來源，但這次 CP score 遠遜簡單對照，BEN/背景 FAR 明顯失敗；只能保留為 attention-mask proposal 的機制假說。
3. **AR one-step innovation**：作 local evidence 候選，但本輪比 NUM_knn1_m4 弱，固定／自適應尺度分別暴露 FP／collapse；目前是重包裝「另一種數值局部分數」，停止主方法主張。

**建議：**本代理不請求 encode。若主模型認為仍需測 C1，先凍結「raw CP state 分段只限制跨段 context、LMP episode 不取消」規則，所有正常／BEN/W/S/WS 同一路由，至少比較 proposal/sham，並以 BEN_LVL、BEN_AMP、contextual anomaly、SHIFT128 coverage、WS FAR/episodes 為共同 gate。單一 attention fork 上限是 3,024 次 global-view forward；加入多個 fork 必須重新核算。

## 5. 交付檔

- `replay_state.py`：CPU replay、LOBO、bootstrap、hash manifest、最小 self-test。
- `test_replay_state.py`：三項 unit tests。
- `condition_metrics.csv`、`metric_summary.csv`、`paired_deltas.csv`：完整 point／episode 結果、分層與配對 CI。
- `thresholds.csv`、`trigger_diagnostics.csv`、`trigger_summary.csv`、`trigger_by_condition.csv`：合法校準與 gate/mask 診斷。
- `regenerated_raw_hashes.csv`、`score_hashes.csv`、`run_manifest.json`：輸入／輸出可重放與雜湊。
