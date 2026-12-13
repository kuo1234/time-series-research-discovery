# S2F｜Representation／attention：halo 與長事件內部 token

**日期：2026-12-03｜狀態：DEV-only 探索；非確認性結論**

## 摘要

- 只讀 6 個已曝光 DEV base、144 組 P1 token／score 與 108 組 I1 `c`/`c̃` 配對；CONFIRM 未讀取。
- 本輪新增 **0 ViT forward、0 encode、0 GPU 秒**；CPU LOBO 與 token scorer replay 約 129.6 秒。
- `BASE_P` 的 CPU scorer replay 與封存分數 max |Δ|=`3.87e-8`，確認評分路徑 parity。
- halo 與 SHIFT128 內部可被 token 特徵有限區分：LOBO AUC `.694`；相對 global-only `+.024 [-.039,+.092]`，不確定。
- tile 特徵沒有讓 c̃ 位移更「安全」：halo 預測 R² `.339`，SHIFT128 內部 `.223`；學到的是 c̃ 目標，不是已識別的純污染方向。
- 將預測位移套入 P-only scorer 後，WS 弱局部 AP／召回幾乎不變；長事件內部覆蓋反而小幅下降。
- 最強的 context-attribution 結果仍是 H3 的 **oracle-assisted** `FZ_TRIM_TILE`，不能當成可部署方法，也不能把其增益歸因於本輪 representation correction。
- 排序：保留「context 歸屬」作有條件方法假說；先做單一 ID3 機制 fork；不推薦 c̃ 線性殘差或無差別抑制 context。
- 下述未執行 fork 預算為 3,024 full-image inputs + 3,024 個 final-3-block suffix branches，共 **6,048 路徑執行**；需另行授權。

## 1. 範圍與重現

### 資料與分析

- 6 個 base：AR2、SEAS、RWS 各兩個 DEV base；144 組 P1 條件，其中 108 組有 I1 `c`/`c̃` 對照，36 組 N0/N1/BEN/W 沒有 c̃。
- 分析以 base 為推論單位；ridge/logistic 採 leave-one-base-out（LOBO）。投影為兩組固定 seed 的 32-D 正交基底；ridge 用其他五個 base 的 S/WS `c̃−c` 目標訓練。
- 另以 frozen P-only OEWK scorer 重放預測 token 修正，並重用封存的 P1、phase-2 分數作對照。每個臂各自用其他五個 base 的 N0/N1 分數校準 1%／2% 門檻；配對 CI 以 6 個 base bootstrap，不把時間點當 iid。
- 同一 learned transform 無條件套用全部 144 組件，沒有以 c̃ 是否存在作 router。token scorer 在 CPU 執行，沒有呼叫 ViT。
- `token_score_parity.json`：首個 N0 條件的 `BASE_P` max |Δ|=`3.8691e-8`；執行範圍、hash 與資源記錄見 `run_manifest.json`。

### 產物

- 程式：[`analyze_repr.py`](analyze_repr.py)（`--self-test` 通過）。
- LOBO token 預測：[`ctilde_prediction_summary.csv`](ctilde_prediction_summary.csv)、[`ctilde_prediction_lobo.csv`](ctilde_prediction_lobo.csv)。
- halo／長事件分類：[`halo_long_probe_summary.csv`](halo_long_probe_summary.csv)、[`halo_long_probe_lobo.csv`](halo_long_probe_lobo.csv)。
- P-only 分數重放：[`token_score_summary.csv`](token_score_summary.csv)、[`token_score_paired_deltas.csv`](token_score_paired_deltas.csv)、[`token_score_conditions.csv`](token_score_conditions.csv)、[`token_score_thresholds.csv`](token_score_thresholds.csv)、[`token_score_scale.csv`](token_score_scale.csv)。
- 統一套用位移與資源/hash：[`unified_routing_displacement.csv`](unified_routing_displacement.csv)、[`run_manifest.json`](run_manifest.json)。遠端逐條 score cache 留在 `~/core2612/S2_S2F_repr/candidate_score_store/`。

## 2. 主要結果

### 2.1 c̃ 位移可預測，但不等於「只去 halo」

以下是 global+tile ridge 的 base-equal 平均值（95% CI；評估資料為 S/WS 的 held-out base）：

| 區域 | c̃ 目標位移／token | 預測更新／token | 預測／真實位移 norm | cosine | ΔR² |
|---|---:|---:|---:|---:|---:|
| 全部 | .300 | .154 | .525 | .598 | .176 `[.119,.226]` |
| halo 8–60 | .609 | .240 | .395 | .621 | .339 `[.316,.359]` |
| SHIFT128 內部 64 | .769 | .218 | .285 | .562 | .223 `[.200,.247]` |
| 強事件本體 | .953 | .308 | .323 | .625 | .305 `[.287,.323]` |
| 弱事件本體 | .186 | .171 | .557 | .574 | .158 `[.041,.246]` |

`c̃` 把強事件像素移除，因此目標本身不只包含 halo 改變。長事件內部目標位移（.769）比 halo（.609）更大；即使預測只重建約 29% 的長事件位移 norm，套用方向仍可能刪減有用的 context。tile 特徵相對 global-only 對 halo R² 由 `.308` 增至 `.339`，但對 SHIFT128 內部僅 `.214→.223`，弱事件則 `.168→.158`。不能把這項 c̃ 預測解讀成污染方向已被分離。

### 2.2 halo 對長事件內部的分類能力有限

僅在 S/SHIFT128 案例上，以 LOBO logistic probe 分 halo 8–60 與 SHIFT128 中央 64 點 token：

| 特徵 | AUC `[95% CI]` | Balanced accuracy | AUC 配對差 vs global |
|---|---:|---:|---:|
| global token | `.670 [.595,.727]` | .630 | — |
| global + tile + cosine | `.694 [.564,.800]` | .643 | `+.024 [-.039,+.092]` |
| 再加 cross-view disagreement | `.694 [.562,.802]` | .643 | `+.024 [-.042,+.089]` |

5/6 held-out base 的 AUC 高於 .5，但 tile 增量 CI 跨 0；cross-view disagreement 沒有再增加 AUC。現有特徵不夠支持可靠的逐 token router。

### 2.3 下游 scorer：c̃ 預測沒有帶來可用增量

各臂自有 LOBO N0/N1 門檻下的 WS 絕對平均：

| 臂 | 弱局部 AP | 弱召回@1% | 強覆蓋@1% | SHIFT128 inner64 | far point | VUS-PR |
|---|---:|---:|---:|---:|---:|---:|
| BASE_P | .810 | .806 | .977 | .917 | .044 | .612 |
| CORR_GLOBAL_TILE_P | .810 | .806 | .975 | .909 | .043 | .613 |
| TILE_P | .858 | .889 | .638 | .053 | .010 | .689 |
| ZFUSE_P | .892 | 1.000 | .863 | .567 | .039 | .681 |
| FUSE_CORR_TILE_P | .892 | 1.000 | .862 | .566 | .039 | .681 |
| ZFUSE | .837 | 1.000 | .940 | .800 | .056 | .669 |

`CORR_GLOBAL_TILE_P−BASE_P` 的 WS 弱局部 AP 配對差為 `.000 [-.001,+.001]`、弱召回差為 0、VUS `+.001 [.000,+.002]`；但強覆蓋差 `−.002 [-.004,0]`、SHIFT128 inner64 差 `−.007 [-.015,-.002]`。S-only 的強覆蓋差 `−.003 [-.005,0]`、inner64 差 `−.010 [-.018,-.001]`。分數變化非常小，沒有弱事件救援。

`FUSE_CORR_TILE_P` 幾乎等同 `ZFUSE_P`（WS 弱 AP、召回、far、VUS 四捨五入相同；SHIFT 差約 −.002）。它相對 `ZFUSE` 的數字差異混合了 P-only/TILE_P 分支與 LMP/TILE 融合差異，不能歸因給 c̃ correction。

安全切片也沒有顯示 correction 增量：W-only 弱召回 `BASE_P=.583`、`CORR_GLOBAL_TILE_P=.583`，而 `TILE_P`／`ZFUSE` 為 1.000；N0/N1/BEN_LVL/BEN_AMP 的 correction FAR 分別為 `.030/.008/.061/.045`，相對 BASE_P 的 `.030/.008/.062/.045` 幾乎相同。tile 分支雖有更低 FAR，卻伴隨 SHIFT128 內部覆蓋大幅降低。

統一套用的 global+tile 更新在七個 family 的相對 token 位移均值為 `.154–.170`；output cosine `.986–.988`、norm ratio `.956–.966`。分數小變化不是因為只對某些 condition 停用 correction。

## 3. 候選排序與反例

以下是研究優先序，不是部署推薦。

| 排序 | 候選 | 支持 | 反例／限制 | 判決 |
|---|---|---|---|---|
| 1 | **Context attribution：只限制事件外 token 讀取事件內 context** | H1–H3 的 fixed-renderer/token 證據支持 context 會流向同窗其他 token；H3 的 `FZ_TRIM_TILE` oracle-assisted WS：weak-local AP `.952`、weak recall `1.000`、VUS `.801`，相對 ZFUSE 的 VUS `+.132 [.072,.195]`、far `−.032 [-.044,-.019]`。 | `FZ_TRIM_TILE` 遮罩外仍使用完美 c̃；強覆蓋 `.891`、SHIFT inner64 `.735`，低於 ZFUSE `.940/.800`。H3 `OR_FULL_LMP m=8` 的 weak AP 雖為 1.000，weak recall 只有 `.417`、weak coverage `.391`，低於 BASE_P 的 weak recall `.806`。 | **保留為有條件方法假說**；先證明 attention 機制，c̃ 不預設為純 nuisance。 |
| 2 | **K3 identity-attention fork（末三 block）** | 可直接檢驗減少 query context 是否降低 halo Q；可從同一 activation fork，避免重跑 patch embedding。 | E-READ 在不同 Yahoo benchmark 的末三 block identity attention 使 TARGET VUS `−.028 [-.040,-.014]`；不是同一 I1 task，但反對把 identity attention 當普遍修正。 | **機制 pilot，不是 detector 候選**。 |
| 3 | **global+tile 局部 token router／分類器** | AUC `.694`，5/6 base 高於隨機；tile 比 global-only 點估計多 `.024`。 | AUC 增量 CI `[-.039,+.092]`；加 view disagreement 沒改善；沒有在分數上驗證出安全 routing。 | 僅保留為診斷特徵，不上線、不加 adapter。 |
| 4 | **LOBO c̃-targeted 32-D ridge residual** | 位移預測 R² 全區 `.176`，halo `.339`；同一更新可無 router 地套用 144 組。 | scorer 弱 AP／召回不變，SHIFT128 覆蓋小幅下降；c̃ 目標同時改變強事件本體。 | **停止作為分數修正候選**；可保留作可否證診斷。 |

額外反例：H2 context-matched memory 雖降低 halo，SHIFT128 內部 coverage 仍下降 `.141`（5/6 base）；E-READ 的 identity-attention 結果也依 block 深度、memory 與 readout 交互而變，不能簡化成「淺層更 local」或「移除 attention 即去污染」。相關既有數字與限制見 [B report](../../../agents/B_attention/B_ATTENTION_REPORT.md)、[H2 report](../../../agents/H2_ctxmem/H2_CTXMEM_REPORT.md)、[E-READ result](../../../../independent_review_2026_11_14/eread/EREAD_RESULT.md)。

## 4. 分級結論

### 已驗證事實

1. 同一 P-only scorer 可在 CPU 重現 `BASE_P`，max |Δ|=`3.87e-8`；此輪沒有新增 ViT forward。
2. c̃ 位移的 held-out 線性可預測性有限；tile 特徵略提高 halo 與強事件預測，但沒有提高弱事件預測。
3. halo／SHIFT128 分類只有中度辨識力；tile 的配對 AUC 增量未確定，view disagreement 無額外收益。
4. LOBO c̃ residual 的 P-only 下游效能近似 BASE_P，對 W-only 弱召回沒有改善，且 SHIFT128 inner64 略降。

### 合理推論

- 強事件 context 同時可能支持長事件內部讀出、又使事件外 token 改變；「halo」與「事件內部 context」不能只靠同一 c̃ subtraction 目標分開。
- 表徵診斷支持 context attribution 作為機制問題，但目前沒有證明哪個 block/head 負責，也沒有證明限制注意力流向能同時保留弱事件與長事件。

### 未驗證假說

- 若對事件外 query 限制讀取 event-token，能否降低固定 renderer 下的 H1 query term，同時保留 SHIFT128 內部與 W/benign/N 的操作點。
- tile-local evidence 能否產生比 c̃ 更安全的 mask 邊界；目前 AUC 和 score replay 均不足以支持答案為「能」。

## 5. 未執行的預先判定 fork（需另行授權）

**目的僅是檢驗 K3 機制，不直接宣稱方法效能。** 使用現有 deterministic DEV renderer 的 6 bases。每 base 選 9 組 S/WS 配對：S-SHIFT128 的 SAME/NEAR/FAR、WS-SHIFT128 的 SAME/NEAR/FAR、WS-SPIKE4 的 SAME/NEAR/FAR，共 54 對；另納入全部 36 組無 c̃ 的 N0/N1/BEN/W 條件作操作點安全檢查。

**Forward-fork 計數：**

- 54 對 c/c̃ × 21 views = 2,268 張；36 個 N0/N1/BEN/W 條件 × 21 views = 756 張。
- 對共 3,024 張輸入各做一次標準 ViT forward，記錄 block 9 輸出／final-3-block 輸入；從該 activation fork 一次 ID3（末三 block attention 改為 identity，保留投影、residual、MLP）。
- 對同一批 activation 做 3,024 次 final-3-block suffix replay。總計 **3,024 full-image forward + 3,024 suffix branch = 6,048 路徑執行**；不做全模型重跑的多參數 sweep。預留 GPU ≤0.25 小時、峰值記憶體 ≤8 GB；實測超出即停。

**固定比較與判定：**

1. 技術 gate：未介入 FINAL token 對既有 cache max |Δ|≤`1e-4`、min cosine≥`.9999`；P-only／LMP scorer parity≤`1e-5`。任一不過即停止。
2. 主要機制量：固定 reference 為同條件 `c_FINAL`，比較 `Q_FINAL=s(c_FINAL,c_FINAL)−s(c̃_FINAL,c_FINAL)` 與 `Q_ID3=s(c_ID3,c_FINAL)−s(c̃_ID3,c_FINAL)`；另以既定 I1 decomposition 報 P-only 與 LMP，不把 reference 變化混入主要 query effect。
3. 支持門檻：ID3 對 H1 query term 的減幅中位數≥50%、至少 5/6 base 同方向、base-bootstrap 95% CI 下界>0；H2/H3 不得反向增加。
4. 安全門檻：WS weak-local AP 配對差 95% CI 下界≥−.02、WS 弱召回差≥−.05、強覆蓋差≥−.05、SHIFT128 inner64 差≥−.10；W-only 弱召回差≥−.05。對 N0/N1/BEN_LVL/BEN_AMP/W 各組，point FAR 配對差 95% CI 上界≤+0.01、false episodes/1k 差上界≤+0.5。門檻以 base 為單位報告，不以 3,024 張圖當獨立樣本。
5. 若機制 gate 未過，停止 attention-surgery 方法線；若機制通過但安全 gate 未過，只報機制、不部署。只有兩者都通過，才另提一個小型、固定規則的非對稱 context-mask fork；不直接假定 c̃ mask 等於可部署 mask。

此提案依賴已曝光 DEV，bootstrap 不能替代 source-disjoint 確認；本輪沒有執行以上 forward，也沒有使用 CONFIRM。
