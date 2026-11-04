# Errata E-a／E-b（2026-11-04）— ViT4TS 列讀出名稱與 encoder 取層

> **只附加，不覆寫。** 依 Issue #60 Reviewer comment 6627817022（`ERRATA_DOCS_GO`）。封存的 protocol、script、SHA256、結果 CSV／JSON 與原始紀錄都未改動；受影響的解說文件只在原文之外附加指向本檔的勘誤段落。這份勘誤**不是**重算，也不改任何方法或判定。
> 來源：`research/ram/upstream_audit/CLIP_SCORE_FAILURE_LOCALIZATION_AUDIT.md`（branch `research/ram-design-review`，2c636ef）§1.3。

## E-a　上游列讀出是「最高 25% row 的平均」，不是「0.25 row quantile」

**原始碼（釘選）：**
- 上游 [`model_utils.py` L266–291 `aggregate_anomaly_map`](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/models/model_utils.py#L266-L291)：每一 pixel column 降冪排序，取前 k = ⌈0.25·240⌉ = **60** 個 row 值的**平均**。
- [`model_utils.py` L293–340 `stitch_anomaly_maps`](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/models/model_utils.py#L293-L340)：上面的 column 值以 step 60 px 縫合、重疊處平均。
- [`vision_inference_subproc.py` L19、L106](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/models/vision_inference_subproc.py#L106)：`agg_percent=0.25`。
- 我方主線 `mm/mm1/mm_score.py: fuse`（L70–77）呼叫 `mu.stitch_anomaly_maps(..., 4, 0.25)`。E-ALIGN、E-CONFIRM、MM-1／2／D、RXF、P1、P3、E-LAYER Stage A／B（`elayer_score.py`／`elayer_b_score.py` 的 `m0` → `ms.fuse`；`ponly` → `stitch_anomaly_maps`）都使用上游讀出；各研究的 A0／M0 對已存 FIXED 的 parity gate（≤ 1e−6）也佐證這一點。
- E-CTX `ectx/run/ectx_score.py: fused_time`（L42–53，封存檔，不改）實作的是 `torch.quantile(mp, 0.25, dim=1)`，即每一 column 的**下四分位數**，不是上游讀出。

**錯誤從哪裡來：** VLM4TS 論文正文把這一步描述為每欄取 q-th quantile（q = 0.25）。`vlm4ts_mechanism_audit.md` §2.4 D4（2026-10-24）早已記錄這個論文與程式碼的不一致，並寫明程式碼是「最大 25% 列的平均」；但之後的 E-CTX 設計與文件沿用了論文說法。

**受影響的敘述：**
- `ectx/results/E_CTX_RESULT.md` §3（第 51–58 行）與 Candidate next steps 第 2 點（第 88 行）；
- `ectx/run/E_CTX_RUN_RECORD.md` 第 24 行；
- `ectx/repro/E_CTX_REPRO.md`（遠場上升 29–63% 的描述，以及第 27 行）；
- `elayer/E_LAYER_PREREG.md` §1 第 17 行（封存原件，不改；勘誤見 `elayer/ERRATA_2026-11-04_Ea_Eb.md`）。

| 主張 | 處置 |
|---|---|
| E-CTX E1 = `CONTEXT_EFFECT_OBSERVED`（token drift） | **不變**（不經過列讀出） |
| E-CTX E2 = `NO_HARMFUL_SPILLOVER_DETECTED`（patch 層級 FAR） | **不變**（不經過列讀出） |
| E-CTX repro `REPRODUCED_EXACT`；E-CTX-1 未觸發 | **不變** |
| E-CTX 觀察 4（編輯 column 中、前景 patch 超過 τ 的偵測率；B6 較局部） | **不受 E-a 影響**（patch 層級）；但受 E-b 影響，見下 |
| E-CTX §3「融合時間分數」：遠場 Δt（SPIKE +0.0150／+0.0097／+0.0080）、argmax 落在編輯 column 的比例（28／24／42／22% vs BENIGN 7.6%）、repro 的「遠場上升為局部的 29–63%」 | **改為範圍限定**：這些只是**下四分位數單窗讀出**的性質，**不代表**上游或主線 ViT4TS 的時間分數 |
| E-CTX §3 事後假說「每欄平均 6.7/15 列為前景 → 0.25 分位數由空白 patch 決定 → 時間分數主要是 context 讀出」 | **撤回**（就上游讀出而言）。下四分位數本來就偏向低值列，所以在那個讀出下「由背景決定」幾乎是必然；對上游的最高 25% 平均，背景只會在前景 row 很少的 column 造成稀釋，這是**待驗假說**（見 audit 設計） |
| E-CTX Candidate next step 2「哪些 row 決定 0.25 分位數」 | **改寫為**：哪些 row 進入上游的最高 60 row（由 audit 設計 AUDIT-1 處理；尚未授權） |
| E-LAYER Stage A／B 所有數字與判定（含 `STAGE_B_HARM`） | **不變**（實際 scorer 用上游讀出；只有預註冊文字的名稱寫錯） |

## E-b　A0 token 是「最後一個 block 經 `ln_post`、未投影」的 patch token；B6／B9 沒有經過 `ln_post`

**原始碼（釘選）：**
- 上游 [`clip_vision.py` L79–88、L127](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/models/clip_vision.py#L127)：`ViT-B-16-plus-240`、`laion400m_e31`、`output_tokens=True`、width 896、patch 16；`_, patch_tokens = self.model.encode_image(image)`。
- open_clip v3.2.0（tag commit 6f93905；與 kuo 安裝的 wheel 檔逐位元相同）[`transformer.py` L800–823 `VisionTransformer._pool`](https://github.com/mlfoundations/open_clip/blob/6f939057c792a2f3d4d58df748de60ca47c4aed4/src/open_clip/transformer.py#L800-L823)：預設 `pool_type='tok'`、`final_ln_after_pool=False` 的分支是 `x = self.ln_post(x)`，然後 `tokens = x[:, 1:]`。[L907–916 `forward`](https://github.com/mlfoundations/open_clip/blob/6f939057c792a2f3d4d58df748de60ca47c4aed4/src/open_clip/transformer.py#L907-L916)：`proj` 只作用在 pooled，不作用在 tokens。
- **實際輸出形狀：** E-CTX 封存 scorer `ectx_score.py` L35 斷言 A0 每張影像 `t.shape[1:] == (225, 896)`、B6 為 225 個 patch token。E-CTX v1 正式執行（2,878 次 forward，gate 全過）沒有觸發這個斷言。
- E-LAYER／E-CTX 的 B6／B9：`elayer_score.py` L27–28、`ectx_score.py` L27–28 對 `transformer.resblocks[5]`／`[8]` 註冊 forward hook，取輸出的 `o[:, 1:, :]`。這是該 block 之後的**殘差流**，沒有經過 `ln_post`。
- 先前紀錄：`vlm4ts_mechanism_audit.md` §A11 與 §2.4 D5、`evidence/vlm4ts_optimization_points.csv` C06、`vlm4ts_o1_temporal_scale/README.md` O7 已寫明「最後一層、經 ln_post、未投影」。D5 當時把論文「penultimate」的語意標為 UNVERIFIED。

**含意：**
- 文件應寫「最後一個 block 輸出經 `ln_post` 的未投影 patch token」，不要寫論文用語「penultimate feature map」。
- E-LAYER 的 B6／B9 − A0 同時改變兩件事：(1) 取用深度；(2) 是否經過最後的 LayerNorm（`ln_post` 的逐 token 置中、縮放與仿射 γ／β）。cosine 距離對純縮放不變，但對置中與仿射參數不是不變的。因此「較淺層 → 較局部 → A3 較好／unread 較差」**不能只歸因於深度**，還混入了讀出正規化的差異。E-CTX 觀察 4 的 A0 vs B6 局部性比較也有同樣的混淆。

| 主張 | 處置 |
|---|---|
| E-LAYER `STAGE_B_HARM`（B6 − A0 −0.0501 [−0.0889, −0.0124]）與所有 arm 的實測數字 | **不變**（既定 arm 之間的實測差異） |
| 「B6 的差異來自較淺層較局部」（E-LAYER Stage A 結果第 3 點、E-CTX 觀察 4 的解讀） | **縮小**為：B6 與 A0 同時在深度與 `ln_post` 上不同，目前無法分離 |
| 「ViT4TS 使用 penultimate feature map」 | **更正**為上述程式事實 |

## 交叉引用

- `ectx/results/E_CTX_RESULT.md`、`ectx/run/E_CTX_RUN_RECORD.md`、`ectx/repro/E_CTX_REPRO.md`、`elayer/README.md`、`elayer/resultsA/E_LAYER_A_RESULT.md`、`vlm4ts_mechanism_audit.md`：末尾附加勘誤段落，指向本檔。
- `elayer/ERRATA_2026-11-04_Ea_Eb.md`：封存預註冊的旁附勘誤。
- `research/paper/CORRECTIONS_Ea_Eb.md`：論文證據地圖與限制的交叉引用。
