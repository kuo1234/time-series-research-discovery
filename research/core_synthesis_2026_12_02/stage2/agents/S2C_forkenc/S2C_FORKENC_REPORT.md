# S2C_forkenc｜Encode 可行性與 forward-fork 驗證

執行模型：`openai/gpt-6-luna`，variant `xhigh`。
- **【事實】** 正確遠端環境重放 DEV：raw 144/144、global render 144/144、tile render 144/144、I1 c̃ render 108/108 全部 exact。
- **【事實】** Fork encoder 的 P1 無介入重編 max|Δ|=0、min cos=0.99999994；全允許 attention mask 路徑亦逐值相同。
- **【事實】** CPU 單元測試 7/7 通過；Gold `key_block` 與固定 renderer `linear_interp` 的 I1 測試各只編 6 個重疊 view。
- **【事實】** 共 182/200 次 ViT image-forward，GPU 約 1.323 秒；ledger 本機／遠端完全相同。
- **【事實】** batch-64 throughput：無遮罩 197.52 img/s；全層 key-block 146.19 img/s；7,000 forwards 估計約 0.00984／0.01330 GPU 小時。
- **【推論】** NumPy 2.5.3 本機 0/144 raw hash exact 與遠端 raw 值僅約 1e-14 的浮點差異相容；不能把這種差異當成來源序列相同的 byte-level parity。
- **【假說】** Gold mask 外 token 與 c̃ 的 cosine 改善僅為單條件 sanity；不構成方法效果或 deployable 證據。

## 1. Raw／render parity（0 encode）

【事實】重放程式 `parity_replay.py` 直接使用遠端 `~/i96_r1/code_v5` 與其 `vendor_i94`，只產生 `fx.bases("DEV", n_per_gen=2)` 六個 DEV base。採 H1 `raw_sha` 定義（連續 little-endian float64 bytes 的 SHA-256）；P1 image hash 使用連續 uint8 array bytes，與 `p1_cache.py:34–35, 153–154, 178–179` 相同。遠端 NumPy 為 1.26.4。

| 比較 | exact | 最大差異 |
|---|---:|---:|
| raw vs `agents/H1_replay/results/full_replay/verified_raw_inputs.csv` | 144/144 | byte/hash exact；Δ=0 |
| raw vs P1 `plan.json` raw hash | 144/144 | byte/hash exact；Δ=0 |
| P1 global render vs `cache_manifest.json` | 144/144 | pixel hash exact；Δ=0 |
| P1 tile render vs `cache_manifest.json` | 144/144 | pixel hash exact；Δ=0 |
| I1 c̃ render vs `~/i102/out/i1/ledger.jsonl` | 108/108 | pixel hash exact；Δ=0 |

全批無 mismatch，故無 mismatch 個案需報最大差異／原因。版本與來源：遠端 Python 3.12.3、NumPy 1.26.4；`i96_core.py` SHA `b67be82f…df9f1f8`、`vendor_i94/i94_pipeline.py` SHA `ac1d3472…d8c1128c`、`i94_fixture.py` SHA `32634634…a0484300`。P1 `plan.json` SHA `c9591402…0136f0`、P1 `cache_manifest.json` SHA `a0e82d49…e46dfa18`、I1 ledger SHA `f2d4965c…af5c67e`。

輸入 H1 `verified_raw_inputs.csv` SHA-256 `de0319a6…525c8fdf`；`parity_replay.py` SHA-256 `e6040ec8…bce7a047`。本次 raw/render summary SHA-256 `12f0807c…d864c626`、case CSV SHA-256 `7a779b23…fa9e1283`、GPU parity JSON SHA-256 `9f9f72d1…ad5514a6`。

### NumPy 版本差異診斷

【事實】以本機 NumPy 2.5.3 重生相同 DEV fixture，與遠端驗證 raw 比較為 **0/144 exact**（其中包括 H3 使用的 108 條 S/WS）。單條 `AR2_202612010001|WS|SPIKE4_a0.4|SHIFT128_a3|NEAR`，本機與遠端 raw 有 1,289/1,440 個 float 不同，max|Δ|=`1.0658141e-14`、mean|Δ|=`1.64696e-15`；兩者前段值一致，第一個差異在 index 102。分解同 seed RNG：`random_raw` 與 `standard_normal` 完全相同；`chisquare(5)` 有 170/1,940 個浮點值不同（max=`8.8818e-15`），`standard_t(5)` 有 167/1,940 不同（max=`2.6645e-15`）。

【推論】本夾具 AR2 raw 以 `Generator.standard_t(5, ...)` 產生創新項，之後經 AR 遞迴傳播；不同 NumPy 版本的 chi-square／Student-t 浮點分布轉換出現極小 round-off 差異，而 SHA-256 要求 byte 相同，因此本機 raw hash 會 0/144（H3 子集亦可為 0/108），但數值差仍約 1e-14。這不是 pixel renderer 不同的證據；遠端正確環境的完整 raw、render parity 均已另行 exact 驗證。

## 2. Forward-fork encoder API

`s2_fork_encoder.py` 的 `ForkEncoder` 繼承 `i96_core.Encoder`：沿用權重 SHA 檢查、灰階 `[0,1]` 複製成 RGB、無 CLIP mean/std、stride-16 patch embedding、位置嵌入、layer-12 `ln_post` 讀出；`intervention=None` 直接走原 `_forward`。`tokens(imgs, layers=(...), intervention=...)` 可回傳一或多層，非第 12 層仍使用共同 `ln_post`。

`Intervention(mode, layers=1..12, ...)` 的每張影像各自建 mask；`True` 表示禁止 query→key，實際送給 open_clip `nn.MultiheadAttention` 的 additive mask 為 `[B*heads,N,N]`：

- `key_block`：`key_tokens` 是 **0-based、row-major、排除 CLS** 的遮罩內 patch token 集 K；遮罩外 query 禁止讀取 K。內側 query 預設不受限；`symmetric=True` 另禁止內側 query 讀取遮罩外 patch。`cls_mode` 支援 `none`、`cls_blocked_from_in`、`out_blocked_from_cls`、`both`。
- `identity`：patch token 只看自身；`include_cls=True` 時 CLS 亦只看自身，否則 CLS query 不限制。
- `local_window`：每個 patch query 可看全部列、欄距 ±`window` 的 patch；`include_cls` 控制 CLS 是否作為 key，並使 CLS query 保持全域。
- `allow_all` 產生全允許 mask，專供 kernel/parity 控制。

`footprint(time_mask, view_start, spill_px=1, rule="any"|"majority")` 將 global time 點映射到 240 個 pixel 欄（pixel p 對應 `s+p`）、16 px patch 欄與全部 15 列 patch token。折線會連接相鄰時間點，遮罩邊界線段可能延伸到相鄰像素欄；`spill_px=1` 保守擴張一欄。`any` 是 patch 任一像素命中，`majority` 是超過 8/16 像素命中。

`repair_render(x, own_fit, time_mask, mode)` 固定使用原條件 c 的 `Own.fit`。`linear_interp` 以未遮罩點插值；`linear_interp_noise` 使用鄰近未遮罩殘差做 block bootstrap（預設固定 seed `20261203`、block 8）。回傳只含遮罩重疊 view 的新 render（`RepairResult.images_by_view`）；未重繪 view 由呼叫端原樣沿用舊 token。

## 3. 測試與 GPU parity（DEV only）

【事實】CPU 測試 `test_s2_fork_encoder.py`：7/7 通過，涵蓋 key/CLS/symmetric mask、identity/local-window/all-allowed、footprint any/majority/spill、view overlap、固定 Own fit 修補、seeded residual bootstrap；不呼叫 ViT。

【事實】GPU：DGX Spark GB10，torch 2.13.0+cu130、open_clip 3.2.0、batch 64；權重沿用 `i96_core.Encoder` 的 SHA-256 檢查（`8fb26589…b36facba`）。P1 `AR2_202612010001|S|SHIFT128_a3|SAME` 的 21 張：

| 檢查 | forwards | max|Δ| | min cos | 結果 |
|---|---:|---:|---:|---|
| 無介入 vs P1 cached tokens | 21 | 0 | 0.99999994 | 通過 |
| 全允許 mask vs 無介入 | 21 | 0 | 0.99999994 | 逐值相同，未觀察到 mask kernel 差異 |

【事實】I1 sanity 條件 `AR2_202612010001|WS|SPIKE4_a0.4|SHIFT128_a3|NEAR` 的 gold strong span 為 `[420,548)`，重疊 views `[4,5,6,7,8,9]`，各 view 的遮罩 token 數為 `[60,120,135,135,75,15]`。全 12 層 `key_block` 僅編 6 張；遮罩外 810 tokens 對 I1 c̃ 的 cosine：fork min/mean/median `−0.1364/0.9010/0.9270`，原 c min/mean/median `0.1085/0.8548/0.8755`。同條件 `linear_interp` 固定 renderer 也只重繪／編 6 張；對 c̃ 的全 token min/mean/median `0.3269/0.9129/0.9544`，遮罩外 `0.6055/0.9487/0.9715`。這是 n=1 的 token sanity，不是方法比較或效能結論。

## 4. Throughput、ledger 與限制

| batch-64 路徑 | 時間 | img/s | 7,000 forwards 估計 |
|---|---:|---:|---:|
| 無遮罩 | 0.3240 s | 197.52 | 0.00984 GPU 小時 |
| 全層非空 key-block | 0.4378 s | 146.19 | 0.01330 GPU 小時 |

【事實】ledger 六筆：P1 無介入 21、全允許 mask 21、Gold key-block 6、linear_interp 修補 6、throughput 無遮罩 64、有遮罩 64，合計 **182 forwards**、1.3230 GPU 秒；`n_new_input_images` 合計 33（重用已送入的 P1 images 之 mask/throughput 路徑記 0，但其 forwards 仍逐張計數）。兩份 ledger SHA-256 完全相同：`6224caaf…424d40f1`。Forward code bundle SHA-256（`gpu_pilot.py`＋`s2_fork_encoder.py`）=`94a2d801…7a654b15`；每列另含 inputs SHA。未產生、讀取或解封 CONFIRM 資料、token 或標籤。

【風險／推論】softmax 遮罩會改變剩餘 key 的重新正規化；即使無遮罩外直接 K 邊，外側 token 統計仍可能變動，正式方法必須配同成本 sham。Pixel spill 與 patch any/majority footprint 不等價；CLS 在 `cls_mode=none` 可先聚合遮罩內資訊，再跨層間接回流。此次 key-block 是 `cls_mode=none`，且沒有 sham、沒有評分 pipeline 的介入結果，不能據此推斷有效性；正式測試需分開 CLS 控制、sham 與 token-level/操作點證據。

## 5. 檔案

- 程式與測試：`s2_fork_encoder.py`、`gpu_pilot.py`、`parity_replay.py`、`test_s2_fork_encoder.py`
- parity：`raw_render_parity_summary.json`、`raw_render_parity_by_case.csv`、`gpu_parity.json`、`pilot_inputs.json`
- ledger：`research/core_synthesis_2026_12_02/stage2/ledger/S2C_forkenc.jsonl`
- 遠端執行記錄：`gpu_pilot.log`；唯讀 P1/I1 快取未修改。

## Erratum 1（Sol R1，2026-12-03；僅追加，不改以上原文）

### 配額、測試與 GPU 前置 gate

- **【事實】** 本次只做 CPU/render、零 encode parity 與 mock 測試；未呼叫 ViT forward 或 `gpu_pilot.main()`。本機及遠端 S2C ledger SHA-256 均為 `6224caaf44acb1c8b250f3d15f5d0ba75498db63a63e7c68c4bb3398424d40f1`，`ledger_total()` 仍為 **182**，沒有新增 ledger entry。
- **【事實】** 遠端 CPU venv 測試 **15/15 通過**，包含 forward mock 拋錯後 reservation/result 都落盤、失敗 reservation 仍計入用量，以及 parity/source 漂移時 GPU render gate fail-closed。
- **【事實】** 最新零 encode parity 為 raw H1/P1 plan **144/144**、原始 render **144/144**、tile render **144/144**、I1 c̃ render **108/108** exact。遠端 Python 3.12.3、NumPy 1.26.4。`raw_render_parity_summary.json` SHA-256=`0ef827ee2aedae392bde0092cb1aae1349895c514ede2bb47d76f892937a400f`；case CSV SHA-256=`7a779b23fe0df1aa4b00e86f2f3d3b17affef10708abb8c88aa4d30dfa9e1283`。
- **【事實】** 以 CPU-only harness 執行 `validate_render_gate()`，stub 已核准 runtime identity，未查詢 CUDA 裝置；runtime/source/archive artifact SHA gate 全數通過。source manifest 與 parity replay 一致（`gpu_pilot.py` SHA `b7688299…ecb1aee`、`parity_replay.py` SHA `a81b0a42…962c52d`、encoder SHA `25b676c8…001190`、ledger SHA `7685aa01…39e8f59`）。i96 core、i94 pipeline、fixture SHA 與 parity summary 所記錄值一致。這是 preflight/hash 驗證，不代表本次實際 GPU runtime 或 forward 已執行。
- **【事實】** `encode_logged()` 在 dispatch 前比對原條件 pixel SHA、source view 對應影像；修補影像另記 forward-image bytes SHA 與 recipe SHA。Reservation 先於 CUDA sync／tokens 呼叫落盤，失敗仍保守計數。

### API 語義補充

- **【事實】** `identity` 預設是 patch-to-patch identity：各 patch 只看自身，CLS 相關邊開放；`include_cls=True` 時 CLS 與 patches 均只看自身，完整隔離。
- **【事實】** `spill_px` 是 sample/time domain 的 redraw-selection margin：修補時將選窗向遮罩邊界外擴張指定的相鄰樣本數；它不是直接把影像 pixel mask 膨脹。幾何 `footprint()` 保留作對照，raster footprint 則以同一 view 原始 render 與修補後 render 的實際 pixel-column 差異計算。

### 六個 DEV base 的 S2B mask／Gold／raster／c̃ 對照

- **【事實】** CPU audit 涵蓋 6 bases、144 conditions、1,440 個 candidate masks、120 個有 Gold 的 conditions、108 個 c̃ conditions，共輸出 30,240 筆 view-level rows。raw 對 H1、P1 manifest 為 144/144 exact；原始 image 對 P1 render hash 為 144/144 exact；c̃ image 對 I1 ledger render hash 為 108/108 exact。Gold strong spans 共 7,128 個時間點（跨條件加總），細節及各 view spans 在 `raster_footprint_by_view.csv`。
- **【限制／事實】** S2B 沒有可用的 archived mask arrays，因此不能宣稱 bit-for-bit mask 重現；此處以 label-free candidate reconstruction 對照 archived diagnostics 的 mask point counts 及 archived forward-view requests。`s2_manifest.json` 記載的 harness SHA 為 `3280a8ad…6572316`，目前 `s2_harness.py` SHA 為 `3e4ee846…1a5eec0`。對 `GATE_CP_SEGMENT_NUM/TILE` 採用歷史 `CP_SEGMENT_PM32`（±32 search）規則後，1,440 rows 的 mask point counts 與 forward-view requests mismatch 均為 **0**；若直接用目前 preregistered in-gate rule，則分別有 **26** 個 point-count rows、**8** 個 view rows 不同。故下表 CP_SEGMENT 數值代表歷史存檔重建規則，不代表目前規則輸出。
- **【事實】** 下表為各 method 跨 144 conditions 與 21 views 的加總；patch 欄位的 `raster-only/geometry-only` 分別是 raster repair footprint 相對於幾何 footprint 的差集大小。c̃ 為相同條件原始 c image 與 I1 c̃ image 的實際 pixel 差；其 pixel/patch 欄加總在各 method 相同。

| Method | Mask points | Mask ∩ Gold-strong points | Repair raster pixel/patch columns | Raster-only / geometry-only patches | c̃ pixel/patch columns | c̃-only vs geometry / repair patches |
|---|---:|---:|---:|---:|---:|---:|
| DECAY_DET_TRIM_NUM | 7,822 | 5,651 | 32,875 / 2,605 | 48 / 0 | 29,828 / 2,266 | 314 / 311 |
| DECAY_DET_TRIM_TILE | 8,856 | 5,643 | 37,055 / 2,853 | 45 / 3 | 29,828 / 2,266 | 316 / 316 |
| GATE_CP_SEGMENT_NUM | 10,930 | 5,630 | 43,723 / 3,311 | 49 / 0 | 29,828 / 2,266 | 319 / 310 |
| GATE_CP_SEGMENT_TILE | 10,930 | 5,630 | 43,723 / 3,311 | 49 / 0 | 29,828 / 2,266 | 319 / 310 |
| GATE_DET_TRIM_NUM | 7,822 | 5,651 | 32,875 / 2,605 | 48 / 0 | 29,828 / 2,266 | 314 / 311 |
| GATE_DET_TRIM_TILE | 8,856 | 5,643 | 37,055 / 2,853 | 45 / 3 | 29,828 / 2,266 | 316 / 316 |
| GATE_HYSTERESIS_NUM | 8,431 | 5,974 | 35,237 / 2,751 | 46 / 0 | 29,828 / 2,266 | 235 / 232 |
| GATE_HYSTERESIS_TILE | 10,388 | 5,884 | 43,094 / 3,231 | 47 / 1 | 29,828 / 2,266 | 255 / 253 |
| VIEW_EXCLUDE_DET_TRIM_NUM | 7,822 | 5,651 | 32,875 / 2,605 | 48 / 0 | 29,828 / 2,266 | 314 / 311 |
| VIEW_EXCLUDE_DET_TRIM_TILE | 8,856 | 5,643 | 37,055 / 2,853 | 45 / 3 | 29,828 / 2,266 | 316 / 316 |

**輸出與 SHA-256：** `raster_footprint_masks.npz`=`4d75e66f…c52788f`；`raster_mask_reconstruction_comparison.csv`=`2544a60b…efab30`；`raster_footprint_by_view.csv`=`dce1253c…57529f`；`raster_footprint_summary.json`=`2956a7ea…febb31a`。CPU renderer 使用 NumPy 1.26.4。這些是描述性 footprint／overlap 統計，不是效果或部署證據。

## Erratum 2（Sol R2／主模型額度結構補充；僅追加，不改以上原文）

### Canonical ledger、phase caps 與確認額度

- **【事實】** 已建立遠端唯一 Stage-2 ledger `~/core2612/S2_LEDGER/canonical_ledger.jsonl`，唯一 lock 為同目錄 `canonical.lock`；本機 append-only mirror 為 `stage2/ledger/canonical_stage2.jsonl`。runner 對 cap check＋reservation 只呼叫遠端交易，不使用舊 per-agent lock。
- **【事實】** 歷史六筆 S2C ledger 以一筆 `history_import` 計入探索用量：182 forwards、1.3230295409448445 GPU 秒（0.0003675082058180124 device-hour）；來源 SHA-256=`6224caaf44acb1c8b250f3d15f5d0ba75498db63a63e7c68c4bb3398424d40f1`。遠端與本機 canonical mirror 完全一致，SHA-256=`12eb9f1e754d3b9d50c042001a6e6667b05b1df67dbc23d74f1a916a2c02747b`。本次沒有新增 reservation。
- **【規則】** 全階段硬上限 9,520；探索（含 smoke、M、D、重試）7,000；pilot phase 上限 smoke 60、M 2,450、D_main 1,400、D_sham 1,400。確認預設保底 2,520，探索不能借用。唯一提高方式是在 pilot 關閉後、任何確認 reservation 前，由 canonical lock 追加一筆 allocation：`event/type="allocation"`、`phase="confirm"`、新的累積 `cap`、`approved_by="root"`、`pilot_closed=true` 與凍結 prereg SHA-256。allocation cap 不得低於 2,520，且不得超過當時 `9,520 − 全部已用／預留`；沒有該紀錄時確認 cap 永遠是 2,520。allocation 不會由 runner 自動產生。
- **【唯讀查詢】** `python3 research/core_synthesis_2026_12_02/stage2/ledger/ledger_status.py` 會列全階段及各 phase 的 used／reserved／cap，並列「若 pilot 此刻結束，confirm 最多可設的總 cap」。目前為 total 182/9,520、exploration 182/7,000、confirm 0/2,520；若此刻由主模型正式關閉 pilot，理論 confirm cap 上限為 9,338。這是查詢上界，不是 allocation，也不代表 pilot 已結束。
- **【後續工作，未改 S2H】** `stage2/agents/S2H_confirm/run_confirm.py` 目前把 S2H cap 寫死為 2,520；S2H pipeline 應改讀 canonical snapshot 的 `phase_caps["confirm"]["cap"]`（沒有 allocation 時仍為 2,520），並遷移至 `CanonicalLedgerClient`。S2C 舊 `Stage2LedgerCoordinator.reserve_batch` 現已預設 fail-closed，只有明確 test-only opt-in 可用。依主模型要求，本輪未修改 S2H 檔案。
- **測試：** canonical ledger CPU 測試 7/7 通過，涵蓋雙 process 共用 cap 競態、phase cap 不可借用、未結 reservation 保守計數、保底確認額度及 root allocation 的全階段上界。

### 正式 CPU preflight 與 gate

- **【事實】** 正式 bundle 已放在 `stage2/agents/S2C_forkenc/pilot_v1p/`，與 canonical ledger 分離；artifacts 明確綁定 `stage2/agents/S2C_forkenc/manifests/`。`runner.py` 僅支援 `--mode cpu-preflight --stub-gpu`，不含 GPU/encode mode；`gate.py` 使用顯式 `GateError`，正式 runner/gate 中無 `assert`。
- **【事實】** 同一正式命令分別以正常 Python 與 `python3 -O` 執行均通過；stub forward 呼叫 0 次、未查詢 CUDA，且 read-only canonical mirror reconcile 通過。`python3 -O .../runner.py --mode cpu-preflight --stub-gpu --self-test-fail-closed` 以 exit 2 拒絕，顯示最佳化模式不會略過安全檢查。這是 CPU/hash preflight，不是 GPU runtime 或 forward 測試。
- **【狀態】** preflight 回報 `dispatch_authorized=false`。V1′ 仍是 DRAFT；M.INTERP、smoke 清單與 D sham raster/arm 配額仍有 blocker，故本 bundle 不授權 encode。
- **正式命令：**
  ```sh
  PYTHONDONTWRITEBYTECODE=1 python3 research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/pilot_v1p/runner.py --mode cpu-preflight --stub-gpu
  PYTHONDONTWRITEBYTECODE=1 python3 -O research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/pilot_v1p/runner.py --mode cpu-preflight --stub-gpu
  ```

### M／D CPU manifests 與精確 forward 計數

- **M【事實】** 36 條件 × 21 views = 756 rows；raw/H1/P1 為 144/144 exact、原始 render 為 144/144 exact、M 的 S 條件 c̃ render 對 I1 為 36/36 exact。K 非空 183 condition-views，SHIFT128 子集 109。O 逐 patch 驗證 16×16 pixels bitwise equality，並分列 O、O∩K、O outside K 及不同像素的排除集合。
- **M【可計數臂】** KB_ALL、KB_CLSOPEN、KB_EARLY、KB_LATE 各 366；DISP 有解 137 pairs／274 forwards、無解 46 pairs；ID3 為 109 pairs／218 forwards。已定義臂精確合計 1,956 forwards，低於 2,450。
- **M【BLOCKER】** 草案只稱 INTERP 使用「oracle mask」，未指定唯一來源、時間範圍或機器生成規則。本輪已撤銷先前臨時以 strong-event label 代替的候選，沒有為 INTERP 產生 mask、view 或 forward 數；`m_forward_counts.json` 將其標成 null。草案粗略公式 2,414（含 218 ID3）比 M cap 少 36，但不能取代缺失的可執行 eligibility／精確計數；凍結前須由主模型定義並重新產生 manifest。
- **D【事實】** 凍結 `DET_TRIM_NUM` masks 共 6×144×1,440，六 fold 都使用 held base 的 N0/N1 凍結 gate；全 864 masks 均保存。全 fold×144 條件共有 4,099 raster-nonempty view rows（僅診斷完整格網）。outer-LOBO 正式 eligibility 為 held-base 條件；其他五 base 的 N0/N1 均無非空 mask，因此 score/tau rows 為 0。正式 D_main 精確去重為 D_INTERP 676 + D_KB 676 = **1,352 forwards**，低於 1,400 cap 48；六 fold 合計分別為 204、198、204、230、204、268。若錯誤地把每 fold 全部 144 條件都送 forward，將需 1,783（超 cap 383），manifest 明確標成不得執行的診斷格網。
- **D sham【BLOCKER】** 在未看 D 結果前已列出 124,842 個不與 frozen gate segment 相交的整體 mask 平移，並標記 50,546 個只符合幾何 redraw-view 數的 offset；這些不是 raster eligibility。逐一 pixel-render 驗證成本很高，故沒有把幾何候選冒充 raster 可配對清單，paired/unpaired raster 數與 sham forwards 均維持 null。另草案未說明 D_KB、D_INTERP 哪一臂／何時觸發 sham，以及 1,400 cap 如何分配；未釐清前不執行。
- **預算核對：** smoke 精確案例仍未凍結（只有 ≤60 cap）。按草案 M 粗估 2,414、已得 D_main 1,352 及 smoke/D_sham phase 上限計，新用量上界為 5,310；加歷史 182 為 5,492，探索額度尚餘 1,508，確認保底仍為 2,520。依已列的 M 粗估、D_main 精確值及 smoke/D_sham 上限估算則為 5,226 新 forwards，含歷史共 5,408；此估算不解除 INTERP 與 sham blockers。

**Manifest／程式 SHA-256：**

| 檔案 | SHA-256 |
|---|---|
| `manifests/d_fold_masks.npz` | `d42c4830794ad37bdc739f11f96b4e7baa2bf4707f880852f4cbb1cc815741ea` |
| `manifests/d_fold_masks_source.json` | `7498906d4c72a538119fbc3425a306999d5e57aff371a37edf9bea79a05c0588` |
| `manifests/m_manifest.json` | `c38d4747e8ad2395181ea91ab4f7defd7f6091eef8f57b4653fa9063d34878d5` |
| `manifests/m_view_manifest.jsonl` | `7e5fea049d6e03f220a51229e300ee4c31d48cd2b00a19cfb0b1e32e394ba1af` |
| `manifests/m_token_masks.npz` | `14a982602e69ccff9e36c67457456f5aacba9c8e84445bf86e44c73905da8952` |
| `manifests/m_forward_counts.json` | `8c0ab5c052b089576f1ccd3ec70d7a8ec0d8e9afb48dec61184953a1aec7378a` |
| `manifests/d_manifest.json` | `b07ef36bf18535d640aafee46ac19be552d70667b402fa6ff24b8ac833da4e36` |
| `manifests/d_fold_conditions.jsonl` | `0f6bb91e6427f23a4b0c331b2dbbf1399b00036f40459ed6e6b7ad5738c18d72` |
| `manifests/d_fold_views.csv` | `aa2e657c76e93754d3068c4fe173e2ac6e4f36ec61278233aaa4b0ae416566c5` |
| `manifests/d_sham_placements.jsonl` | `9f0a5237df243372b69f06292975208adfc924a0931000e90317927b0bcac8c6` |
| `manifests/d_sham_summary.json` | `e84cc7f8fa3e86a0fed9567343747f5f9663a83103399a2e3e9a8cd4447747ed` |
| `manifests/pilot_forward_counts.json` | `d6a62c6472cc502e5268a7f423ab2e131d409abd781fc49e95a48afd286993c0` |
| `ledger/canonical_ledger.py` (local/remote) | `c3856e2789c514b178050389dd0905ca051a3572a05356f48504c617d0f79eab` |
| `ledger/canonical_policy.json` (local/remote) | `d697afa094217421d14fd2d22ebd0ee9e9fc86576458d0da993cdcd96230dfe5` |
| `ledger/canonical_stage2.jsonl` (local/remote) | `12eb9f1e754d3b9d50c042001a6e6667b05b1df67dbc23d74f1a916a2c02747b` |
| `pilot_v1p/runner.py` | `be10b1f929c9b7b28d8f299d358dcb131c5dece1fca8a98f5d2fb2e30e02c4cf` |
| `pilot_v1p/gate.py` | `57a23466ba1b998fab92f783984489f471f7a2163f846615ed32cd59f57d42f1` |

**範圍聲明：** 本 Erratum 只記錄 CPU/render、ledger 交易與 gate 測試；未讀取 CONFIRM，未建立 encode reservation，未呼叫 ViT forward，未 commit。

- **測試補記：** 遠端 CPU venv 對改動相關的 pilot/ledger/encoder/canonical 測試共 **24/24 通過**；其中 `encode_logged` 錯誤路徑使用 mock encoder 並令 mock `tokens()` 拋錯，沒有呼叫 ViT。另本機完整 unittest discovery 因本機環境未安裝 `torch`，無法匯入 legacy GPU test module；遠端 venv 已完成上述測試集。

## Erratum 3（v3 §7 落地、M INTERP／分析器與 fail-closed runner；僅追加）

### v3 manifest 與精確預算

- **M.INTERP【CPU manifest 已完成】** 依 §7.2 的強事件 `[start,end)` 對 c、c̃ 兩側做端點線性內插，兩側都用 c 的 Own fit 重繪；只以 `render(c_interp)` 對 `render(c)` 的 raster pixel diff 決定共用 view 清單。逐 view manifest 保留原／修補 image-byte SHA、recipe SHA、非空狀態、bitwise O 集，以及相對原 O 的新增／移除 patch IDs；NPZ 保存兩側修補後 raw sequence 與 token mask。
- **精確計數：** INTERP 756 個 condition-view 記錄中有 183 個 raster-nonempty condition-view；366 個 c/c̃ 輸入依 image bytes＋intervention 精確去重為 **183 forwards**。既有六臂為 1,956 forwards，故 M 排程合計 **2,139/2,450**，尚餘 311；INTERP 未觸發 §7.6 移除規則。Smoke 清單為 **54/60**；D outer-LOBO 主臂為 **1,352/1,400**。D Sham 使用 S2B 凍結清單：114 個 pairable 條件、每個觸發臂 676 forwards、每臂 cap 700；兩臂都觸發時共 1,352/1,400。
- **像素／recipe 重驗：** 以遠端既有 DEV raw、P1/I1 render cache 及固定 renderer 重新 CPU build；raw SHA 144/144、P1 original render 144/144、I1 c̃ render 36/36 exact。runner 的 batch recheck 另以臨時目錄重建並比對 15 個輸出檔 bytes、8 個來源 SHA，結果 `byte_exact_cpu_rebuild`。沒有呼叫 encoder。

### `analyze_block_m.py` 與既有 cache 驗證

- 完成 O token cosine distance／Δ／ρ、K 欄距分層、固定 ref=c 的成對 Q（LMP 與 P-only）、ref=c̃_FINAL 敏感度、137 對 DISP 可解子集上的 KB_ALL−DISP、10,000 次 base bootstrap（seed `20261204`）及 §2 判定表。
- CPU-only scorer 與遠端既有 FINAL-token cache 做 **288 項** parity（36 條件 × 2 readout × 4 query/reference 配對），最大絕對誤差 **1.4395724667881638e-08**（門檻 1e-5）。72 個 cached condition/readout no-op checks 的 `max |ρ|=0`、`max |R|=0`；合成差異塌縮注入使 ρ、R 朝預期正向增加（約 1）。本次未生成介入臂 tokens，故未產生 M 效果判定。
- 遠端 parity 完整結果僅寫入 `~/core2612/S2_PILOT/m_parity_cpu_20261204_v3/final_score_parity.json`，SHA-256=`605d5f12a2c3e805be9b793d9d6fb60401933c8492d598311a51edf4a7638908`；本機只同步摘要 `manifests/m_final_score_parity_cpu_summary.json`，SHA-256=`c0db2d0e4747e3b5ee24eca5d538f720d0e20092c732d118c9ac44b06cda9f65`，並保存 sidecar。摘要綁定 P1 cache manifest、I1 ledger、72 個 verified token-cache SHA 與 12 個 factorial archive SHA。

### fail-closed run gate、測試與執行狀態

- runner 支援 CPU preflight 與批次 `run` 協調：run 先向 canonical ledger 原子預留，再重建 raw/pixel/repair manifests、逐 bytes 比對，最後只呼叫 SHA 明確釘選且位於 repo 內的 dispatcher。M/D 須有 canonical 成功 smoke receipt；D sham 另須 `approved_by=Sol R3`、匹配主臂／結果 SHA 的 trigger。輸出目錄限制在 `~/core2612/S2_PILOT/`，並同步本機摘要。測試以 CPU fake ledger/dispatcher 驗證成功順序及失敗拒絕，沒有真 ViT forward。
- 實際 `cpu-preflight --stub-gpu` 通過：stub forwards=0、未查 CUDA；canonical ledger 仍為歷史 182 forwards、**0 reservation、0 confirmation**，GPU device-hour 使用量維持 `0.0003675082058180124`。實際 `run` 因 `PREREG_V1P.md` 與 `PREREG_V1P.sha256` 尚不存在，在連線／reservation 前拒絕；因此本輪新增 encode forwards=**0**。
- 遠端 CPU venv 測試 **35/35 通過**（S2C/ledger/encoder 28 項、V1P runner/gate 7 項）；包括 optimized-Python fail-closed、預留先於重驗、失敗 reservation 計帳、smoke receipt／canonical result 綁定及 sham trigger 簽核檢查。未讀取 CONFIRM，未 commit。

### 本輪 artifact／程式 SHA-256

| 檔案 | SHA-256 |
|---|---|
| `build_pilot_manifests.py` | `feca540408f0f4770c10edb7e8ec1b7ddd68a4defe42b153d87ff51370d379aa` |
| `analyze_block_m.py` | `72819ce0878c0e02c9e7408b5db685ffcd1036fdd26da54fecc0e9dc2c2442fe` |
| `pilot_v1p/runner.py` | `c4f9d35b2725b241e46102558603b9eedc755d864294209bded69d4bb44abf58` |
| `pilot_v1p/gate.py` | `5cd410f30e5a16bfce188dbaf317b5879f82079afd6ffe9f52cc2d61c306d9d8` |
| `manifests/m_manifest.json` | `b09902062285fe75d0e5fae35e22bc16a2c239e6f7f2fef621a44c179549e340` |
| `manifests/m_view_manifest.jsonl` | `6b87ae09a015c2bb7e2c95d83b9e0dbbf278c993e65be3e81ab3256cf83ae483` |
| `manifests/m_token_masks.npz` | `0e8a4c2aec9613038c5a863a8e1b57cb8fda17e488d853299463cd9a3cbaf203` |
| `manifests/m_interp_view_manifest.jsonl` | `e9fbc03c2890872401acc8b86d232a3fd5b3b95528881965ccc51f02a547d093` |
| `manifests/m_interp_sequences.npz` | `27ba787cdfddc3fcf4760c26b79e1952d2657191e5dc6f5c5eec4f40798ac85e` |
| `manifests/m_forward_counts.json` | `5332604b5cd346c05aed3523cd3310c7c054a38e89b937cdd1a66749aa1cf2c9` |
| `manifests/m_smoke_manifest.json` | `6afaf5446f7d73a3c95889260dc35c3d3d08efde6a69d953b079fbff72868460` |
| `manifests/d_manifest.json` | `cf3c2cbe4b2acae67f37173cb04f032469cd6b7b37ecac84cb03c752fd165868` |
| `manifests/d_sham_summary.json` | `46b8e2b27d385b7474e09eef0cf712f7fa04bd518d7335219529f50d51f03dbf` |
| `manifests/pilot_forward_counts.json` | `864e4dd9147c06a74d888f15badacc5aff49b3f8fa0847515621d5cb13984201` |
| `manifests/m_final_score_parity_cpu_summary.json` | `c0db2d0e4747e3b5ee24eca5d538f720d0e20092c732d118c9ac44b06cda9f65` |

**範圍聲明：** Erratum 3 僅補記 v3 CPU manifests、scorer cache parity、fail-closed 測試與 SHA；V1′ 仍是 DRAFT，沒有 dispatch、沒有新增 reservation／encode、沒有修改本節之前的報告內容，亦未 commit。

## Erratum 4（Sol R3）
- Worker `score_outputs` 現記錄 `ref=original_c_FINAL` 與實際 encoder 輸入 `pixel_sha256`；KB/sham-KB 綁原圖，INTERP/sham-INTERP 綁修補圖。Dispatcher 與 runner envelope 傳遞 `repair_result_manifest`／`repair_result_sha256`，runner 將其寫入完成摘要及 ledger result。
- Runner sham gate 對齊 S2B trigger：要求 `pending_sham_arms` 完整且僅含 PENDING 臂、`approved_by=root`、canonical `approval_sha256`；核對兩個 worker result-manifest SHA、prereg/bundle SHA、`decision_manifest`（decision JSON）及 `decision_artifact_manifest`。
- **實測 CLI 差異：** `score_block_d.py` 接受重複的 `--repair-result-manifest PATH`／`--repair-result-sha256 SHA` 與 `--include-sham`，但不接受 `--trigger`；root trigger 由 `decide_block_d.py --trigger` 驗證。S2C runner 在 sham reservation 前驗簽，decider 再驗一次；未改 S2B。
- CPU dry-run 直接執行 S2B scorer 與 decider CLI，四種 arm 的 pixel/recipe/cache provenance 均通過，且完成 root trigger／sham 決策介面驗證。此介面測試使用合成 score cache 與明確標記的合成 decision metrics，不是科學結果。
- 測試：M 分析器 8/8、ledger 11/11、pilot gate/runner 7/7；py_compile、whitespace 與 `git diff --check` 通過。E2E 成功及 smoke 失敗、sham 超額、未簽核、bundle SHA 不符、`python -O` 拒絕路徑皆通過；encode/GPU calls=0。
- 正式 freeze 仍阻塞：凍結 prereg 與 sidecar 不存在；現有 S2C sham views/masks 仍為空，不能建立正式 bundle 或執行正式 pilot。
- SHA-256：`canonical_ledger.py` `5a4511c635e3d6fe228b7be276c923056194805c37665ac7a6290b6efd0a4a8d`；`build_pilot_manifests.py` `364b16fb230c4231fd7c5674b7ee0ed9f2d8eb259fa7bd40df539563bfe72eed`；`analyze_block_m.py` `14b7f69741ef464c96ab08f6a06bd697c3869570190cdc03ea6856f620d3a95d`。
- SHA-256：`pilot_v1p/gate.py` `9f53499c99733eafe0c3a030c3a542b0ec109c7c5f0c3c9e8f1ae80e8da41e6e`；`runner.py` `57f5ab182f93b96cdfd793d8b8f54786b8930c946f92e2402e83d18bd510a8d1`；`dispatcher.py` `0b733cd15f0f2ff2ac169d5afed1477c62abc4003d289736116b2206b4c7d08e`；`worker.py` `1734b75528eed3527d80cd8af651757937c583b2af27c3d17e5847e7e0bf492c`。
- SHA-256：`dry_run_e2e.py` `48acef4af49856d5adaad8e8b575cabcc89eadfdb7f488ebca84fd04f8038115`；`test_analyze_block_m.py` `368fbd5763da62878a1b624caf61b179713af7024a8e93c46edbdc3b1a5ae11f`；`test_canonical_ledger.py` `e8931e198530cf3c81d88b56c443bd21fc10a98bd02b79010b213fe87eb07d74`；`pilot_v1p/test_gate.py` `743dd07476fa5b07c190b7c15e613401a80c4a7f440d7041d1b293c304721936`。
- 範圍僅限 `agents/S2C_forkenc/` 與 `stage2/ledger/`；未修改 S2B、未 commit、未派生子代理。

## Erratum 5（接手 session；2026-12-04）

- **【事實】** Sham 在遠端 `kuo`、Python 3.12.3／NumPy 1.26.4 以 `build_pilot_manifests.py` CPU/render 重建；raw 144/144、原圖 render 144/144、c̃ render 36/36 parity 全數 exact。來源 S2B sham manifest SHA=`21f3c4b1…933aca0`、D manifest SHA=`5be3405e…697066fd`；來源 S2C fold mask SHA=`d42c4830…815741ea`。未讀 D 結果，未呼叫 encoder／GPU。
- **【事實】** 114 個 pairable 條件逐一以原 fold mask＋凍結 `chosen_shift` 重生遮罩，`chosen_mask_sha256` 與 114 個 NPZ 遮罩陣列皆完全相符；以原 c 的 Own fit 做 `linear_interp`，比對實際 raster-diff 非空 view、pixel 欄、patch 欄及 key token。114/114 條件 sham/main raster view 數相等、兩臂各 676 rows；沒有 placement mismatch、缺漏或多餘 key。`d_sham_views.csv` SHA=`e6e3f285…700cf5`；`d_sham_masks.npz` SHA=`7da89c08…936de7b`；sham 每臂 676／cap 700，兩臂合計 1,352／phase cap 1,400。
- **【事實】** 初次 audit 曾把 `repair_render` 的幾何重繪候選誤當非空 view；S2C builder 已改為用原圖／修補圖實際 raster diff 篩選。個別 `SEAS_202612010001|S|SPIKE4_a5|SAME` 的額外幾何候選 view 6 raster diff 為空，故不派送。這是 eligibility 實作修正，不是更動 S2B placement 或 prereg 規則。
- **【事實】** 已產生 `stage2/FREEZE_BUNDLE_V1P.json`：bundle 檔案 SHA=`db04485dba41490734302cc625ff5ddba8d35be9217a6d677bb9d7e72fa1b6ac`，canonical `content_sha256`=`6d6bb3a367d9cb9b86f52ed0abd8e1f035b25972570dbdf5281e2282cb5edf7b`，綁定 prereg SHA=`54c309264261af99cdcef645ee390c380940010ef5a5d5fb1f020d4668bd96a0` 及下列 40 個檔案 SHA：

| Bundle 相對路徑 | SHA-256 |
|---|---|
| `research/core_synthesis_2026_12_02/stage2/PREREG_V1P.md` | `54c309264261af99cdcef645ee390c380940010ef5a5d5fb1f020d4668bd96a0` |
| `research/core_synthesis_2026_12_02/stage2/PREREG_V1P.sha256` | `cecdac1e5a4e0574bd2fc3148a3571c1c4d8b539fc6203a1770b454fbb9aa631` |
| `research/core_synthesis_2026_12_02/stage2/agents/S2B_routing/pilot_d/d_manifest.json` | `5be3405eadee9eedbc8baa65279aad6959eba1efb17fab3b3b18f094697066fd` |
| `research/core_synthesis_2026_12_02/stage2/agents/S2B_routing/pilot_d/d_manifest.sha256` | `84c0b74569dfa5d45edab1f3a473d6081b5a9c9e24aff49a0e341e4ce67ea5d5` |
| `research/core_synthesis_2026_12_02/stage2/agents/S2B_routing/pilot_d/decide_block_d.py` | `d897c6b2433df363fb550337ff0d8654bc17da848916be9aa588a7f62d7a90e0` |
| `research/core_synthesis_2026_12_02/stage2/agents/S2B_routing/pilot_d/freeze_contract.py` | `7fb5b32029517696e462927bc11dc91ee84a555706713082518455383783a221` |
| `research/core_synthesis_2026_12_02/stage2/agents/S2B_routing/pilot_d/freeze_sham_manifest.py` | `b1dcfae7390c6186812cd9189aecdb6407488e1f1c44874455d92e2ade0b2600` |
| `research/core_synthesis_2026_12_02/stage2/agents/S2B_routing/pilot_d/score_block_d.py` | `f52e54c68555aa1741c843ed2b8f0609bd2096fcddcf2401fd673e56f932d0ca` |
| `research/core_synthesis_2026_12_02/stage2/agents/S2B_routing/pilot_d/sham_manifest.json` | `21f3c4b1ebd8af79391fa175fea512e9e5e68fe4bd1887e626cd25968933aca0` |
| `research/core_synthesis_2026_12_02/stage2/agents/S2B_routing/pilot_d/sham_manifest.sha256` | `d460255946d4e77e4291b53448cea088211e8de94f281be06cfb2b4024e33f3d` |
| `research/core_synthesis_2026_12_02/stage2/agents/S2B_routing/pilot_d/test_block_d.py` | `ba65af61017a75243575a1f5e9e9374ffc9c0ef2f07b984921d0a89108c59fb6` |
| `research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/analyze_block_m.py` | `14b7f69741ef464c96ab08f6a06bd697c3869570190cdc03ea6856f620d3a95d` |
| `research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/build_pilot_manifests.py` | `3a67e37865bfa2c991e883315e01007d02515f34eb1e0cbc97095dea3ccd0084` |
| `research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/manifests/d_fold_conditions.jsonl` | `0f6bb91e6427f23a4b0c331b2dbbf1399b00036f40459ed6e6b7ad5738c18d72` |
| `research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/manifests/d_fold_masks.npz` | `d42c4830794ad37bdc739f11f96b4e7baa2bf4707f880852f4cbb1cc815741ea` |
| `research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/manifests/d_fold_masks_source.json` | `7498906d4c72a538119fbc3425a306999d5e57aff371a37edf9bea79a05c0588` |
| `research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/manifests/d_fold_views.csv` | `aa2e657c76e93754d3068c4fe173e2ac6e4f36ec61278233aaa4b0ae416566c5` |
| `research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/manifests/d_manifest.json` | `449f743f0a511b88c2afbbadede4904a06cafaae0de7cb81482c062718643972` |
| `research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/manifests/d_sham_masks.npz` | `7da89c0880dec2335f6732233e05201a98fe58df00a1567f1d3f7bc4b936de7b` |
| `research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/manifests/d_sham_placements.jsonl` | `d7012684eb2f291529d3591911b94759b1790d243d9d11d00585ac633501cb78` |
| `research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/manifests/d_sham_summary.json` | `fc1d080f500f0a2a1b156741edea539ea75358cb4cc0b6428fbd96bcdcc89d8e` |
| `research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/manifests/d_sham_views.csv` | `e6e3f28516dfa61a7b7f371b37de03fa1488e262d876e193a991e369d0700cf5` |
| `research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/manifests/m_final_score_parity_cpu_summary.json` | `c0db2d0e4747e3b5ee24eca5d538f720d0e20092c732d118c9ac44b06cda9f65` |
| `research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/manifests/m_final_score_parity_cpu_summary.sha256` | `668d029f9f4220ed244f39f107c3799d1bc81814c35587bd26ccf8a2f78f2a1e` |
| `research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/manifests/m_forward_counts.json` | `5332604b5cd346c05aed3523cd3310c7c054a38e89b937cdd1a66749aa1cf2c9` |
| `research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/manifests/m_interp_sequences.npz` | `27ba787cdfddc3fcf4760c26b79e1952d2657191e5dc6f5c5eec4f40798ac85e` |
| `research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/manifests/m_interp_view_manifest.jsonl` | `3d8215bb5d06d138d98b6015d3c4d4c0ecce11edc6661588bdb75019567db4f1` |
| `research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/manifests/m_manifest.json` | `aef49b33dba756039a014fc201f7209f44346c648dddc72579e2011ed9087a55` |
| `research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/manifests/m_smoke_manifest.json` | `30dc1451c9ec0a96f7c7b67d61eacbb1b894c981536933ab8df1a92811f2a150` |
| `research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/manifests/m_token_masks.npz` | `0e8a4c2aec9613038c5a863a8e1b57cb8fda17e488d853299463cd9a3cbaf203` |
| `research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/manifests/m_view_manifest.jsonl` | `02a854eb3fabe19e73ae393aa8cb99828aa15116f65aed7e4efeadd64718a6bc` |
| `research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/manifests/pilot_forward_counts.json` | `aaed3b01ac3a38c4f9315e569b03f353bb915285dd43b604145d672b04aef93e` |
| `research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/pilot_v1p/dispatcher.py` | `0b733cd15f0f2ff2ac169d5afed1477c62abc4003d289736116b2206b4c7d08e` |
| `research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/pilot_v1p/dry_run_e2e.py` | `ef807abc9a2308747dc23be75eb0ce901fb4a79bf0ba5e3cc79c900ca1cab4f6` |
| `research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/pilot_v1p/gate.py` | `889483da031073bb5d6002b1ede5a3177db4716bc158e9511e166e1793d669f2` |
| `research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/pilot_v1p/runner.py` | `33bbe899391d07586e97aa3a1d902b92419e447ac323c1f56775e89d3c5b9b1a` |
| `research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/pilot_v1p/worker.py` | `1734b75528eed3527d80cd8af651757937c583b2af27c3d17e5847e7e0bf492c` |
| `research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/s2_fork_encoder.py` | `25b676c8f2d4f11e9bc6006a8979863301b8d3e9f60899bcd3e0228109001190` |
| `research/core_synthesis_2026_12_02/stage2/ledger/canonical_ledger.py` | `5a4511c635e3d6fe228b7be276c923056194805c37665ac7a6290b6efd0a4a8d` |
| `research/core_synthesis_2026_12_02/stage2/ledger/canonical_policy.json` | `cd22fd5a344e473d38293090be183126fcf2867b1ead0258779f80489a8a4fab` |

- **【事實／限制】正式 CPU dry-run**：`dry_run_e2e.py --bundle .../FREEZE_BUNDLE_V1P.json` 通過；真 bundle 的 S2C gate/preflight 使用明示的 synthetic read-only ledger fixture，smoke 54 → M 2,139 → D_KB/D_INTERP 各 676 → 兩 sham 各 676 均走 fake ledger/worker，模擬總數 5,079（含歷史 182），encode/GPU/CUDA calls=0。拒絕路徑 smoke 失敗、sham 超 700、未 root 簽核、bundle SHA 不符、`python -O` 全通過。真 S2B `score_block_d.py`／`decide_block_d.py` CLI 的 interface dry-run 通過，但輸入是明確標記的 synthetic metrics/cache fixture，不是科學結果。
- **【BLOCKER；未改 S2B】** 對正式 prereg＋正式 bundle 直接呼叫 S2B scorer CLI，於讀取任何結果前被 `agents/S2B_routing/pilot_d/freeze_contract.py:76–77` 拒絕：`PREREG_V1P.md` 的歷史來源檔名 `PREREG_V1P_DRAFT.md` 命中「任何 DRAFT 子字串」檢查。S2B 檔案依任務限制未改，因此 dry-run 的 S2B 真 CLI 測試使用臨時 synthetic frozen-input bundle；不能宣稱已完成「S2B CLI 以正式 bundle」的端到端驗收。此項需 S2B/Owner 修正後另重跑。
- **【BLOCKER；未改遠端 canonical policy】** 正式 online `runner.py --mode cpu-preflight --stub-gpu` fail-closed：本機綁定 policy SHA=`cd22fd5a…a8a4fab`，遠端 `~/core2612/S2_LEDGER/canonical_policy.json` SHA=`d697afa0…30dfe5`，遠端版本缺 `pilot_arm_caps`／`pilot_max_attempts`。未為讓 preflight 通過而降級本機 per-arm cap，也未改遠端 canonical policy。正式 bundle 以 synthetic read-only ledger 的 CPU stub preflight 通過：`smoke_forwards=54`、forward calls=0、CUDA queried=false、canonical reservation=false。唯讀 `ledger_status.py`：歷史 182、未完成 job 0、smoke/M/D_main/D_sham reservation 全為 0、canonical mirror match=true；本機 ledger SHA 仍為 `12eb9f1e…c02747b`。
- **【事實】測試**：S2C gate／M analyzer／canonical ledger unittest **27/27 通過**；六個改動 Python 檔 AST parse 通過。`PREREG_V1P.md` 與 sidecar 未修改；未改 S2B 檔、未 commit、未派生子代理、未產生任何真 encode 或 reservation。
- **正式命令模板**（repo 環境先設定 `ROOT="$PWD/research/core_synthesis_2026_12_02/stage2"`、`RUNNER="$ROOT/agents/S2C_forkenc/pilot_v1p/runner.py"`；`RECHECK` 含正式 bundle/artifacts、`--i96-code "$HOME/i96_r1/code_v5"`、`--p1-run "$HOME/i96_r1/p1/run"`、`--i1-dir "$HOME/i102/out/i1"`、verified raw、fold masks/source、S2B D/sham manifest 路徑。每批使用唯一 batch ID；以下命令目前會先被 online policy mismatch gate 拒絕）：
  ```sh
  RECHECK=(--bundle "$ROOT/FREEZE_BUNDLE_V1P.json" --artifacts "$ROOT/agents/S2C_forkenc/manifests" --i96-code "$HOME/i96_r1/code_v5" --p1-run "$HOME/i96_r1/p1/run" --i1-dir "$HOME/i102/out/i1" --verified-raw "$HOME/core2612/S2_S2C_forkenc/verified_raw_inputs.csv" --fold-mask-npz "$ROOT/agents/S2C_forkenc/manifests/d_fold_masks.npz" --fold-mask-source "$ROOT/agents/S2C_forkenc/manifests/d_fold_masks_source.json" --d-manifest "$ROOT/agents/S2B_routing/pilot_d/d_manifest.json" --sham-manifest "$ROOT/agents/S2B_routing/pilot_d/sham_manifest.json")
  python3 "$RUNNER" --mode run --phase smoke --arm SMOKE --batch-id "$SMOKE_BATCH_ID" --gpu-job-id "$GPU_JOB_ID" "${RECHECK[@]}"
  python3 "$RUNNER" --mode run --phase M --arm "$M_ARM" --batch-id "$M_BATCH_ID" --gpu-job-id "$GPU_JOB_ID" "${RECHECK[@]}"  # 每個 M_ARM 個別派送
  python3 "$RUNNER" --mode run --phase D_main --arm "$D_MAIN_ARM" --batch-id "$D_MAIN_BATCH_ID" --gpu-job-id "$GPU_JOB_ID" "${RECHECK[@]}"  # D_KB、D_INTERP 個別派送
  python3 "$RUNNER" --mode run --phase D_sham --arm "$D_SHAM_ARM" --batch-id "$D_SHAM_BATCH_ID" --gpu-job-id "$GPU_JOB_ID" --trigger "$HOME/core2612/S2_PILOT/sham_trigger.json" "${RECHECK[@]}"  # 僅 root 簽核後、逐 pending arm 派送
  ```
