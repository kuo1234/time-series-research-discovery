# S2H_CONFIRM 設計與 GENSMOKE 報告

- **狀態：** fixture v2、CPU sanity 與凍結後 pipeline 已備妥；本輪不執行確認實驗。
- **執行模型：** `openai/gpt-6-luna`；本工作環境未提供 variant 可核驗資訊。
- **安全界線：** 未生成 CONF2、未呼叫 CONFIRM/unlock、ViT forward = 0、encode = 0。
- **GENSMOKE：** 3 個新 base × 27 條件 × 21 views = 1,701 張 CPU render；每個 base 的 35/35 個事件均通過可見性檢查。
- **Score contract：** 固定 NumPy 假 token，LMP 相對 i94 最大誤差 `1.67e-16`，P 相對 i96 最大誤差 `0`；不是模型輸出。
- **S2B mock：** 8 種 anchor／候選、81 個條件、24 個 fold-method 門檻；label/type/ctilde invariance 17 項通過，分數均為 mock。
- **Seed：** GENSMOKE `202701019001–003`；提議保留 CONF2 `202701010001–012`，已查 15 組既有範圍、無重疊。
- **預算：** 每個凍結 base 567 次 forward；最多 4 bases（2,268 次）可進入確認 encode，硬上限 2,520。
- **凍結狀態：** 候選、primary endpoints、門檻與決策規則尚未凍結；CONF2 pipeline 會拒絕非 `FROZEN` manifest。
- **測試：** 9 個 unittest 通過；CPU smoke 結果、render hashes 與版本／source hashes 隨附。

## 1. 範圍與資料隔離

本交付只包含 `stage2/agents/S2H_confirm/` 的新檔案，以及遠端 `~/core2612/S2_S2H_confirm/` 的副本與依賴。沒有改動 Stage 2 其他工作內容、沒有 commit。

`s2_fixture_v2.py` 對外只提供 `GENSMOKE` 和要求凍結 manifest 的 `CONF2`。CONF2 的 seed 僅列為提議保留範圍；無 Owner `FROZEN` manifest、明確 base IDs、候選／primary endpoint／門檻政策／決策規則及精確 forward 預算時，生成器拒絕執行。沒有讀取、生成或解封既有 CONFIRM 資料。

## 2. Fixture v2

- 長度 `T=1440`；renderer 使用 i94 `Own`／`draw`，21 個 240 點全域視窗、stride 60。
- 三個新隨機過程族：`ARMA21_T`（穩定 AR(2)+MA(1)、標準化 t(4) shocks）、`DUALDRIFT`（週期緩變雙載波與低通隨機 drift）、`SMOOTH_SV`（均值回歸過程與平滑隨機波動）。
- 每 base 的 `R_b` 為線性 detrend 後 0.5%–99.5% 分位距。事件振幅固定為規格中的係數乘該 base `R_b`；沒有依偵測結果或評分回饋調整。
- 24 個核心條件：N0/N1、BEN_LVL/BEN_AMP、2 個弱事件、6 個 S-only 及 12 個 WS；另加 `W|BUMP16_a0.5`、`W|VAR64_a0.06`、`W|FREQ96_a0.1`，共 27 組。
- base、layout、N1 reference 與事件形狀／variance 使用分流、可重播的 RNG namespace。事件 span 使用 end-exclusive 座標。

## 3. GENSMOKE 實測

執行位置為遠端 Linux CPU-only 環境，Python 3.12.3、NumPy 1.26.4、SciPy 1.16.3、Torch 2.13.0+cu130；`CUDA_VISIBLE_DEVICES` 為空。耗時約 31 秒。摘要來源：`cpu_sanity.json`；逐條件 raw/pixel hash：`cpu_render_hashes.json`。

| V2 族（對照 i94 同序位 smoke seed） | sd | q99−q01 | ACF(1) | ACF(60) | 四個 360 點 R_b 最大／最小 |
|---|---:|---:|---:|---:|---:|
| ARMA21_T（i94 AR2） | 0.194 | 0.981 | 0.651 | 0.050 | 1.238（1.506） |
| DUALDRIFT（i94 SEAS） | 0.833 | 3.570 | 0.987 | −0.523 | 1.163（1.123） |
| SMOOTH_SV（i94 RWS） | 0.226 | 1.177 | 0.548 | −0.034 | 2.285（1.231） |

括號內是 i94 描述統計。這只是每族一條 GENSMOKE 序列的分布 sanity，不代表族群推論或偵測效能；不同族的尺度不相同，後續事件振幅依各自 `R_b` 定標。

實測 3 個 base 各有 35 個含事件條件；事件 span 均在 plot／view 安全範圍，且各事件至少一個 view 的事件時間欄位與 N0 render 有像素差異。Own 正規化均在 `[0,1]`；總 render 數 1,701，encode 與 ViT forward 均為 0。

CPU score contract 以固定隨機 token 張量測試 i94 O(EWK)-LMP 與 i96 P/OEWK／stitch parity，最大絕對差分別為 `1.67e-16`、`0`。這僅驗證分數介面，不是 ViT forward、真實 token 或確認證據。

S2B interface smoke 將明確標記為 mock 的分數陣列送入既有 S2B v2 routing 與 outer-LOBO；共 81 cases、8 methods、648 condition-metric rows、24 thresholds、324 diagnostic rows。S2B whitelist metamorphic test 17 項通過（打亂／移除條件欄位，以及注入 labels／ctilde 均不改變候選）。CPU JSON 同時附 S2B/S2C source SHA map，可供主模型凍結 manifest 填寫。這只證明介面和評估路徑可連接，不可解讀成方法結果。

本次執行的 fixture SHA-256：`8d8c670d022cecf0318f44fd44c106e1642e9ea88439f17ecdb21844d7fbe4ff`；pipeline SHA-256：`c439dfcfe12b6e921979dc0be8c733e9bf5d0a8e485834615d8286fc9f3b1108`；81-case raw/pixel hash manifest 摘要：`eca3c1a8e84bde046da3c48eb600b22aa0268d2425878df9fcdf21ff2cfef5ff`。CPU 產物另記錄 i96 core 與 renderer 的 source SHA。

## 4. 凍結後確認流程

1. 主模型先提供 `status=FROZEN` manifest，明列 base IDs、候選、primary method/endpoints、threshold policy、decision rules、bootstrap seed、S2B/S2C source SHA map 及 exact encode 計畫。
2. Fixture 每 base 有 27 條件 × 21 全域 view = 567 次 forward。outer-LOBO 至少需 3 base；最多 4 base，合計 2,268 forward。5 base 的 2,835 forward 超過 2,520 保留上限，manifest 會在生成前被拒絕。
3. `--mode freeze-render-gate` 依凍結 base 產生 raw／pixel hashes，記錄 renderer、fixture、pipeline source SHA 與 runtime。主模型將 gate SHA 寫回 freeze manifest；驗證使用不含此 addendum 欄位的 protocol digest。
4. `--mode run-confirm` 先逐 case 重驗 freeze／runtime／renderer／raw hash／pixel hash及完整 batch hash；任何差異即停止，gate 通過後才允許 S2C encoder 和 ledger coordinator。Encode 另驗 Torch 2.13.0+cu130、open_clip_torch 3.2.0，並記錄 encoder、ledger、i96 core／i94 renderer source SHA。每個 case 先保守預留 21 forward，記錄輸入、程式 SHA 與 GPU 秒數；S2H cap 2,520、Stage 2 cap 9,520。
5. encoder 只處理 21 個全域 views，不建立 zoom-tile encode。計畫比較 global `LMP_OEWK`、`BASE_P`、`NUM_knn1_m4`、`ZFUSE_NUM` 和凍結的 NUM-branch S2B 候選；不使用需額外 tile views 的 `ZFUSE`／`TILE_P`，也不把全域 P 冒稱 TILE_P。
6. outer-LOBO 每 fold 只用其他 bases 的 N0/N1 校準 DET gate（0.1% FAR），同一 fold gate 套用其他 bases 與 held base；每個完整候選再用其他 bases N0/N1 校準 1% FAR 評估門檻。
7. 輸出弱局部 AP／recall／coverage、strong AP／coverage、SHIFT128 inner64 coverage、joint recall、far point（含 halo）、episodes/1k、VUS-PR；分 N0/N1/BEN/W/S/WS 與 SAME/NEAR/FAR。另報每條件 gate/mask trigger、mask 對事件 span ±8 的 precision/recall（僅診斷）。
8. 統計單位為 base：先做 base 內條件等權平均，再以固定 seed 做 10,000 次 paired base bootstrap、95% CI、正／負 base 數；候選與 ZFUSE_NUM、BASE_LMP、BASE_P、NUM_knn1_m4 對照。

## 5. 檔案與重播

- `s2_fixture_v2.py`：新 base、事件表、seed audit、CONF2 authorization gate。
- `run_confirm.py`：CPU smoke、score／S2B interface smoke、render gate、S2C ledger／encoder 與 outer-LOBO pipeline。
- `test_s2_fixture_v2.py`、`test_run_confirm.py`：最小測試（9 tests）。
- `cpu_sanity.json`、`cpu_render_hashes.json`：遠端 GENSMOKE 摘要與 hash manifest。

測試命令：

```bash
python3 -m unittest discover -s research/core_synthesis_2026_12_02/stage2/agents/S2H_confirm -p 'test_*.py' -v
~/vlm4ts_phase_r/venv/bin/python3 research/core_synthesis_2026_12_02/stage2/agents/S2H_confirm/run_confirm.py --mode cpu-smoke
```

本報告不凍結任何候選或判準；CONF2 生成、render gate 與 encode 均未在本輪執行。

## Update 1｜Direct plan、canonical ledger 與假 token E2E（2026-12-04）

本節更新 runner 的啟動及驗證介面；本次仍**沒有**執行 CONF2、ViT forward 或 encode。

- **直接規劃：** 主模型可提供 `--n-bases 1..12` 與候選清單，不再需要舊版固定最多 4 bases／寫死 2,520 的啟動流程。每 base 固定 `27 × 21 = 567` forwards；使用 seed `202701010001–012`，以 `ARMA21_T → DUALDRIFT → SMOOTH_SV` 輪替分配，使族群數盡量平均。outer-LOBO 的實際分析仍要求至少 3 bases。
- **Canonical budget：** runner 讀 `CanonicalLedgerClient.snapshot()["summary"]["phase_caps"]["confirm"]` 的 `cap` 與 `remaining`，以目前剩額預檢整批計畫；每個 21-view batch 在呼叫 encoder 前先向同一 canonical lock `reserve(phase="confirm", scope="confirmation")`，完成後 `finish`。遠端 S2H 與 ledger 同機時使用同一 server handler／lock，工作站端仍走 SSH RPC。此次讀到 cap/remaining 均為 **2,520**、confirm used/reserved 為 **0**：4 bases（2,268）可排，5 bases（2,835）不可排；12 bases（6,804）須先有足夠的 canonical allocation。
- **候選及對照：** 三個候選為 `STITCHED_PRESERVE_DET_TRIM_NUM`、`PRESERVE_VIEWEX_DET_TRIM_NUM`、`SCALE_SAFE_VIEWEX_DET_TRIM_NUM`；第二個直接呼叫 Block D 的 `candidate_score(..., "D_VIEWEX")`，並在每項目逐值核對 `D_NONE` 與 stitched primary 相同。固定對照為 `BASE_LMP`、`BASE_P`、`NUM_knn1_m4`、`ZFUSE_NUM`；沿用 v2 outer-LOBO：其他 bases 的 N0/N1 決定 gate 與各方法 1% tau，統計 bootstrap 單位為 base，10,000 次 paired bootstrap 使用 followup2 seed `202612021003`。
- **判定與 scope：** 輸出 followup2 完整 22 項判準；primary 為 stitched candidate，另外兩候選套用同表但只作 secondary。候選對四個固定對照的 paired deltas 一併輸出。`BUMP16_a0.5`、`VAR64_a0.06`、`FREQ96_a0.1` 各自列 scope 說明與分層摘要，不混入核心 W 組或 22 項 primary 判定。
- **GENSMOKE 假 token E2E：** 遠端 Linux CPU 環境使用 Python 3.12.3、NumPy 1.26.4、Torch 2.13.0+cu130；3 bases × 27 conditions × 21 views 共 1,701 renders。固定隨機假 token 逐 case 走 token scorer、raw-derived NUM、候選、控制、outer-LOBO 與判定器；得到 567 condition-metric rows、21 thresholds、66 判準列（每候選 22）及 147 scope summary rows。score contract 與候選 whitelist invariance 17 項通過。**假 token 演練數值不是 ViT 輸出、CONF2 結果或研究證據；其中 20/22 等假資料判定不得作研究解讀。**
- **零執行副作用確認：** 本次 `cpu_sanity.json` 記錄 `encode_forwards=0`、`vit_forward=false`、`conf2_generated=false`。演練前後 canonical confirm used/reserved 都是 0；沒有建立 ledger reservation。完整摘要與 fake-token hash／source SHA 在 `cpu_sanity.json`、`cpu_render_hashes.json`。
- **測試：** S2H 本機及遠端 unittest 均 **12/12 通過**。遠端 CPU E2E 命令：

  ```bash
  ~/vlm4ts_phase_r/venv/bin/python3 ~/core2612/S2_S2H_confirm/run_confirm.py \
    --mode cpu-smoke --n-bases 3 \
    --candidates STITCHED_PRESERVE_DET_TRIM_NUM \
      PRESERVE_VIEWEX_DET_TRIM_NUM SCALE_SAFE_VIEWEX_DET_TRIM_NUM
  ```

- **正式命令（會生成 CONF2 並實際 encode；本次未執行）：**

  ```bash
  ssh kuo '~/vlm4ts_phase_r/venv/bin/python3 \
    ~/core2612/S2_S2H_confirm/run_confirm.py --mode run-confirm --n-bases 4 \
    --candidates STITCHED_PRESERVE_DET_TRIM_NUM \
      PRESERVE_VIEWEX_DET_TRIM_NUM SCALE_SAFE_VIEWEX_DET_TRIM_NUM
  ```

  先以相同參數改用 `--mode plan` 可只讀 canonical snapshot、確認可用 cap，不生成資料或預留 forwards。`run-confirm` 僅應由主模型明確啟動；每批仍以 canonical reservation 作最後一道 cap 檢查。

## Update 2｜Runtime／renderer parity gate（2026-12-04）

- **指定環境已固定：** GENSMOKE、render-gate 與 run-confirm 僅允許由 `~/vlm4ts_phase_r/venv/bin/python3` 啟動。runtime gate 同時硬性要求 NumPy `1.26.4`、Torch `2.13.0+cu130`、`open_clip_torch 3.2.0`、Matplotlib `3.10.7`；任何版本或 interpreter 路徑不符都會在生成／render／forward 前停止。render-gate manifest 記錄完整 runtime，驗證時逐項比對。
- **指定環境 E2E：** 使用該 venv 重跑 GENSMOKE CPU 假 token E2E；通過 score contract、S2B outer-LOBO、followup2 判定與 scope 摘要。仍是 1,701 renders，encode `0`、ViT forward `false`、CONF2 未生成。
- **跨 venv 像素比較：** 同一 `ARMA21_T_202701019001 / N0` render，`vlm4ts_repo/.venv_a0`（Matplotlib 3.11.0／open_clip 3.3.0）及指定 `vlm4ts_phase_r/venv`（Matplotlib 3.10.7／open_clip 3.2.0）的 pixel SHA-256 均為 `aff9d98091f725c81f3df6ccb9c9dc955ea059c335378c84f7644ca040f65d96`，本次此序列比較相同。此單一 hash 比較不取代 runtime gate，也不推論其他 renderer inputs 必然相同。
- **目前規範命令：** 以下 smoke、render-gate、run-confirm 一律使用指定 venv；render-gate/run-confirm 仍需各自參數與 canonical budget 通過。

  ```bash
  ssh kuo '~/vlm4ts_phase_r/venv/bin/python3 ~/core2612/S2_S2H_confirm/run_confirm.py --mode cpu-smoke --n-bases 3 --candidates STITCHED_PRESERVE_DET_TRIM_NUM PRESERVE_VIEWEX_DET_TRIM_NUM SCALE_SAFE_VIEWEX_DET_TRIM_NUM'
  ssh kuo '~/vlm4ts_phase_r/venv/bin/python3 ~/core2612/S2_S2H_confirm/run_confirm.py --mode freeze-render-gate --freeze <FROZEN.json> --render-gate <gate.json>'
  ssh kuo '~/vlm4ts_phase_r/venv/bin/python3 ~/core2612/S2_S2H_confirm/run_confirm.py --mode run-confirm --n-bases 4 --candidates STITCHED_PRESERVE_DET_TRIM_NUM PRESERVE_VIEWEX_DET_TRIM_NUM SCALE_SAFE_VIEWEX_DET_TRIM_NUM'
  ```
