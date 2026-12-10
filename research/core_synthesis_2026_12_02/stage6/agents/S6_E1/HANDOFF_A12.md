# HANDOFF：S6-A12（交接給 GPT luna）

寫於 2026-12-11（Claude Sonnet 5.5）。規格：`stage6/STAGE6_PLAN_DRAFT.md` 的「修正案 S6-A12」；動機：`stage5/reviews/S5_REVIEW_R11.md` §1–§3。全部只作描述。不要 commit／push；不要修改 `S6_W0`、計畫檔、`PREREG_*`。

## 1. 一句話狀態

**S6-A12 四項的計分全部已跑完，結果 JSON 都在；`S6_E1_REPORT.md` 的 §11 已寫完（內容依結果撰寫）。只剩 (a) kuo 上 A12 測試仍在跑（一個程序，持 slot6），(b) 讓審查者／你核對 §11 的數字，(c) 把 kuo 測試結果追加成 §11.8。** 沒有任何尚未執行的計分。

## 2. 四項各自的狀態

| # | 項目 | 狀態 | 結果檔（本機 `stage6/agents/S6_E1/results/`；kuo 同名在 `~/core2612/S6/agents/S6_E1/results/`）|
|---|---|---|---|
| 1 | residual × 幾何分解（a、b、d × 無 PCW／只置中／完整 PCW，均值與 covariance 來源分開交叉；c、e、f、e_proj 另有兩種契約格；24 格）| **已完成** | `S6_E1_a12_decomp_tracking_seamx.json`（`cell_results`、`decomposition`、`regression_vs_main_e1`）|
| 2 | argmax patch 追蹤（弱目標 45 個 query patch；最近窗、argmax patch 座標、是否在副本事件形狀內、P-only 讀出權重；等權與加權吸引率）| **已完成** | 同一 JSON 的 `cell_results.*.tracking`；逐 patch 陣列在 `S6_E1_a12_tracking.npz`（鍵：`格子||group||target||arm||欄位`）|
| 3 | 接縫 × 遠端 context 交叉控制（W1b′ 13 組）| **已完成**（13／13 可構造，不可構造 0 組）| 同一 JSON 的 `cell_results.<契約格>.seam_x_remote(_per_group)` 與 `seam_x_remote_construction`；模型前計數 `S6_E1_seamx_precount.json` |
| 4 | key-block 補充（修正版 KB_TARGET 逐組逐對照分數；第二個隨機 ViT seed 20261214；控制依距離／左右分層）| **已完成** | `S6_E1_a12_keyblock_pretrained.json`（clip、dino_v1）、`S6_E1_a12_keyblock_random.json`（seed 20261213、20261214）；逐組在每個骨幹的 `a12_per_group`，分層在 `a12_analysis.stratified` |

另有：`S6_E1_a12_tables.md`（由 `e1_a12_tables.py` 自動產生的全部表格）。

回歸檢查已通過：與主 E1 對應的 13 個契約格，W1a／W1b′ 的 raw 估計與 `S6_E1_scores_analysis.json` **逐位元相同**；key-block 的 CLIP／DINOv1／隨機 ViT 13 與先前 `S6_E1_keyblock_target_fixed.json` 相同。

## 3. kuo 上現在還在跑的東西、PID、slot、log

| 項目 | 值 |
|---|---|
| 唯一還在跑的程序 | PID **1675167**（`python3 -m unittest test_e1_a12_numpy test_e1_a12_torch -v`，父殼 `bash run_e1_tests.sh kuo …` PID 1675103）|
| 它持有的 slot | **gpu_slot6.lock**（`owner.json` 內 pid 1675167、`memory_fraction` 0.05）。程序結束時 `slot_guard` 會自己刪鎖；**不要手動刪，除非確認該 PID 已不存在且 `owner.json` 的 pid 確實是它**|
| log | `~/core2612/S6/agents/S6_E1/logs/kuo_tests_a12.txt`（完成後有 `Ran N tests` 與 `OK`／`FAILED`）；測試日誌 JSON：`logs/e1_test_log_a12_kuo.json` |
| slot2 | **已釋放**（`run_e1_a12.py` 在舊規則下持有 slot2，已跑完並自己刪鎖）。目前 kuo 的 `gpu_slot2.lock` 不是我的 |
| 其他 slot | slot0、3、4、5 是 W2-R 的；**不要碰**。slot7–9 沒有我的鎖 |
| 先前的計分程序 | `run_e1_a12.py`、兩個 `run_e1_a12_keyblock.py` **全部已結束**（沒有殘留程序；一個等待 slot 的重複程序在取得鎖前就被我終止，沒有留下鎖）|

kuo 測試結束後請：
```bash
ssh -n -o BatchMode=yes kuo 'grep -E "^Ran|^OK|FAILED|^(FAIL|ERROR):" ~/core2612/S6/agents/S6_E1/logs/kuo_tests_a12.txt; ls ~/core2612/S4_LEDGER | grep lock'   # 確認 slot6 已被釋放
cd /Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage6/agents/S6_E1
scp -q kuo:core2612/S6/agents/S6_E1/logs/kuo_tests_a12.txt kuo:core2612/S6/agents/S6_E1/logs/e1_test_log_a12_kuo.json logs/
```
若 kuo 測試失敗：先看 `grep -A15 "^FAIL\|^ERROR" logs/kuo_tests_a12.txt`。lab 上同兩檔已 33／33 通過（§4），失敗最可能是 kuo 的負載／時序，不是邏輯問題；一個失敗測試不影響已存的結果 JSON。

## 4. 尚未執行的部分（只有測試收尾；沒有計分）

沒有未執行的計分。若要**重跑**某一項（例如審查發現問題），指令如下（都在 kuo；資源規則：**只用 slot6–9**、可用 RAM ≥ 6 GiB 才啟動、CUDA 宣告 0.05（`lab.enc()` 實際 torch 上限 0.08；實測每程序約 1.0–1.2 GiB）、batch 8；slot 滿時會等待最多 `E1_WAIT_HOURS`，預設 12）：

```bash
cd ~/core2612/S6/agents/S6_E1
AUTH="<你的授權說明，例如 main-model per Owner instruction S6-A12 rerun 2026-12-11>"

# item 1+2+3（約 25 分鐘牆鐘；GPU 約 130 s）
E1_AUTHORIZED_BY="$AUTH" bash launch_e1_a12_kuo.sh decomp
#   -> results/S6_E1_a12_decomp_tracking_seamx.json 與 S6_E1_a12_tracking.npz（會覆蓋同名檔；先備份）

# item 4：預訓練兩個骨幹（約 20 分鐘）與兩個隨機 seed（約 25 分鐘）；可同時各佔一個 slot
E1_AUTHORIZED_BY="$AUTH" E1_TAG=pretrained E1_BACKBONES=clip,dino          bash launch_e1_a12_kuo.sh keyblock
E1_AUTHORIZED_BY="$AUTH" E1_TAG=random     E1_BACKBONES=random_vit13,random_vit14 bash launch_e1_a12_kuo.sh keyblock
#   -> results/S6_E1_a12_keyblock_{pretrained,random}.json
```
log 在 `logs/e1_a12_<kind>_<tag>_<時間>.log`。啟動後請檢查 `for d in ~/core2612/S4_LEDGER/gpu_slot[6-9].lock; do cat $d/owner.json; done`。

**重新產生表格（本機即可，無 GPU）**：
```bash
cd /Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage6/agents/S6_E1
python3 e1_a12_tables.py results/S6_E1_a12_decomp_tracking_seamx.json results/S6_E1_a12_keyblock_pretrained.json results/S6_E1_a12_keyblock_random.json > results/S6_E1_a12_tables.md
```

## 5. 跑完之後的分析與報告步驟（大部分已完成；請你接手核對與收尾）

1. **核對 §11 的數字**：`S6_E1_REPORT.md` 的 §11 是我依 `S6_E1_a12_tables.md` 與 JSON 寫的。建議用腳本抽樣核對下列最重要的數字（我是用 python 直接讀 JSON 取得，沒有獨立重算）：
   - §11.1 主要格子表與「分解對比」（`decomposition.w1a.contrasts`、`…w1bp_primary.contrasts`、`geometry_share_of_pipeline_total`）；norm／角度／有效 rank 取自 `cell_results.*.geometry`（`final.erank_centered` 等）；copy−clean 間隔取自 `cell_results.*.tracking["weak/B"].margin_mean_eq`。§11.1 末段「copy 與 clean 的最近距離間隔」的數字已在交接前對照 JSON 核對並修正（a +0.047、b／d 管線 +0.122／+0.130、b／d 歸因 −0.006／−0.003；`tracking["weak/B"].margin_mean_eq`）。
   - §11.2 追蹤表（`tracking["weak/B"]` 各欄 `_eq`／`_weighted`）。
   - §11.3 接縫×遠端表（`seam_x_remote.all_constructible.raw.wave` 與 `.seam_quality_subset`；`wave_minus_fill`；`seam_x_remote_audit.*.boundary_jumps` 的 jump／threshold 比：wave 中位數 0.93、54% ≤1；fill 0.55、81%）。
   - §11.4 的分層表與第二個隨機 seed（`a12_analysis.stratified.query_only.<target>.<stratum>.specific_reduction.<est>`）。
2. **在 §11 末尾補 §11.8**：kuo 測試結果（項數、耗時、日誌路徑）。lab 已通過 33／33（`logs/e1_test_log_a12_lab.json`；A12 兩檔）。
3. **仍需注意的資源／宣告一致性**：`e1_slots.py` 由主模型改寫（slot6–9、`owner.json`、`memory_fraction`＝0.05）；`lab.enc()` 的 torch 上限是 0.08，與宣告的 0.05 不一致（實際用量約 0.01）。§11.0 已寫明；若要一致，需要改 `lab.py`（不屬 S6_E1，**我沒有改**）或把宣告改成 0.08。
4. **對外回報的主要數字**（§11 已有；回報時請引用 JSON 欄位並標明「描述性」）：
   - 弱目標 ΔR 在固定 a 幾何時，移除 residual 的表示效應為 **+0.026**（變少遮蔽），幾何效應 **−0.064**，管線總效應 −0.038（幾何占 1.68 倍）；單換 covariance 來源只有 +0.002，單換均值來源 −0.022，兩者交互 −0.044：弱 ΔR 的加深需要自己的均值與自己的 covariance 同時出現。
   - 追蹤：b、d 管線格最近窗在副本槽 97.7–99.2%，但 argmax patch 落在副本事件形狀內只有 18–20%（a：29%；加權 43%）；DF_Q0 在 b、d 管線格也有 0.73／0.80 的最近窗落在副本槽。
   - 接縫×遠端（a）：遠端效應｜接縫相容 +0.0230 [+0.0134, +0.0327]（C_ctx′ 全體 +0.0301）；近端／接縫效應 +0.0243；只換填充值 +0.0007；交互 −0.0172；`wave` 格引入新遠端邊界（混淆）；b、d 管線格遠端效應只在接縫相容時存在（+0.005–0.006）。
   - key-block：第二個隨機 seed（20261214）與 seed 13 的 query-only 都沒有特異縮減（raw 差 CI 含 0）；預訓練 CLIP／DINOv1 有；DINOv1 的對照縮減隨距離上升（遠層特異縮減 0.12，raw 差 CI 含 0）。

## 6. 檔案與環境清單

本機 `stage6/agents/S6_E1/`（kuo 同路徑 `~/core2612/S6/agents/S6_E1/`；lab 測試環境 `~/HDD/s6_e1_test/`）：

| 檔案 | 用途 |
|---|---|
| `e1_a12.py` | 格子（`CellSpec`、`build_cells`、`make_state`）、幾何統計、讀出權重（對真實 P-only 讀出線性重建）、追蹤、副本形狀遮罩、接縫×遠端視窗構造與審核、對比代數、控制分層特徵 |
| `run_e1_a12.py` | item 1–3 的 runner（`--authorized-by`、`--wait-hours`；非 batch 8 即拒絕）|
| `run_e1_a12_keyblock.py` | item 4 的 runner（clip、dino、random_vit13、random_vit14；逐組 dump、分層、`ratio_interpretation`）|
| `e1_slots.py` | 新 slot 規則（slot6–9、`owner.json`、6 GiB 底線）；**主模型改寫過**，我只使用 |
| `e1_a12_tables.py` | 結果表格 |
| `count_seamx.py` | 模型前計數（13／13 可構造） |
| `launch_e1_a12_kuo.sh` | kuo 啟動腳本（`decomp`｜`keyblock`）|
| `test_e1_a12_numpy.py`（21 項）、`test_e1_a12_torch.py`（12 項）| 測試；`run_e1_tests.sh <host> test_e1_a12_numpy test_e1_a12_torch` |
| `e1_scoring.py`（小改）| `score_w1a_group` 新增 `pretransformed`、`arm_hook`；`score_w1bp_group` 新增 `pretransformed`；預設行為不變（回歸 0.0）|
| `test_e1_torch.py`、`test_e1_backbones.py`（小改）| slot 守衛改用 `e1_slots`（尚未在 kuo 重跑這兩個舊檔；它們在新規則前已 99／99 通過）|

## 7. 測試狀態與已知問題

- lab：`test_e1_a12_numpy`＋`test_e1_a12_torch` **33／33 通過**（832 s）。
- kuo：同兩檔**執行中**（PID 1675167，上面的 log）；numpy 部分已通過，torch 部分進行中。
- 舊三檔（`test_e1_numpy`、`test_e1_torch`、`test_e1_backbones`）：kuo 99／99（kbfix，3,573 s）；lab 最終完整跑在 A12 開始前仍在執行，結果不明（見 §10.1）。我之後只改了它們的 slot 守衛 import，**請在 kuo 重跑一次確認**（`bash run_e1_tests.sh kuo test_e1_numpy test_e1_torch test_e1_backbones`，約 1 小時，host 忙碌時更久；GPU slot 需用 slot6–9，守衛會自動等）。
- 已知問題／限制：
  1. 宣告 0.05 與 torch 上限 0.08 不一致（§5.3）。
  2. 「a 均值＋own cov」格的 anchor IQR 約 9e-5，z 無意義（只看 raw）。
  3. `wave` 格的新遠端邊界混淆（§11.3）。
  4. 控制集 `mixed` 層為空：尖峰足跡都是單欄。
  5. （已解決）§11.1 copy−clean 間隔數字已對照 JSON 核對。
  6. 逐 patch 追蹤的 `.npz` 約 26 MB；JSON 約 1.8–2.3 MB 每個；請不要把 `results/` 的大檔誤當成需要整理的垃圾。

## 8. 不要做的事

不要中斷 kuo 上的 PID 1675167 與其父殼；不要刪 slot0/3/4/5（W2-R）；不要刪 slot2（現在不是我的）；不要改 `S6_W0`、`PREREG_*`、計畫檔；不要 commit／push。
