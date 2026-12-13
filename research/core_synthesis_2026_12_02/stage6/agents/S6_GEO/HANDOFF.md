# S6_GEO 交接（Claude → GPT luna）

寫於 2026-12-10T18:05Z（lab2 時間）。規格：`stage6/PREREG_GEO.md`（v1 定稿，不得修改）。任務原文：實作並執行零樣本 pilot，照實報告，不論正負。
**我（Claude）只做到「全量執行已啟動」；評估、分析、報告都還沒做。**

## 1. 目前狀態（全量 511 條，正在 lab2 上跑）
| 項目 | 值 |
|---|---|
| 主機 | `ssh lab2`（RHEL 9，RTX A6000；他人佔用約 18 GB、使用率約 100%） |
| 遠端 PID | python：`1774531`（父 bash：`1774528`）。確認指令：`ssh lab2 'pgrep -u $(id -u) -af "geo_run.py --out"'` |
| 輸出目錄 | `~/geo_pilot/out_full`（= `/home/p76141495/geo_pilot/out_full`） |
| log | stdout：`~/geo_pilot/out_full/run_stdout.log`；逐序列紀錄：`run_log.jsonl`；起跑時間：`host_notes.log`（2026-12-10T17:03:18Z） |
| 分數檔 | `~/geo_pilot/out_full/scores/<series>.npz`（只存點分數，不存 token）；完成標誌：stdout 最後一行含 `"summary"` |
| 進度（18:04:52Z） | 147 / 511，已跑 3,686 s，RSS 5.74 GiB |
| 預估完成 | 序列依名稱排序，總窗數 101,998；起跑時估計 ≈ 124 分鐘，目前實測偏慢。**預估約 2026-12-10 19:30–21:00Z**，請以 `run_stdout.log` 的 `i` 與 `elapsed_s` 重新估算 |

**不要殺這個程序。** 若它異常中止（`pgrep` 無輸出且 log 無 `"summary"`）：程式可續跑，已完成且 code fingerprint 相同的序列會被跳過，直接用同一指令重啟即可（見 §3）。
注意：`geo_run.py` 內有 RSS 守門（`RSS_LIMIT_GIB = 9.5`，超過會 raise MemoryError，目標是單一程序 ≤ 10 GB）。RSS 目前 5.7 GiB 且隨最長序列上升（最大 664 窗）。若因此中止，照實記錄，續跑即可；**不要改程式碼**（改了 code fingerprint，已完成的序列會被重算）。

資源約束（任務給的）：GPU ≤ 18 GB（`geo_run.py` 設 0.30 × 46 GB ≈ 13.8 GB）、單程序 RSS ≤ 10 GB、不得干擾他人程序、不得動 kuo 上任何東西（kuo 只讀）、不要 commit／push、lab2 若完全不可用就停下回報，不改用其他主機。

## 2. 環境
- Python：`~/envs/geo/bin/python`（conda env，Python 3.12）：torch 2.13.0+cu130、open_clip_torch 3.2.0、numpy 1.26.4、scipy 1.16.3、pandas 2.3.3、scikit-learn 1.7.2、matplotlib 3.10.7、pillow 12.0.0（皆與 kuo 對齊）。
- 環境事故紀錄（已修）：安裝 matplotlib 時 pip 把 numpy 升到 2.5.5、matplotlib 3.11.2；已釘回 numpy 1.26.4／matplotlib 3.10.7／pillow 12.0.0，`pip check` 無衝突。記錄在 `~/geo_pilot/env_setup.log`。**不要再 `pip install` 未釘版本的套件。**
- 資料根：`~/geo_pilot/core2612/`（自 kuo 唯讀複製：sp 資料與 vendored 程式、`lab.py`、`e21_list.csv`、P4 `sequence_index.csv` 與 labels、lineage 排除表、`S4_BENCH` 的 manifest、`S7/inputs/S4_BENCH_DEV_per_series_metrics.csv`）。權重：`~/geo_pilot/weights/`；TSB_AD：`~/geo_pilot/pylib`。
- 程式（lab2 上是本機 `S6_GEO` 的複本；本機為準，修改需重新 `scp`，但**全量執行期間不要改**）：
  - lab2：`~/geo_pilot/research/core_synthesis_2026_12_02/stage6/agents/S6_GEO/`
  - 本機：`stage6/agents/S6_GEO/`：`geo_core.py`（臂 G0–G4、秩融合）、`geo_run.py`（一次 forward 同取末層 a、b）、`geo_eval.py`（官方 VUS-PR 與次要指標）、`geo_analysis.py`（§3–§5 分析與判定）、`geo_preflight.py`（開跑前檢查）、`test_geo.py`（16 項單元測試）、`launch_geo_lab2.sh`（環境變數與 nice 的包裝）。
- 所有指令都透過包裝 `bash launch_geo_lab2.sh <script.py> [args]` 在 `.../S6_GEO` 目錄下執行（它設定 `GEO_ROOT`、`S4LAB_*`、`PYTHONPATH`、執行緒數，並用 `nice -n 10`）。

## 3. 跑完之後要執行的指令（可直接複製）
先等全量結束（以下 `$G` 是 lab2 上的程式目錄）：
```bash
ssh lab2
G=~/geo_pilot/research/core_synthesis_2026_12_02/stage6/agents/S6_GEO; O=~/geo_pilot/out_full
cd $G

# 0) 確認跑完：應有 summary 行、scores 共 511 個檔、log 無 Traceback
tail -2 $O/run_stdout.log; ls $O/scores | wc -l; grep -c Traceback $O/run_stdout.log
pgrep -u $(id -u) -af "geo_run.py --out" || echo "not running"

# (若中止) 續跑：同一指令，已完成的會被跳過
# nohup bash launch_geo_lab2.sh geo_run.py --out $O >> $O/run_stdout.log 2>&1 < /dev/null &

# 1) 評估：官方 harness s4_metrics.evaluate_one（whole-series VUS-PR / AUC-PR），
#    10 個分數向量 × 511 條（G0–G4 × x30/k3），加 p=1% 預算的事件召回與長事件覆蓋；每條一個 JSON，可續跑
nohup bash launch_geo_lab2.sh geo_eval.py --out $O --workers 6 > $O/eval_stdout.log 2>&1 < /dev/null &
#   完成標誌：eval_stdout.log 最後出現 {"evaluated": 511, "of": 511 ...}；且 ls $O/metrics | wc -l 為 511

# 2) 分析（§3–§5）：組內平均 → 組等權平均；組級 bootstrap 10,000 次，seed 202712110901，95% 雙尾；
#    分層 ALL/UCR/MULTI/NONUCR；P1=G3−G0、P2=G1−G0；判定表照 §4
bash launch_geo_lab2.sh geo_analysis.py --out $O --tag GEO
#   產出：$O/GEO_analysis.json、$O/GEO_per_series.csv、$O/GEO_result_tables.md；終端機會印判定
```
把結果拉回本機（本機路徑建議）：
```bash
D=/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage6/agents/S6_GEO/results
mkdir -p $D/scores_not_copied
scp lab2:geo_pilot/out_full/{GEO_analysis.json,GEO_per_series.csv,GEO_result_tables.md,run_log.jsonl,run_stdout.log} $D/
scp -r lab2:geo_pilot/out_pre/{preflight_report.json,parity_manifest.json} $D/
scp lab2:geo_pilot/out_full/host_notes.log lab2:geo_pilot/env_setup.log $D/
# 分數檔（511 × 10 條點分數）若要保存再 scp -r lab2:geo_pilot/out_full/scores；體積自行先 du -sh
```
**若有序列的評估或分析報錯，或 VUS-PR 為 NaN：** 規則是「工具／環境錯誤修正後繼續並記錄；計分、分析、資料選取的錯誤則停下回報」。先看 `GEO_analysis.json` 的 `undefined_vus_x30` 與 `series_used`（各對比實際配對到的序列數）。

### 分析設計中已定下的細節（照 PREREG 的解讀，報告要寫明）
- 每條序列的 VUS-PR 取官方 `get_metrics` 的 `VUS-PR`（whole-series），窗長 `find_length_rank(raw_x)`；被截斷的序列（P5 的 crop 規則：前 40,000 點）用截斷後的 label 與 raw x，與分數幾何一致。
- 對比只用「兩邊都有定義」的序列（成對完整案例）；VUS-PR 未定義（無正例）的序列被排除，數量記錄在 `undefined_vus_x30`。
- bootstrap：每個（對比、分層）都用新的 `default_rng(202712110901)`，結果各自可重現。
- 判準：P1／P2 皆為「ALL 的差 ≥ +.01、CI 下界 > 0、且 UCR／MULTI／NONUCR 三層點估計皆 ≥ −.02」。判定表依 §4 順序：P1 過 → `GEO_FUSION_PROMISING`；否則 P2 過 → `GEO_SINGLE_PROMISING`；否則兩 CI 皆含 0 → `GEO_NO_GAIN`；G3−G0 的 CI 上界 < 0 → `GEO_HARMFUL`（`geo_analysis.verdict` 的 `flags` 欄位同時列出各條件）。
- **規格缺口（會輸出 `NO_LISTED_ROW`）**：若 P1／P2 都沒過、但也不是「兩 CI 都含 0」、也不是「G3−G0 CI 上界 < 0」（例如 CI 下界 > 0 但差 < +.01），PREREG §4 沒有對應列。程式照實標 `NO_LISTED_ROW` 並列出 flags，**不要硬套**，報告中描述實際數字並請 Owner 裁決。
- P1、P2 兩個主要對比**不做多重比較校正**，報告需明寫。
- 次要（描述）都在 `GEO_analysis.json` 的 `secondary_contrasts`／`levels`／`complementarity_x30`：G2、G4、k3 版本、AP、p=1% 事件召回、長事件覆蓋（≥100 點）、G0 與 G1 的逐序列 Spearman 與 oracle 缺口（`max(G0,G1)` 的 VUS）。
- 次要中「在 W1a 探針上重現 ΔQ／ΔR」（§5 的「若成本允許」）**尚未做**，未被要求立即執行；若不做，報告中寫明未做。

## 4. 已完成的開跑前檢查（§6）與結果（全部在 lab2、同一主機）
完整數字：`lab2:~/geo_pilot/out_pre/preflight_report.json`。容差在看到任何 GEO 數字之前寫在 `geo_preflight.py` 頂部：token 相對 L2 ≤ 5e-3、per-token cosine ≥ 0.999、E21 grid patch 最大差 ≤ 2e-3、readout Spearman ≥ 0.999、與 kuo P5 基準點分數的 VUS 差 ≤ 0.02。
1. **G0 與 kuo `lab.py` parity**（3 條：UCR `326_UCR_id_24_Medical_tr_1875_1st_4187`、MULTI `001_NAB_id_1_Facility_tr_1007_1st_2014`、NONUCR `019_NAB_id_19_Facility_tr_1007_1st_1171`）：
   - 渲染：lab2 算出的影像 SHA 與 kuo token 快取檔名逐一吻合（影像逐位元相同）。
   - token（fp16 後）：max abs diff 0.0078、相對 L2 ≤ 6.4e-5、最小 cosine 0.9999998。**通過。**
   - G0 的 PCW x30／k3 grid 對 kuo 的 E21 float16 grid：patch 最大差 1.3e-4～5.9e-4；readout Spearman ≥ 0.99999。**通過。**
   - 官方 VUS-PR（G0_x30 vs kuo P5 `point_baselines` 的 PCW_x30）：差 0.0、1.9e-4、4.9e-5。**通過。**
2. **末層 b 與 `e1_variants` (b) 逐位元相同**（同機，64 窗，batch 64 與 8）：runner 同時取 a、b 的結果 == 單獨呼叫 (b) / (a)；(b) == 獨立手寫的 `a + FFN(LN2(a))` 重新推導（max abs 0.0）；a == `lab.enc().tokens`（max abs 0.0）。**全部 `true`。** 健全性：a 與 b 的 max abs 差 37.6（確實不同）。
3. **秩融合單元測試**：`test_geo.py` 16 項全過（百分位秩、ties 取平均秩、權重 .5 對稱、對單調變換不變、臂語意、b 的 PCW 狀態、判定邏輯、事件召回／覆蓋）。重跑：`cd $G && bash launch_geo_lab2.sh -m pytest -q test_geo.py`。
4. **煙霧測試**：上述 3 條序列經 `geo_run → geo_eval → geo_analysis` 全流程無誤（3 條 15 秒），輸出在 `~/geo_pilot/out_pre/`（`SMOKE_*`）。然後依 §6-4 直接開跑全量。

## 5. 規格疑義：G0 對 S4_BENCH 的差異
§6-1 要求「抽 3 條序列，核對 G0 的 VUS-PR 與 S4_BENCH 的 PCW_x30 相近」。實測 G0_x30 的官方 VUS-PR：

| 序列 | mine G0_x30 | kuo P5 PCW_x30 | S4_BENCH PCW_x30 | 差(對 P5) | 差(對 S4_BENCH) |
|---|---|---|---|---|---|
| UCR 326_… | 0.92642 | 0.92642 | 0.92642 | 0 | 0 |
| MULTI 001_NAB_id_1_… | 0.75283 | 0.75302 | 0.64499 | 1.9e-4 | **0.1078** |
| NONUCR 019_NAB_id_19_… | 0.62316 | 0.62321 | 0.61806 | 4.9e-5 | 0.0051 |

解讀（我的判斷，非定論）：S4_BENCH 的 `PCW_x30` 來自 `S7/code/s4_vit4ts.py` 的 `AP_x30_ovl_PCW_PONLY`，是另一條管線（P-scale 距離矩陣＋P-only 讀出），不是 `lab.readout` 的 E21-A1 管線；而 P5／本 pilot 的 G0 與 kuo 的 `lab.py`＋E21-A1 grids 一致（上面 §4-1）。因此兩者在個別序列上不必相同，MULTI 那條 0.108 的差異我**未**進一步追查原因，也沒有因此停下。PREREG 把這一項只當健全性檢查（「跨主機不要求逐位元相同」），但「相近」沒有量化容差，也沒說 S4_BENCH 的 PCW_x30 是否與 lab.readout 版本同一契約。**請在報告中照實列出此表並請 Owner 釐清：G0 的基準契約是 P5 的 lab.readout 管線（本 pilot 採用）還是 S4_BENCH 的 P-only 管線。** 全部 3 條的比較都已寫進 `preflight_report.json`（`vus_S4_BENCH_PCW_x30`）。

## 6. 煙霧測試看過的 3 條序列（揭露）
開跑前我看過這 3 條序列（均屬於 511 條，所以不是獨立樣本）的 G0/G1/G3 的 VUS-PR 與煙霧版「分析表」：UCR `326_UCR_id_24_Medical_tr_1875_1st_4187`、MULTI `001_NAB_id_1_Facility_tr_1007_1st_2014`、NONUCR `019_NAB_id_19_Facility_tr_1007_1st_1171`。煙霧版只有 3 組（每層 1 組），結果為 G1−G0 約 −0.097、G3−G0 約 −0.054（ALL，3 組），純屬程式路徑測試，無推論價值。**之後沒有改動任何臂、權重（固定 .5）、判準、分析程式或參數**；全量執行用的是同一份程式（code fingerprint `53fdaa21fb1a36eb`）。報告中應寫明這點。

## 7. 報告的預期格式（繁體中文）
1. **判定**：`GEO_FUSION_PROMISING` / `GEO_SINGLE_PROMISING` / `GEO_NO_GAIN` / `GEO_HARMFUL` / `NO_LISTED_ROW`（含各條件 flags）。不論正負，照實寫。
2. **主要數字表**：P1（G3−G0）、P2（G1−G0）在 ALL／UCR／MULTI／NONUCR 的組數、兩邊水準、差、95% CI，以及 P1／P2 各子條件（≥ +.01、CI 下界 > 0、三層 ≥ −.02）是否通過。明寫「兩個主要對比，未做多重比較校正」。
3. **各臂水準**：G0–G4 × x30／k3 的 VUS-PR、AP、1% 預算事件召回、長事件覆蓋（group-equal mean，四個分層）。
4. **互補性（描述）**：G0 與 G1 的逐序列 Spearman、oracle `max(G0,G1)` 缺口、G1 勝過 G0 的序列比例。
5. **開跑前檢查**：§4 的結果摘要＋§5 規格疑義表。
6. **揭露**：煙霧 3 條已看過、無任何改動；本 pilot 的 hypothesis 來自已曝光 DEV（探索性）；R11 提醒（固定 a-PCW 不是無偏的純表示真值；「雙分支」本身不構成新意）。
7. **成本與主機紀錄**：主機 lab2（RTX A6000、他人約 18 GB／100% 使用率下共用）、起訖 UTC（起跑 2026-12-10T17:03:18Z；完成時間請取 `run_log.jsonl` 最後一筆 `utc`）、牆鐘時間、GPU 時間（`run_log.jsonl` 每條有 `encode_gpu_s`、`grid_gpu_s`）、`gpu_peak_alloc_gib`、`rss_peak_gib` 的最大值、評估與分析耗時、環境事故（matplotlib 升級 numpy → 已釘回）、`run_stdout.log` 有無例外／續跑。另外記錄 kuo 只做了唯讀 tar／cat，未動任何東西、未在 kuo 跑 GPU。
8. **未做項目**：W1a 探針上的 ΔQ／ΔR 重現（§5「若成本允許」）；未 commit／push。

## 8. 禁止事項（原任務）
- 不修改任何 `PREREG_*` 或計畫檔；規格疑義只寫在報告。
- 不修改被指定為唯讀的目錄（`stage4/agents/S4_MAIN`、`stage6/agents/S6_E1`、`S6_W0`、`stage5/agents/S5_P5`、`stage4/harness`）；不改 kuo 上任何東西；不在 kuo 上跑 GPU；不殺他人程序、不耗盡記憶體。
- 不 commit、不 push。
