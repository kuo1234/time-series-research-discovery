# 統計訂正與封存審查

[研究結論](README.md) · [事前驗收第 2 節](../EVALUATION.md) · [正式發行包](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-nf-v1-results-9423e4f) · [原機 CPU 訂正程式](reissue.py)

## R1 驗收完成

[原機回報](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7906076155) · [訂正發行版](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-nf-v1-stats-r1-545eb75) · [逐種子原表](r1/seed_stability.csv)

- `nf_v1_results.zip` 與 `nf_v1_stats_r1.zip` 均通過外層 SHA-256、ZIP 完整性與內部清單核對。R1 的 SHA-256 為 `f0c6316607525cc46498e3ee0bd32fbdfc7b6dd3c1d01ae897e81a80f4df4b86`。包內 29 個檔案逐檔核驗，輸入摘要符合原包。兩份程式分別與 PR 的修正程式和預備補丁逐位元組相同。原機 `checks.json` 記載人工測例及不變表核對通過。
- 比對兩版 `summary/`，僅 `contrasts.csv`、`paired_controls.csv` 的四個成對區間欄位，以及 `seed_stability.csv` 的 `S_pair_lo_pp`、`passes` 有差異。三張額外診斷表均已收到。審查端沒有重跑模型或統計。
- **逐種子有一項改變。** N6 Bi 26015 對 V2 Bi 的 S F1-max 成對下界由 −0.27 改為 +8.86 個百分點，`passes` 由 False 改為 True。主種子 26011 仍未通過背景條件，`seed_stability_summary.csv` 和 `decisions.csv` 逐位元組不變。162 項總判決仍為 78 PASS、83 FAIL、1 NOT_RUN。

## 1　原版成對區間錯誤與修正

釘選 [nf_stats.py 第 108–124 行](https://github.com/kuo1234/time-series-research-discovery/blob/9423e4f96259301e04bf82914169358f86e7b85b/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/neural_fusion/driver/nf_stats.py#L108-L124)及[第 177–195 行](https://github.com/kuo1234/time-series-research-discovery/blob/9423e4f96259301e04bf82914169358f86e7b85b/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/neural_fusion/driver/nf_stats.py#L177-L195)。兩段都在正式 ZIP 內，原始 SHA-256 為 `e6e424b4acff62d433e4cb35890aec16b66d183a52f4c14e224cc255de1f33aa`。

**高優先修正。** 重抽的單位和兩方法共用抽樣索引的設計可保留。問題在每個背景加總後，堆疊陣列的軸選錯。下表用 D＝10,000 次成對抽樣、G＝4 個背景、A＝3 檔、K＝3 個計數說明。

|步驟|交付程式|預期|
|---|---|---|
|每個背景做 `einsum("du,uak->dak")`|D × A × K|相同|
|依背景堆疊|`stack(..., -4)` 產生 G × D × A × K|`stack(..., axis=1)` 產生 D × G × A × K|
|取各自最佳檔或固定檔，再作方法差|G × D|D × G|
|沿最後一軸取平均|每背景一個抽樣均值，共 4 個值|每次抽樣一個等背景均值，共 10,000 個值|
|取 2.5%、97.5% 分位數|量到背景均值的差異|量到配對抽樣下宏平均差的變動|

舊程式確實抽了 10,000 次，只是分位數的輸入只剩四個值。無權重的點估計走另一條路，仍為 G × A × K。背景重抽直接使用四個觀測差列舉 256 種有序抽法，與成對重抽分開。

- **舊版已由 R1 取代。** 涉及 `contrasts.csv` 和 `paired_controls.csv` 內所有非空的 `pair_lo/hi` 與百分點欄、`seed_stability.csv` 的 `S_pair_lo_pp`、相關逐種子及彙總判決、對單向釋出版的正式 PASS 和總 PASS／FAIL 筆數。沒有做成對重抽的消融和跨層比較保留空值。
- **可直接讀** 作者與一對一 F1、逐背景與每批差、背景區間、刪一結果、風險、同段峰值、逐件覆蓋與交換表。S 的雙基準主張已因 V2 背景下界 −1.50 個百分點未過。N6 對 N0 的觀測差為 +11.75 個百分點，R1 確認通過 S 的穩定性驗收。
- **配對規則不改。** 以資料種子、背景、T 分層，每一對的正常與注入一起抽。兩方法同索引。每次先加總 TP、FP、FN，再按原規格各自重選 α，最後四個背景等權平均。固定檔及方向交互同樣檢查形狀。PCG64 種子 4219401 不變。

## 2　原機 CPU 訂正指令留存（已完成）

只需[正式包 nf_v1_results.zip](https://github.com/kuo1234/time-series-research-discovery/releases/download/s12-nf-v1-results-9423e4f/nf_v1_results.zip)。程式將五批 `tables/` 放進暫存工作區，直接讀已完成的計數，不需要重新推論、抽層、載入模型、取得真實資料或再取十個點分與層分包。保留原 ZIP 不覆寫。請在本 PR 的新提交目錄執行，`RESULTS` 改為現有包路徑。

~~~bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
MP=research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp
PY="$HOME/vlm4ts_phase_r/venv/bin/python"
RESULTS="$HOME/Downloads/nf_v1_results.zip"
OUT="$(mktemp -d)/stats-r1"
"$PY" -B "$MP/neural_fusion/review/reissue.py" "$RESULTS" "$OUT"
cd "$OUT"
sha256sum -c nf_v1_stats_r1.zip.sha256
unzip -tq nf_v1_stats_r1.zip
unzip -q nf_v1_stats_r1.zip -d check
(cd check && sha256sum --quiet -c SHA256SUMS)
printf 'Upload from %s\n' "$OUT"
~~~

程式使用舊包附的 `nf.py`、`legacy.py` 和 `nf_stats.py`，搭配 Python 3.12、NumPy 1.26.4、pandas 2.3.3、SciPy 1.16.3。從原檔副本精準替換堆疊軸，增加形狀檢查，平均軸明寫為背景軸。所有額外分表只做診斷。沒有改寫既有實驗分支、封存或判決門檻。

### 已執行的驗收與回傳規格

1. 輸入 ZIP 須為 `6a39fee8cd92c28c20838b350f5d5a8b35b47d5dfea9adac277d1a9bfe7de639`。先用 2 背景、3 次抽樣的人工測例，逐次取出樣本與向量化路徑對照。刻意使用不同軸長，包含重複抽中、各檔、重選和方向交互。
2. 每個有配對重抽的正式差矩陣都要符合 `(10000, 4)`。原始分數、計數、背景區間、刪一結果、所有不相關表都必須與原包一致。僅允許成對區間與其下游判決欄位改變。若停在比對，請保留錯誤列和版本，不要刪掉檢查後繼續。
3. 新包自動包含重出的 `summary/`、修正後的程式、`checks.json` 與內部摘要。`close_by_gap.csv` 按 1、4、16、60、240 和近距離合併分列兩類短事件，近距離只有含異常側。`quiet_by_T.csv` 合併 S 三批同長度的純正常側。`swap_by_group.csv` 按批次、背景、長度及適用條件分組，可查 Q4 的 `inside`、強度 2、寬度 1。`all_in_bin` 僅指該寬度類別在該條全部標中。
4. **完成後請將 `nf_v1_stats_r1.zip` 和 `nf_v1_stats_r1.zip.sha256` 上傳至新的 pre-release，於 PR #123 留連結和新舊判決差。** 不必重傳原始包，不要覆寫舊發行版。特別列 N6 對 N0、V2、N1 的兩類區間與五種子、固定 0.1 和 F1-max。若 CPU 程式失敗，先回傳錯誤與套件版本即可。

本次審查端僅使用 `--prepare-only` 核對真實交付 ZIP、目錄轉接及修正後 Python 語法。沒有執行數值測例、完整重抽或產生新統計判決。原機已完成上述步驟，無須再交同一包。

## 3　下載、隔離與封存

|交付階段|檔案與核對結果|
|---|---|
|[CPU 核對](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-nf-v1-cpu-edfcc62)|主包內 53 個檔案摘要通過。原機記載 V2 使用 `f2f88625` 凍結 FULL，1,326 項等價性核對 PASS，V2_PICK 是拆段前對照。|
|[N2–N6](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-nf-v1-train-9423e4f)|34,849 個檔案摘要通過，36 個權重檔逐一對上登記。|
|[N7 與舊合成層分](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-nf-v1-n7-9423e4f)|主包 20,254 個檔案摘要通過，18 個權重檔符合登記。九個舊層分包的 NPZ 鍵集合與 CPU 分工清單一致，收據記載末層 29 路相符。S6 僅正常側。|
|[正式結果](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-nf-v1-results-9423e4f)|主包 183 個檔案摘要通過。五個點分和五個層分 ZIP 都逐檔驗證。所有正式原分、融合輸出與層分 NPZ 均符合各批 seal。|

共重取 23 個 ZIP，逐包核對外部 SHA-256、內部成員及其摘要，見[完整包摘要](SHA256.txt)。未在審查端重建 ViT 分數、重載神經模型或重播預測。逐陣列一致性依原機驗證，這裡核到的是檔案位元組及跨表一致性。

- **輸入與程式。** `registration.json` 的 SHA-256 為 `e770b2ec7ba8d182ea8aa67f1879241e17ebe6e48596091f5a3bdb31e32027c1`。登記的 26 個程式、參數及索引檔與 `9423e4f9` 的 Git 物件及交付副本逐一相符。五批登記名冊使用依 key 排序的 JSON，seal 另記原序 CSV。兩種序列化的摘要均回查通過，沒有要求兩種格式同一摘要。
- **資料隔離。** 對照 TRAIN 3,520、VAL 1,120、CAL 288 及舊清冊。新批次的 key 與輸入 SHA 對舊清冊及其他新批次沒有碰撞。兩個訓練包的存取紀錄都符合角色與切分摘要。54 項合併登記與 PAPER11 相符。校準表按完全相同的列去重後，兩個舊包的聯集等於正式 342 列。這些核對能確認紀錄一致，無法由事後公開檔案證明機器上沒有任何未記錄存取。
- **封存時間。** 原機 05:56:49 UTC 登記。S10、S11、S12 各 576 條，CLOSE3 672 條，Q4 544 條，總共 2,944 條。最後一批於 06:52:38.451 封存，最後一次驗證於 06:54:17.017 完成，全批放行 06:54:17.446，開標 06:54:17.729。各批預測檔、名冊、層分紀錄與核驗摘要皆可對回。登記和 seal 未於開標前公開，僅能驗原機紀錄順序。原機另報排程與 GPU 並行度調整。
- **曝光時序。** 依後續要求另跑的 PAPER11 core 與 all 分別在 04:59、05:57 UTC 公告，早於正式五批全部封存，和[原定舊資料診斷順序](../RUN.md)有差異。PAPER11 與本次共用的權重摘要一致，未見改換主候選的紀錄。保留這項時序限制，不升格為外部盲測。
- **同段核對。** 在五批的 `location_by_mask.csv.gz` 逐 key、遮罩、方向、α、寬度類別檢查，七個定位欄位的 N、C、TP、FP、FN、TP11 一致。這張表的偵測計數來自該條完整遮罩，會在各類別重複，且無事件的條目不出現在換峰表。因此只在這張表讀 N、C、P，整體風險另讀 `risk_by_arm.csv`。
- **真實驗證。** 本次 `R_NF/status.json` 明記沒有核准的未見真實名冊。程式中 `nf_stats.py` 的判決及 `nf_stage.py` 的交付均固定寫入 NOT_RUN。日後若真的有新名冊，須另接真實資料驗收與授權彙總，不能直接沿用這兩處常數。

## 4　尚未涵蓋的問題

原包提供的 `short_*_retained` 比較的是新舊總數，逐件保留須另看 `old_only`。目前缺原規格的 [N0,N1,Y] 和 [A3P,N1,Y] 八格，`A_only_hit` 只排除了 V2 的命中，不能當成對所有方法獨有。部分按群、按 T 的風險與近距離分寬缺少對應總判決。程式補出近距離分寬、各長度正常觸發與換峰分組，沒有重做全部次要分析。逐件的 N7 新舊互補、相鄰兩件切開後都標中的比例，以及 N7 去層後在固定 V2 區間選峰，都需另用原機輸出才能回答。本篇未將它們視為已通過。
