# SHORT｜Review 5 三分解與交接資料

## 範圍與限制

所有帶標籤輸出只使用 `pool_E1.csv` 的 109 條 E=1 序列、9 個來源組及合成自測。未讀、未計算 E=0 命中。此前置讀取曾預覽 `series.csv` 前幾列部分 E=0 命中欄的限制，仍適用；因此結果不是完全盲態、也不是未曝光驗證。

依第五次審查 §4.4，三欄分解如下：

1. **原分數只改池化：** 同一 B0 FIX240 點分數，以 240 點均值對照 240 點窗內 max；未改模型或編碼。
2. **同 token 換讀出：** W240/S60 同次輸入的 L6 token，對照官方 B0 patch 讀出（L6/native）與 OM-PERM 欄讀出（W6）。同時列出 B0+L6、B0+W6 固定 mean/max 融合。
3. **重新繪圖（細尺度）：** G120 W120/S30、G60 W60/S15；前向影像數及每千原始點數在 B 表列明。

原先預登記的 C10/C20 trailing-60 rolling-max 支路另外完整列為 CPU 對照，不硬塞進上述三類。C10/max 與 C20/max 都是同一個逐點 max、沒有使用 10%／20% 權重，屬預期重複對照。B0/window_max 是逐件配對基準。表中補回／流失為事件數／涉及來源組數；留一來源組為描述性敏感度，移除該組後在其餘組重新等權計算，不重擬合任何模型或權重。每臂×留出組的完整值見 `handoff_loso.csv`。

L6 native vs W6 OM-PERM used the same L6 tokens: recall 86.171% → 88.636%; event exchanges relative to L6: 5 rescued, 3 lost.

## Review 6 補充：事件長度與輸入去重

|事件長度|E1 ID／事件數|不同輸入 SHA|B0|B0max|L6|W6|B0+W6 平均|B0+L6 平均|21 種方法至少一法命中|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|1 點|20|16|6|10|9|9|8|9|11|
|2–59 點|36|21|19|32|30|30|26|27|36|
|≥60 點|53|41|51|50|51|53|51|51|53|

此表引用 Review 6 已核對的 E1/P0 結果；「至少一法命中」是 21 種方法的聯集，不是部署方法成績。109 個 ID 保留為逐件列；依原始輸入連續 float64 的完整 SHA-256 去重後是 78 份輸入（47 份單例、31 組雙 ID）。同一輸入的兩個 ID 可能有不同切點，因此不合併 B/C 列；交叉表見 `handoff_input_aliases.csv`，B/C/配對表均另附 `input_sha256`。

## 窗均值精度與選窗差異

SHORT handoff 本身已用 float64 逐窗直接平均；它沒有用前綴和相減，因此本臂不需要由舊 prefix 實作改選窗。Part V runner 原本使用 float64 前綴和相減，已改為逐窗 float64 直接平均；Review 6 的常數尾段合成反例中，B0 維持 600，W6 與 B0+W6 平均都由舊結果 900 改為直接平均的 600。P0 E1 的既存逐窗重播比較為 2,289 個系統×序列中 0 個入選窗清單改變、0 個命中改變。合成差異不是實際 Part V 成績錯誤證據。細項見 `handoff_pooling_precision.csv`。

## 各臂相對 B0 窗內 max

|分解欄|臂|B0 窗內 max 召回|臂召回|組等權召回差|補回/組|流失/組|可比/不可比事件|留一組差值範圍|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|1_original_score_pooling|B0/mean|80.319%|59.938%|-20.381 pp|2/2|18/4|109/0|-23.762…-10.429 pp|
|additional_registered_CPU_control|C10/mean|80.319%|60.467%|-19.852 pp|3/2|18/4|109/0|-23.167…-9.833 pp|
|additional_registered_CPU_control|C10/max|80.319%|88.985%|+8.667 pp|4/3|6/3|109/0|-2.750…+11.833 pp|
|additional_registered_CPU_control|C20/mean|80.319%|61.356%|-18.963 pp|3/2|16/4|109/0|-22.167…-8.833 pp|
|additional_registered_CPU_control|C20/max|80.319%|88.985%|+8.667 pp|4/3|6/3|109/0|-2.750…+11.833 pp|
|2_same_L6_tokens_different_readout|L6/native|80.319%|86.171%|+5.852 pp|6/4|8/3|109/0|-5.917…+12.833 pp|
|2_same_L6_tokens_different_readout|W6/OM-PERM|80.319%|88.636%|+8.317 pp|6/4|6/2|109/0|-3.143…+13.524 pp|
|2_same_L6_tokens_different_readout|B0+L6/mean|80.319%|86.245%|+5.926 pp|4/3|9/3|109/0|-5.833…+10.833 pp|
|2_same_L6_tokens_different_readout|B0+L6/max|80.319%|72.382%|-7.937 pp|3/3|15/4|109/0|-21.429…+3.571 pp|
|2_same_L6_tokens_different_readout|B0+W6/mean|80.319%|76.012%|-4.307 pp|2/2|9/3|109/0|-5.679…-1.845 pp|
|2_same_L6_tokens_different_readout|B0+W6/max|80.319%|71.853%|-8.466 pp|2/2|15/4|109/0|-22.024…+2.976 pp|
|3_redraw_fine_scale|G120/mean|80.319%|74.234%|-6.085 pp|2/2|13/3|109/0|-7.679…-1.845 pp|
|3_redraw_fine_scale|G120/max|80.319%|71.493%|-8.825 pp|2/2|16/3|109/0|-10.762…-3.929 pp|
|3_redraw_fine_scale|G60/mean|80.319%|82.003%|+1.685 pp|3/3|15/5|109/0|-10.605…+6.395 pp|
|3_redraw_fine_scale|G60/max|80.319%|82.604%|+2.286 pp|3/3|16/3|109/0|-9.929…+8.571 pp|

## 可重建資料

- **A 表**：每臂設定，`handoff_A_arms.csv`。
- **B 表**：109 序列 × 每臂結果、校準、成本，`handoff_B_series_arm.csv`。
- **C 表**：逐事件排名及第一個事件窗／第 K 窗，`handoff_C_events.csv`；全部候選窗均分、池化分數、索引、NMS 前後排名及抑制者另存為 kuo 私有工作目錄的 gzip CSV，不放 repository。
- **逐件配對**：`handoff_pairs.csv`；留一來源組表 `handoff_loso.csv`。
- **Review 6 補充**：`handoff_review6_event_lengths.csv`、109 列輸入 SHA 對照 `handoff_input_aliases.csv`、選窗精度差異 `handoff_pooling_precision.csv`。
- 檔案 SHA、位元組數、資料列數及路徑統一記於 `handoff_index.json` 和 `handoff_SHA256SUMS.txt`。

- `handoff_A_arms.csv` — `handoff_A_arms.csv`; 15,169 bytes; SHA-256 `78d1edfeb026ccbe2aa44914577ab8c945df8357c178205e3bb240f6e7c75671`
- `handoff_B_series_arm.csv` — `handoff_B_series_arm.csv`; 1,473,989 bytes; SHA-256 `086146c7187e456d71ff6b5c647c8c10647966dd1b9b723c87b8c06dd60fe524`
- `handoff_C_events.csv` — `handoff_C_events.csv`; 593,544 bytes; SHA-256 `b00c851427bd803d9ae9ae3dc7c611b8f45c2f84cc1b6ee55b4f0a5b8a05a9ff`
- `handoff_pairs.csv` — `handoff_pairs.csv`; 398,157 bytes; SHA-256 `8cccf5430366a6b513f9d281b4bac0752b1a2fc95cf0ca203922280f98bc70bd`
- `handoff_loso.csv` — `handoff_loso.csv`; 17,708 bytes; SHA-256 `ab87dfa07430799a12bd5fc3ef502a7064b6df3bd30090e44b023b6228174686`
- `handoff_review6_event_lengths.csv` — `handoff_review6_event_lengths.csv`; 247 bytes; SHA-256 `b18dd8ecd815148d4193b91e744bce7df887179991bd0f229877eb601f2b25ae`
- `handoff_input_aliases.csv` — `handoff_input_aliases.csv`; 36,855 bytes; SHA-256 `b144a8dba95d162ad4b5471898157e640f630a09aaf16e792e3220868781e5cf`
- `handoff_pooling_precision.csv` — `handoff_pooling_precision.csv`; 299 bytes; SHA-256 `252bb8b09d9374e866848567759ab33313a989a9d0c3b59c234a011eabb4690a`
- `C_candidates.csv.gz` — `/home/p76141495/short_gpu_20261217/handoff/C_candidates.csv.gz`; 32,859,474 bytes; SHA-256 `6110d0ca17706cb702f1feab003411ddfab5b37fb9f82b88510509ad8fc44c01`
- `REPORT.md` — `REPORT.md`; 5,521 bytes; SHA-256 `da4bc8b19e378cb874d33145749ee0ada68f7d8db7c4815103bcdad6472bd178`

## 判讀

窗內 max 只改 B0 的候選排序與告警名單，不改點分數；因此 B0 mean/max 的 AP、VUS-PR 與點級 p99 數值相同。G120/G60 的新增視窗與編碼時間是實際細尺度前向成本；L6/W6 讀出使用同一批 W240 L6 token，不額外增加此對照內的圖像前向。所有數字限於已曝光 E1 探索池。
