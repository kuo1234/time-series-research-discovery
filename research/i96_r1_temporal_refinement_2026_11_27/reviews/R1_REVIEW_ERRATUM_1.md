# I96 R1｜Reviewer 勘誤 1

承接 [#96](https://github.com/kuo1234/time-series-research-discovery/issues/96) 與 [PR #97 自審](https://github.com/kuo1234/time-series-research-discovery/pull/97#issuecomment-7239993771)，基準 `94d6475`。本次是既有分數的 CPU 評估重放、標籤核對和 guide 權重診斷：0 新 CLIP encode、0 訓練，#94／`i96:` CONFIRM 維持封存。

**判定：JOINT 在現有 DEV 的定位增量成立，但等權融合解釋了原比較的大部分增量，共同 reference 的貢獻仍未識別。** Decoder 的 coarse token 與 guide 都有可測的條件增量，方向隨資料及指標而變；本輪不足以凍結 decoder 候選。DEV 與 Yahoo/NAB 均已曝光。

## 1. 等權融合縮小了 JOINT 的比較差距

沿用 `robust_z`（逐序列 median/MAD，退化時用 std），固定等權加入 `ZFUSE_P`（BASE_P＋TILE）、`ZFUSE_TINT`（TINT＋TILE）；歷史 `ZFUSE`（LMP＋TILE）重放差為 **0**，另列作 `ZFUSE_LMP`。REAL 補齊三版。TINT 使用和 JOINT 全局半部對齊的插值 P token，但這個 score-only 對照仍未控制每個 reference view 內的匹配及分數正規化。沒有按標籤選權重。

| DEV WS：JOINT − 參照 | Weak local AP（95% CI） | VUS-PR | Weak recall | Strong coverage |
|---|---:|---:|---:|---:|
| `BASE_P` | +0.0535 [+0.0271, +0.0796] | +0.0587 | +0.0398 | −0.1053 |
| `TILE_P` | +0.0432 [+0.0317, +0.0580] | +0.0236 | +0.0722 | +0.1415 |
| `ZFUSE_LMP` | +0.0475 [+0.0366, +0.0578] | +0.0268 | −0.1204 | −0.0712 |
| `ZFUSE_P` | +0.0057 [+0.0019, +0.0094] | +0.0141 | −0.1306 | −0.0403 |
| `ZFUSE_TINT` | +0.0093 [+0.0067, +0.0122] | +0.0116 | −0.1259 | −0.0521 |

對 P/TINT 融合，JOINT 的 WS point AP 分別 +0.0081/+0.0061，halo −0.0214/−0.0159；W-only weak local 對 `BASE_P` 只 +0.0057（CI 跨零），weak recall 則 +0.2083。DEV 各臂分開以其他 base 的 N0/N1 校準：名目 1% FAR 下，JOINT 的 N0/N1/BEN_LVL/BEN_AMP 實測為 **0.96%/1.09%/2.72%/2.94%**；`ZFUSE_P` 為 1.11%/0.92%/2.81%/1.25%。[DEV 配對表](erratum1/results/dev_paired.csv) 含 W、S、WS 的指標及各臂實測 FAR，並列兩臂絕對水準。

| REAL：JOINT − 參照，VUS-PR | Yahoo A3 | Yahoo A4 | NAB | 三 benchmark 等權 macro（95% CI） |
|---|---:|---:|---:|---:|
| `BASE_LMP` | +0.3179 | +0.2941 | −0.1072 | +0.1683 [+0.1512, +0.1853] |
| `BASE_P` | +0.2690 | +0.2275 | −0.0547 | +0.1473 [+0.1321, +0.1627] |
| `TILE_P` | −0.0913 | −0.0709 | +0.0702 | −0.0307 [−0.0447, −0.0146] |
| `ZFUSE_LMP` | +0.0688 | +0.0756 | −0.0494 | +0.0316 [+0.0200, +0.0441] |
| `ZFUSE_P` | +0.0236 | +0.0060 | −0.0167 | +0.0043 [−0.0033, +0.0124] |
| `ZFUSE_TINT` | +0.0338 | +0.0323 | −0.0206 | +0.0152 [+0.0068, +0.0244] |

Macro 水準：LMP 0.3419、P 0.3629、JOINT 0.5102、TILE 0.5409、`ZFUSE_P` 0.5059。JOINT 在 Yahoo VUS 低於固定數值 diff／kNN m=4，在 NAB 高於兩者、低於 CLIP LMP/P 及三個 tile 融合。NAB >64 點 masked AP（40 條）相對 LMP −0.1192、P −0.0588、TILE +0.0765；P-only 讀出的部分代價已存在於 BASE_P。長事件與資料族有混雜；沒有 REAL 的合法門檻校準，沒有報 REAL FAR 或推論部署表現。[REAL 配對表](erratum1/results/real_paired.csv) 提供 point AP、VUS、三組長度切片及配對區間；上表 NAB／macro 採下文的標籤修正版，四位小數的方向與原映射相同（部分四捨五入末位可變）。

## 2. Decoder 的三個直接消融

下表為 DEV WS，以相同條件取差後按 base bootstrap。normal-only／`_AUG` 與 STU／JSTU 全部拆開；[DEV](erratum1/results/dev_paired.csv) 同時報 point AP／覆蓋／recall 等，[REAL](erratum1/results/real_paired.csv) 只報兩臂均執行的消融。

| `_AUG` 配對差 | Weak local AP（95% CI） | VUS-PR（95% CI） | Weak recall（95% CI） |
|---|---:|---:|---:|
| STU FULL−GUIDE | +0.0715 [+0.0550, +0.0890] | +0.0653 [+0.0550, +0.0754] | −0.0667 [−0.1019, −0.0342] |
| JSTU FULL−GUIDE | +0.0406 [+0.0318, +0.0502] | +0.0414 [+0.0346, +0.0480] | −0.0231 [−0.0408, −0.0074] |
| JSTU FULL−COARSE | −0.0013 [−0.0119, +0.0108] | +0.0035 [−0.00001, +0.0071] | +0.0898 [+0.0583, +0.1204] |
| JSTU GUIDE−STU GUIDE | +0.0875 [+0.0686, +0.1096] | +0.0365 [+0.0292, +0.0438] | +0.0926 [+0.0602, +0.1269] |

- **Coarse token 的條件增量**：FULL−GUIDE 在 DEV 提升 local／VUS，JSTU 的 halo −0.0073、強覆蓋 −0.0168。REAL JSTU FULL−GUIDE VUS 在 A3/A4/NAB 為 −0.0246/−0.0251/−0.0067，三者配對區間均低於零。`STU_GUIDE` 推論沒有 coarse token 資訊，仍由 CLIP tile teacher 蒸餾；`JSTU_GUIDE` 會另外串接全局 P token。FULL/COARSE 有 coarse residual，GUIDE 無；名義等參數數量不足以控制有效容量或優化路徑。
- **Guide 對 coarse 的條件增量**：DEV JSTU FULL−COARSE 的 halo +0.0197、強覆蓋 −0.0162，local 的 CI 含零。REAL A3/A4 的 JSTU VUS +0.1094/+0.0693，NAB +0.0021（CI 含零）。不同指標有增減，「完全打平」與「收益全來自 guide」均過強。`guide` 是 OWN 去線性趨勢／全序列 min-max 後的 canvas 浮點值，保留畫布量化前訊息；本輪沒有獨立原振幅尺度或多頻帶路徑，R2 未測。
- **保留全局路徑的增量**：JSTU GUIDE−STU GUIDE 的 VUS 在 NAB +0.0930，在 A3/A4 −0.2432/−0.0442。JSTU 保留 P-only 路徑，未保留獨立的 LMP 讀出。對固定等權 `LF_{P,TINT,LMP}_SG`（BASE_P／TINT／BASE_LMP＋STU_GUIDE_AUG），DEV JSTU GUIDE 的 local +0.0346～+0.0625，但 recall −0.2213～−0.2120；REAL macro 上三個 late-fusion 都高於 JSTU GUIDE／FULL。對 `BASE_P`，JSTU FULL AUG 的 DEV local +0.0164 [−0.0015, +0.0345]、recall −0.0657 [−0.1046, −0.0259]。固定數值 diff/kNN 對照亦列於表中。CI 含零表示未辨識明確差異，未做等價檢定。
- **訓練解讀**：`_AUG` 同時改變資料量、擾動分布與訓練步數（6k → 8k）；單訓練 seed，以上 CI 只反映評估樣本變異。原 anomaly-erasure 診斷僅 3 base／2 event，背景 cosine 0.80–0.82、弱事件 cell 0.45–0.77，且距離峰值降低；結果相容於正常流形塌縮，成因未單獨識別。normal-only FULL 的 A3 VUS 相對 `BASE_P` 仍為正（STU +0.292、JSTU +0.077）。

## 3. JBU 權重數值邊界與對照

原 float32 `w / sum(w).clamp_min(1e-12)` 可讓權重和小於 1；極端 1D guide 會把整組權重算成 0。[CPU fixture](erratum1/code/test_e1_jbu.py) 重現兩種情況；[log-weight softmax 修正版](erratum1/code/e1_jbu_fix.py) 在 fixture 上恢復權重和與一般情況的數值平價，未用於重算封存 JBU 分數。CPU/CUDA 各跑一次重建的 Stage D canvas 權重，逐窗觸發計數相同：

| JBU1D | Clamp fine cells | 全零權重 cells | Clamp 窗 | 受影響條件／序列 |
|---|---:|---:|---:|---:|
| DEV | 23,580／30,051,000（0.0785%） | 285（19 窗、9 條件） | 1,567／33,390 | 512／1,590（涵蓋 30 base） |
| A3 / A4 | 各 0／2,250,000 | 0 | 各 0／2,500 | 各 0／100 |
| NAB | 4,845／3,975,300（0.1219%） | 0 | 176／4,417 | 13／45 |

JBU2D/JBU2D_SHUF 在所有資料組的 clamp、全零及 nonfinite 權重計數皆為 0；JBU1D nonfinite 也為 0。完整[分組 census](erratum1/results/jbu_census.csv)與[受影響清單](erratum1/results/jbu_affected_units.csv)已附。排除 clamp 條件／序列的[敏感度分析](erratum1/results/jbu1d_without_clamped_units.csv)保留 DEV WS 的負 weak local 差（−0.1094，原 −0.0985）；NAB VUS 差 +0.0176 [−0.0079, +0.0424]（31 條）。這是更換評估子集，無法估計修正權重的效果。全零權重會產生零 token；對非零權重，後續 cosine 正規化可抵消共同縮放，但極小 norm 和 underflow 仍可能影響結果。缺 inference token 無法把權重觸發率直接換算成分數誤差。

直接配對 `JBU2D−SHUF`：DEV WS weak local **+0.1205 [+0.0867, +0.1548]**、VUS +0.0695 [+0.0552, +0.0847]；A3/A4/NAB VUS 分別 +0.0207 [+0.0138, +0.0298]、+0.0023 [−0.0035, +0.0078]、−0.0006 [−0.0057, +0.0052]。DEV weak local 相對 BASE_P 仍下降。NAB JBU2D−分數平滑 VUS +0.0305 [+0.0091, +0.0525]，所以不能將此 NAB 效果歸於已測的分數平滑，或由 SHUF 的 CI 宣稱等價。凸組合限制可達的 feature，guide-dependent 權重仍可傳入定位資訊。

## 4. 完整性與已知缺口

- [完整性報告](erratum1/results/integrity.json)：150 DEV + 735 REAL 共 **885 個 NPZ、70,580 條分數向量**。與封存清單逐檔核對 SHA-256、鍵集合、ZIP 重複鍵、長度、finite；DEV 同條件 metadata/labels 與 DEV 夾具重建一致，各臂 N0/N1 齊全。DEV 數值轉鍵分數與 #95 原陣列逐值一致，30 個來源 NPZ 與 30 個 metadata hash 均符合 #95 `numeric_integrity.json`；來源與現用標籤一致。#95 未在這份封存中記錄獨立 raw/fixture digest，無法做歷史 raw 位元平價。Stage D `BASE_P_D` 與 Stage A/C 的 `BASE_P` 逐值核對。
- REAL 245/245 的 raw CSV hash 符合 Stage C 封存，Vision/Numeric/Stage D 的序列、資料路徑、`T/Tc` 一致。兩個 `anomalies.csv` 已記本次 SHA-256；原 run 沒有歷史標籤檔 hash。1,868 個標註事件的起訖都有對應 timestamp，未發現無匹配 timestamp 造成的人工單點。NAB 10 條序列的 timestamp 有下降，16 條有重複（共 146 個額外列）；維持原 score 列順序、按實際 timestamp 落點重建 span 後，只有 `Twitter_volume_UPS` 的 scored map 改變（3 點、5 → 6 個連續 span）。NAB 45 條共 1,000 個未計分尾點，只有 `speed_6005` 的跨界事件少算 40 個標註點；沒有整個事件因尾端裁切被排除。未打分的尾端沒有補分。
- [REAL 標籤 audit](erratum1/results/real_label_audit.csv)、[受影響序列重放](erratum1/results/real_corrected_series.csv)、[修正前後主對照](erratum1/results/real_corrected_fusion_ablation.csv)與[JBU 對照](erratum1/results/real_corrected_jbu.csv)分開封存。NAB point AP 與 VUS 的已列配對差最多分別改變約 0.000006、0.000082；mid 5–64 的支援從 4 增至 5 條，部分配對差變動最多 0.0765，該小切片應採修正版。REAL 244 條有計分事件（100/100/44）；宏平均只等權這三 benchmark。DEV 按 base bootstrap（2,000 次），REAL 按系列（各 benchmark 4,000 次，macro 分層重抽）；`frac_boot_gt0` 是 bootstrap 平均差為正的比例，逐 base／series 勝率另見 `frac_units_gt0`。
- [庫存與 hash](erratum1/results/inventory.json)：`kuo:~/i96_r1/` 的 DEV/REAL scores、6 份 decoder checkpoint、程式版本與訓練資料均可讀。42.6 GiB teacher 為 `train/val/aug/augval` 的獨立合成訓練／驗證 cache（float16 coarse/tile tokens、float32 canvas）；沒有發現可對齊 DEV/REAL 條件的 inference token cache。Teacher cache 無法替代本輪推論 tokens，故 P1 未執行。

## 5. 其餘解讀勘誤與唯一下一步

- R5S4 / R5S8 / SHIFT15 的 DEV WS weak local 差依序 −0.00305 / +0.00868 / +0.01618；R5 的 weak recall 分別 +0.0333 / +0.0324。R5 同時調整 positional embedding 與 token 候選數；SHIFT15 也調整 coverage 與 reference 數。沒有真實資料 R5 結果。Tile 的 4 點是 nominal patch span，注意力可跨 patch；原結果只涵蓋已測的生成方式。
- JOINT 的兩分支對同一 reference token 計 joint metric。現在的 score 對照還混有 k 次序統計、投影及分數正規化；不能據此把增量全歸於 span 或共同 reference。歷史 `code`～`code_v5` 與回放範圍見 [PROVENANCE](../code/PROVENANCE.md)。Tile／JOINT 約 5× encode；decoder 約 1× encode，但 15×60 OEWK 約 24× 原 grid runtime 的歷史量測，不能拿 encode 次數代替整體成本。
- **唯一優先方向**：若下一輪另獲准取得一份小型、同批對齊的 inference token cache，先固定 15×60 形狀、window-disjoint eligibility、分支尺度與投影，比較「每 reference view 內各自取 token min 後等權平均」和「同一 token pair 取 joint min」，維持同一第 k reference view。Joint min 的值代數上不低於兩個獨立 min 的平均；判準用相同資料的排序與以其他 base 校準的固定 FAR 表現。現階段保留封存，等待 Reviewer。

## 重放

在 `kuo` 複製 `erratum1/code/` 與原 `results/manifests/` 到獨立工作目錄 `$E`（本次 `$HOME/i96_r1/erratum1`），使用原版 `code_v5`。以下假設 `$S` 是 repository 裡這份 study 路徑（彙整也可下載 CSV 後於本機執行）。

```sh
source ~/vlm4ts_phase_r/venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
R=$HOME/i96_r1
E=$R/erratum1
O=$E/out
cd "$E"
python -m pytest -q code/test_e1_*.py
python code/e1_integrity.py "$R" manifests "$O/integrity"
python code/e1_fusion_build.py dev "$R" "$O/fuse_dev"
python code/e1_fusion_build.py real "$R" "$O/fuse_real"
python "$R/code_v5/eval_scores.py" "$O/fuse_dev_eval.csv.gz" "$O/fuse_dev"
python "$R/code_v5/eval_real.py" "$O/fuse_real" "$O/fuse_real_eval" --refs BASE_LMP BASE_P JOINT_P
python code/e1_label_replay.py "$R" "$O" "$O/integrity"
for split in DEV REAL; do
  for device in cpu cuda; do
    python code/e1_jbu_census.py "$split" "$O/jbu" --device "$device"
  done
done
python code/e1_tables.py "$S/results" "$O/fuse_dev_eval.csv.gz" "$O/fuse_real_eval/real_eval.csv.gz" "$O/tables"
python code/e1_jbu_tables.py "$O/jbu" "$S/results" "$O/tables"
```

`e1_tables.py` 核對重放臂與已封存的共同評估列（容差 1e−12），統計前確認兩臂的條件集合一致。原 SHA-256 清單保持有效。本次獨立跑原評估／核心測試 **62 passed、3 skipped、1 deselected**（排除會執行 encoder 的測試）；JBU 權重和 timestamp 映射新增測試 **5 passed**。
