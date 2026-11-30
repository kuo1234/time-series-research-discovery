# I96 P1｜共同 reference 機制 pilot

承接 [#96](https://github.com/kuo1234/time-series-research-discovery/issues/96) 與 [PR #97 二審授權](https://github.com/kuo1234/time-series-research-discovery/pull/97#issuecomment-7268962104)。這是六個已曝光 DEV base 的機制 pilot。規格、樣本及容差見[凍結協議](PROTOCOL.md)。

**判定：停止目前 shared-token 候選；保留全局＋tile 表徵的增量。** 在匹配設定相同時，共享 token 沒有增加 WS 的 weak local AP、VUS 或校準後的 weak recall，且降低強事件覆蓋；正向差異僅見於少數指標／切片，幅度很小。共享 view 相對獨立 view 也未顯示實質增量。此判定限本批條件與設計，沒有確認性或 REAL 擴展。

## 樣本、平價與運算

- 6 base × 24 條件＝144，涵蓋 72 WS／12 W／36 S／24 normal+benign。各 base 的 metadata/labels 與 sealed Stage A 逐條一致。凍結 manifest SHA-256 為 `c959140284074d4b8a66df7c666c85b3c16a44f5c6889b1bda1249017f0136f0`。
- `kuo` GB10：3,024 global + 12,096 tile = **15,120 image encodes**（含首條 smoke），無重試、0 training。每條的 float32 inference cache 均保存；合計 12.193 GB（11.36 GiB）。[Plan](results/plan.json)、[cache manifest](results/cache_manifest.json)、[encode ledger](results/attempts.jsonl)記錄程式／版本、校驗及每條運算。
- 四個重放臂 `BASE_P/TINT_P/TILE_P/JOINT_P` 全 576 對逐點一致：max/mean abs diff 0、Spearman 1；有事件的 point AP 與 VUS 差皆 0。[逐條平價](results/sealed_parity_by_condition.csv)／[摘要](results/sealed_parity_summary.csv)。
- V、I、J 使用同一細格點、同一分支正規化及同一 window-disjoint 規則。每 query 的 eligible views 為 14–17 個，`k=3`。J 採分支距離公式，對原 concatenated OEWK 的 grid/stitch 最大差分別為 `1.42e−6`／`4.07e−7`，均低於預設 `3e−6`。有效 per-view 和 post-k gap 均通過非負性檢查；`I−V` 沒有非負保證。見 [matching manifest](results/matching_manifest.json) 及[逐條診斷](results/matching_diagnostics.csv)。
- Render＋encode 約 97.0 秒，四個原臂的重放約 90.0 秒；新三臂 matching／gap 診斷約 107.1 秒（含讀取及存檔）。[分段計時](results/budget_and_runtime.json)。16 項匹配測試、3 項原事件切片測試、校準自檢與 144 條 gap 分區完整性檢查通過。

## 配對結果

| WS 配對差 | Weak local AP（95% CI） | Weak halo AP | Point AP | VUS-PR | Weak/Joint recall | Strong coverage |
|---|---:|---:|---:|---:|---:|---:|
| J−I | −0.0018 [−0.0089, +0.0044] | −0.0053 | +0.0023 | −0.0002 | 0 / 0 | −0.0323 |
| I−V | +0.0004 [−0.0019, +0.0028] | −0.0022 | −0.0001 | +0.0014 | 0 / 0 | −0.0205 |
| J−V | −0.0014 [−0.0091, +0.0051] | −0.0074 | +0.0022 | +0.0012 | 0 / 0 | −0.0528 |
| J−ZFUSE_P | +0.0005 [−0.0081, +0.0083] | −0.0096 | +0.0170 | +0.0213 | −0.1111 / −0.1111 | −0.1013 |
| J−ZFUSE_TINT | +0.0055 [−0.0012, +0.0127] | −0.0098 | +0.0108 | +0.0172 | −0.1111 / −0.1111 | −0.1372 |

- **共享 token 的條件效果（J−I）：**WS VUS −0.0002 [−0.0033, +0.0028]；weak local 在六個 base 中 2 正 4 負，介於 −0.0167 到 +0.0092。WS 強覆蓋 −0.0323 [−0.0419, −0.0208]，六個 base 皆負；代價集中在 SHIFT128（−0.0647），SPIKE4 強事件差為 0。S-only point AP +0.0041 [ +0.0006, +0.0080 ]，伴隨強覆蓋 −0.0339。W-only weak local −0.0202 [−0.0399, −0.0034]，VUS −0.0271 [−0.0547, −0.0039]。WS SAME 的 VUS +0.0029（描述性切片），沒有一致的 local 或 recall 增量。
- **共享 view 的條件效果（I−V）：**WS local 與 VUS 的 CI 均跨零；S-only VUS −0.0017 [−0.0032, −0.0006]。V、I、J 的 WS weak/joint recall 都是 0.8889；相較 BASE_P 的 WS VUS 0.6123，三臂均約 0.702。這份 pilot 的大部分 VUS 增量在不共享 view／token 的 V 就出現。
- **實用控制：**J 相對兩個 score fusion 的 WS point AP／VUS 有小幅增益，兩個 fusion 的 weak/joint recall 均為 1.0、強覆蓋更高。名目 FAR 1% 下，V/I/J 的 N0／N1 實測依序為 1.56%/0.93%、1.69%/0.93%、1.44%/1.01%；BEN_LVL 為 2.43%、2.41%、2.49%，BEN_AMP 為 3.85%、3.90%、3.28%（`ZFUSE_P`／`ZFUSE_TINT` 的 BEN_AMP 為 1.08%／1.11%）。這些是在五 base 校準下的觀察，不是所有臂在相同**實測** FAR 的性能。

## Gap：正常也會抬升

下表按 base 等權。N0/N1 對全段，WS 對相應的區域；末欄為逐點同位置配對 N0 後平均。`N0` 的全段抬升已不小。WS event 相對周圍 halo 的 projected gap 較高，但其 N0 配對差接近零：weak 只有 1/6、strong 2/6 個 base 為正。RWS/SEAS 也可見不同方向，沒有共同的事件專屬分數抬升可解釋排序或操作點的改善。

| 區域 | 平均 per-view gap | 平均 post-k gap | 平均 projected 差 | Projected − aligned N0 |
|---|---:|---:|---:|---:|
| N0 | 0.01161 | 0.00899 | 0.01243 | — |
| N1 | 0.01200 | 0.00922 | 0.01248 | +0.00004 |
| BEN_LVL | 0.01127 | 0.00886 | 0.01228 | −0.00016 |
| BEN_AMP | 0.01113 | 0.00916 | 0.01253 | +0.00010 |
| WS weak | 0.00607 | 0.00472 | 0.01126 | −0.00028 |
| WS strong | 0.00964 | 0.00873 | 0.01278 | −0.00030 |
| WS weak-only halo | 0.00615 | 0.00353 | 0.00967 | −0.00280 |
| WS strong-only halo | 0.00618 | 0.00431 | 0.00959 | −0.00278 |
| WS 重疊 halo | 0.00613 | 0.00439 | 0.00969 | −0.00290 |
| WS 其餘背景 | 0.00638 | 0.00371 | 0.00973 | −0.00271 |

同位置配對控制幾何與 coverage；N0 仍是另一條件的序列，不能用 gap 差單獨歸因於事件。局部正負混合或非負 gap 均不構成 shared-token 候選的驗收證據。如果之後有新的互補訊號提案，優先以 V 及固定分數融合為對照；本輪不擴編、也不把這個判斷外推至 R2／R4。

## 讀表約定

V=`INDEP_VIEW`、I=`SHARED_VIEW`、J=`SHARED_TOKEN`。配對先在同 base、同條件取差，再按六個 base 平均及 bootstrap；CI 只作描述。名目 1% FAR 由同臂其他五個 base 的 N0/N1 校準；實測 FAR 另報，故 recall 應和同時的正常／benign 結果一起讀。

- [1,152 逐條評估列](results/eval_conditions.csv.gz)、[校準](results/eval_calibration.csv)、[臂水準／實測 FAR](results/eval_arm_summary.csv)、[配對與 CI](results/eval_paired.csv)、[六個 base 個別效果](results/eval_paired_bases.csv.gz)。配對表也分層報 weak type、strong type 及 SAME/NEAR/FAR。
- [Gap 分布](results/gap_by_condition.csv)、[逐 base 條件平均](results/gap_by_base.csv)：區分 per-view `D_J−D_I`、post-k `S_J−S_I`、以及實際投影／stitch 後的 `J−I`。後一項因 top-25% readout 非線性，不等於把 post-k gap 單獨投影。原空間中不把共享 token 造成的機械性分數抬升當異常證據。
- Gap 區域互斥：weak、strong、各自獨有 halo、重疊 halo、背景；token 的四點名義支援跨桶者另列 `mixed_column`，不混入事件或 halo。未對齊的窄事件不一定含有完整的四點 column，故 token 表可能沒有該事件的專屬 column；projected 表仍以精確評分點選取。`minus_aligned_N0` 逐點／逐 token 配對相同絕對位置、phase、rows、coverage 與 eligible mask；鄰域可能含對側 halo，已在分桶中區分。

## P0 補充

REAL 全序列 AP/VUS 仍引用 [P0 修正版](../R1_REVIEW_ERRATUM_1.md#4-完整性與已知缺口)。NAB `Twitter_volume_UPS` 的 9 點與 317 點 fragments 同屬原 annotation #5，共 326 個 scored rows、分到長事件。依原 annotation ID 重放後，NAB 5–64 切片支援從 5 降回 4 條；原 event 與 contiguous fragment 兩種定義見[補充說明及配對表](label_followup/LABEL_FOLLOWUP.md)。

同一視窗 `TILE` 自身 4× image encode；`JOINT` 為 1＋4=5×。這不是總執行成本。JBU stable 只修正權重正規化；本輪沒有再估計 JBU 模型分數。CONFIRM 仍封存。

## 勘誤（追加，見 [R1 勘誤 2](../R1_REVIEW_ERRATUM_2.md)）

以上原文保留。勘誤 2 修正四處解讀：
1. V 在算術上等於兩支 OEWK 格點在 readout 前的平均。「保留全局＋tile 表徵的增量」應讀為兩支分數的融合，與聯合表徵無關。
2. Gap 章節的 `minus_aligned_N0` 混入了強異常造成的整條序列位移。改以同序列對照後，事件專屬抬升存在，強事件 6/6 為正，但沒有轉成排序增益。
3. 「J−I 強覆蓋 −0.0323」是門檻轉移造成的；在相同序列內誤報率下為 +0.004。
4. 「fusion recall 1.0／強覆蓋更高」是因為 fusion 在 WS 序列中以約 2 倍誤報率運作。

停止 shared-token 候選的判定不變。
