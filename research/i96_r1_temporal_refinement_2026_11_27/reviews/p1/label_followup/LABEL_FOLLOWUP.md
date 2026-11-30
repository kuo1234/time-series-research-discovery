# P0 勘誤補充：REAL 長度切片保留原始標註事件 ID

`Twitter_volume_UPS` 有 **5 個原始標註事件、6 個連續 row fragments**。9 點 fragment 與後面的 317 點 fragment 都屬於標註 #5；合計 **326 個 scored rows，歸為長事件（>64）**。它不代表一個獨立中長度異常。此補充只重放 length-masked AP；全序列 point AP/VUS-PR 仍以 [P0 修正版](../../R1_REVIEW_ERRATUM_1.md#4-完整性與已知缺口)的 [fusion/ablation CSV](../../erratum1/results/real_corrected_fusion_ablation.csv) 與 [JBU CSV](../../erratum1/results/real_corrected_jbu.csv) 為主引用。原封存與 P0 修正版均保留。

## 原始列順序與標註對應

`anomalies.csv` 內的區間以原列表順序編號（1-based；來源沒有另外命名 ID），timestamp 起訖皆含。下列列索引為 0-based、右端不含，對應原始 CSV 資料列與 score array；header 不算一列。

| 標註 ID | 原 timestamp 區間 | 原列順序的 scored fragments | 原事件 scored rows |
|---:|---|---|---:|
| 1 | `[1425291473, 1425386273]` | `[1027, 1344)` | 317 |
| 2 | `[1425416273, 1425511073]` | `[1443, 1760)` | 317 |
| 3 | `[1425517973, 1425612773]` | `[1782, 2099)` | 317 |
| 4 | `[1427170073, 1427264873]` | `[7289, 7606)` | 317 |
| 5 | `[1427591873, 1427686673]` | `[8695, 8704)`（9）；`[8707, 9024)`（317） | 326 |

第 5 個標註起始 timestamp `1427591873` 在列 8695 與 8707 出現。列 8704–8706 的 timestamp 倒退為 `1427590973`、`1427591273`、`1427591573`，均早於該標註起點。舊映射將這 3 列收為 positives；P0 exact membership 移除它們，且保留兩側確實匹配的資料列。`T=15866`、`Tc=15840`，本序列的 26 個未計分尾列均無標註。完整資料見 [annotation map](results/twitter_annotation_map.csv) 與 [replay summary](results/replay_summary.json)。

## 切片規則

- **Fragment 定義（P0 修正版）：**各原始標註的 timestamp membership 取原列順序中連續的 runs，每段以自身長度分桶。**Event 定義：**以同一原標註在 `[0,Tc)` 內匹配的唯一列位置數分桶，該 ID 的所有 fragments 共用一個 bucket。相同 timestamp 若出現在多個列位置，每個列位置各計一次。桶界為 `1–4`、`5–64`、`>64`。
- **交疊：**每個 ID 各自計算 membership 與長度；同 bucket 取 positives 聯集，單一列最多計一次。同一列若同屬不同 bucket 的 ID，可在兩個切片各成為 positive。原標註不按相鄰或交疊合併。這批 scored prefix 無跨 ID 交疊、也無相鄰 ID 邊界，因此 fragment 定義在這批資料等同於全標註聯集的連續 row segments。
- **尾端與 buffer：**先裁到 `[0,Tc)` 再分桶；沒有 scored member 的事件不分桶、不產生 buffer。每個 scored fragment 在 row space 左右各擴 16 列並裁回 prefix，取**所有事件與所有桶**的擴張聯集。該桶的 positives 全保留；negatives 限聯集以外，其他點遮罩。分段事件的空隙只在被 buffer 覆蓋時遮罩，不以兩段之間的整個包絡排除。對 Twitter，三列 gap 仍被 buffer 遮罩，不進入 length AP 的 negatives。
- **彙整：**tie-aware AP，先逐序列再配對；無該桶 positives 的序列留空。延續 P0 的 4,000 次逐 benchmark 配對 series bootstrap。三 benchmark 都有配對支援才列等權 MACRO；本批三個長度桶皆沒有完整的三 benchmark 支援。

## 影響量

核對 245 條 REAL 序列，244 條有 scored positives；1,868 個原標註均有 scored rows（其中 1 個尾端被裁切），合計 1,869 scored fragments。以 6,832 條既有 score vectors 重放，fragment AP 對 P0 修正版逐列、逐桶吻合（絕對容差 `1e-9`，含空值）。**只有 `Twitter_volume_UPS` 改變長度桶的 positives**。新定義下該序列 28 個 arms 的中長度 AP 均為空值；例如 JOINT 的長事件 masked AP 由 `0.256102188` 變為 `0.255318709`。

| NAB 配對差 | 桶 | Fragment | Event | Event − Fragment |
|---|---|---:|---:|---:|
| `JOINT_P − ZFUSE_P` | 5–64 | −0.028166 | −0.035216 | −0.007050 |
| `JSTU_GUIDE_AUG_P − NUM_diff1` | 5–64 | +0.305836 | +0.382295 | +0.076459 |
| `JBU2D_SHUF_P − BASE_P_D` | 5–64 | −0.075172 | −0.094023 | −0.018852 |
| `JOINT_P − BASE_P` | >64 | −0.05877335 | −0.05877213 | +0.00000122 |
| `JOINT_P − NUM_diff1` | >64 | +0.21115703 | +0.21113589 | −0.00002113 |

NAB 5–64 的配對支援 **5 → 4 條**；配對差最大絕對變動為 `0.076459`，來自移除這 1 條序列。NAB >64 的支援維持 **40 條**，配對差最大絕對變動 `0.00002113`。短桶配對值無變動。以 [event/fragment 配對表](results/paired_length_ap.csv) 的 `_event` 欄引用原事件長度切片（`n` 為配對序列數）；[單序列分數表](results/twitter_length_ap.csv) 同列兩種定義。這些都是按事件長度選點的 masked point AP。

## 重放（0 image encodes）

從本機 checkout 複製這份補充程式到 `kuo` 的衍生目錄：

```sh
S=research/i96_r1_temporal_refinement_2026_11_27
ssh kuo 'mkdir -p "$HOME/i96_r1/p1/label_followup/code"'
scp "$S"/reviews/p1/label_followup/{replay,test_replay}.py kuo:i96_r1/p1/label_followup/code/
```

在 `kuo` 執行（使用現有 P0 `erratum1/{code,manifests,out}` 與封存 `code_v5`）：

```sh
R=$HOME/i96_r1
L=$R/p1/label_followup
PY=$HOME/vlm4ts_phase_r/venv/bin/python
export PYTHONPATH="$R/erratum1/code:$R/code_v5/vendor_i94"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" -B -m pytest -q -p no:cacheprovider "$L/code/test_replay.py"
"$PY" -B "$L/code/replay.py" "$R" "$L/results"
```

程式核對原 raw／score hashes、P0 標註與融合 score hashes、原有評估切片以及共同 score arms 的逐值平價。輸出僅寫入 `~/i96_r1/p1/label_followup/`。
