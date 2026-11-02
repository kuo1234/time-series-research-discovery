# P1 結果：重複異常 masking 與長事件自我遮蔽的合成否證（2026-11-02 執行）

> 設計封存：[`P1_DESIGN.md`](P1_DESIGN.md)（`e5f2de2`）；執行腳本與 P2 規則封存於 `9bf7cd7`；結果 commit `fc617e8`。封存檔案一律未修改。
> 合成資料，不是真實資料的證據。**事前的計數模型預測被否證**，結果與它相反，原文保留。

## 0. 摘要
| 判定 | 結果 | 計數模型的先驗 |
|---|---|---|
| **H1a `K3_ANTI_MASKING`** | **`SUPPORTED`**：R ∈ {2, 3}、L ∈ {30, 120} 時 k3 − k1 = **+0.0685 [+0.0357, +0.1046]**（n=120，15 個 cluster） | `NOT_SUPPORTED` ✗ |
| H1b `MASKING_ONSET_R2` | `NOT_SUPPORTED`：R=2 的 masking 比為 k3 0.962、k1 0.854 | `SUPPORTED` ✗ |
| H1c `K3_CROSSOVER` | `CROSSOVER`：k3 − k1 在 R=1 為 −0.015 [−0.028, −0.001]；R=2 為 +0.070；R=3 為 +0.068；R=5 為 +0.079 | 不成立 ✗ |
| H2 `LONG_EVENT_SELF_MASKING` | `NOT_SUPPORTED`：G(30)=+0.125 → G(480)=+0.076（比例 0.60 > 0.5）；OEWK VUS 從 0.752（L=120）降到 0.696（L=480） | `SUPPORTED` ✗ |
| H3 原始值 MP 對照 | 封存標籤為 `MIXED`，但**實際上 OEWK 在全部 13 格都勝過 MP_k3**（差值 −0.18 到 −0.51）；見 §3 | 可能成立 ✗ |
| H4 稀有正常模式 | 描述：前 q 高分點落在稀有正常段的比例，kNN arm 約 0.60（k1_self 0.70），median arm 約 0.45，DIFF／MP 約 0.25 | 所有 memory arm 都高 ✓（kNN 最嚴重） |

**依 P2 封存規則（§3），P3 的主要 arm 為 C\* = AP_k3_ovl（OEWK）。**

## 1. 執行紀錄
| 項目 | 值 |
|---|---|
| kuo job | `064f9011-9b88-4416-aa08-29aa0a0be69d`（owner 2026-11-02「都跑 上kuo」） |
| 範圍 | 435 條，T=6000，97 個窗口／條，**42,195 次 encode**（上限 45,000），0 API |
| 閘門 | 生成器測試 `P1_GEN_TESTS_PASS 5942`；渲染窗口數 = 42,195；M0 vs E-ALIGN FIXED：TS2 5.6e−8、TS4 8.6e−8 |
| 封存檔 SHA-256 | job 內 `mm_score.py`、`mmx_score.py`、`p1_metrics.py`、`P1_DESIGN.md` 與 repo 相同（[`out/SHA256SUMS`](out/SHA256SUMS)） |
| 成本 | GPU 計分 wall 1,250 s；每條序列 encode 約 0.5 s，arm 約 2.3 s |
| 順序 | 分數 manifest（[`out/scores_manifest.json`](out/scores_manifest.json)）與原始值 arm manifest 建立後，才讀取事件 |

## 2. 各格 macro VUS（[`out/p1_macro_by_cell.csv`](out/p1_macro_by_cell.csv)）
- 全部 H1+H2 序列的平均：AP_k3_ovl 0.682、AP_k1_ovl 0.639、AP_k3_self 0.571、AP_med_self 0.555、AP_med_ovl 0.545、M0 0.543、AP_k1_self 0.397、MP_k3 0.328、MP_k1 0.274、DIFF 0.247。
- **排除重疊窗口的效果（R=1）：**
  - k1：+0.39（L=30）、+0.39（120）、+0.23（240）、+0.16（480）。
  - k3：+0.125、+0.109、+0.092、+0.075。
  
  這與 MM-D/RXF 在 NAB 上的方向一致，而且 k1 對此更敏感。
- **重複次數多時，median 反而較好：** R=5 且 L ≥ 120 時，M0／AP_med_ovl（0.57–0.60）高於 OEWK（0.52–0.53）與 k1（0.44–0.46）。

## 3. 解讀與限制
1. **計數模型錯了。** 事前推論是：patch 比對與位置無關，每次異常的 sub-patch 都落在 3–4 個窗口，所以 R ≥ 2 時 k3 就會被遮蔽。實際上 k3 在 R=2 幾乎沒有損失（masking 比 0.96）。可能原因是每個窗口獨立做 min-max 繪圖，加上 patch 內的背景脈絡不同，同一波形在不同窗口的 embedding 距離不夠小，第 3 近鄰常常不是 masking 參考。這是事後解釋，未經測試。
2. **H1a 的支持有異質性（事後分解，未預註冊）：** BURST 為 +0.109（80% 的序列 k3 較好），BUMP 只有 +0.028（47%）；背景 OU 為 +0.142，RG 為 +0.044，TT 為 +0.020。所以「k3 較抗 masking」主要出現在高頻、非週期背景的情境，不是普遍性質。
3. **k1 在 R=1 略好**（−0.015，CI 不含 0），與已讀 NAB 上 k1 ≈ k3 一致。k 的選擇是一個取捨：沒有重複異常時 k1 稍好，有重複異常時 k3 好很多。
4. **H2 的標籤：** 增益比例 0.60 沒有低於封存門檻 0.5，所以是 `NOT_SUPPORTED`。但方向一致（增益隨 L 單調下降，L=480 時 OEWK 的 VUS 下降 0.057），屬於「有方向、未達門檻」，不能寫成「沒有自我遮蔽」。
5. **H3 標籤的語意缺陷（揭露）：** 封存規則只有 `RAW_MP_DOMINATES_SYNTHETIC` 與 `MIXED` 兩種結果，沒有「OEWK 全面勝出」。實際上 13 格全部是 MP_k3 − OEWK < 0。這只代表在**這個合成構造**下（相同波形，m=60 的 z-normalized MP），不能外推到真實資料；E-EXPAND 在已讀 UCR 上，TSB-AD MP 反而勝過 FIXED。
6. **H4：** 對只出現一次的正常模式，kNN arm 比 median 更容易把它排到前面（0.60 vs 0.45）。這是 kNN 記憶的已知代價：memory 越「局部」，越會把罕見的正常型態當成異常。
7. 合成資料只用來檢驗機制，不能取代真實資料；P3 的結論必須獨立看待。

## 4. 檔案
- `out/`：
  - [`p1_summary.json`](out/p1_summary.json)（判定與統計量）
  - [`p1_per_series_arm.csv`](out/p1_per_series_arm.csv)
  - [`p1_macro_by_cell.csv`](out/p1_macro_by_cell.csv)
  - [`p1_manifest.json`](out/p1_manifest.json)（合成事件真值）
  - 閘門、範圍、log 與 manifest
- 分數 npz 留在 kuo `$RUN/p1_masking/`（沒有提交）。
