# G1 NAB 描述性 guardrail 結果：`G1N_GUARDRAIL_FAIL`

- **封存協定**：[G1_NAB_GUARDRAIL_PROTOCOL.md](../G1_NAB_GUARDRAIL_PROTOCOL.md)，commit `2d4fd8f`。owner 於 2026-10-24 授權。
- **執行環境**：kuo GB10，牆鐘 1,174 秒。
- **工作量**：9,294 次影像編碼（B 4,559 窗 × 2，加上 A 決定性抽查 176 次）；上限 10,000 次、1 小時。0 VLM、0 訓練。
- **資料**：NAB artificialWithAnomaly、realAdExchange（Orion 公開 bucket）。
- **輸出檔**：[判定](g1_nab_verdict.json)、[逐序列](g1_nab_per_series.csv)、[逐 α](g1_nab_per_alpha.csv)、[碎片](g1_nab_fragmentation.csv)、[決定性檢查](g1_nab_determinism.json)。

**技術檢查**：
- 兩臂 preflight 都 PASS；checkpoint SHA 一致；11 條的資料指紋一致；預算防護 PASS。
- A 決定性抽查：max|Δscore| 為 1.8e-7（art_daily_flatmiddle）與 3.4e-7（exchange-2_cpc_results），都 ≤ 1e-4，計數完全相同，判 PASS。（初版誤寫為「Δ = 0」，已更正。）
- 推論失敗 0 條；B 的上游 global JSON 與重算計數一致。

## Guardrail（預先登記：任一資料集 macro ΔM1 < −0.02 即 FAIL）

| 資料集 | 序列數 | M1 A（w240） | M1 B（w28） | ΔM1 | 描述性 CI | Δ>0 | M2 Δ | M1mask Δ |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| artificialWithAnomaly | 6 | 0.2619 | 0.1635 | **−0.0984** | [−0.183, −0.031] | 0/6 | −0.0916 | −0.0993 |
| realAdExchange | 5 | 0.3751 | 0.2117 | **−0.1633** | [−0.265, −0.061] | 1/5 | −0.0997 | −0.1646 |

**兩個資料集都低於 −0.02，判定為 `G1N_GUARDRAIL_FAIL`。** 不得宣稱「固定改用短窗」普遍適用。A3 的 `G1_CONFIRM_PASS` 不受影響。只有 6／5 條序列，CI 只作描述，不是顯著性檢定。

## 評估器差異：repo 計數膨脹掩蓋了傷害（E1 在新情境的實例）

| 資料集 | 臂 | F1-max（repo 計數） | F1-max（Orion unweighted） |
|---|---|---:|---:|
| Art | A | 0.5455 | 0.4444 |
| Art | B | **0.6667** | 0.4444 |
| AdEx | A | 0.6154 | 0.5833 |
| AdEx | B | 0.5909 | 0.5385 |

- 在 Art 上，B 的 repo F1-max **看起來提高了** 0.12，但 Orion 依真實事件計數的結果完全沒有變化，而 AUPRC 下降了 0.098。
- 原因：B 把長事件切成更多段偵測。α=0.1 時 Art 的 repo TP 為 15、Orion tp 只有 6；單一事件最多被 5 段覆蓋，A 最多是 4 段（見[碎片](g1_nab_fragmentation.csv)）。
- AdEx α=0.1 時，B 的 TP 18 對 Orion 10，5/11 個事件被拆成 2 段以上。
- 這個例子直接說明：若只看論文的 repo F1，會把對長事件的傷害誤讀成改善。

## 對 O1 的意義（描述性，不作機制結論）

- w28 在 A3 的點異常（每個事件 1–2 點）上排序大幅改善（ΔM1 +0.245），但在 NAB 的長事件上（每個事件約 150–400 點）排序變差。這顯示**最佳時間尺度與事件尺度相依**，固定的任一窗長都不是最好的。
- 這支持 G2 的方向：需要 label-free 的**局部或依序列選擇尺度**的機制，而不是全面改窗。Reviewer 已指出，在 ≤ 2 倍的預算內，「整條序列二選一」最多只能讓約 11.8% 的序列跑短窗，所以應優先研究局部 coarse-to-fine。
- 限制：
  - 只有 2 個 NAB 資料集、11 條序列；
  - 窗長、拉伸、patch 統計、memory 參照與窗口數仍是一起變動的；
  - NAB 的長事件與 A3 的點事件還同時有序列長度與領域上的差異。
