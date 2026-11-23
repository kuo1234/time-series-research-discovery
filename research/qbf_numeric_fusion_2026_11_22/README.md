# Q-BF：固定局部（16）＋窗口（240）數值融合 vs OEWK — 最小否證實驗（Issue #84，獨立 Draft PR，不合併）

- 問題：一個零訓練、固定的局部＋窗口原始值融合，能否在 Q-B 同一批序列與同一評估器上兼顧 VUS-PR、Point AP、EVT-AUC 與定位，而不輸給 INC（OEWK）？
- 唯一候選：`MIX = 0.5·Q(s16) + 0.5·Q(s240)`，s16／s240 是 Q-B 封存的 A16_RAW／A240_RAW 對齊後分數，Q 為序列內平均名次 /(T+1)。
- **事前判定：`NUMERIC_FUSION_INSUFFICIENT`。**

| `MIX − INC` | 差 | 98.33% CI |
|---|---|---|
| VUS-PR | −0.143 | [−0.220, −0.072] |
| EVT-AUC | −0.035 | [−0.055, −0.016] |
| Point AP | −0.131 | [−0.207, −0.059] |
| 事件內定位比例（95% CI） | −0.092（0.688 vs 0.780） | [−0.167, −0.019] |

- MIX 在每個指標上都落在 A16_RAW 與 A240_RAW 之間（VUS 0.429，兩臂 0.385／0.568），沒有超過較好的單臂；EVT 也輸給既有的 `RAW_APk3_ovl`（−0.022）。損害在 NAB 與 NASA 同向。
- **必須同時引用的限制**：
  - 已曝光 DEV 非 Yahoo 65 條（64 有標籤、109 事件、全部 ≥17 點），探索性；
  - 只否證「排名平均」這一個運算子，不能推論 CLIP 必要；
  - 排名融合丟掉振幅；Q 使用整條序列，非因果；
  - 事前的互補性子判定 `COMPLEMENTARITY_SUPPORTED` 只代表 MIX 比較差的單臂好，不是「兼顧」。

## 讀檔順序

1. `FUSION_RESULT.md`：判定、主要估計、單臂與既有融合、來源與事件分層、成本。
2. `ADVERSARIAL_REVIEW.md`：反對證據、事後動機、規則缺陷、分數形狀與排名混淆。
3. `RESEARCH_DECISION.md`：下一步與停止建議。
4. `FUSION_PROTOCOL.md`：事前封存協定（封存提交 `af066c1`）。
5. `GATE0_AUDIT.md`、`gate0/`：不讀標籤的契約與資料稽核（kuo job `ed9abac0`）。
6. `code/`：程式、測試、`SEAL.sha256`；`run/`：逐序列與逐事件指標、統計 JSON、parity、新向量與雜湊、完整 logs（kuo job `82bfd8e1`）。

## 授權邊界

0 CLIP encode、0 GPU、0 訓練、0 新標籤／HOLD、0 權重或運算子搜尋；從 `main` 開出的獨立分支；不改 `main` 與 PR #76–#83 的任何封存檔。
