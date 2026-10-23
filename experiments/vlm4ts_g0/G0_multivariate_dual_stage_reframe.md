# VLM4TS 多通道雙階段研究：重新定義與驗收設計（僅設計，未授權實驗）

> **狀態：CONDITIONAL_RESEARCH_CANDIDATE / DESIGN_ONLY。** 本文件是 PR #11 新研究方向的提案，不是既有 G0 通過或 G1 授權。Issue #9 原候選召回研究的唯一實驗判定仍為 `G0_PROTOCOL_INVALID`，H1/H2 仍為 `NOT_PROVEN`。保留 v3/v4 失敗紀錄、舊 smoke 和原始檔案，PR 繼續 Draft。此版本不執行新實驗、訓練、GPU、VLM API 或下載資料集。

## 1. 自審：先修正先前論述的四個問題

1. **原始 VLM4TS 不只是「CLIP 直接判斷異常」。** 固定官方 SHA `8ab8c16414eb2c1a861dfc3e76f458180035a879` 的 ViT4TS 把**單通道**序列轉成多張重疊折線圖，利用預訓練 CLIP image encoder 的多尺度 patch 特徵和同序列的 memory，產生連續分數及 `get_intervals` 候選。Stage 2 接收**長時段單通道圖與候選**，可刪除、調整，且在已有候選時可加入新區間；若 Stage 1 完全沒有候選，官方 `detect()` 直接返回空集合、不會呼叫 VLM。全序列前處理及 memory 屬 transductive。論文主體、官方 API 均為 univariate；逐通道 union 或多通道圖片是我們新增的非官方 wrapper。
2. **原始 Stage 2 已輸出 `abnormal_description`。** 增加自然語言描述或「VLM 解釋相關係數」本身不是新貢獻；官方回傳主要還是 `start/end/severity`，目前缺乏獨立評估過的跨通道關係、證據指向、可核對主張和拒答。
3. **兩個研究目標不能互相替代。** 多通道候選增益不能證明 VLM 必要；VLM 的解釋增益也不要求先證明官方 ViT4TS 一定漏檢。應將 screening 與 explanation 設計為可分別失敗/保留的假說。
4. **「每張 224 點圖的均值/PSD 必須完全不變」過度嚴格。** v4 既有局部差異只證明 *possible univariate cues*，不等於原單通道 detector 實際辨識了事件。不得事後改門檻讓既有 36 筆資料 PASS，也不得把其解讀成 B0 的負面結果。應比較正常波動的局部分布、單通道偵測對照、splice/sham、實際 false proposals，且用未看過的資料與凍結 protocol 驗證。

## 2. 研究定位：Relation-Aware Multivariate VLM4TS（暫定名稱）

**維持原方法可辨識的兩階段精神，不宣稱已實作官方 multivariate ViT4TS。**

```text
Time-aligned multivariate series + available normal history
          |                                  |
          v                                  v
 A. Original ViT4TS per-channel       B. Relation-aware numeric proposal
    (univariate image encoder)            (train/calibration-only relation model)
          |                                  |
          +---- frozen, budget-matched candidate fusion ----+
                               |
                               v
                   Fixed event/candidate packet
                               |
             +-----------------+-----------------+
             v                 v                 v
       Numeric template   Text-only LLM   Multichannel VLM
             |                 |                 |
             +------ same evidence IDs, scope, candidate set ------+
                               |
                               v
           Structured claims + deterministic evidence verifier
                 (unknown/abstain supported; no causal leap)
```

### H-S：Screening 的可否證假說（次要）
在明確標記的跨通道依賴異常上，於**相同 16-slot 候選預算、同可用正常歷史、固定 false-alarm budget** 下，ViT4TS per-channel B0 加上關係候選 R，能比 B0 及強數值單通道／多通道基線穩定增加 event-level recall，且 sham、正常誤報與單通道事件不惡化。R 使用的關係特徵（lag/covariance/phase/conditional residual）必須先與簡單 numeric-only detector 比較。

- **低新穎性風險：** 若僅靠 plain lagged regression/correlation residual 就達到所有收益，這只是已知數值篩選器整合，不單獨主張論文新方法。
- **檢驗限制：** 官方 score + 自訂 calibration/top-k wrapper 不等於 `get_intervals`；原生 intervals 必須另表、不得直接與固定預算方法的 F1 比。禁止將離線 global top-k 當線上延遲。保持 full-series transductive 與 prefix-only 資訊範圍差異的披露；若需公平因果對照，另設共同 observation scope。

### H-E：VLM 的獨特增益假說（潛在主要貢獻）
對**完全固定、相同的候選事件**和等價的可見歷史/數值證據，對齊多通道視覺 + evidence-grounded VLM verification/explanation，相較於 **(i) 強數值模型 + 固定文字模板、(ii) 相同數值資訊 + text-only LLM、(iii) 原版單通道 VLM4TS 解釋**，可提升跨通道關係類型、通道配對、事件時間範圍與證據主張的正確性，並減少缺證據的肯定式敘述；在資訊不足時應適當 abstain。

**必須區分：** 觀察到「A→B lag 由 4 變弱」是可核對的描述，不等於「設備 B 故障」的 root cause；沒有拓樸、控制紀錄、維修標註就不可宣稱因果診斷。VLM 不應從圖上憑空估出精確 correlation/lag，精確值應由固定 numerical evidence provider 供應並附證據索引。

**條件式主張：** H-E 可以在共同固定的外部候選/人工指定評估區間上獨立檢查；這隔離了解釋能力，不代表端到端偵測效果，也不准把 oracle 候選當作實際可部署的 screening 性能。

## 3. Stage 2 的最小解釋輸出契約（設計示例）

```json
{
  "event_id": "e0001",
  "span": [1000, 1800],
  "decision": "CONFIRM | REJECT | INSUFFICIENT_EVIDENCE",
  "relation_type": "lag_shift | decoupling | covariance_change | univariate | unknown",
  "channel_ids": ["A", "B"],
  "claims": [
    {
      "kind": "observed_lag_change",
      "observed": "lag_B_relative_A=0",
      "reference": "normal_lag=4",
      "units": "samples",
      "evidence_ids": ["normal_pair_A_B", "event_pair_A_B"],
      "scope": [1100, 1700],
      "status": "UNVERIFIED | SUPPORTED | UNSUPPORTED"
    }
  ],
  "explanation": "Observable evidence only; unknown cause stays unknown.",
  "abstain_reason": null
}
```

- Schema 只示意必要欄位；數值主張需由**獨立 checker**核對事件時窗、通道、證據 ID、統計值與正常基準，不能因模型自評 `SUPPORTED` 就視為真實。Checker 不得接觸 hidden test labels。
- 驗證條件與資料可用時間需凍結。對 evidence removal、channel swap、正常模式切換和近似重複證據做消融，要求不支援的主張消失或轉成 abstain。
- 若聲稱「解釋可用於診斷」，必須額外有實際可驗證的因果標註與盲評；目前不設此主張。

## 4. 先證明不是已知作法：文獻與強 baseline

| 參考 | 已有能力／風險 | 本提案必須檢查的增量 |
|---|---|---|
| He et al., AAAI 2026 VLM4TS | 單通道 vision screening + VLM refinement，已帶 `abnormal_description` | 非僅添加解釋欄位，而是跨通道 evidence contract + 可驗證 fidelity |
| Yang et al., ACL Findings 2026 TIME-RA / RATs40K | 具 multivariate 異常種類及結構化推理；其標註可能受自動/LLM feedback 影響 | 不宣稱「第一個多通道解釋」；檢查 relation attribution 與 independently-checkable evidence |
| Zhang et al., ICML 2026 AnomSeer | 細粒度數值分析訊號 + MLLM anomaly reasoning | 不把 numerical evidence injection 或 verifiable reasoning 概念本身當成新穎點；需獨立增益/成本 |
| Zhou & Yu, ICLR 2025 | 系統檢查 LLM 讀時序圖及 anomaly reasoning 的能力與限制 | 圖像輸入可能有優勢，但不得預設 VLM 會準確理解細微時序關係 |
| Zhong et al., Applied Sciences 2026 | event-level evaluation 與 verifiable counterfactual explanation | evidence checking/反事實也非全新；需釐清與現有方法差異 |

來源（供 Codex 再深入核對）：
- https://github.com/ZLHe0/VLM4TS
- https://ojs.aaai.org/index.php/AAAI/article/view/39319
- https://aclanthology.org/2026.findings-acl.562/
- https://proceedings.mlr.press/v306/zhang26aw.html
- https://proceedings.iclr.cc/paper_files/paper/2025/hash/05774fb74e863308c4b460c9f49f6918-Abstract-Conference.html
- https://www.mdpi.com/2076-3417/16/11/5450

需額外搜尋 **multivariate visual TSAD / graph-based anomaly attribution / numerical-grounded VLM** 的更直接競品；不能用此初步表格聲稱 novelty clearance。

## 5. 最小評估設計與嚴格控制

**資料設計先於執行：** 使用尚未被查看的新案例組；至少包括 (1) 正常穩定跨通道關係、(2) 合理正常模式/lag 改變、(3) 破壞關係的事件、(4) 單通道局部形狀／幅度異常、(5) splice/joint-roll/sham、(6) ambiguity 與缺失通道。可提出長 core + 預先固定 normal donor + 同通道 splice sham，並以正常-正常 donor 波動作統計對照；**不保證嚴格局部等價，必須報出 univariate detectability**。另一種固定 univariate streams 的跨記錄錯配只適合作記錄層級 relation reasoning，不代表局部 TSAD。

**同一組候選 + 同樣 evidence scope**：先為 explanation-only 固定事件集；比較 Numeric+Template、Numeric→Text LLM、原單通道 VLM4TS-style、Aligned Multichannel VLM 無證據版、Aligned Multichannel VLM + identical numerical evidence、相同版 + verifier。原單通道與多通道的 chart 信息量不等，應獨立量化圖像帶來的增量，不准把資訊優勢偽裝成模型推理能力。不能把事件標籤/異常類別/故障通道作為 prompt 已知輸入。

**主要指標：** event precision/recall 與假警報（screening）；claim-level evidence-support precision、unsupported/hallucinated claim rate、relation-type / channel-pair F1、span grounding、abstention on ambiguous cases（explanation）。精確 numeric claims 由 deterministic checker 校核，semantic correctness 另用盲評或已獨立驗證標註；不可把 VLM 自己寫的敘述作 ground truth。全部報 per-case、negative outcomes、token/latency/費用、跨 seed 變異，不使用 point adjustment、test threshold tuning。

**預先停止條件：**
- 若 Stage 1 在 matched budgets 下不優於足夠強的 numeric-only multivariate detector，**撤回 screening novelty 主張**；H-E 仍可單獨審查。
- 若 Stage 2 不能在主張忠實性/關係歸因超越模板和 text-only LLM，或差異僅是更好看的文字、更多證據、額外 oracle 信息，**停止 VLM-specific 方法主張**。
- 若 verifier 只是刪除所有解釋而提升 precision，必須同報 coverage 與合理 abstain trade-off。
- 無法建立可靠的 ground truth/evidence checker，或正常模式和干擾對照失效，則標為 `DESIGN_INVALID`，不改寫舊 G0 判定。

## 6. 新 track 的 Gate（與 Issue #9 舊 G0 完全分離）

- `DUAL_STAGE_DESIGN_ONLY`：目前狀態。文獻、範圍、schema、消融及成本尚待獨立檢查。
- `DESIGN_NO_NOVEL_INCREMENT`：經查核等同既有方法、或無法指出 VLM 特有的可驗證貢獻 → PARK。
- `DESIGN_EVAL_INVALID`：獨立標註、資訊公平性、反例/對照或 evidence checking 不成立 → 修設計或 PARK。
- `DESIGN_READY_FOR_TINY_PILOT`：研究假說可否證、基線與標註可靠、獨立 review 通過；**不等於已授權模型呼叫**。
- 真正的 `SCREENING_SIGNAL` 與 `EXPLANATION_SIGNAL` 只能由之後另行授權、預註冊的有效實驗報告，不能由本設計文件宣告。

## 7. 分派給 Codex 的下一項工作（零模型成本）

只做**P0 設計審查**，不改任何原先失敗結果：
1. 擴充實際近期競品矩陣（至少原 VLM4TS、TIME-RA、AnomSeer、1–2 個直接 multivariate/attribution 方法），逐項列其輸入、候選規則、監督訊號、解釋輸出、可驗證證據、成本及本提案剩餘的 gap；明確允許否定本研究路線。
2. 為 H-S / H-E 各寫一頁可否證的 evaluation protocol；優先選出一個**更可能建立有效增量**的主貢獻，並把另一個定為可選支援或直接 PARK。
3. 寫詳細的 evidence schema、checker 失敗案例、abstain 條件、盲評標註來源與 test-label 防洩漏清單。無獨立 ground truth 必須 STOP，不得拿模型生成解釋作真值。
4. 提出極小的新案例評估包、per-arm 推論次數/單次成本上限、seed 與 protocol 先封存的策略，和三條明確 STOP；**只提交設計供 reviewer 判定，不呼叫模型也不實作 sweep**。
5. 維持 PR Draft，不 merge、不關閉 Issue #9，不替換舊 `G0_PROTOCOL_INVALID`；設計通過後再另案提出 P1/P2 的實驗授權。

**Owner/reviewer 尚未授權：** GPU/ViT 新 sweep、任何 VLM API/付費請求、LoRA 或 fine-tuning、大型資料集下載、新 v5 合成資料的調參與訓練。