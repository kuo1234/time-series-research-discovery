# S6_E1 唯讀交叉審查：W1b′／E1（S6-A6／A7／A8）

> **【嚴重｜結果適用範圍】`KB_TARGET` 遮罩比 S6-A8 多封鎖 CLS query → spike/control key，關閉部分 CLS 中繼路徑，故目前 `KB_TARGET` 結果不能用來判讀「直接 vs. 間接 attention 傳遞」。若要作此判讀，修正遮罩後只需重跑三個骨幹的 `KB_TARGET`（尖峰及 K=8 對照；`query_only` 與 `symmetric` 兩版）。W1b′ 與末層變體分數不受此問題影響；`KB_S2_ALL` sanity 亦不因這項修正而失效。**

**日期**：2026-12-10　**審查者**：獨立唯讀審查  
**審查對象**：`3c98801`（S6_E1 最新提交）  
**範圍**：`stage6/agents/S6_E1/` 的 W1b′ 建構、W1 一致性、E1 變體與 PCW 契約、key-block、`score_probe` 回傳介面、測試及啟動資源閘；對照 S6-A6／A7／A8、`S6_E1_REPORT.md` 與 S6_W0。  
**限制**：未執行研究計分或測試；測試結果僅核對現有報告與日誌。未修改 `S6_E1/`、`S6_W0/`，也未 commit／push。

## 摘要

| 等級 | 數量 | 判定 |
|---|---:|---|
| 嚴重 | 1 | `KB_TARGET` 封鎖 CLS 中繼路徑，key-block 主要機制判讀無效 |
| 中 | 1 | 特異縮減解讀閘未落入輸出／報告 |
| 輕 | 0 | 依本次更新聚焦，略過非結果效度項目 |

W1b′ 的 donor／crossfade、週期契約、像素檢查及 13／7 子集與路由，整體符合 A6／A8；E1 的 a–f 變體、`e_proj` 敏感度、兩種 PCW 契約、anchor zone 與批次鎖也有相應實作。現有日誌記錄 kuo、lab 各 91/91 測試通過（`S6_E1_REPORT.md:46–51`）；其中有 W0 parity、ClearCLIP／q-q parity、三骨幹遮罩及端到端合成管線測試。測試通過不消除此處的規格偏差。

## 發現

### 1. 【嚴重】`KB_TARGET` 也阻擋 CLS 對鍵欄的注意力，使主要機制判讀失效

S6-A8 將 `KB_TARGET` 定義為只阻擋計分欄 query 對尖峰欄的注意力，並明示間接路徑保留（`STAGE6_PLAN_DRAFT.md:441–444`）。實作卻把它設成 `cls_blocked_from_in`（`stage6/agents/S6_E1/e1_variants.py:171–176`）；`build_blocked()` 因此也封鎖 CLS query 對同一鍵集合的注意力（`:217–218`）。這會額外關閉 `尖峰欄 → CLS → 計分欄` 的中繼路徑，而 key-block 的主要解讀正是直接與間接傳遞的區分。此選擇已在實作者報告揭露（`S6_E1_REPORT.md:168–171`），測試也明確把 CLS 列納入預期遮罩（`test_e1_numpy.py:326–336`），但仍與 A8「只阻擋計分欄」的規格有差異。

**建議／重跑範圍**：若要保留 A8 的「間接路徑保留」判讀，修正 `KB_TARGET` 為只封鎖計分欄 query，並使 CLS query 不封鎖這些 key；更新測試後，重跑三個骨幹的 `KB_TARGET` 尖峰與全部 K=8 控制，並涵蓋 `query_only`、`symmetric` 兩版。`W1b′`、a–f／`e_proj` 的分數無須重跑。若 Owner 選擇保留 CLS 封鎖，則需先改規格，且原定直接／間接機制結論不能由此條件推出。

### 2. 【中】S6-A8.7 的特異縮減解讀閘沒有明確落到報告輸出

規格要求：只有該骨幹、該目標類型的未阻擋 ΔQ 組級 bootstrap CI 下界大於 0，才解讀特異縮減比值；否則只報 raw 差值，並將比值標成「不解讀」。（`STAGE6_PLAN_DRAFT.md:455`）

目前 `specific_reduction()` 無條件產生縮減比值與 CI，未接收或檢查對應的未阻擋 ΔQ CI，也沒有輸出可辨識的解讀狀態（`stage6/agents/S6_E1/e1_analysis.py:521–603`）。未阻擋摘要雖另行輸出，包含各估計量的 CI（`stage6/agents/S6_E1/e1_keyblock.py:344–348`），但需報告使用者自行對照。實作者報告的 A8 對照表只列到第 6 點，未列第 7 點；§7 仍把小分母解讀門檻列為待決問題（`stage6/agents/S6_E1/S6_E1_REPORT.md:10–17,184–188`）。現有特異縮減測試驗證手算值與零分母，未覆蓋 CI 下界通過／未通過時的解讀標記（`stage6/agents/S6_E1/test_e1_numpy.py:560–589`）。

**建議**：輸出逐骨幹、逐目標的 `ratio_interpretation`，以 `unblocked_summary` 中相應 raw ΔQ 的 95% CI 下界 `> 0` 為唯一通過條件；否則標為 `not_interpreted`，仍保留 raw 差值。補上通過與未通過兩種測試，並更新實作者報告。尚無研究分數，因此目前不能判定任何目標的比值是否通過此閘。

## 核對通過項目與測試涵蓋

- **W1b′ 建構**：donor `[80,160)`、crossfade `[80,84)`／`[156,160)`、計分 zone `[104,136)`、半週期反相契約與第 6–8 欄逐位元像素檢查，均對應 A6；計數器與實際 runner 使用相同 `audit_group()`（`e1_probes.py:61–77,110–166,181–243,261–299,421–469`）。
- **W1 一致性／`score_probe`**：E1 的每個計分呼叫都經 `scored_value()` 檢查 `status == "SCORED"` 且 `score` 非空（`e1_scoring.py:63–68,307–328,396–400`）；測試包含標準 CLIP／W0 CLEAR token parity 及 W1a raw 分數比對（`test_e1_torch.py:107–149,724–765`）。
- **E1 變體與契約**：a–f 定義涵蓋 residual／FFN 與 q-k／q-q 對照，`e_proj` 僅列敏感度；管線契約與 attribution 契約分別依各變體及標準 CLIP clean tokens 擬合 PCW（`e1_variants.py:52–64`、`run_e1.py:88–90,251–286`）。報告所列官方 ClearCLIP 與固定批次 parity 有測試支撐。
- **W1b′ 子集／路由**：primary 以週期、像素、render 為準，接縫品質為共變量，7 組敏感度及同號降級流程符合 A8（`e1_analysis.py:68–84,115–204`）；有 13／7、反號及不可估計測試。
- **key-block 其餘契約**：K=8、seed 20261216 隨機欄控制、欄數匹配及不相交；`KB_S2_ALL` 僅作 sanity；`query_only`／`symmetric` 皆有輸出。CLIP、隨機 ViT、DINO 的遮罩全層測試及合成端到端測試已記錄通過。

## 結論

Owner 已指示正式計分立即開始，本審查不作為啟動阻擋。其餘 W1b′ 與末層變體計分可獨立使用；但現有 `KB_TARGET` 結果不得作為 A8 所述直接／間接傳遞的判讀依據，除非修正後依上列範圍重跑。任何特異縮減比值仍須逐骨幹、逐目標套用 S6-A8.7 CI 下界門檻；該閘不要求重跑原始分數。

FIX_BEFORE_RUN
