# 六輪封存、重查方法與證據限制

[審查結論](README.md) · [原計畫](../README.md) · [固定規格](../protocol.json) · [前輪 CPU 審查](../../m2_n0_cpu/review/AUDIT.md) · [本輪查核程式](verify.py)

審查對象為 [PR #123 同一則留言](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7939914567)截至 **2026-12-22 17:22:32 UTC** 的內容。按回傳順序檢查六個 pre-release。共用的 Git 基準 [7493d960](https://github.com/kuo1234/time-series-research-discovery/commit/7493d9607f841bc1cfa7547802023905f261679b) 提供計畫，實作要從各 ZIP 的 `code/` 和 `implementation.json` 取得。標籤名稱尾碼是程式清單摘要前八碼，與整包 SHA-256 分開使用。

|回傳與版本連結|ZIP|程式摘要|清單項數，不含 SHA256SUMS|
|---|---|---|---:|
|[P0～P3](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-m2-multipeak-cpu-v1-f595265f)|`m2_multipeak_cpu_v1.zip`|`f595265f`|80|
|[段外 01](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-m2-outside-cpu-v1-f0934b1f)|`m2_outside_cpu_v1.zip`|`f0934b1f`|37|
|[Patchref 02](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-m2-patchref-v1-0b336ae1)|`m2_patchref_v1.zip`|`0b336ae1`|48|
|[RRM01 03](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-m2-rrm-v1-bf775aa9)|`m2_rrm_v1.zip`|`bf775aa9`|60|
|[M2-R01 04](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-m2-route-v1-e8d836e1)|`m2_route_v1.zip`|`e8d836e1`|35|
|[VEC01 05](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-m2-vec-v1-f228683b)|`m2_vec_v1.zip`|`f228683b`|43|

原始下載逐項比對 GitHub 提供的大小與摘要、各 `.sha256`、內部清單與實際成員。六包一致。程式固定六個完整 ZIP 摘要、核對內部 303 項以及實作對照表，並依封存規則以 Python `json.dumps(code, sort_keys=True)` 序列化計算程式摘要。P0～P3 包的 `spec/protocol.json` 與本目錄上一層的原規格逐位元組相同。保留原規格，僅在計畫首頁加入審查入口。

## 可直接複核的步驟

從本目錄執行，Python 3.10 以上，僅使用標準函式庫。把六包原始 ZIP 放在同一資料夾。選用 [前輪 CPU v1](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-m2-n0-cpu-v1) 的 `receipts.csv` 可加驗歷史 P0。輸出指定全新目錄，省略 `--out` 時只檢查。程式不解壓到工作樹、不匯入包內程式、不接觸模型。

```bash
python3 verify.py /path/to/zips \
  --prior /path/to/previous_cpu_v1/receipts.csv \
  --out /tmp/m2-review-check
diff -ru evidence /tmp/m2-review-check
```

本次含前輪比對通過。以下列出主要逐列檢查與對應回傳表。

1. **P0 重播與 F1。** 350 檔 × 2 方法 × 2 方向 × 4 設定的 5,600 列，接前輪未合併版本，逐一比對 d、H、遮罩、段界、峰位摘要。50,400 列 `receipts` 與 `alarms` 主鍵一一對應。P0／P1／P2 遮罩和段界相同，G／GT／MID／P3 峰位相同。檢查 TP＝覆蓋＋重複、總峰＝命中不同事件＋正常峰＋重複峰、正常點拆帳及 FN。由逐檔 TP、FP、FN 及一對一計數重建各來源 F1，確認 11,776 列 `f1_by_source` 的固定值、最佳 α、來源等權值，並檢查 64 筆 `direct_pairs` 的左右值與差。
2. **命中身分。** 以匿名檔鍵、事件序號接 P0～P3 與 01，U279 Bi .1 的 16,202 件寬度、H 與 D 命中逐件相符。對 13,009 對相鄰短事件重建雙中和共段，核對有效分離的必要條件與 GT 到 P3 救回旗標。有效分離仍需空隙中真正常點被判陰性，公開資料沒有絕對座標，該條件採用原機 `code/metrics.py` 與回傳旗標。另對全部 M2 相鄰對查 P3 與 MID 的差集，追蹤 `single_trace` 舊失去的十件。
3. **01 → 02。** 01 的 14,504 列 `receipts` 中有 1,400 個 H，逐一對上 M2-P0。除另套門檻的 Dq 外核對同額點數。02 的 5,250 筆列聚合紀錄與 H 預算相同，原四列 W60、W240、Bi 的遮罩摘要與 01 完全相同。由 `reference` 逐檔合計真值 BLOCK 覆蓋與相對 BASE 得失，避免混淆相對 H 的得失欄。
4. **02 → 03 → 04。** 23 檔 W60 BASE 的 `reference_risk` 與 `flow_receipts` 比對分數和遮罩摘要，另核 03 的 D 與 Bi 遮罩。由 `flow` 檢查 HIGH 相對各自基線的增量和同事件延續。04 的 H 回接 01，並對 23 檔逐檔核對 03 Bi 的覆蓋和成本。04 共 3,999 格警報，檢查所有點數與受限臂段數、Transfer106 的實際短事件分母與峰命中。段長順序、間距及 DP 最優性另依原機 `audit.csv` 和程式判讀。
5. **04 → 05。** 依 U279 與 T 限制重建 129 檔。對照兩輪 `replay.csv` 的 BASE、HIGH 摘要與原 d 的 VUS。05 的 `receipts`、`scores` 共 8,385 組逐鍵相符，M2、HIGH、VEC 共 387 個官方欄值與快速計分值吻合。逐檔比較 M2 與 VEC 的分數、最高 B 點集合摘要、得失與成本。接 `bank`、`influence` 檢查置換重複、兩個主要增益案例和 AP 的來源集中度。另閱 `locality` 與 `thresholds`，距真值 4 點內與半窗內可能重疊，不相加。

### 隨附證據

- [f1.csv](evidence/f1.csv) 節錄兩範圍、兩方向、兩個 α 口徑、兩種 F1、四個直接比較。`pair_id` 可接回原表，`lo/hi` 為配對差區間，`drop_min/drop_max` 為刪一範圍。`status` 保留原表依預期方向的判定。
- [short.csv](evidence/short.csv) 為 U279、M2、Bi、固定 .1，有短事件的來源與總計。`outside` 是 H 未覆蓋的短事件件數。`P3_only_vs_MID`、`MID_only_vs_P3` 按相鄰事件身分比較。`rescued` 指 GT 共段而 P3 有效分離。
- [vec.csv](evidence/vec.csv) 為 129 檔逐檔資料。`changed` 和 `swap` 分別是實際變分點數和最高 B 點新進點數。`same_mask`、`same_score` 為 8 個 PERM 中，分別與 ADAPT 參考遮罩相同、與最終 VEC 曲線摘要相同的次數。`vus_pp`、`ap_pp` 均取 VEC 減 M2 的百分點差，`fp_delta` 為純誤報段數差。

## 修訂、曝光與仍不可查證的內容

- P0～P3 首次彙總把舊單點清單誤當成對稱差，55 列中有兩列是同一事件在兩種預算下的共同命中。改用聯集、補齊空分箱後從彙總續跑。`REPRODUCTION.md`、`analysis_revision.json` 和 `revision/` 記錄版本。01 的像素、欄位追查，02 的鎖列干預，03 的 HIGH 專屬對照，04 的真值移位上限及 05 的影響度均分開解讀。
- 02 有模組路徑、張量形狀及權重檢查修訂。03 追加實驗首度寫表被防覆寫中止，修正隔離路徑後原機記載 23 檔私有陣列一致。04 修正匯入及匯出欄名。05 修正報表誤加總文字欄與歷史目錄處理。詳見各 `errors.csv` 和封存紀錄。公開表未發現足以推翻上述結論的版本矛盾。雜湊一致本身不能證明執行先後或完全排除標籤洩漏。
- 以匿名檔鍵連接，只靠輸入或標籤摘要會誤配事件。Transfer106 有 105 種輸入摘要。NEK 的 `u0158`、`u0160` 輸入相同而標籤不同，M2 和 VEC 均給相同分數。反過來，UCR 的 `u0222`、`u0229` 標籤相同而輸入不同。未刪除官方樣本。將來切訓練與測試集時至少要將相同原始訊號放同一側。
- 本審查讀取已公開的表、封存及實作，做一致性與描述性核對。沒有重跑 GPU、產生新預測、重新抽樣信賴區間或以標籤找最佳參數。私有點分、完整座標、相似度張量與原機依賴未隨六包提供，故無法僅靠這些 ZIP 從輸入重現峰、反事實映射、官方 VUS 或原始抽樣。表內引用的區間、位移與真值上限均取自原機，新增差集和來源分析只用於審查。
