# NIGHT17 原機計畫包 v1

[下載 ZIP](night17_plan_v1.zip) · [SHA-256](night17_plan_v1.zip.sha256) · [NIGHT16.1 與 ALL870 審查](../night17_plan/REVIEW.md) · [平行規約](../night17_plan/PLAN.md) · [執行接線](../night17_plan/RUN.md) · [回傳](../night17_plan/RETURN.md)

含 16 個文件與原型檔及內部 SHA256SUMS。以 PR #128 的 `197f2fb8` 為上游基準。請將原機實作和工作輸出放在新目錄。舊私有快取、計分環境、GPU 引擎與權重不在 ZIP 內。新實驗依原機實測及開標後報表判讀。

```bash
sha256sum -c night17_plan_v1.zip.sha256
unzip -q night17_plan_v1.zip -d night17_source
cd night17_source/night17_plan
sha256sum -c SHA256SUMS
python3 -B test17.py -v
```

請按 RUN.md 補齊原機開標與報表接線，完成後另發行 `night17_results_v1.zip` 和外部 `.sha256`，貼回 PR #128。
