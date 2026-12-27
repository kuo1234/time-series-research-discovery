# NIGHT14 原機計畫包 v1

[下載 ZIP](night14_plan_v1.zip) · [外部 SHA-256](night14_plan_v1.zip.sha256) · [完整計畫](../night14_plan/PLAN.md) · [執行手冊](../night14_plan/RUN.md) · [回傳規格](../night14_plan/RETURN.md)

封裝自 `79f260a39c3853fdce6de86dfc2f1b21511f5ab3`。內含 `night14_plan/` 和 `night13_plan/` 的五個相依模組。下載兩檔至同一目錄後執行下列指令，保留兩個平行目錄。完整原生評分另需研究分支、原機環境與私有快取。

```bash
sha256sum -c night14_plan_v1.zip.sha256
unzip -q night14_plan_v1.zip -d night14_work
```

此包只含計畫與原型。實驗完成後請依回傳規格另交匿名化的 `night14_results_v1.zip` 及外部 SHA-256，並在 PR #128 附上 Pre-release 連結。
