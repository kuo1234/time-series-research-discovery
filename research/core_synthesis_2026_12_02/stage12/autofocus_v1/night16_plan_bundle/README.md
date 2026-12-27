# NIGHT16 原機計畫包 v1

[計畫 ZIP](night16_plan_v1.zip) · [SHA-256](night16_plan_v1.zip.sha256) · [審查](../night16_plan/REVIEW.md) · [三條線](../night16_plan/PLAN.md) · [原機執行](../night16_plan/RUN.md) · [回傳規格](../night16_plan/RETURN.md)

匯出自 [e13d41c0](https://github.com/kuo1234/time-series-research-discovery/commit/e13d41c0b3cb11f865966461266de2511ae4ece9)。內含 6 份文件、15 個 NIGHT16 Python 檔、工作表、設定模板、相依摘要及 12 個上游相依程式。舊證據連結請從 GitHub 閱讀。保留四個相鄰目錄，另備原機工作樹、私有快取和計分環境。

```bash
sha256sum -c night16_plan_v1.zip.sha256
unzip -q night16_plan_v1.zip -d night16_source
(cd night16_source && sha256sum -c SHA256SUMS)
```

所有測例、實驗和計分交由原機執行。完成後另行發行 `night16_results_v1.zip` 及外部摘要，將連結貼回 PR #128。
