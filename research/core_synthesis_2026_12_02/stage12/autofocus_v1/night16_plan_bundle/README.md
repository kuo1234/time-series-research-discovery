# NIGHT16 原機計畫包 v1.1

**[TSB-AD-U 全部 870 檔補測要求](ALL870.md)**　已封存的 v1.1 涵蓋官方 Eva 350 檔。延伸補測 472 個評估檔與 48 個調參檔，分列 Full822 與 All870。補充文件獨立於原 ZIP，原盲封照常進行。

[修訂版 ZIP](night16_plan_v1_1.zip) · [SHA-256](night16_plan_v1_1.zip.sha256) · [U350 驗收](../night16_plan/PLAN.md#本輪全量範圍與紀錄沿用)

文件修訂版依據 [提交 e293eed696609a1da73afbdff6d76b188e8d7c46](https://github.com/kuo1234/time-series-research-discovery/commit/e293eed696609a1da73afbdff6d76b188e8d7c46)。正式評分須完整涵蓋 U350 的 17 臂共 5,950 筆。原機自行決定紀錄沿用與補算方式。程式與實驗設計不變。

已開始盲封時，請用原封存版本完成開標。文件也列入摘要，新版解壓至獨立目錄即可查閱，請勿覆蓋執行中的目錄。

```bash
sha256sum -c night16_plan_v1_1.zip.sha256
unzip -q night16_plan_v1_1.zip -d night16_source_v1_1
(cd night16_source_v1_1 && sha256sum -c SHA256SUMS)
```

## 歷史版本 v1

[計畫 ZIP](night16_plan_v1.zip) · [SHA-256](night16_plan_v1.zip.sha256) · [審查](../night16_plan/REVIEW.md) · [三條線](../night16_plan/PLAN.md) · [原機執行](../night16_plan/RUN.md) · [回傳規格](../night16_plan/RETURN.md)

匯出自 [e13d41c0](https://github.com/kuo1234/time-series-research-discovery/commit/e13d41c0b3cb11f865966461266de2511ae4ece9)。內含 6 份文件、15 個 NIGHT16 Python 檔、工作表、設定模板、相依摘要及 12 個上游相依程式。舊證據連結請從 GitHub 閱讀。保留四個相鄰目錄，另備原機工作樹、私有快取和計分環境。

```bash
sha256sum -c night16_plan_v1.zip.sha256
unzip -q night16_plan_v1.zip -d night16_source
(cd night16_source && sha256sum -c SHA256SUMS)
```

所有測例、實驗和計分交由原機執行。完成後另行發行 `night16_results_v1.zip` 及外部摘要，將連結貼回 PR #128。
