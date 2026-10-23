# P2 固定pilot設計封存結果

日期2026-10-24。唯一判定：**`P2_PILOT_DESIGN_READY_FOR_OWNER_APPROVAL`**。

完整研究設計在 [P2_frozen_clip_pair_pilot_design.md](P2_frozen_clip_pair_pilot_design.md)，其執行前bytes已hash封存，故不再於該檔回填新結果。本結果是其末節所指case-index生成後的獨立交付。新namespace的 [manifest.json](../experiments/swat_p2/manifest.json) 包含完整48窗index、全部事件duration／舊IoU上界、分母與版本化config，SHA-256=`55b60158cc646a9d9b69f23ddbf01dcd9bb4292f9948b299ba09c4972d04a0e4`。

## 固定case-control集合

| 項目 | 前半 | 後半 |
|---|---:|---:|
| full raw points | 225,000 | 224,919 |
| 原potential events | 21 | 14 |
| 排除censored ID18後有效events | 20 | 14 |
| 新local-overlap eligible events | 20 | 14 |
| 舊IoU≥.1 eligible events | 20 | 13 |
| half-contained full-grid windows | 4,014 | 4,009 |
| zero-attack normal windows | 3,722 | 3,194 |
| unique local-positive windows | 204 | 767 |
| partial/multiattack ambiguous | 79 | 48 |
| uncertain-excluded windows | 9 | 0 |
| 選定primary anomaly /normal windows | 12 /12 | 12 /12 |

正case事件IDs前半`[0,1,3,5,6,8,10,12,13,15,17,20]`，後半`[21,22,23,24,25,26,28,29,30,31,32,34]`；排除ID18、沒有其他attack／uncertain component混入。每個positive只代表其event的一個中央局部case。所有48個primary窗口互不重疊、在原grid／原gap／各half內，24個normal對任何原attack零交集。Normal以time-of-day優先匹配，最大差8秒；absolute日期距離逐case保存，不聲稱匹配了所有工況。

ID21原長度35,900點，新局部overlap通過但舊IoU失敗（上界.00624）。這個差異是明確新metric，不更改舊P1c/d的34/33可涵蓋事件統計，也不聲稱中央case等於onset偵測。完整source attack點prevalence為54,621/449,919≈12.1402%；本cohort為24/48=50% positive-case prevalence，兩者不是同一抽樣／計量單位。不可將case-control AP/precision/F1外推部署效能。

## 唯一模型提案與授權界線

正式encodes：N48＋R32＋Q20=100；I-full200、joint100、I-half200、J shared/independent-reference scorer重用feature0；合500，三個visual arms各固定2 warmup合6，**總506 image-equivalents**。另設absolute cap800（含失敗／任何重複），GPU wall≤20min，0VLM/API／neural training。numeric AR/ARX是同pair正常fit的待執行基線，CPU成本另報。

細節包括fixed scaler／RGB tensor policy／descriptor／scorer／numeric lags與215-residual RMS／cal99%／AUROC/AP範圍／逐case得失／quality collapse、numeric dominance與end-to-end latency STOP均已在hash封存設計中明訂。沒有新的未列控制、adaptive renderer或test-driven調參。本次**只生成index／設計**，未載入CLIP、未下載weight或取得模型分數；506是待批准提案，不是已消耗或已授權額度。

## 驗證與資源

6項CPU synthetic/integrity tests通過：長短事件local/IoU、排除不確定ID、12/12不足即停止、epoch time-of-day／負窗匹配、所有primary非重疊與分母partition、拒絕缺項／空的reviewed-input anchor。候選source coverage/result先與owner審過的commit `1809e4897437224725c208e56e9b5dd49d251013`精確bytes核對，避免篡改P1d spans後再封存。所有P1c/d aggregate/hash/seal/marker與來源memmap在本次前後重驗不變。

獨立review發現的coverage-result輸入綁定、anchor缺項繞過、設計Markdown/resource-wrapper未封存與numeric規則不完整，已在唯一正式CPU生成前修正。完整模型協定MD、config、case-generator與resource wrapper都納入manifest輸入hash。後續若變更任一設計，需新版而非沿用此seal。

CPU index生成wall1.828s、監控peak55,746,560 bytes（53.16MiB）、新disk51,340 bytes；0network／scratch data新增／raw signal圖／model／GPU／training／paid API。100ms process／1s disk輪詢屬偵測式上限，本次無超限。僅輸出選窗index、時間／label aggregate與hash，不發布raw signal值。

下一決策是owner審查這**一份**固定48-case、506-encode提案是否執行一次tiny pilot；不是再開P1 gate。若批准後結果無增量或成本優勢，按已凍結STOP停止，不靠重新選case救題。確認性完整SWaT／獨立dataset或episode另作未來研究；本探索設計不提供外部泛化、新穎性或純關係因果證據。PR #14仍Draft，不合併；PR #11歷史G0及Issue #9保持原狀。
