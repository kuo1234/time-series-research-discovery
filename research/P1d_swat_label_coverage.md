# P1d：SWAT_LABEL_ALIAS_V2 與固定窗口事件覆蓋敏感度

查核日2026-10-23；依 [owner review 5628650635](https://github.com/kuo1234/time-series-research-discovery/pull/14#pullrequestreview-5628650635) / [Issue #13 P1d](https://github.com/kuo1234/time-series-research-discovery/issues/13#issuecomment-6365620501)，只用既有raw檔與重驗hash的P1c memmap。沒有重下載、模型、GPU、training、paid API或signal圖。

## 新版契約與外部證據

Owner的獨立review提供兩個外部證據：[Process-aware ML Based Intrusion Detection for Industrial Control Systems，§4.2.1](https://thesis.dial.uclouvain.be/bitstreams/43ad9415-1c72-4f7f-a94e-5a587c88b13b/download) 指出Attack_v0有37筆`A ttack`；[另一份SWaT重現紀錄](https://cloud.tencent.cn/developer/article/2373880) 將該token映射為1。來源／日期及證據層級寫入 [label_contract.json](../experiments/swat_p1d/label_contract.json)。本次0-network執行沒有另抓PDF／網頁；引用依據是2026-10-23 owner已供應且採納的外部查核內容，不冒稱本次獨立全文驗證。

這足以授權一個明確的新label契約，不認證Kaggle binary與iTrust等價、41次launched attacks、scenario時間表或純跨通道關係GT。論文§4.2.2所述可能AM/PM不符僅作scenario限制：本地沒有官方scenario list，scenario-based affected channels與attack-count correspondence保持 `UNVERIFIED`，不修正其他interval或把attack標籤當物理異常起點。

`SWAT_LABEL_ALIAS_V2` 規則：外圍strip/casefold的Normal→0、Attack→1；**只有strip後仍精確等於`A ttack`的原token**在main→1、conservative→UNKNOWN(-1)。別名本身區分大小寫，不接受`a ttack`、`A  ttack`、tab或任意內部空白清理；其餘未知token在兩種policy都拋錯。這比一般文字正規化更窄，且符合本次37筆已見token的明確授權。原XLSX與原字串不改，只新增raw-token→derived-label稽核。

## 凍結、censor 與分母

新manifest先封存新契約／code SHA及全部P1c public artifact hashes（包括舊audit與marker），並原樣複製P1c pair、scaler、split、R32/Q20與四block各24窗口。執行前重驗兩個來源SHA、parse-summary、memmap、P1c code/seal與新manifest；P1d使用新的exclusive marker，從不呼叫／重跑P1c audit。執行後再次核對P1c全部產物hash。

固定且兩版本共用：完整Attack raw順序、gap segmentation、full grid8,027窗，以及四block-local grid選出的96窗。UNKNOWN政策在看本次覆蓋結果前凍結：

- 在原1秒segment內將Attack+UNKNOWN形成potential event component，遇Normal或gap才斷開。含UNKNOWN的**整個**component censored，包含unknown-only component；不在UNKNOWN附近切成多個已知attack事件。
- scored window如直接接觸UNKNOWN則拒絕；若不直接接觸UNKNOWN、但接觸被censor的event context，另列context拒絕。這個保守政策排除的範圍可能大於37點，全部明列，不把未知當Normal。
- 每scope分別報固定窗口支持域與accepted-window有效支持域的union、normal/attack/unknown點數；unknown不進normal／attack分母。事件總potential數、有效valid數、censored數分開，不以刪事件後較小分母掩飾不確定性。
- IoU≥.1只用完整原事件，不截到window／block／half邊界。正窗口是對有效事件達IoU；正常窗口必須與所有事件零交集；其餘已知事件交集但IoU不足列ambiguous。
- 每半≥3 distinct有效sampled-eligible events且至少1個正常sampled window才滿足預定coverage。所有固定窗口不變，拒絕不等於重新抽窗。完整horizon／fullgrid／sampled／各half分母均保存，事件ID在兩政策間按同一potential component對齊。

此片段僅檢查label與幾何coverage，不計AP/F1或模型得失。任何不足只導向一次新評估設計決定，不能持續微調P1小gate或事後增加attack-aligned窗。

## 執行結果

待契約先封存後執行；未依結果調整規則。
