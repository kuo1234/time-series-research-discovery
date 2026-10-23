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

**唯一判定：`P1D_LABEL_VALID_COVERAGE_INCONCLUSIVE`**。新版label mapping有明確外部依據，37筆精確別名符合契約；但兩版本在預定前、後半各只涵蓋2個合格事件，未達每半至少3個。未移動或新增任何窗口，未執行模型。

契約在2026-10-23先由commit `d38ab9f`封存再執行；manifest SHA-256為 `50f76b07db7f71038951060bc724aa0f9a81b9b9239774231d0c2e538edade7f`。交付完成日2026-10-24。原P1c artifact、原始SHA、manifest、audit與marker的hash於執行前後均相同。

### 37筆別名位置（僅範圍metadata）

全部37筆為一段：raw零起算 `[172268,172305)`（Excel rows172271..172307），source wall clock `2015-12-30 09:51:08` 至 `09:51:45` exclusive。前一筆為Normal，後一筆為Attack，兩側沒有gap。Main把它接到同一個事件ID18；conservative censor完整potential event ID18 `[172268,172589)`，不將後續已知Attack拆成新事件。原字串與raw檔沒有修改，映射與adjacency原件在 [alias_audit.json](../experiments/swat_p1d/alias_audit.json)。

### 兩政策覆蓋結果

| 指標 | main alias→Attack | conservative alias→UNKNOWN |
|---|---:|---:|
| 全horizon Normal / Attack / UNKNOWN點 | 395,298 /54,621 /0 | 395,298 /54,584 /37 |
| potential /valid /censored事件 | 35 /35 /0 | 35 /34 /1（ID18） |
| full grid窗口總數 | 8,027 | 8,027 |
| full grid normal /attack /IoU ambiguous窗 | 6,920 /381 /726 | 6,920 /373 /725 |
| full grid direct-UNKNOWN /context拒絕窗 | 0 /0 | 4 /5 |
| full grid eligible事件 | 34 | 33（排除ID18） |
| sampled窗口 | 96 | 96（未重抽） |
| sampled normal /attack /ambiguous窗 | 85 /4 /7 | 85 /4 /7 |
| sampled拒絕窗 | 0 | 0 |
| sampled eligible事件IDs | [2,15,27,34] | [2,15,27,34] |
| 前半eligible IDs／normal窗 | [2,15]／46 | [2,15]／46 |
| 後半eligible IDs／normal窗 | [27,34]／39 | [27,34]／39 |

**只在固定96窗的評估集合上不變**：別名／ID18均未被sampled窗接觸，所以sampled event IDs與window classes一致。不能宣稱全資料invariant：conservative全grid排除9窗、censor1個事件，有實質分母差異；任何未來全grid成績須報敏感度而不是忽略。

### 支持域與分母

| scope | main支持域points（Normal/Attack/UNKNOWN） | conservative固定支持域 | conservative有效窗支持域 |
|---|---|---|---|
| 全grid | 449,848（395,227/54,621/0） | 449,848（395,227/54,584/37） | 449,512（395,212/54,300/0） |
| sampled96 | 21,504（19,255/2,249/0） | 與main相同 | 與main相同 |
| sampled前半48 | 10,752（10,352/400/0） | 與main相同 | 與main相同 |
| sampled後半48 | 10,752（8,903/1,849/0） | 與main相同 | 與main相同 |

全horizon前／後半raw點分母225,000／224,919；main正label點11,757／42,864，conservative11,720／42,864，前半另37點UNKNOWN。前半potential事件21、後半14；conservative前半有效20（censor18），後半14。full block-local候選窗前／後半4,010／4,005，而sampled各48；兩者grid起點不同於global fullgrid，不能把淨差12窗當成只刪12窗。完整事件raw/timestamp範圍、ID、censor與各scope分母均在 [main_coverage.json](../experiments/swat_p1d/main_coverage.json) / [conservative_coverage.json](../experiments/swat_p1d/conservative_coverage.json)。這些是label／幾何可覆蓋事件，不是detector命中或F1成績。

### 驗證與成本

10項deterministic tests通過，涵蓋精確allowlist、兩政策拒絕未知token、normal/attack鄰接與edge UNKNOWN、整component censor、full-span IoU、固定／有效union分母、contract／舊P1c marker tamper與one-shot重試拒絕。獨立pre-execution review無重大問題。新P1d沒有改動或重跑P1c。

freeze0.998s＋run2.828s，合計**3.827秒**，監控peak **83,607,552 bytes（79.73MiB）**、new disk peak173,949 bytes；0network、0圖、0model/GPU/training/paid API。100ms process監控與1s disk監控是偵測式、非OS硬性上限。只輸出aggregate label/range/index/denominator，沒有raw signal資料。

## 一次性後續設計決定（提案，不執行）

不再追加微型P1 gate來修96窗。建議owner只在下一次決策選擇：**另立明確label-stratified、event-balanced的小型可辨識性評估**，在既有來源上固定每個有效事件最多一個窗口、正常對照與前後half分開，對UNKNOWN-censored事件一致排除，再比較same-pair joint與independent/numeric controls。這將是新的、使用label定義cases的設計，不能稱無偏全horizon performance，也不能回填本次的coverage PASS。其case選擇／數量／成本須在任何模型分數出現前另行審查封存；本輪沒有選窗、生成新case或授權執行。

若owner不接受這種明確縮小的研究問題，應PARK而不是再換pair／窗口找成功。現有35個attack-labelled spans不證明純關係因果；scenario AM/PM／affected-channel與官方binary parity仍 `UNVERIFIED`。PR #14維持Draft，舊P0/P1/P1b/P1c判定與PR #11的G0原件保持不變，Issue #9未關閉。
