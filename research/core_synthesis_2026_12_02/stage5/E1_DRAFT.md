# E1 執行摘要：EDB E1-B／C／D／E／F

**狀態（2026-12-09）：Owner 已確認使用權；P5 開發閘門仍為 PENDING。依 Owner 的時序澄清，已先完成 E1-E／E1-G 保管人 metadata／格式工作；P5 encode/grid/RR 特徵與計分仍未開始。** 真實 `.atr` 僅在 custody 內用於去識別詞彙、channel metadata 及 E1-G 分類／配對計數，沒有轉換逐點標籤。

## 決定摘要

| 項目 | 狀態 |
|---|---|
| EDB E1-B | 90/90 signal-0 格式與物理單位可解碼、250 Hz、1,800,000 點；所有掃描列出的可能 ST/T signature channel 均為 0，對應 signal 0。標籤契約仍 blocked |
| EDB E1-C | 45 段與 record×segment×method score receipt 工具僅以合成資料測試 |
| EDB E1-D | 已按訓練血緣、歷史開發曝光兩欄重判；個人層級未知使 metadata claim class 為 **`TRANSFER_EDB`** |
| EDB E1-E／E1-G | E1-G raw-aux codebook 已依修正案實作並完成 custody 分類／計數；歧義排除 87 筆、未配對排除 0 筆、有效群 2；未出現新正規化樣式。依 >20% 排除及 <30 群兩項門檻，**`LABEL_CONTRACT_BLOCKED`**；codebook 未凍結 |
| EDB roster | custody metadata roster 仍為 90 records／79 groups；E1-B／E1-D 資格 89 records／78 groups。E1-G 有效群數 2；收據為 `evaluation_authorized=false`、外部狀態 `CONFIRM_BLOCKED` |
| Owner 權利確認 | 已記入 `PREREG_S5_P5.md` §7（commit `2e3fd36`）；ODC-By 1.0、學術研究、只發布彙總指標與逐群差值，不重新散布訊號／標註 |
| P5 開發閘門 | **PENDING**；僅 EDB encode/grid/RR 特徵與計分待通過後進行；metadata／格式 audit 已先完成；未檢視或重算 P5 結果 |
| CARE | 獨立 `care_custody/` 已依指示刪除；刪除記錄在 custody 上層 |
| 逐點標籤／P5 評分 | **未執行**；未產生逐點標籤、特徵、分數或 score receipt |

本輪不 commit／push。P5 開發目錄中的既有使用者工作未修改。

## 1. E1-D：逐群雙欄判定（僅既有 lineage metadata）

`agents/S5_DATA/edb_e1d_group_status_v1.csv` 對既有 79 個 pseudonymous subject groups 逐群記錄兩欄及證據；它是 metadata audit，不是新 HMAC roster。

| 證據群 | 本輪訓練血緣 | 歷史開發曝光 | E1-E 處理 |
|---|---|---|---|
| 30 個有明確 EDB→QTDB lineage 的群 | `UNKNOWN`：沒有 EDB 個人到凍結 P5 訓練 group 的 crosswalk | `UNKNOWN`：QTDB lineage 已知，但不能逐人確認哪個衍生 UCR root 實際進入歷史方法選擇 | 不因 UNKNOWN 排除；保留並標為 `TRANSFER_EDB` |
| 1 個 reviewer-preview 群 | `UNKNOWN`：同上，沒有 EDB 個人到 P5 訓練 group 的 crosswalk | `EXPOSED`：E1-D graph 與 R1 確認 reviewer preview | 整群排除 |
| 其餘 48 群 | `UNKNOWN`：沒有 EDB 個人到凍結 P5 訓練 group 的 crosswalk | `UNKNOWN`：Stage 3／4 的來源家族關係未能個人層級閉合；不能證明 `VERIFIED_UNEXPOSED` | 不因 UNKNOWN 排除；整體仍為 `TRANSFER_EDB` |

因此 30 個 QTDB 群不是已證實 `EXPOSED`；可證明的是來源 lineage，無法證明它們逐一對應至實際使用的歷史開發記錄。依 E1-E，只有 `OVERLAP`／`EXPOSED` 排除，`UNKNOWN` 保留但降低主張等級。E1-B 格式與 channel 檢核全數通過；正式 metadata roster 為 89 records／78 groups。此資格不代表可計分，因標籤契約仍 blocked。

依據：`edb_subject_graph_v1.csv`、`edb_qtdb_record_crosswalk_v1.csv`、`p5_training_lineage_exclusion_v1.csv`、Stage 3 UCR manifest、Stage 4 `groups_v1.csv`／`exposure_registry_v1.csv`、`S4_REVIEW_R1.md`。歷史核查顯示 Stage 3 有 LTSTDB-root case；Stage 4 有 5 個 QTDB／LTSTDB UCR source groups，且 R1 確認 PROTO-12 曾用於方法選擇。這些沒有足夠的 EDB 個人 join key。

## 2. E1-E：WFDB 標註契約與 E1-B

- 通用 codebook 參照 WFDB `ecgcodes.h`：`s`／18 = STCH（ST change）、`T`／19 = TCH（T-wave change）、`"`／22 = NOTE、`+`／28 = RHYTHM。通用標準不把 NOTE／rhythm aux 定義成 ST/T episode，也不賦予 `s`／`T` 起訖語義；沒有查閱 EDB 資料庫說明。
- 新 converter 依精確 `symbol × privacy-normalized aux style × channel` 規則轉換。未列入 frozen codebook 的目標候選標記會回報 **`LABEL_CONTRACT_BLOCKED`**，不會因 channel 或 symbol 不同而 `continue` 忽略。
- aux 樣式先將數字、時間、識別碼及未核准文字正規化；詞彙掃描器只會輸出相異三元組與白名單狀態，不含次數、record ID、sample time／position 或 raw aux。每筆轉換診斷記錄「是否辨識到目標標記」。
- 起訖、中間、未配對、巢狀、重疊、越界、尾端與分段邊界規則均有合成測試。整筆先轉換，再依固定 40,000 點邊界切段；事件跨界時標籤在相鄰段自然延續；未配對起點不在尾端自動閉合。
- 保管區內的 scanner 只輸出相異 `(symbol, normalized aux style, channel, whitelist status)`；沒有輸出出現次數、record ID、時間／位置或 raw aux。清單與 SHA 保留在 custody metadata。
- E1-G codebook 將正規表示式直接套在 custody 內的原始 aux，按 `(類型, 方向)` 計數；INFO／OTHER_LEAD、節律 `+` 及其他 symbol 依規格忽略。歧義標記與未配對標記均採整筆記錄排除，歧義類別優先計數。
- 合成測試涵蓋表列類別及前次 scan 的 34 個 `(symbol, normalized style, channel)` signature；每個 signature 均以原始 aux 範例 round-trip，另測試 counter 配對與 fail-closed 門檻。
- custody audit 結果：歧義排除 87 筆、未配對排除 0 筆、有效受試者群 2；沒有出現新正規化樣式。合計排除超過合格記錄 20%，且有效群少於 30，因此 E1-G 為 `LABEL_CONTRACT_BLOCKED`；codebook 維持 `PENDING`，沒有凍結。
- E1-B physical decode 已執行：90/90 格式與物理單位解碼成功、250 Hz、1,800,000 點；全體可能 ST/T signature 的 channel 為 0。schema 類別只作描述性分層，不等同導程。
- `.atr` 僅在 custody 解析供詞彙／候選 channel 核對及 E1-G 分類／配對計數；未呼叫逐點 episode converter，未產生逐點標籤。

## 3. 授權、CARE 與 custody 狀態

- Owner 使用權紀錄：PhysioNet European ST-T Database v1.0.0；ODC-By 1.0；P5 學術研究；只發布彙總指標與逐群差值，不散布訊號、標註或逐點標籤；引用 Taddei et al. 1992 與 Goldberger et al. 2000。鏡像格式為 `agents/S5_DATA/owner_authorization_v1.json`。
- Owner 澄清：P5 gate 只限制 EDB encode/grid/RR 特徵及評分；E1-E metadata／格式工作可先完成。授權紀錄的 `p5_development_gate` 仍為 `PENDING`，未改成 PASS。metadata scanner／E1-B／roster 使用 Owner 權利確認但不要求 P5 gate；unseal 仍要求明確 PASS。
- 正確 custody 主機為 `kuo` 經 `lab` 跳板。WFDB 4.3.1 僅安裝於 `private/vendor/`；header schema 在 custody 內重算 signal-0／lead HMAC，未輸出導程原文。32-byte HMAC key 僅供 custody 內 HMAC 計算讀取，key bytes 未輸出或匯出。
- `care_custody/` 原大小 3,347,066,229 bytes、6 files；確認 ingress process 不在執行後刪除。遠端記錄：`~/core2612/S5_DATA/care_custody_deletion.log`。EDB 獨立 custody 未刪除。

## 4. 名冊與下一個 gate

- custody `metadata/edb_p5_roster_v1.csv` 已取代舊版；其 89/78 是 E1-B/E1-D metadata eligibility，不等於 E1-G 有效群數且不能用於評分。E1-G receipt 與 roster receipt 均記錄 `LABEL_CONTRACT_BLOCKED`、有效群 2；`external_status=CONFIRM_BLOCKED`、`evaluation_authorized=false`。
- repository 中舊的非 custody 草稿未以逐筆 HMAC 名冊覆寫；正式新 roster 留在 custody，避免將逐筆 pseudonymous roster 移出保管區。
- SHA-256：roster `00486a36435331da23bf51433af6820fb29d15dca0600b4f89adad7b11180c27`；更新後 roster receipt `5d27be6fb001e035346fda2895da0680dfd68b7946ffa64b9b58c9abf1784b6f`；E1-G receipt `a94e0b60a3b27224de427fa5c6992a1c9e9706a2f7021f47d861e440b908289d`；E1-G **未凍結** codebook `6e1db5dcd3e76996db0a07ec0256ac27364e8d3e70f838d63b4bab8da38b0dad`；E1-B `54bed97da0aa86baf4e22638d7a4e99bc8c8002e582517655f9b5bf5465e9062`；scan `47c79d245f2227fb4c4a33b92bc1b6d9c6ec3cc68b24af10513880aedd1654a2`。
- score receipt、真實分數、標籤解封與 CARE 均未執行。

## 5. 交付位置

- 正式契約及 Owner 確認：`PREREG_S5_P5.md` §7。
- 逐群 E1-D audit：`agents/S5_DATA/edb_e1d_group_status_v1.csv`。
- 通用 codebook 與 pending template：`agents/S5_DATA/wfdb_st_t_codebook_v1.md`、`wfdb_st_t_codebook_v1.json`。
- 授權格式／確認紀錄：`agents/S5_DATA/owner_authorization_template_v1.json`、`owner_authorization_v1.json`。
- E1-G 分類／配對 audit 與合成測試：`edb_e1g_contract.py`、`run_edb_e1g_custody.py`、`test_edb_e1g_contract.py`。
- 合成轉換器、掃描器與 E1-B 測試：`wfdb_st_episode_labels.py`、`scan_wfdb_st_t_vocabulary.py`、`validate_edb_e1b_custody.py`、對應 `test_*.py`。

E1-G 門檻未通過，故不得凍結或解封標籤；若要改變此判定，須另有正式修正案／審核依據，不可依結果反推放寬規則。P5 gate 通過前仍不得做 EDB encode/grid/RR 特徵或評分。
