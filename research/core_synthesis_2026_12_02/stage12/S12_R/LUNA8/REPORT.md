# LUNA8 E0 全量重算報告

## 結論

LUNA8 E0 的 450 條分數與標籤評估均已完成。唯一中斷發生在最後寫出結果表：`tables.py` 將 CSV 字串 `"0"` 當成真值，對無事件序列的空召回欄呼叫 `float("")`。修正只限表格驗證；沿用已寫出的評估輸出重建表格，**沒有重跑計分或標籤評估**。

預登記主讀數為 W480/S120 相對 B0 的來源組等權事件召回差 **−2.862 pp [−5.312, −0.431]**（216 組，10,000 次組重抽）。依凍結計畫判為「此方向降為低優先」，不作永久 NO-GO。次要同 stride 對照 S240/S120 相對 B0 為 −1.542 pp [−3.523, +0.110]；W480/S120 相對 S240/S120 的直接診斷為 −1.320 pp [−3.917, +1.357]。

所有結果是已曝光 E0 資料上的探索，不是未曝光或獨立確認。

## 設計、執行與重算理由

- Cohort：E0 450 條、metadata 共 217 個來源組；其中 449 條有事件，涵蓋 216 個有事件來源組。唯一無事件序列為 `TSBADU::277_NEK_id_1_WebService_tr_500_1st_17`；三臂的 `event_recall` 依既有口徑留空，無事件列不納入召回平均。
- 系統：唯讀 Part V B0；新臂 S240/S120（W240、stride 120）與 W480/S120（W480、stride 120）。共同候選窗 240/60、`K=ceil(n/100)`、NMS 120；主要估計仍是 W480/S120−B0，依來源組等權重抽 10,000 次、seed `202712161000`。
- 外審 9 §5.5 指出的 `84f605b3` 修正，是只將有合法參考的 query grid（`legal > 0`）映回點分數，避免零合法參考格以零分污染重疊平均。舊 runner 產生的既有 424 條不能和修正後程式的結果混用，因此以同一修正版 runner 全量重算 450 條；全數新分數及輸入／程式指紋通過驗證，之後才開啟標籤評估。三條冒煙測試的 B0 有限遮罩完全相同，逐點最大差為 0。
- 外審所稱的比較應寫作「**同 stride、近似張數**」，不是「同視圖數」。依 E0 長度與右端補圖幾何：

| 新臂 | 視圖數 | 有效 query | 參考數 |
|---|---:|---:|---:|
| S240/S120 | 245,007 | 245,007 | 173,657 |
| W480/S120 | 244,107 | 244,080 | 172,843 |

  W240 每條恆比 W480 多兩張，故上述是近似張數。凍結的 `PLAN.md` 未修改；本報告採用更正後名稱。
- W480/S120 有 9 條序列含零合法參考 query，共 27 張；另有 27 條共 106 張 query 少於 3 個合法參考。新版 runner 排除零合法 query 後仍完整覆蓋各序列點分數；v3 封包逐條驗證起點、合法參考數、query mask、coverage mask 與指紋。

## 全量結果

組等權絕對召回與配對差如下；差值單位為百分點，區間為 95% 組 bootstrap。

| 讀數 | 組等權召回 | 相對 B0 組等權差 | ID 等權差 | 輸入 SHA 等權差 |
|---|---:|---:|---:|---:|
| S240/S120 | 60.2724% [55.1726, 65.3209] | −1.542 [−3.523, +0.110] | −0.723 | −0.819 |
| W480/S120 | 58.9524% [53.9282, 63.8273] | **−2.862 [−5.312, −0.431]** | −3.590 | −3.271 |

W480/S120 三層的組等權差均為負：TSB-MULTI −2.217 pp、TSB-SINGLE −2.193 pp、UCR −5.606 pp。W480/S120 對 S240/S120 的同 stride 機制診斷為 −1.320 pp [−3.917, +1.357]。唯一主讀數未達預登記正向條件。

### 排除九條零合法參考序列的次要敏感度

此為幾何外審要求的次要、事後敏感度，不替代 450 條主讀數。排除 `TSBADU::010`、`TSBADU::277`–`279`、`TSBADU::281`–`285` 共 9 條後，保留 441 條有事件序列、209 個來源組：

| 讀數 | 組等權差相對 B0 |
|---|---:|
| S240/S120 | −1.594 pp [−3.696, +0.175] |
| W480/S120 | −2.320 pp [−4.680, +0.040] |

完整排除名單、逐條彙總命中數與重抽索引均在 v3 封包的 `sensitivity_excluding_zero_legal.json`、`sensitivity_metrics.csv` 和 `sensitivity_bootstrap_indices_n209.u16le`。

## 無事件列的表格修復

`series_metrics.csv` 有 1,350 列；無事件序列對 B0、S240/S120、W480/S120 各一列，`events=0` 且 `event_recall` 空白。原始評估已在 450/450 完成並寫出 `summary.json`、`series_metrics.csv`、`event_hits.csv`；執行只在 `tables.write()` 失敗。`tables.py` 現依數值事件數判斷是否轉換召回，維持無事件列排除於召回估計的既有口徑。

恢復時只重建 `tables.md` 並更新完成狀態與表格輸出指紋。重建前後下列逐條評估輸出 SHA 相同，確認未改動、未重跑：

| 輸出 | SHA-256 |
|---|---|
| `scores_manifest.csv` | `19149d0748f5ed1d72b9d669f3d2a3efa3a5ba97a6950ff743771c1ac4a36048` |
| `series_metrics.csv` | `46c240134f3dc4e3cca213098fdbf8cc792696a4596d269f3e75dbe97f65c1e3` |
| `event_hits.csv` | `59503176df18708425ab3e3e1b9de1c8f5d5fd33b32b514cd97c135fb471237c` |
| `summary.json` | `3b503f23fcb4f0332fac89e52c64dc2331c6a0c45330787ec400c8cce2ad2f23` |
| 重建後 `tables.md` | `b9b3eed8d9ff532c6ceb05e134f0201610b29ba55ae55cd3ea39dfcddd7196be` |

完成狀態保留明確的 table-only recovery 紀錄：原執行時 `tables.py` SHA `9283e843…faaa7`，修復後 SHA `ef965be0…abd9f6`；計分與標籤評估均未重跑。執行身分與封包器允許的差異僅限這個表格程式指紋。

## 可重算封包與執行指紋

kuo 工作站上的 v3 封包：

- 目錄：`~/explore_2612/S12_LUNA8/owner_v3/`
- 壓縮檔：`~/explore_2612/S12_LUNA8/owner_v3.tar.gz`
- 2,739 個檔案（含 `SHA256SUMS`）；解開後檔案總位元組數 504,261,239。
- tar.gz 293,226,858 bytes，SHA-256：`eda0b7bc733a352eb007af5b0cdf85a3de0c9a0d48749163046d780fc11c128e`。
- `SHA256SUMS` SHA-256：`d6d11c5f6d7236d403cee29244a1dfcce8f595d0818d562dc74e8f6d802a86e9`。
- `package_owner_v3.py --check` 驗收 1,350 個逐點分數檔、所有 sidecar／遮罩／幾何、9 條排除敏感度、檔案名單與雜湊；封存檔與目錄逐檔相符。

封包含每系統逐點 float32 分數、coverage、視圖起點、reference IDs、逐 query 合法參考數與 mask、sidecar、manifest、輸入／程式／權重／輸出指紋、重建表格、主機環境快照、排除九條敏感度及 bootstrap 索引；不含原始標籤或事件邊界。

主要指紋：runner `b3975f681389fa926ba51a482bb910b662e5015e9b680ccc5dc0de4053e82ab8`；凍結計畫 `18ce8eb9ac102a7251e36f477382cf8852c35e9e687a3d19864de24fbed7ce5b`；權重 `8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba`；E0 cohort IDs `5633957e4bc89e93118d3b65ba775a77ea516a9fb50faafe2aead2d226238091`。完整逐項 SHA 以封包中的 `code.json`、`execution.json`、`scores_manifest.csv`、sidecar 和 `SHA256SUMS` 為準。

執行資源記錄：S240/S120 CUDA stream 10,917.7 秒、牆鐘 10,917.8 秒；W480/S120 分別 10,959.1 秒、10,959.3 秒；兩臂最大 CUDA allocation 各 3,317,643,264 bytes。整個 Python process RSS 高水位 20,452,691,968 bytes，非單臂歸因。

`execution.json` 的 Python 3.12.3、NumPy 1.26.4、SciPy 1.17.1、PyTorch 2.13.0+cu130、CUDA 13.0、NVIDIA GB10 與 BLAS／執行緒資訊是**打包主機快照**；計分啟動時未捕獲同等環境快照，封包亦明確標示此限制。

## 驗證

- `python3 test_package_owner_v3.py`：通過（含零事件空召回、table-only identity 變更範圍、封包來源名單測試）。
- `python3 -m py_compile tables.py package_owner_v3.py test_package_owner_v3.py`、`git diff --check`：通過。
- kuo 上 `python3 tables.py --check`：`TABLES_MATCH`。
- kuo 上 `python3 package_owner_v3.py --check owner_v3`：`PACKAGE_CHECK_PASS files=2739 scores=1350`。
