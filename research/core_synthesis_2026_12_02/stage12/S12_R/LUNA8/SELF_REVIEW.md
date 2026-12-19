# LUNA8 E0 自我審查

## 交付範圍與凍結邊界

- [x] 沒有修改凍結 `PLAN.md`、主讀數或判讀門檻。
- [x] 沒有修改 `S12_FUSE/V/`。
- [x] 比較名稱在報告中採用外審 9 建議的「同 stride、近似張數」；PLAN 保持凍結。
- [x] 主結果仍以全部 450 條為準；排除九條只列次要、事後敏感度。

## 執行完整性

- [x] 修正版 runner `b3975f68…e82ab8` 對 450 條計分；全量新分數在標籤開啟前完成身分核對。
- [x] 從 run log 核實 450/450 標籤評估完成；評估 CSV 與 summary 已寫出，僅最末 `tables.write()` 因零事件空召回欄失敗。
- [x] 修復 `tables.py` 的字串 `"0"` truthiness 錯誤；空召回仍代表沒有事件，不參與任何召回平均。
- [x] 沒有重跑計分或標籤評估。`scores_manifest.csv`、`series_metrics.csv`、`event_hits.csv`、`summary.json` SHA 均與修復前相同。
- [x] 恢復後 `full/status.json` 標記 complete，並保留原始錯誤、舊／新 `tables.py` SHA、未重跑聲明與新輸出 SHA。
- [x] 外審 9 §5.5–5.6 幾何核對：W480 零合法 9 條／27 query；少於 3 個參考 27 條／106 query；兩臂視圖、有效 query、references 均符合 review9。
- [x] 評估估計仍排除 1 條無事件序列，故主讀數為 449 條有事件序列、216 組；不把無事件列當成零召回。

## 封包與可重現性

- [x] v3 目錄 2,739 檔、504,261,239 bytes；封存 293,226,858 bytes。
- [x] `SHA256SUMS`、壓縮檔 SHA 已記入 `REPORT.md`；打包器逐檔檢查 1,350 個分數陣列、sidecar、遮罩、合法參考幾何和敏感度 bootstrap。
- [x] 封包未包含標籤或事件邊界；標籤衍生彙總數字有明確標示。
- [x] `execution.json` 說明為打包主機快照，不冒稱計分啟動環境。
- [x] 打包器檢查曾先攔下原始來源 basename 與角色名不一致；修正為按來源角色名封裝後，最終 `PACKAGE_CHECK_PASS` 與 archive 逐檔驗證通過。這只是封裝路徑修正，不影響分數或評估。

## 結果解讀與限制

- 主讀數 W480/S120−B0 為 −2.862 pp [−5.312, −0.431]，按凍結規則降為低優先；不外推為該研究方向普遍無效。
- 排除九條後 W480/S120−B0 為 −2.320 pp [−4.680, +0.040]，仍為次要敏感度，不能取代全 450 條主結果。
- 結果來自已曝光 E0，不能稱為獨立確認。
- 沒有計分啟動時的完整 Python／BLAS／主機快照；只報告封裝時取樣的環境資料。
- PR 分支同步時需保留既有 PR 獨有提交，不 force-push。

## 本地及遠端檢查

- `python3 test_package_owner_v3.py`：通過。
- `python3 -m py_compile tables.py package_owner_v3.py test_package_owner_v3.py`：通過。
- `git diff --check`：通過。
- kuo `tables.py --check`：`TABLES_MATCH`。
- kuo `package_owner_v3.py --check owner_v3`：`PACKAGE_CHECK_PASS files=2739 scores=1350`。
