# Stage 4 新確認資料取得與 label-free 稽核（v1）

日期：2026-12-06
狀態：資料已取得；標註仍封存。此報告不是解封、偵測或評分結果。

## 摘要（10 行）

1. 【事實】依取得前凍結的候選決策，取得 pinned MCM 與 PSM；候選報告 SHA-256 為 `37eb72a0…01259aa2`。
2. 【事實】MCM 有 60 條數值序列、9 個 domain；56 條通過 `T≥240`、全有限且非恆定的 label-free 條件。
3. 【事實】PSM test 有 25 個數值 channel、每條 87,841 點、每分鐘取樣；全部通過同一長度／完整性條件，但共用一個 pooled-system group。
4. 【事實】合計 81 條合格單變量 streams；來源分組在重疊合併前為 10 groups，按已驗證跨組訊號匹配保守合併後為 8。
5. 【事實】刪除有 DEV／跨來源候選重疊連結的確認 streams 後為 9 groups；仍未達至少 10 groups 的目標。
6. 【事實】DEV 全序列 raw／z-normalized exact hash 均無匹配；局部視窗檢查有 21 個連結，涉及 4 條候選序列。
7. 【事實】候選來源間無全序列 exact hash；找到 5 個局部視窗連結，其中 3 個跨 group，連到 PSM `feature_21`。
8. 【事實】PSM `test_label.csv` 只保存並計 SHA-256；MCM 含標註的原始 ZIP 留在 sealed，未解析標註欄。
9. 【事實】未跑偵測器、評分或繪圖，未用 GPU；最終稽核使用 Python 3.12.3、NumPy 1.26.4、固定 seed `20261206`。
10. 【推論】目前資料量達序列數門檻，但不符合 group 數及嚴格獨立性條件，不應宣稱已建立合格的獨立確認集。

## 1. 範圍與封存

依 `STAGE4_BRIEF.md` 與取得前候選文件執行。候選決策先凍結，才取得下列固定版本：

| 來源 | 固定版本 | label-free 取得內容 |
|---|---|---|
| Microsoft Cloud Monitoring（MCM） | `microsoft/cloud-monitoring-dataset@6a07a53c2fac495fb6831811df4c980d6c04bd10` | 60 個 CSV 的 Timestamp／Value 欄位；含標註欄的原始 archive 封存在 `sealed/` |
| PSM | `eBay/RANSynCoders@948e61eb579815ff2a6bce721332d8220d59ca47` | train／test 的 timestamp 與 25 個特徵；`test_label.csv` 原封封存，只計 SHA-256 |

開發資料重疊檢查只讀 1,120 個 NPZ 中的 `x` member；沒有開啟 label member。任何標註值、比例、事件數或事件長度均未計算。輸出資料與 audit manifest 留在遠端 `~/core2612/S4_DATA/confirm_v1/`；未將大型資料複製回本機。

## 2. Label-free 完整性與數量

序列合格條件固定為長度至少 240、所有數值有限、且非恆定；條件只用於完整性篩查，不代表標註有效或資料已獲准作確認集。

| 來源 | 序列／streams | 合格 | Group 單位 | 長度／取樣資訊 |
|---|---:|---:|---|---|
| MCM | 60 | 56 | 9 個上游 domain | 全體長度 min／median／max = 176／720／20,160；每序列中位取樣間隔分布為 60–3,600 秒 |
| PSM test | 25 個 feature channels | 25 | 1 個 pooled server system | 每 channel 87,841 點；`timestamp_(min)` 嚴格以 1 分鐘間隔 |
| 合計 | 85 個候選數值序列 | 81 | 10 個上游 groups | 合格序列長度 median = 1,248，範圍 358–87,841 |

PSM train 另有 25 個 channels，僅作來源／重疊稽核，不計入確認序列總數。PSM 的 train 特徵有空值（稽核記錄 4,195 個非數值欄位），未作確認序列。MCM 9 個 domain 均至少有一條通過完整性條件的序列；多個 channel 或同 domain 序列不增加獨立 group 數。

## 3. 重疊與 group gate

開發重疊使用 256 點 z-normalized window、stride 16、0.01 精度量化雜湊，再以完整 window RMSE ≤0.015 驗證；同一對齊位移至少 4 個不同視窗且跨度至少 304 點才列為連結。常見 bucket（超過 50 條開發序列）忽略。這是保守的數值相似性警示，不是資料來源血緣的證明。

- DEV exact full-series raw hash 與 z-normalized hash 均為 0。
- DEV 有 21 個通過門檻的局部 window links，涉及 4 條候選序列：MCM `purchase-01.csv`、MCM `unavail-01.csv`、PSM train `feature_21`、PSM test `feature_21`。
- 候選來源之間沒有 exact full-series hash；有 5 個 window links，其中 3 個跨 group：MCM `purchase-01.csv`／`unavail-01.csv` 與 PSM train/test `feature_21` 的連結。其他兩個連結在 MCM 同 domain 內、或 PSM train/test 同 system group 內。
- 以 domain／system 為 group，10 個上游 groups 合併跨 group 訊號連結後為 8；排除有 DEV 或跨來源連結的確認 streams 後為 9。兩種保守口徑均低於 10-group 門檻。
- Exact raw/z hash 無匹配不排除未被此方法檢出的同源資料；局部近似匹配也可能來自常見或量化訊號形狀，需避免把它解讀成已證實資料血緣。

因此 PSM 目前只能視為有條件的單一 system group；`feature_21` 有多個 DEV window links，且 pooled label 並非 channel 專屬。MCM 的 9 個 domain 也不是 9 個已證明互相獨立的來源群。候選報告所列授權／資料權利條件仍須另行核實，尤其 repository license 不必然等同資料提供者授權。

## 4. 更正紀錄

保留中間 audit 輸出，不覆寫；**只有 `confirm_data_manifest_v1_verified.json` 與 `confirm_series_label_free_v1_verified.csv` 是本報告採用的最終 label-free audit**。

1. 首次輸出 manifest 有尾端字面 `\n`，且 PSM 的 `timestamp_(min)` 曾被當成第 26 個特徵；該輸出保留，最終 audit 從原始 feature CSV 重算。
2. 第二次解析將 MCM 被雙引號包住的數值誤當成非數值，造成錯誤的不合格判斷及全 NaN hash 假匹配；最終 audit 去除值欄外層 CSV 引號後重新計算完整性與重疊。
3. 最終 manifest 明列前兩版的 hash 與更正原因；不得使用中間版數量或 overlap 結論。

## 5. 重現性、hash 與執行限制

- Seed：`20261206`；流程無隨機抽樣。Python `3.12.3`、NumPy `1.26.4`。
- 遠端以 `nice -n 10`、OMP／MKL／Numba／OpenBLAS 執行緒各 2、單次 timeout 2,400 秒執行；未使用 GPU，未操作 vLLM。
- 前兩次稽核的程序快照 RSS 最高約 1.6 GiB；最終 verified pass 未保留峰值 RSS 計量，因此不宣稱有精確的最終峰值數字。
- PSM label 檔未被解析；以下僅為該封存檔的 SHA-256。MCM 含標註的 archive 亦維持封存。
- 遠端每個 MCM value-only 檔及 PSM 數值輸入／輸出的逐檔 SHA-256，均記於最終 JSON manifest。

| 輸入／輸出 | SHA-256 |
|---|---|
| 取得前候選報告 `confirm_candidates_v1.md` | `37eb72a0ada25c440d7487daedccedb1d18f3e306c76a9aa5031640801259aa2` |
| MCM pinned archive | `f5667d2c45f806929e8a179edb07d48e43d24794244f4c95e527f4fd42c31489` |
| PSM `train.csv` | `816e0e2a5356b3b09d356925cd9a0fe1d327e3b350e9336d26ee3e650c72e112` |
| PSM `test.csv` | `566bc50117d13f58793d830c14975c55f627cab63953265d7d6ce2dbcf2b0f80` |
| 封存 PSM `test_label.csv`（僅 hash） | `e5b6b0c716a9b3d52e3a1b06761527811f75a218790c37b8a5e806741aeb0676` |
| DEV `dev_series_v1.csv` | `3ae502adbe19f7bc30ff7bf1d9e54b2bde1a272ca05a6052e7cfa1a8112f7616` |
| DEV 1,120 個 `x` arrays 的 canonical digest | `0625266185bfd971423d6140f6eb167cbb91876523ed0a0046276a71a6a0a92b` |
| 最終 corrected series manifest | `f7b5a825553554dc4db8c40605f0efa48042aa76aab5ce944cc96887ab16a07d` |
| 最終 audit manifest | `0539c7cd32c868c065a788ce07832bef7f3b8dc0c3a236e984d1be5c7a21497f` |

最終程式 hash：`acquire_confirm_v1_run1.py`（實際取得程式）`28fbc4c12ea069780cbb0c69198a4b623ddb9b84d019b3333dd0b8747668ead9`；`acquire_confirm_v1_verified.py`（更正 parser helper）`d741a66531ded11fbe730e3129b6f1a7b25e2700756916d2b242d9b15580e96a`；`audit_confirm_v1.py`（最終重算）`eda6e04cadc0012eb444eaaa24fd59946f3951c0e113f3b8ec5a70bc01738d43`。

## 結論分級

### 【事實】

- 取得 60 條 MCM 序列與 PSM test 的 25 個 feature streams；label-free 合格數為 56 與 25。
- 10 個上游 groups 經候選跨來源 window links 保守合併後為 8；排除 flagged streams 後為 9，未達至少 10 groups。
- DEV exact full-series hash 為 0；局部 window links 涉及 4 條候選序列。標註仍封存，沒有偵測、評分或繪圖。
- 最終可重現 audit 是遠端 `audit/confirm_data_manifest_v1_verified.json` 及 `audit/confirm_series_label_free_v1_verified.csv`；前兩版已被明確標為 superseded。

### 【推論】

- 這批來源達到至少 40 條合格序列，但未形成達標的獨立確認資料：group 數不足，而且觀察到的跨來源／DEV 訊號連結需要保守處理。
- PSM 不應按 25 個 channels 計為 25 個獨立樣本；若日後使用，須限定為單一 pooled-system group，並先決定如何排除或處理 `feature_21` 的重疊警示及 system-level label estimand。
- 在補足獨立來源群、澄清資料權利與完成方法／評估契約 freeze 前，不解封標註，也不以本資料集宣稱完成獨立確認。

### 【假說】

- 部分 DEV／候選 window matches 可能反映資料來源重疊，也可能由離散、重複或常見服務訊號形狀造成；目前數值證據不足以判定來源血緣。
- MCM 其餘未 flagged 序列仍可能適合後續探索，但目前 group 數與標註適配性不足以支撐本輪獨立確認結論。
