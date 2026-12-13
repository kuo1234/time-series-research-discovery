# E22B：E22 相關分解計畫

## 目的

依 R5 審查 B1、B2，拆解 E22 的事前 P2 相關比較。原始 SELF_PCWs 對 PREF_PCWp 同時改變參考來源與白化統計量估計來源；本補充只作既有 E22 結果的事後描述性分析，不重新編碼、不改主要判決、不設成功判準。

## 資料與限制

- 優先使用遠端 `~/core2612/S4_MAIN/lab_remote/code/e22_out/rows/` 的 E22 逐序列 JSON 與 `grids/` 的 NPZ；以 `e21_list.csv`、DEV manifest 核對身分、split、group、stratum、前綴長度及事件長度。
- 若遠端沒有完整逐序列輸出，僅可從已存在的 E22 grid 以 CPU 重算分析；不得新 encode。遠端 Python 為 `~/vlm4ts_phase_r/venv/bin/python3`。本地分析亦使用 CPU。
- 主要統計母體限 E22 原評估器列為 `status=ok` 的合格序列，DEV-A、DEV-B 分開。分析單位為來源組：先在組內平均各序列的 `event_len_median` 及各臂 VUS-PR，再計算組級 Spearman。
- bootstrap 以來源組為單位、有放回抽樣；每次在同一組重抽樣上計算兩個相關係數並取配對差。10,000 次，seed `202712090101`；報 2.5／97.5 百分位區間。若抽樣造成相關不可定義，依實際有效重抽樣數註記，不靜默補值。

## 分析

1. 每個 split 分別計算六格的 `Spearman(event_len_median, x30−k3)`：參考 SELF／PREF × 統計量來源 RAW／PCWs／PCWp。
2. 固定統計量來源，對 PCWs、PCWp、RAW 各自計算 PREF rho − SELF rho 的配對組級 bootstrap 95% CI。
3. 固定參考來源，對 SELF、PREF 各自計算 PCWp rho − PCWs rho 的配對組級 bootstrap 95% CI。RAW 不存在第二種白化估計來源，故不作此比較。
4. B2 前綴診斷：在 MULTI 且 `n_pre < 10` 的合格序列中，按 DEV-A／DEV-B 分別彙整 PREF 每個 query 的合法參考數 `c`，報 query 數、序列／組數、分位數及 `c` 的離散頻數；另報 x30 使用的近鄰數 `ceil(0.30*c)` 的分布及平均。若 grid 不足以還原 query-level `c`，改以已保存的 E22 `PREF_c` 陣列，不從 VUS 彙總量推算。

## 輸出形式

- 可重跑的 CPU 分析腳本、來源檔指紋與完整表格輸出置於 `stage4/agents/S4_MAIN/e22b_out/`。
- `stage4/agents/S4_MAIN/E22B_REPORT.md` 說明 estimand、來源、樣本數、全部 rho／差值 CI 與短前綴近鄰分布；明確標示事後描述性、既有 E22 cache、零新 encode，並將原對角比較限定為雙因子比較。
- 報告不以任何結果作因果識別，也不據此改寫 E22 預先登記判決。
