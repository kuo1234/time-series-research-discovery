# 第十次外審重算與開標前核對

[審查全文](../CODEX_STAGE12_REVIEW10.md) · [研究版來源](https://github.com/kuo1234/time-series-research-discovery/blob/0279193d2eac42b80125848b923ff4360c9ab2a3/research/core_synthesis_2026_12_02/stage12) · [凍結計畫](../period10/PLAN.md)

所有腳本都在本機讀檔。重算不連主機、不取得 MGH 訊號或標註、不變更兩項研究的計分版本。PERIOD10 來自 Kalyakulina et al. [LUDB 1.0.1](https://doi.org/10.13026/eegm-h675)，PhysioNet，ODC-By 1.0，使用[公開衍生包](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-period10-ludb-d664afb2)。輸出只列彙整。

## 準備

以下在 PR 分支的 `stage12/reviews/review10` 目錄，用 Python 3.12 虛擬環境執行。實測 NumPy 2.2.6、pandas 2.3.3、wfdb 4.3.0。兩個原包放在同一目錄，不必解壓。若已有研究版工作樹及原包，可直接指定 `S12`、`PACKS` 並略過相應下載。

```bash
REPO=kuo1234/time-series-research-discovery
REV=0279193d2eac42b80125848b923ff4360c9ab2a3
TMP=$(mktemp -d)
PACKS="$TMP/packs"
mkdir "$PACKS"
git fetch --no-tags origin research/core-synthesis-2026-12-02
git worktree add --detach "$TMP/research" "$REV"
S12="$TMP/research/research/core_synthesis_2026_12_02/stage12"
gh release download s12-period10-ludb-d664afb2 --repo "$REPO" --dir "$PACKS" --pattern 'period10-*.zip'
python -m pip install -r ../period10/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

## PERIOD10

```bash
BLIND=3eb9a694034b5cfd435cf57e3fc61b3e5c2b0021b2af851ce40a3f9ebc69c63a
RESULT=7408dab4a973c17054af00627761691e72137484b5f73513cfaf25631067be5f
printf '%s  %s\n' "$BLIND" "$PACKS/period10-blind.zip" "$RESULT" "$PACKS/period10-result.zip" | sha256sum -c -
(cd ../period10 && python -B -m unittest -v && python -B protocol.py check "$PACKS" --blind-sha "$BLIND")
python -B period_audit.py "$PACKS" --s12-r "$S12/S12_R" > "$TMP/period.txt"
diff -u period_results.txt "$TMP/period.txt"
```

單元測試會印出假資料的 `not_supported stable n 200`。接著才是公開原包的 `domain_signal stable n 152`。只查 LUDB 可省略 `--s12-r` 及最後一行。完整重算會核對 PERIOD8、9 的曲線及 PERIOD9 的預測與真值雜湊。[輸出](period_results.txt)中 `stage1_fail` 指未通過第一階段條件，`disagree` 只計第一階段已過但三段不同意。百分位與中位數可能受平台末位差異影響。原始三法須逐筆相同。

|附加項目|意義|
|---|---|
|best、edge|全域最佳、不同 R² 容差下的最短候選|
|component、same_gate|第一個連續合格區間的最高 R²，分別重算閘門或只替換原回答者的全段估計|
|near_peak|原回答者的全段估計移到最近合格局部峰|
|dip_else_h、h_else_dip|先用名稱前面的讀法，拒答才用另一個|
|oracle|用真值計算既有答案聯集的上限，不能部署|
|fixed400|LUDB 的事前常數對照。在合成輸出中只供對齊欄位|

## MGH A1 的公開檔案與合成測試

```bash
R1="$S12/S12_R/R1PRE"
(cd "$R1/A1" && sha256sum -c LOCK)
python -B check_batch.py "$R1/A1"
python -B probe_queue.py "$R1"
python -B capacity.py "$R1/STRESS.md"
```

預期為 994 筆、2,982 個檔案摘要、三批各 100 人。合成測試在臨時目錄核對指定版本的程式後匯入，只呼叫本機函式。90 萬點邊界例通過，另五個情境原收集器均會完成，核對器依序通過完整交件與合法排除、拒絕名單漏人、輸入不符和依賴版號不符。輸出中的裸雜湊是原 `merge` 印出的模擬 manifest SHA。計時程式假設每位受試者固定成本，無 GPU 執行。

另可在裝有 SciPy 的環境重跑研究版既有測試。

```bash
(cd "$R1" && python -B test_acquire.py -v && python -B tables.py --check)
```

## 實際批次的唯讀核對

在有權限的環境中，`R1/A1` 是研究版名冊，`LIVE` 指向保管批次的目錄。單批目錄需名為 B1、B2 或 B3，包含 `complete`、`ready.json` 和 `batch/{audit,manifest,hashes}.json`。每次只檢查已收齊的批次。主機有合併分數檔時加入 `--scores`，會逐一讀取 `batch/<id>.npz`。以下範例為 B1 完成時及三批皆完成時。

```bash
python -B check_batch.py "$R1/A1" "$LIVE/B1" --scores
python -B check_batch.py "$R1/A1" "$LIVE/B1" "$LIVE/B2" "$LIVE/B3" --scores
```

只回讀索引時移除 `--scores`，用標準庫即可。比對兩端印出的 complete 和 ready SHA-256 及原始鎖定承諾。**只傳名冊目錄會核排名，沒有檢查任何實際批次。** 工具按送審時一人一片的 A1 格式與固定程式版本檢查，不改寫檔案，不驗臨床內容，不取代原程式重選窗、排除依據覆核或提交後的開標授權。任何版本差異都應保留初次輸出另查。
