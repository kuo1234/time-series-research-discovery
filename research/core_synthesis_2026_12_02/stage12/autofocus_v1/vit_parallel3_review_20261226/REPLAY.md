# 第三批外部重驗

在研究分支 checkout 的本目錄執行。全程 CPU，程式不從 ZIP 匯入程式、不解壓 pickle、不要求權重或私有檔案。結果檔只含匿名匯總及失件分箱。不要使用 `-O`。本次環境為 Python 3.12.14、NumPy 1.26.4、pandas 2.2.3、SciPy 1.15.3。建議單執行緒 BLAS 及至少 4 GiB 可用記憶體。

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
repo=kuo1234/time-series-research-discovery
tag=s12-vit-parallel3-2c7b9c88
work=$(mktemp -d)
gh release download "$tag" -R "$repo" -D "$work" -p 'vit_parallel3_results.zip*'
(cd "$work" && sha256sum -c vit_parallel3_results.zip.sha256)
zip="$work/vit_parallel3_results.zip"
python3 -I ../vit_parallel3/verify.py "$zip"
python3 -I audit.py "$zip" "$work/rebuilt"
python3 -B -I test_quota.py
diff -qr results "$work/rebuilt"
```

如手上已有第二批封存 `vit_parallel2_results.zip`，在新輸出目錄執行 `python3 -I audit.py "$zip" "$work/with-prior" --vp2 /path/to/vit_parallel2_results.zip`。程式比對 freeze 的第二批 SHA。只取共同臂與共同平滑，排除第二批單向 F。排序聯合向量再核數值，非跨批匿名鍵連結。若不同平台出現輸出字串尾數差，先比較欄位與程式的 1e−9 驗收，不能自行上調公差。程式要求輸出目錄尚未存在。

另在已安裝 [TSB-AD 指定版本](https://github.com/TheDatumOrg/TSB-AD/tree/2d7471eb05d94061bdb5ffbbc38741201124e9e9) 與其相依套件的環境執行 `python3 -I native_check.py`。先核對 basic_metrics.py、metrics.py 和受審 checkout 的 fastvus.py SHA，再執行 15 個構造測例。6 次多指標入口可能因預測全空報 precision 警告。此處只核 VUS-PR。沒有從 ZIP 執行程式。成功應見 `15 fixtures, 30 opt and 6 get_metrics comparisons`。此步不等於重算第三批私有分數。

## 程式如何驗證

- `init/inventory` 先核 ZIP 釘選 SHA、manifest、凍結檔、排名可用性、原生欄位、重用 digest、Bi 與 CAP240 相同 span、臂全集與定位總計。另執行原驗證器檢查完整收據、每槽及配對守恆。
- `draw/rebuild` 以獨立的整數抽籤與 bincount 產生權重，先核抽樣順序與每個位元組，再從檔級輸入重建全部已刊對比，不用已刊 CI 反推。對每欄核 NaN、有效抽次、方向、每個刪群值及穩定性。驗證表格正確不會把未啟動的順序檢定變成正式通過。
- `verify_gates/check_grid` 以已重驗的配對量、每檔警報、命中集合及幾何表重建條件。重算 61 格的兩種上限選擇，三個固定 α 回接原警報。上限差大於 5% 僅記 within_cap_only。無點可達記 unreachable。
- `rank_review/probes` 用匿名實際 Top-B 段數重建 HARD 選擇，以 digest 核對三平滑。換預算僅重選已有兩條原生分數。全域與來源內置換各重設 PCG64(1280421)，保留放行數，10,000 次。固定來源內配額的亂置不需要也不容許將來源帶入前向。
- `flow_review/moves` 依 (key,eid) 去重。短含單點，長 >60。以已覆蓋、已選主峰、最終採納集合計新失。重播 SAFE 子集時只有被保留的槽沿用已封存提案，其餘退原 seed。只算事件，未重畫小窗。
- `thin/quotas` 固定每檔共同槽數後保留主峰。已鎖定的點命中集合記為 S。最後一層 n 槽需選 b 個。尚未命中事件 e 有 f 個支持槽，新增的期望貢獻為 `1−C(n−f,b)/C(n,b)`，逐事件相加即可，無須假設事件獨立。上界為 S 以外可達事件數與 b 的較小者加已命中數。下界先用盡不增加該類事件的槽，再依支持數由多至少取至填滿。正常峰用線性期望，重複峰用守恆。各類界限不能視為同一選法。來源重抽針對條件期望，未加入實際隨機挑槽的額外波動。

[縮額單元測試](test_quota.py)另外窮舉 7,680 組小案例的所有同層取捨，核對五個指標期望和三類事件上下界，涵蓋已被主峰命中、正常槽、重複槽、無附加名額和全收。

## 輸出索引

|檔案（均在 results/）|用途|
|---|---|
|`replay.csv`|逐面板的抽樣單位、對比、刪群、資訊不足及最大絕對誤差|
|`native.csv`、`sources.csv`、`mechanism.csv`|VUS 與來源依賴、控制間的直接差。equal 是來源等權，drop2 是窮舉刪二來源最小值，jack 是刪一來源 jackknife 敏感度|
|`hard_budget.csv`、`hard_random.csv`|level 0–5 是 B/2、B、2B、2.5%、5%、10%。flips 相對 B。at_least 是置換達觀察值的次數|
|`r1_risk.csv`、`exchanges.csv`|前者 level 0–2 是三個比例，後者 budget 同 HARD。far 為距事件 >60，both 為 q4 和 q12 都高，isolated 是任一比例的旗標|
|`alarms.csv`|已獨立重算且全精度核過的發布配對表節錄。方向為該臂減 M2，負向風險另判|
|`controls.csv`、`l2_choices.csv`|隨機控制 20 次及交換缺配。at_least 一律按原數值 ≥ 計，正常峰愈低愈好|
|`retention.csv`、`alternatives.csv`|固定 M2 的事件差集及替代臂對直接參考的比較。lost 是舊事件失去最後一個採納點|
|`lost.csv`、`moves.csv`、`posthoc.csv`|五件確認與一件 DEV 長失、移動與事後限制。width_bin 分界 120/240/480/960，距端點上限記 4，L2 欄是移動兩點的次數|
|`recut.csv`、`recut_split.csv`|重切相對原 M2 同名定位。K、width、short 等為差，new/keep/lost 為集合計數，new_P 和 old_P 是兩邊主峰總命中。K_delta 正負號按檔分組|
|`quota_B.csv`、`quota_D.csv`、`quota_source_B.csv`、`quota_source_D.csv`|B 採 D 的移動前種子，D 採移動後位置。prefix 按槽次序，extras 附加槽同池。all 和 parents 為全體，其他總數只含可行檔。空區間表示不足或未做全體判斷|

原始表的合成題、上下限、可見性與費用定義見[原始重驗說明](../vit_parallel3/REPRODUCE.md)。對照結果與研究決策見[審查報告](README.md)。
