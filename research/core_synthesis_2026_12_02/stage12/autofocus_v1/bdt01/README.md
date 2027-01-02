# BDT01 原機 CPU 盲選｜E6 Bi 0.1 K

[結果與六問](REPORT.md) · [預先指定的計畫](https://github.com/kuo1234/time-series-research-discovery/blob/1a09652011b80746f6964e74e14fd52da7b3cca7/research/core_synthesis_2026_12_02/paper/stage12_vit/BDT01_BLIND_PLAN.md)

**PASS 是執行驗收；研究目標 NO。** 此為已曝光資料的事後盲選，U350 與其 U279 子集同解。18 個固定方案、3 類各 100 回隨機對照；無新編碼、無模型訓練。保留基準 B=L4_RAW、D=L4_LOCK2。P 依第 4 / 12 層兩半參考的四相位負載偏差取最弱一致證據，以 D 的最強半組支持否決。設定、數值精度與失效政策見 config 及 src/selector.py。

### 公開核驗

使用經審閱的固定提交副本，在下載目錄之外執行，不從 ZIP 匯入程式。Python 3.12 標準庫即可驗包。外部摘要也可直接傳十六進位值。

```sh
python3 -IB verify_public.py /path/to/bdt01_blind_v1.zip /path/to/bdt01_blind_v1.zip.sha256
python3 -IB verify_public.py /path/to/clean/public
python3 -IB tests/test_package.py /path/to/clean/public
```

人工測試使用 Python 3.12.3、NumPy 1.26.4，於受信任的程式副本執行 `PYTHONPATH=src:tests python3 -B -m unittest discover -s tests -p 'test_*.py'`。不含逐槽、真值、可回查鍵或私有掛載，不能從公開 ZIP 重建原機事件。

### 原機程序與隔離

原機以腳本平放的受限工作目錄執行，發布時依角色分入 src/、tests/。以共享 CPU 額度器限制並行數，BLAS 各 1，無 GPU；以下為去除排程器後的命令，變數為相應完整摘要。資料角色使用相對邏輯名稱。僅可信匯出及評分程序可解碼通過父摘要與逐檔摘要的原機 E6 pickle，禁止用於外來資料。重現歷史隨機流須原機凍結匿名次序。

```sh
python3 -PB export_blind.py data
python3 -PB smoke.py mock2
python3 -PB seal.py run2 42e4737584ba6eee7f0da7af995fcebe1d5cd38f "$INVENTORY_SHA"
python3 -PB score.py run2 "$SEAL_SHA" score2
python3 -PB validate_run.py validated.json
```

匯出依 OLD、OVER、REST 清單與 seal.cache 逐檔核對，不讀原序列。預測控制器僅讀已凍結白名單，另啟乾淨程序，初始化程式及合成陣列後以 Linux Landlock 拒絕檔案系統讀寫，經標準輸入接收匿名序號及七個純數值欄，不給檔名。主程序與評分程序非同一沙箱，信任邊界詳 isolation。原機第一次試跑計時模組不是預定提交的最終版，已隔離、不開標；正式提交版從頭執行，每個方案逐點、理由和隨機抽樣與試跑相同。控制器另用兩工反序重播，打亂槽列並核對。評分首次與補表版使用同一預測封存及開標收據；補加長度細分、欄位定義及驗算，15 表舊欄完全一致。驗證程式 validate_run 亦依賴未發布的原機試跑收據。

### 表格讀法

- actual / retention / targets / subset：相異事件；`new_vs_D` 不扣損失，`net_vs_D` 扣。`added_set_symdiff` 是兩面板新增集合的對稱差。補集另列，不獨立選參。
- actions / protection / signals：槽動作、舊槽身分轉移及參考品質。`P-B` 撤銷回 B、`P-T` 撤銷第三位置；不同於 B2 / T2。ablation 的動作歸因只限短件對 D，計數差則按 baseline。strata 的 dense 為相鄰短事件間正常間隔 1–239 的成對命中。
- ceilings / diagnostics：逐檔必保 D、BD 聯集、BD12 再保指定 12。缺額時全組上限填 NA，不以可行部分代替。source_summary / uncertainty：整來源配對，無分母抽樣另列。random_controls 的逐回分位為經驗分布，非確認區間。
- cost：共享讀出只計一次；逐臂 in-memory 為跨檔加總，含前置的 inclusive 欄不能相加。RSS 為共用工作程序峰值而非逐臂歸因，讀寫為邏輯量，未分攤或無定義填 NA。NA 亦用於不適用原因、零分母或不可行界限。摘要清單對應發布檔；原機表的 CRLF 統一為 LF。
