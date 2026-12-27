# CPU11 重現與核對

[結論](README.md) · [壓測](STRESS.md) · [檔案雜湊](SHA256SUMS)

從本目錄執行，保留相鄰的 `amve_cpu09`、`amve_cpu10` 及本目錄全部已提交結果。

```bash
python3 -IB verify.py
bash replay.sh /path/to/persistent/amve11
```

第一條用標準庫核對檔案、分母、原 BANK 對照、選擇承諾、逐件得失、上限、名額和新面板。研究假設可以失敗，核對成功會印出 `OK`。第二條為完整重現或續算，用可寫的獨立外部工作目錄。Linux cgroup v2、Python 3.12.14、NumPy 2.3.5、SciPy 1.17.0，沿用 CPU09 鎖。使用單執行緒 BLAS、最多四個 CPU 工作程序。不可加 `-O`。原環境的中間分片約 54 MiB，無需 GPU、模型、網路或真實檔案。逐位重播可能受浮點及壓縮庫版本影響。

- 中間分片有內外 SHA-256、片號和順序檢查，缺少的片重新產生，內容不同會拒收。表格重算必須與已提交版本相同。首輪生成器各階段牆鐘約為 65 秒（開發、正常庫與歷史）、110 秒（新面板）、108 秒（第二輪）與 47 秒（稀疏批次），未含評分與驗收。
- [audit.py](audit.py) 從 CPU11 重播上輪的舊位置及 BANK 強度，核 [legacy.json](results/legacy.json)。若有另行重建的 CPU10 工作目錄，執行 `python3 -IB audit.py /path/to/amve11 /path/to/amve10` 可逐列讀回原 32 片比對。本次已直接比對。另測調換同伴、複製及順序。[integrity.py](integrity.py) 在獨立目錄試缺片、多片、損毀、換片和精確恢復一片，並在 60 張圖檢查舊函式、輸入不變和重複推論。
- [score.py](score.py) 首次輸出時兩套已比對一致的舊件計數同名，CSV 寫入失敗。`797a73a8` 合併該行輸出欄位後重跑。預測、正常門檻、開發臂、評分規則未更動。

## 測試順序與可解讀範圍

1. `f80fe2a9` 提交主規約，`ffcb67e3` 固定候選，`3dec9939` 提交決策和開發規則，`e2089b7d` 封存開發預測。`36498330` 提交 [選擇](results/choice.json) 後才製作新留出。正常庫 4,096 根，兩個開發情境各 128 根。開發標籤只用於選一個臂。
2. `26fdd2be` 增列等額交換，`5d5932b1` 提交主面板每臂動作及座標摘要後才開標。`8ee0bc2e` 為主結果。主臂以外設定均是診斷。舊重播的事件已在 CPU10 曝光。
3. `f5466b38` 固定短谷與接收條件，`1658a2f8` 封存第二批決策。`f5c0d2a0` 包含已開標資料上追加的上限、門檻敏感度及小名額長圖比較。`51996818` 固定低盛行率反證，`70cc98ba` 封存全部稀疏批次後才開標。所有後續檢查只作探索，不回填主驗收。
4. 生成器依注入位置繪製合成視覺圖。候選函式只接收單幅圖。配額端取得分組後的無標籤分數、既有名額與批次索引，不取得未命中件數。選臂、候選和開標程式分離，藉決策雜湊驗證重播。生成規約公開，沒有第三方保管的隱藏測試集。新根代表新噪音與注入位置，並未獨立於合成機制。

## 表格對照

| 檔案 | 解讀 |
|---|---|
| [fresh_results](results/fresh_results.csv) · [fresh_exchange](results/fresh_exchange.csv) | 每列是一個臂。前表含 216 組網格及 28 個主對照、消融與別名，部分決策相同。後表含 67 個額外決策。`gain_* / loss_*` 對原 BANK 額外事件逐件比較。`budget` 列改對相同外生額度、相同是否付滿條件的 BANK。|
| [fresh_locks](results/fresh_locks.csv) · [fresh_flow](results/fresh_flow.csv) | `old_*` 是 D 和舊路聯集，`miss_*` 僅完全避框且既有點漏掉。`head/longpool/fullpool` 分別是首位、五長、再加一短峰的檔級可達。`local` 為兩法都送但座標不同，`released/received` 為原有新無／原無新有。|
| [fresh_intervals](results/fresh_intervals.csv) · [fresh_strata](results/fresh_strata.csv) · [joint](results/joint.csv) | 區間為總數差，含按母波重抽、刪背景族和固定分配的分塊差。`joint` 重抽主臂正常根及測試母波，不重抽 CPU10 原門檻。|
| [companions](results/companions.csv) · [bounds](results/bounds.csv) | 共享批次改變可影響整批排序。`local_ceiling` 是原來有送的檔最多能中多少新件，`cross_ceiling` 可換檔。`min_repeat_at_bank_fp` 每批正常中心不得超過原數，不控制五點正常。|
| [reserve](results/reserve.csv) · [reserve_flow](results/reserve_flow.csv) · [reserve_locks](results/reserve_locks.csv) | 第二批全部策略、預定三組流向及固定位置保留。`nominal/scale/broad/decoy/inverted/unknown` 分別為一般、增益、寬平台、假支持、反轉及可變平台。|
| [fixed](results/fixed.csv) · [exchange_recheck](results/exchange_recheck.csv) · [sparse](results/sparse.csv) | 小額強制比較以同額 BANK 為基準。`sparse` 的 `K` 是各批向下取整再合計，`false_batches` 為至少一個新增正常中心的批數。|

`sent = long + short + repeat + normal + spill`。`single` 是短件子集，`spill` 指碰框而原中心漏掉的事件。`normal5` 是所有新增五點窗中的正常點總數，`empty` 是五點全空的窗數。`clean_active` 是新路在全正常版本觸發，`silent` 限其中舊補窗為零者。原有正常補窗聯集為 `old_clean + silent`。若計入固定 D，所有合成檔原本就有輸出。零分母只列計數，不轉成命中率。
