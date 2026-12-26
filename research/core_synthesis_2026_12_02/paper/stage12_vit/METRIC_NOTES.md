# 第 III、V 節｜計分核稿筆記

這是內部核稿紀錄，不是新的實驗。正文見[問題定義](PROBLEM_FORMULATION.md)與[評估指標](EVALUATION_METRICS.md)。文獻 [32] 描述 VUS 概念，[3] 描述 TSB-AD；式 (9)–(12) 特別針對下述程式版本，不能直接推論其他實作數值相同。

## 哪一個量可以支持哪一種主張？

- **排序**：NONE 原生 VUS-PR，逐檔等權。分母是共同有效檔，不是事件或時間點。調整平滑或改成全排名時另外列。常數分數與沒有正負兩類是兩件事；後者沒有排名結果，不能補零。
- **發多少警報**：Bi、α = 0.1 的固定操作點優先。F1-max 是來源內看標記後的最佳操作點；不能拿來回答固定門檻的誤報負擔。FP₁₁ 包含未配對框，純空框只計沒有相交邊的框。
- **找到幾件異常**：C、P、M 都除以同群全部真實事件；若只除以 C，必須標為條件定位率。多個峰擊中同一事件，不增加 M。保持 K 只代表名額相同，不代表相同母框或相同種子。
- **交接是否有用**：小窗相交、合法可達、可見可採納、回退後可達與下游實測是不同問題。上限以真值作事後配對，不是推論結果。保長條件鎖住原已擊中的長事件，並非要求長事件淨數不減而已。

## 三種區間計數如何辨認

對同一組零容差相交關係，[作者程式版全相交 F1](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/evaluation/evaluation_utils.py#L304-L315) 以相交對數計 TP，[預印本 v2 p. 11](https://arxiv.org/pdf/2506.06836v2#page=11) 只計命中的預測框數。兩者共用純空框與未覆蓋事件的計數。最大一對一 F1 按式 (17) 以最大匹配數計 TP，兩側剩餘者都計入錯誤。E2 的 `author` 指作者程式版，`match` 指最大一對一。表 III 列出前者，表 D.1 對照兩者。未將預印本公式套用於封存成績。

[定義測例](check_metrics.py)刻意保留一個純空框，以便辨別 TP 口徑。單檔真值為 `[1,2)` 和 `[4,5)`，警報為 `[0,6)` 和 `[7,8)`，零容差。三種 (TP, FP, FN) 依序為 `(2,1,0)`、`(1,1,0)`、`(1,1,1)`。這組構造只用於測試。另以小型二元序列窮舉框內整數位置，對照每一種真值子集的最大匹配。上限 U₁ 須逐檔先限縮事件群。無覆蓋時 P/C 未定義。

## 原生版本與跨批差異

核對 TSB-AD `2d7471eb05d94061bdb5ffbbc38741201124e9e9`。在 `TSB_AD/evaluation/` 下，`basic_metrics.py` 的 SHA-256 為 `1fcddedf5ada1d5221f39ee568c7fddb9e7181bd7e1c19636c2cbecf40c97707`；`metrics.py` 為 `13957d15d3ebb2b743a4bebfa3a68af31e82a58ecc568557b4081ad90e38094d`。

1. `find_length_rank(..., rank=1)` 只在評分端決定 w。早期排名和 CPU 重播的原分核對取 `generate_curve(y,z,w,"opt",250)[-1]`。第二批的 `post/native.py` 呼叫 `get_metrics(z, y, slidingWindow=w, pred=None, version='opt', thre=250)`。核對 `RangeAUC_volume_opt`、`new_sequence`、`sequencing` 及 `metric_PR`。排名納入等於門檻的點；切警報不納入。AP 合併同分群；VUS 即使沒有緩衝，仍有事件觸及因子。
2. 第二批 `release2/stats.py` 的零分母保留缺值，不能沿用另一重播協議的全零 F1 記 0 規則來填表。來源重抽保留重複抽中的次數，第一批 F1 只引勘誤後版本，見 [E4](EVIDENCE.md)。
3. 第二批 `matched_risk` 只比較三個 α。同覆蓋時封存程式依元組內的 α 字串取最大；不套用擴充 61 點協議的低風險優先規則。把風險上限選出的結果和固定點結果分開。
4. 第二批 `release2/locations.py` 的 `windows.feasible` 使用每個名額的可行區間；`near.reachable11` 將首槽限在原主峰。比較上限前須核對是否鎖主峰。交接定義另區分送題集合 O 和可回退集合 F，不把可見小窗的整個區間當成合法答案。
5. §V-E 保留第二批實際採用的風險規則。擴充網格未納入主稿。交接規格只界定可行動作，沒有聯合收益的實測主張。歷史比較的有效檔、抽樣單位和候選數以各版封存為準。

## 對照必須分清的兩種截斷

- M2 與等權法先將每尺度不高於中位數的分數設成零，再融合。TTA、B0 及 LEN 保留單尺度曲線。非嚴格單調的截斷可造成同分，與計分端的最小最大正規化有別。見 [E1a](EVIDENCE.md)。
- CAP240 限制的是跨度。若 `T // 100 ≤ 240`，它與 Bi 採完全相同的算子。Old129 所有檔案都符合，不能將兩列當成獨立的穩健性證據。對照完整性見[附錄 D](PAIRED_CONTROLS.md)。

## 從封存配對表轉錄

- 第一批終版 `paired.csv` 的 `left` 為候選、`right` 為對照，`delta = sign × (left_value − right_value)`。若 `sign = −1`，還原為候選減對照時，點值取負，區間 [L,U] 轉為 [−U,−L]。表內數值已套用 `scale`，每萬點及百分點切勿重乘。最差刪群值還原時也要交換最小與最大。［E4a］
- 第二批 `stats/paired.csv` 的差值為 `right_value − left_value`。核稿時先核方法順序，再核分母與單位。`files` 為切分檔數，`denominator` 依指標改變，`valid` 為有效重抽次數。同批 `stats/ranking.csv` 的 `valid` 則是有效檔數。例見[附錄 A.4](DATA_AND_SPLITS.md)。［E5a、E6a］

## 重驗

在倉庫根目錄執行（Python 3.10 以上，不開 `-O`）：

```sh
D=research/core_synthesis_2026_12_02
P=$D/paper/stage12_vit
A=$D/stage12/autofocus_v1
python3 -I "$P/check_metrics.py"
python3 -I "$P/check_tables.py" "$A/vit_parallel1/final1/vit_parallel1_results.zip" "$A/vit_parallel2/final2/vit_parallel2_results.zip"
```

第一支程式用集合運算與小型窮舉匹配驗算，不讀私有時序。四組人工標記與分數的預期值來自上述版本的原生計分環境；依次測試 `(w,J) = (0,T)、(1,250)、(4,250)、(5,T)、(7,250)`。零窗長只測函式邊界。允差 10⁻¹²；正式實驗快慢交叉核對另用 10⁻⁹。若已有可信任、安裝相依套件的原生環境，可加 `--upstream` 並指定含 `TSB_AD` 的父目錄，即時比對 VUS 核心函式及 scikit-learn AP；預設只核對既存參考值，不重跑原生程式。

第一組人工輸入的 AP 為 7/9，w = 0、J = T 時的 VUS-PR 為 5/9。第 V-I 節使用相同事件邊界，但直接指定母框與種子，並非從這組排名分數切框。該例的作者程式版全相交 F1 為 1，最大一對一 F1 為 2/3，移動附加峰不會改變這兩個值。

第二支程式核對兩份封存檔的摘要與兩張 CSV（30 列排名配對、24 列定位）。這是封存結果核對，不是從原始資料重跑模型，也沒有重新推算歷史 TTA 與警報表的每一格；後者的出處見 [E1–E3](EVIDENCE.md)。
