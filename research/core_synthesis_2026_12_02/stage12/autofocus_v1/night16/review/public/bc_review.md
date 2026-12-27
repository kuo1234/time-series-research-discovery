# NIGHT16.1 B/C：U350 開發面板

|五窗|單點可見|單點原位|相異新增|正常標點|全域重複|空窗|
|---|---:|---:|---:|---:|---:|---:|
|CTX|412|268|471|7827|452|1491|
|B16|414|267|440|7891|419|1512|
|CTX_C16|412|260|469|7845|436|1491|
|B16_C16|414|259|436|7905|409|1512|

- B16 − CTX，single：總差 -1，檔均 -0.00286，95% CI [-0.12245, 0.11291]，p=0.94571。
- CTX_C16 − CTX，repeat_global：總差 -16，檔均 -0.04571，95% CI [-0.09966, -0.00298]，p=0.069193。

## 逐關結果與未通過條件

- B16: FAIL (exact,distinct,noise)
- C16: FAIL (normal,exact,distinct,dense)
- C16_B16: FAIL (normal,exact,distinct,dense)
- B16_keep_CTX: FAIL (lost_short,lost_long,visible_lost_short,visible_lost_long)
- CTX_C16_keep_CTX: FAIL (lost_short)
- B16_C16_keep_CTX: FAIL (lost_short,lost_long,visible_lost_short,visible_lost_long)
- B16_C16_keep_B16: FAIL (lost_short)
- B_upgrade: FAIL (B16,B16_keep_CTX)
- C_upgrade: FAIL (C16,CTX_C16_keep_CTX)
- joint_upgrade: FAIL (B16,C16,C16_B16,B16_C16_keep_CTX,B16_C16_keep_B16)

## 五窗上限

- CTX / none：350 檔最優，原位 396，無解 0，逾時 0，未決 0，無服務 0。
- CTX / long：350 檔最優，原位 396，無解 0，逾時 0，未決 0，無服務 0。
- CTX / all：350 檔最優，原位 344，無解 0，逾時 0，未決 0，無服務 0。
- B16 / none：350 檔最優，原位 395，無解 0，逾時 0，未決 0，無服務 0。
- B16 / long：350 檔最優，原位 395，無解 0，逾時 0，未決 0，無服務 0。
- B16 / all：350 檔最優，原位 344，無解 0，逾時 0，未決 0，無服務 0。

## 口徑

判定只限 K5。主差 Holm 由總表合併 R 後判讀；B、C 各八項另校正。CONF 未執行。
可見與精確均扣除碰過 M2 或 PEAK 的整件。short 含 single。全域重複含舊件，repeated 只計額外點內重複。
舊池內外依 CTX 十窗切分；near 取最近單點，edge 指距邊 ≤2。能提案指有票窗可覆蓋。
依 ink 順序在名額用盡前遭擋列 gap，其後列 budget。聯合臂分別與 CTX、B16 逐件比較。
密集全中計 D0 加額外點；alarm13 不跨中間其他事件，connected 只看單點距離。
ridge 探索限同窗相鄰有事件的 ink 峰距 3–12，token 谷底 ≥.8 為 high。split 表示未同保兩峰。
容量為事後診斷，exact 只合計最優證明檔；各枚舉最大值可來自不同組合。缺件及無解分列。
來源整群 PCG64 seed 16 重抽 10,000 次。尾端方向按改善定義排序；來源占比為有號總差比。
成本 searched 為 CTX 合法與額外搜尋起點之和；固定 CTX 仍沿用 ink，B_NOINK 移除新提案及標點 ink。
