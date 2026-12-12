# Stage 8 G0′ P5 全池診斷

**狀態：** `G0_PRIME_GATE_PASSES`  
**執行時間（UTC）：** 2026-12-11T10:14:16Z 至 2026-12-11T10:14:21Z  
**Manifest v2 SHA-256：** `1dcb6650344f2a027629f75638899b4e2e54373620c10e8c3b8e5b070aebad94`

## A1 §3(a)–(d) 與 §4

| 診斷 | 結果 |
|---|---:|
| H0 漏失事件中可由 T2 觸及 | 3789 / 29102 = 0.1302 raw；0.4505 組等權 |
| D=48 組等權換算可觸及漏失事件 | 466.510 |
| T2 候選事件命中比例 | 1525 / 4110 = 0.3710 raw；0.7149 組等權 |
| Oracle 固定-k 召回增量 | 0.0238 raw；0.0874 組等權 (H0 0.4825 → 0.5700) |
| B1′ 固定-k 召回增量 | -0.0009 raw；-0.0425 組等權 (H0 0.4825 → 0.4400) |

**停止條件：** oracle < .03 = False；D48 可觸及 < 6 = False；B1′ ≥ oracle 的 80% = False。
**判定：** `G0_PRIME_GATE_PASSES`

## A1 §3(e)：可觸及漏失事件類型／長度分布

全池事件數 31274；H0 漏失 29102；可觸及 3789。全池事件長度 tercile cutpoints=[1.0, 1.0] 點；可觸及漏失長度 min/median/max=1/1.0/4418 點。

| 維度 | 類別 | 全部事件 | H0 漏失 | T2 可觸及漏失 | 不可觸及漏失 |
|---|---|---:|---:|---:|---:|
| stratum | MULTI | 31068 | 29056 | 3761 | 25295 |
| stratum | NONUCR | 58 | 12 | 10 | 2 |
| stratum | UCR | 148 | 34 | 18 | 16 |
| sequence_event_count_bin | 1 | 170 | 35 | 19 | 16 |
| sequence_event_count_bin | 2-5 | 509 | 218 | 102 | 116 |
| sequence_event_count_bin | >5 | 30595 | 28849 | 3668 | 25181 |
| event_length_tercile | long | 4580 | 3787 | 828 | 2959 |
| event_length_tercile | short | 26694 | 25315 | 2961 | 22354 |

## 執行界線

- P5 全池：511 序列／381 組；讀取 511 個 labels；候選與 B1′ 排序先全池凍結，再讀 labels。
- 只讀 H0_x30 score 與 Data 原始訊號；未讀 HEADROOM metrics、EDB 或 Stage 7；0 次 VLM 呼叫。
- 本結果是已曝光 DEV 上的描述性分析；不等於 G3 確認性證據。
