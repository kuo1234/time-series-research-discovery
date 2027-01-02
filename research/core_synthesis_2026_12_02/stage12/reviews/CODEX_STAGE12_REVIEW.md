# PR #123 審查｜已知週期之後，視覺模型還需要什麼？

> **修訂結論（審查至 `1ed6d33`）**　建議保留 B0，開始多感知融合與逐支消融。各分支可以有盲區。評估應看相同總告警額度下的新增命中、原命中流失、正常負擔、延遲和成本。P4 覆蓋與 MIDDLE 解讀已處理，PREFIX 仍待核對完整結果及重現流程。
>
> [閱讀二次審查修訂版](CODEX_STAGE12_REREVIEW.md) · [重算程式](pr123_rereview.py)

## 初審紀錄（快照 `b618ff9`）

下文保留當時的問題與章節編號，方便追溯後續修正。最新判讀及待辦請以二次審查為準。

[PR #123](https://github.com/kuo1234/time-series-research-discovery/pull/123) · [快照更新](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7768223116) · [研究問題 #122](https://github.com/kuo1234/time-series-research-discovery/issues/122) · [探索計畫 §7](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage12/S12_EXPLORE_PLAN.md#L67-L77)

**建議保留審查用 Draft，繼續探索。先修正校準與覆蓋，再決定是否擴大有序比對及相鄰差分。** 評判標準沿用 §7，以相同告警預算下相對 B0 的改善為主。數值方法只作機制診斷。本次審查以 PR 第二次快照 `b618ff9654400e45ee184fe2837b2ed2d72d8cae` 為界，基底為 `2674c18`。該快照的 A、B、PREFIX 尚無本輪完整結果。已曝光 DEV 只能支持探索判讀。

本次對照預登記、方法、日誌、實作和原始結果表。增算使用已提交的 CSV、JSON、JSONL 和逐點 NPZ，沒有重跑模型或專案測試。文中「補算」指本次事後檢查。所有 ID 均為資料序列編號。機率、平均值依各節標明的單位彙整。

## 審查摘要

| 優先事項 | 影響 | 建議如何確認修正 |
|---|---|---|
| 前綴校準 | 四條序列的無參考窗會被計成零分 | 只重建受影響的 F1 校準分布，核對 F1＋L 變化 |
| 正常抖動 | jitter 沿用同一組分數校準及評估，無法衡量門檻移用風險 | 用獨立正常資料固定門檻，併報抖動誤報與交換命中 |
| 短週期覆蓋 | P4 有 24 個注入尖峰完全落在視窗外 | 對照相同步距與共同覆蓋，另報每千點成本 |
| 跨週期差分 | C1 多命中三件，但平移錨點後只淨增一件 | 保留 B0，分開衡量離線檢索與實際告警時間 |

## 一、先釐清「切得剛好一圈」能解決什麼

已知 P₀ 能決定窗寬。要穩定辨識異常，還需要決定起點、移動步距、能看到幾圈、每一欄能看到多少原始點，以及怎麼把分數轉成告警。

- **位置。** 例如每天 24 點，知道一天有 24 點，仍須知道第一點是午夜還是中午。若資料完全週期化、訓練和測試採同一固定相位，任意一致起點也能工作。風險來自不同窗的起始相位、週期抖動與跨邊界事件。相對相位遮罩中，共同減去一個固定錨點會相消。改變切圖位置、逐圈追蹤相位，才會改變觀測。
- **覆蓋。** W=24、S=60 只會看到 [0,24)、[60,84)……。第 35 點的尖峰根本不在輸入中。即使 W≥S，W=60、S=60 時常只有一張圖可看，W=240、S=60 時內部點通常有四張重疊圖。換 W 會改變邊界效應、平均次數和有效參考數。
- **上下文。** 若正常序列為 A、B、A、B，每一圈 A 和 B 各自都正常。把第三圈換成 B，單看這圈能找到正常 B，比對前一圈到當前圈的轉換才會看到 B→B。就算已知正確邊界，單圈最近鄰也會遇到這個限制。
- **辨識與定位。** W=470 時 15 欄平均每欄約 31 點，W=240 時約 16 點。長窗有利上下文，也可能把單點尖峰擠在較粗的時間格上。C 線把同一週期分數鋪滿整圈，進一步限制定位。
- **判讀。** [PERIOD 原始結果](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage12/S12_PERIOD/REPORT.md#L36-L41)中，PER1 相對 FIX240 的 ΔVUS-PR 為 −0.0135，95% 區間 [−0.0426, +0.0184]，284 條／96 組。不能宣稱單週期普遍較差。−0.2070 則是 W 固定 240 時，同時更換正規化、白化與參考庫的落差。兩個比較要分開。

**補算。** [PERIOD 逐序列資料](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage12/S12_PERIOD/series.csv)與[全量事件表](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage12/S12_TAXONOMY/full/events.csv)按 ID 連接，限制前綴 ACF 與 Welch 在 10% 內一致。兩者都由資料估計，不能當作已知真實週期。先逐序列相減、組內平均、組間等權。

| 估計一致的 PER1 | 序列 | 來源組 | ΔVUS-PR |
|---|---:|---:|---:|
| 全體 | 197 | 60 | −0.0269 |
| P₀ < 240 | 142 | 51 | −0.0349 |
| P₀ = 240 | 4 | 1 | 約 0 |
| P₀ > 240 | 51 | 10 | +0.0202 |

同一來源組可以跨列。長短週期的資料組成不同，無法據此把差異歸因於窗長。PER1 限 W≥60，下節的覆蓋空隙只適用於 P4 的 V0-PER。

## 二、發布下一批結果前優先處理

### 1. 高優先｜F1 校準混入沒有合法參考的視窗

[前綴校準](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage12/S12_PREFIX/prefix.py#L137-L145)只找到第一個有效查詢 q0，之後一次計算至 first。合法查詢可能中間有洞。[Stage 7 的 CUDA 歸約](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage7/agents/S7_P1/s7_p1.py#L297-L317)遇到零合法參考回傳 0，會通過有限值檢查，並進入重疊平均和 [F1＋L 分位數](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage12/S12_PREFIX/metrics.py#L25-L32)。

| 受影響的序列 | 前綴長度 | 各前綴查詢的合法參考數 |
|---|---|---|
| 005 NAB、147 MSL | 594、590 | 2、1、0、0、1、2 |
| 013 NAB、026 NAB | 623、624 | 3、2、1、0、1、2、3 |

這四條都在開發半。**直接風險是 F1＋L 的校準分布。** 八格主效應和 F1 測試分數本身不使用此分布。fff／ppp 兩角即使完全吻合，也驗不到這個問題。尚無最終分數可估計偏差大小。

**修正。** 用逐窗遮罩保留所有合法查詢，按各自原始起點累加分數與覆蓋次數，分母只計有效窗，最後只取有覆蓋的點。不可把移除無效窗後的稀疏序列送回假設等距的尾端補值函數。核對這兩種參考數排列，先只重建四條校準分布，再重算 F1＋L。另有 70 條因第一個測試窗不足三個參考被排除，屬既定共同樣本規則，另列冷啟動敏感度即可。

### 2. 高優先｜合成正常抖動的校準和評估用了相同分數

[設計鍵值](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage12/S12_X/fixture/design.py#L13-L16)使 jitter 的 case 和 control 都讀取同一個 `jitter_i`。[表格程式](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage12/S12_X/fixture/tables.py#L35-L48)再以 control 本身的上尾定門檻。這能檢查分位數規則，無法回答以正常穩定週期校準後，正常抖動會引發多少告警。此問題沒有改動 swap 的 0/4 與 3/4。

**補算。** 使用 [points.npz](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage12/S12_X/fixture/points.npz)，把同配置 `normal_i` 的門檻固定後套給 `jitter_i`。沿用 [P,T−P)、第 floor(0.01N)+1 大值、嚴格大於。四條等權，每格為正常點超標率。

| 以穩定週期的分數定門檻 | i=0 | i=1 | i=2 | i=3 | 平均 |
|---|---:|---:|---:|---:|---:|
| B0 | 34.93% | 8.40% | 0.76% | 0.31% | **11.10%** |
| L12 欄最近鄰 | 43.54% | 85.49% | 0.83% | 15.24% | 36.28% |
| L12 固定欄 | 53.06% | 100.00% | 15.90% | 29.86% | **49.70%** |
| L12 最佳循移 | 51.60% | 89.90% | 0.83% | 21.91% | 41.06% |

這是四條配對合成序列的門檻移用診斷。每條仍各自使用離線全段 PCW 和參考庫，分數尺度也可能改變。不能把 49.70% 當成真實線上誤報率。下一輪用獨立正常資料固定製圖、PCW、參考庫與門檻，在新種子上同時評估穩定正常、正常抖動、良性整圈平移和次序交換。另列每萬點告警段數、超標點占比與持續時間。

### 3. 高優先｜P4 的短週期臂存在確定的觀測空隙

[視窗生成](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage12/S12_PROBES/views.py#L115-L132)把所有 W 的步距設為 60。[評估程式](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage12/S12_PROBES/results.py#L62-L74)將無覆蓋事件計為漏報，正常分母及峰值 AUC 則只計有限分數。方法文件有揭露。這種計算可描述整套政策的結果，無法單獨解釋表示能力。

**補算。** [P4.csv](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage12/S12_PROBES/P4.csv)中每類有 204 條可放置，51 條 P₀<60。V0-PER 有 24 個 SPIKE、4 個 SHAPE、1 個 PER×0.5 在事件內完全無分數。24 個尖峰全部滿足 `a % 60 ≥ P₀`。其餘 153 條 P₀≥60 的描述性對照如下，按 33 個來源組等權。

| 注入 | V0-PER 偵測 | V0-PREF 偵測 | V0-PER 正常點超標 | V0-PREF 正常點超標 |
|---|---:|---:|---:|---:|
| SPIKE | 68.97% | 72.74% | 3.79% | 3.73% |
| SHAPE | 58.72% | 57.90% | 3.77% | 3.61% |
| SCALE | 50.47% | 43.97% | 3.13% | 3.09% |
| PER×2 | 71.27% | 70.18% | 3.19% | 3.28% |

同樣採前綴參考後，週期窗在某些類型仍有價值。分層屬事後分析，未固定相同誤報率，不能直接選優。建議保留原端到端表，另列幾何覆蓋、校準成功率、共同覆蓋下的成對結果。短週期用 S≤W 補齊覆蓋，W240 也給相同步距，另報每千點編碼次數。固定告警數和固定編碼成本應分別比較。

## 三、三個核心審查問題

### 4. 合成交換排除了哪些捷徑？

[平滑段生成](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage12/S12_X/fixture/fixture.py#L31-L41)和[接縫像素檢查](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage12/S12_X/fixture/REPORT.md#L51-L66)支持「已查過的接縫沒有額外跳點」。B、C 等長、等面積，交換後乾淨片段集合不變，這比直接剪貼更有說服力。

仍有兩個限制。第一，正常與交換序列經整窗編碼，位置嵌入、跨邊界 patch 和全窗注意力均可改變 token。對同一條序列重用 token 比較讀出，無法保證正常圖與交換圖只差 token 排列。第二，固定欄相對 B0 同時改變列池化、參考窗是否共同選擇和順序約束。按[同層對照](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage12/S12_X/fixture/REPORT.md#L8-L22)，高噪音下固定欄門檻命中 3/4，欄 NN、任意排列各 1/4。相同 top1 預算則分別為 2/4、1/4、1/4。B0 為 0/4。L6 固定欄 top1 為 3/4，仍需核對 L6 任意排列及正常抖動，才適合比較層別。

**建議。** 獨立編碼 A/B/C/D 一次，固定向量後只交換 B/C，同一批資料再做整圖重編。分別比較「同 token 下讀出能辨序」與「實際整窗管線能辨序」。把異常所在週期、相位、雜訊與種子交叉變動，避免難度和位置一起改變。若整體旋轉在應用上是正常狀態，就應計為負例。目前 L12 固定欄與最佳循移在 rotation 均 4/4 超門檻，不能直接宣稱具旋轉容忍度。

### 5. C 線能否證明模型懂得跨週期轉換？

[共同評分程式](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage12/S12_X/C/evaluate.py#L60-L99)在各法與雙錨點共同可用區間比較。配對合成資料中，「非法轉移當圈超過正常最大分」支持兩種表示都留下訊號。ABB 是把 ABAB… 中的一個 A 換成 B，局部會變成 BBB，因此有兩條連續的非法 B→B 邊。L3 的四次最高分都晚一圈，也可能捕捉到第二條非法邊。[合成生成器](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage12/S12_X/fixture/fixture.py#L65-L85)只標被替換的那圈。建議把「首個非法轉移」「被替換週期」「持續違規段」分開評分，再加一個只有單條非法邊的例子。先約定合法 A→B→C→A，插入 A→C，接著由 C→A 恢復，便只有一條非法邊。

**補算。** 用 [pilot.json](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage12/S12_X/C/pilot.json) 的 B0_common 和 [anchor.csv](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage12/S12_X/C/anchor.csv) 配對，沿用共同區間，11 條逐序列等權。B0 使用全段，C1 使用前綴且沒有 PCW。此表是管線比較，無法單獨識別相鄰差分的因果效果。

| 方法 | 命中 | 平均 AP | 平均 VUS-PR | 相對 B0 新增命中／流失 |
|---|---:|---:|---:|---|
| B0 | 3/11 | 0.2585 | 0.4417 | 基準 |
| C1 相鄰差分 | 6/11 | 0.1673 | 0.3176 | +048、387、806／無 |
| C1 起點平移約 P₀/4 | 4/11 | 0.1667 | 0.2661 | +048、806／−780 |

三件救回都值得留，但證據強度不同。048 的 AP 由約 .022 升到 .458，平移後仍命中。387 原本 B0 的 AP 約 .947，輸在候選排名，C1 命中卻只剩 .565，平移後又漏。806 的事件僅一點，8 個候選中 4 個都會重疊，選一個的均勻隨機命中機會已有 50%。780、797 各是 2/5。應同步呈現每件的候選難度。

**時效性。** C1 新救回的 048、387、806 事件長度各 97、48、1 點，首個命中窗所需的最後一筆分數在事件起點後 283、114、159 點才齊。三件都晚於標註終點。全段排名還要等更晚，這些是資料可用時間的下界。可主張事後檢索增量，及時告警要按實際發布時間重評。不要把完成週期後回填的點分數當成當下可用。

**建議。** 在相同的前綴參考、特徵、幾何與覆蓋下比較 C0、C1、C2，並同步保留 B0。長圖、3×15 欄串接之外，增加每圈池化為 5 欄後的 3×5 串接，以分開解析度與分開編碼的影響。固定一組錨點偏移量，先按序列彙總，不能看過標籤才挑最佳偏移。

### 6. 全量分類的 MIDDLE 能否成立？

**依預登記規則可以保留。對根因的解讀應收窄。** [分類規則](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage12/PREREG_S12_TAXONOMY.md#L23-L45)依短、中、長先後選第一個新奇度過門檻的尺度。它標示最早可辨識的尺度，不能直接標定異常是順序錯亂、持續時間變化或尖峰。沒有可靠週期時則用 60／240／720。10 件 LONG 有 5 件採回退尺度。

**補算。** [事件表](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage12/S12_TAXONOMY/full/events.csv)的 391 條單事件序列，B0 共漏 72 件。剔除 UNKNOWN 後，兩種口徑的分母不同。

| 分類 | 漏報中 CYCLE＋LONG | 命中中 CYCLE＋LONG | 漏報組等權 | 命中組等權 |
|---|---:|---:|---:|---:|
| 主規格 | 19/71，26.8% | 97/319，30.4% | 24.9% | 26.1% |
| 相同候選數的正常區塊 | 31/70，44.3% | 157/318，49.4% | 39.8% | 41.6% |

兩種口徑下，這兩類在漏報中的比例都沒有高於命中。44.3% 代表可能改善的事件池，不能解讀為 B0 特別弱在時間結構。主規格的組級 95% 區間 [10.7%, 40.6%] 跨過兩個門檻。替代規格是 [21.1%, 58.8%]。MP 在 LONG 命中 8/10 與 18/23，所以依舊規則都落在 MIDDLE。新目標是相對 B0 的改善，後續不應讓 MP 單獨決定是否推進。

**偏差尚未完全處理。** [pseudo-event 程式](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage12/S12_TAXONOMY/full/taxonomy_full.py#L65-L90)以 K 個連續正常窗的最大值配對事件最大值，改善了多次取極值的問題。但 [join.cpp](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage12/S12_TAXONOMY/full/join.cpp#L38-L44)允許重疊事件的查詢匹配鄰近正常窗，正常對正常則排除距離 ≤m 的匹配。正常區塊也未整塊從參考庫移除。兩邊參考池不對稱，K 個重疊窗的有效獨立樣本數又較少。原始 16 件 CYCLE 漏報有 4 件改成 AMP，因此「上下界」缺少數學保證。改稱敏感度結果，另做同一排除帶、按區塊留出參考、同 K 及同相位範圍的對照。預先選固定來源組，再看其他組能否重現。

## 四、程式與評估細節

### 7. A、B 的比較先鎖定窗口、參考數與版本

- **共同候選格。** [a_eval.py](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage12/S12_X/A/a_eval.py#L81-L91)的 PER1 重放截至最後一個 P₀ 窗的末點，其餘臂截至 floor(T/60)×60。[a_report.py](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage12/S12_X/A/a_report.py#L165-L168)會把 PER1 重放也放入彙總。按現有 11 條的長度補算，9 條能跑 PER1，7 條候選數差一個，例如 048 為 126 對 127，419 為 147 對 146。這些案例向上取整後預算未變，但可選窗、AP 和 VUS 的區間可能改變。只把重放列在核對表，或在配對交集重新算雙方。此限制不適用於共用相同截止點的主要 A 臂。
- **同一 S 的比較。** [報表](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage12/S12_X/A/a_report.py#L54-L69)的「W 改變、S 相同」仍用 A0 當差值基準。對 P₀=24，S_rel=6，A0 是 60。請另列各 W 的 S_rel 臂直接減 W240_Srel，只用共同可評序列。W 固定時另減同 W 的 S60，避免把密集觀測算給窗寬。
- **T-A1 與 B。** [原 RAND](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage12/S12_TAXONOMY/pilot/ta1.py#L75-L115)配平候選 patch 總量，不保證逐窗有效性與 x30 的 k 相同。空集合回退 B0 有記錄，舊樣本實際零次。三組都重置同 seed 可重現，不能當成三次獨立隨機重複。[B 的 RANDM](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage12/S12_X/B/b_run.py#L184-L209)已逐窗配平，值得保留。但 [H-B2](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage12/S12_X/B/ARMS.md#L46-L49)把 SHUF10 也稱為「同數量」並不成立，隨機平移相位會改變每窗可用欄數。改成逐窗置換現有 PH10 遮罩的欄標籤，或把現有 SHUF 改名為未配平負對照。報告空參考窗比例和整個查詢無參考的比例，兩者不可混用。
- **版本。** [Sinkhorn 溫度](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage12/S12_X/B/b_run.py#L94-L103)已改成逐矩陣，A 也有[快取指紋核對](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage12/S12_X/A/a_run.py#L83-L102)。但 [B 輸出](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage12/S12_X/B/b_run.py#L301-L325)看到舊 npz 就跳過，無法由檔名判定是修正前或修正後。若使用全新輸出目錄，這項風險可消除。建議把程式版號、遮罩設定、種子和 token SHA 寫進輸出並於恢復時驗證。B 的 L6 使用 FP16 快取，L12 為 FP32，層別結論需補同精度對照。
- **再現性。** [PERIOD 檢查器](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage12/S12_PERIOD/reproduce_tables.py#L64-L104)已逐一比對值、區間和計數，但只建六個範圍。加上開發／驗證各三個分層共十二個範圍，才能涵蓋 results.json 的 144 格。建議比較鍵集合、有限值狀態及數值，避免單側 NaN 通過比較。PR 首頁也應指向 b618ff9 更新並校正依賴描述。此基底已包含 Stage 7 的 s7_p1.py，實際 GPU 環境仍需外部資料、權重和路徑。

### 8. P1、P4 與 T-A2 的成功指標

- [P1](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage12/S12_PROBES/REPORT.md#L34-L54) 的 EDGE − OFF 為 −0.1201，使用全段參考。更接近前綴部署的 PREF-DELAY-120 − PREF-EDGE，VUS-PR +0.0890，1% 候選事件召回 **−1.59 個百分點**，區間 [−3.27, −0.09]。此為多項探索對比之一。要同時列事件召回、等待時間與點排序。DELAY 指額外可使用的視窗，不等於端到端告警延遲。
- [P4](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage12/S12_PROBES/REPORT.md#L65-L96) 的 SCALE 上 T 偵測 72.51%，正常點超標 28.85%，V0-PREF 則為 41.78% 與 4.45%。這可用於尋找互補事件，不能證明融合後會淨增。固定校準資料、正常告警段數及超標點數再比較。單獨命中的比例也不等於同額度下可新增的事件。
- [T-A2](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage12/S12_X/pooling/REPORT.md#L1-L13) 共有 4,936 個告警窗，六種替代匯總的淨命中均少於 mean。組等權召回差的區間均含零，建議保留 mean。補算 [alerts.jsonl](https://github.com/kuo1234/time-series-research-discovery/blob/b618ff9654400e45ee184fe2837b2ed2d72d8cae/research/core_synthesis_2026_12_02/stage12/S12_X/pooling/alerts.jsonl) 發現 165 Stock 只發出 4 個 mean 窗就和 104 件事件重疊。將等寬告警和不重疊的事件依時間先後做一對一配對，mean 命中由 1,779 變成 1,156，組等權召回為 58.68%，top48 為 58.22%，max 為 57.06%。六種替代仍低於 mean。保留原始指標，再附一對一口徑可讓使用者知道單次告警能處理幾件事。

## 五、下一輪最有價值的比較

**同意讓 B0 一直提供證據。** 固定 K 個告警時，只加正向分數仍會改變排序，不能保證原命中不被擠掉。所有融合都要逐件記錄救回和新增漏報。建議以兩張表分別呈現沿用全段資訊的離線 B0，以及只使用當時可取得資訊的固定窗基準。後者所有臂共用參考來源、校準時段、實際發布時間與冷啟動政策。

| 優先順序 | 比較 | 判斷依據 |
|---|---|---|
| 1 | 修正四條 F1 校準，完成 PREFIX 八格、F1、F1＋L、L-only 與 F2-PREF | 先報固定另外兩因子的單一改動及交互作用。F2 含另一半全段資料，另列離線先驗。PX-A1 同機核對可接受，同時保留原跨機偏差。 |
| 2 | B0、B0＋固定欄、B0＋C1、B0＋兩者 | 在同一批候選上各自排序、NMS、取 K。先各自測增量，再看聯合效果。固定欄保留欄 NN、任意排列及正常抖動對照。 |
| 3 | 真週期與真邊界、真週期與估計邊界、雙估計 | 合成資料先拆週期誤差、固定錯位與累積漂移。新增全覆蓋、同 S 與相近成本對照。真實資料保留低信心及無可靠週期序列。 |
| 4 | 在未用來選臂的來源組，以凍結規則驗證 | 匯報相同 K 下的淨救回、來源組等權配對差及區間、正常負擔、延遲、覆蓋和成本。11 條是依 B0 命中狀態選出的探索樣本，不估計母體收益。 |

### 複核方式

[重算腳本](./pr123_audit.py) 只讀取已發布的結果，使用 NumPy 和 pandas。從本次審查提交的儲存庫根目錄執行下列命令。若後續快照更新了資料，請將第二行的目錄換成 `b618ff9` 對應的 Stage 12 目錄。

```sh
python3 research/core_synthesis_2026_12_02/stage12/reviews/pr123_audit.py \
  research/core_synthesis_2026_12_02/stage12
```

腳本只彙總本次補算，未重建上游模型特徵、標籤或訓練流程。
