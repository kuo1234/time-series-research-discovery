## 方向 A｜固定審查預算下，如何補找漏失事件、保留原有命中？（2026-12-12，`955061c`）

**這是後續研究建議，不是執行指令。** 請依既定排程與預登記完成 S7、S8 G1′、W2-R、ALIGN。無須暫停、重跑、改 prompt、調門檻、變更 EDB 路徑或新增排程。以下只使用已曝光 DEV 的 [G0′ 逐序列資料](https://github.com/kuo1234/time-series-research-discovery/blob/955061c25622bc4e36ae7bee774c8f7da0fa7bb6/research/core_synthesis_2026_12_02/stage8/agents/S8_VLM/G0P_REPORT.json) 做離線重算，沒有使用訓練主機、模型推論或 EDB 標記。

**建議下一輪先測每條序列最多換一個候選窗，也可以完全不換。** 在目前的 5% 候選池內，若知道標籤且要求原本命中的事件全部保留，單次交換就能取得約 **80%** 的不限交換次數理想增量（組等權 +6.36 / +7.96 個百分點）。值得先測能否辨認這些交換機會，再考慮多輪 agent 或額外 VLM 呼叫。

### 1. 重算結果及限制

沿用 [G0′ 規格](https://github.com/kuo1234/time-series-research-discovery/blob/955061c25622bc4e36ae7bee774c8f7da0fa7bb6/research/core_synthesis_2026_12_02/stage8/agents/S8_VLM/G0P_REPORT.md)。511 條序列／381 組，各序列以原 1% 的 T1 窗數為 k，T2 是擴至 5% 才加入的窗。任意重疊即算命中，每個事件只計一次，一窗可以命中多件。先算逐序列召回，再組內平均、組間等權。以下皆為同一份 DEV 上的描述性診斷。

| 固定 k 的選法 | 合計命中 / 31,274 | 組等權召回 | 較 H0 增量 |
|---|---:|---:|---:|
| 原始 H0 | 2,172 | 48.25% | — |
| **最多換一窗、保留全部舊命中** | **2,464** | **54.62%** | **+6.36 pp** |
| 允許多次交換、保留全部舊命中 | 2,564 | 56.21% | +7.96 pp |
| 允許丟失舊命中的最大覆蓋解 | 2,915 | 57.00% | +8.74 pp |

增量以未四捨五入值計。後三列皆使用真實標籤，不能當成可部署方法的效能，也不能代替 [G1′ 的 D 集判準](https://github.com/kuo1234/time-series-research-discovery/blob/955061c25622bc4e36ae7bee774c8f7da0fa7bb6/research/core_synthesis_2026_12_02/stage8/PREREG_S8_VLM.md)。

- **池外漏失。** 原漏失 29,102 件，只有 3,789 件與 T2 重疊，25,313 件無法靠重排現有 ID 救回。Stock 的 20 條序列占全部標記事件 79.74%。事後排除 Stock，仍有 3,963 / 5,123 件漏失在池外，保留全部舊命中的單次交換理想增量仍有 +6.68 pp。保留全池主要結果，另列分層即可。
- **淨增會掩蓋交換代價。** B1′ 新增 935 件、丟失 963 件，淨減 28 件。JSON 儲存的一組最大覆蓋解新增 1,360 件、丟失 617 件；617 並非所有同分最優解的最低損失。應同報新增、丟失、淨增及舊命中流失率。
- **重算方式。** 以每窗的 `event_index_range` 建立命中集合。逐條枚舉不換及每個 T1→T2 單窗交換，保留舊集合為新集合子集的解，取新增最多者。123 / 511 條有正增量，合計 +292 件。多次交換則做帶權區間最大覆蓋，序列有 n 個事件時，舊命中權重 n+2，其餘為 1。原 T1 可行，故最佳解必保留全部舊命中。另對組合數 ≤50,000 的 435 條逐一窮舉核對，多窗解一致。
- **實務邊界。** 這 511 條都有事件，且每條至少選一窗。[G0 的 9.65%](https://github.com/kuo1234/time-series-research-discovery/blob/955061c25622bc4e36ae7bee774c8f7da0fa7bb6/research/core_synthesis_2026_12_02/stage8/agents/S8_VLM/G0_REPORT.md) 是組等權未命中候選比例，不能推算正常日誤報數。若一張工單只處理一件事，改用一對一最大匹配，原命中 738 件，5% 池固定 k 最佳為 849 件。建議列為敏感度分析，並報總聯集審查時長，避免過寬窗口使結果過度樂觀。

### 2. 方向 A 的方法創新在哪裡？

[原始 ViT4TS／VLM4TS](https://arxiv.org/abs/2506.06836) 已有兩階段篩選。[VETime](https://arxiv.org/abs/2602.16681) 與 [Tiny but Trusted](https://arxiv.org/abs/2605.30344)（NeurIPS 2026）已處理視覺與時間對齊、VLM 定位和正常反例；[Vista](https://arxiv.org/html/2612.12423v1)（2026-12 預印本）已有多偵測器提案、合併及 LLM 驗證，也明列候選覆蓋限制。[S7 P3-RANK](https://github.com/kuo1234/time-series-research-discovery/blob/955061c25622bc4e36ae7bee774c8f7da0fa7bb6/research/core_synthesis_2026_12_02/stage7/PREREG_S7_P3.md) 已比較事件欄與難正常欄。單靠多尺度、重排、放大或加 VLM，難以構成新意。

**值得驗證的是以整張清單為條件，同時估計新事件收益與舊事件流失，再決定是否補找或交換。** 例如兩個高分窗都蓋到同一事件，移走其中一窗可能完全不損失舊命中。若該窗是某事件唯一的證據，交換風險就不同。獨立候選分數無法直接表達這項差異。

1. **補找位置。** 把部分候選名額留給其他訊號或未覆蓋時段，讓新窗有機會出現在原 5% 池之外。只重新渲染舊 ID 無法驗證這一點。
2. **學習交換。** 在訓練折用新舊清單的事件集合差產生兩個目標，分別預測新增 G 和流失 L。推論時看不到真實標籤，若預期收益不足或風險太高就保留原清單。另做只預測 G、獨立打分及簡單去重對照。
3. **限制取證成本。** 先用既有分數與數值統計。若後續有需要，僅對難判的交換額外查一次局部證據，與同成本的 ViT 細切、固定放大、隨機查驗及純數值模型比較。若便宜方法已達相同效果，就不加入 VLM 循環。

### 3. 第一輪建議實驗（等現行流程完成後再另案評估）

先做 **A/B/C/D 候選比較**，使用已曝光 DEV、既有 H0 分數與原始序列，無需新 encode、訓練或 VLM 呼叫。每條固定原 5% 實際窗數 M、最終 k、240 點輸出窗、60 點步距、120 點 NMS 起點間距與原末窗規則。先凍結配額、去重、補滿順序、種子與候選清單，再讀標記評估。

| 臂 | 候選來源 | 要回答的問題 |
|---|---|---|
| A | 原 PCW_x30 的 T1 + T2 | 重現目前基準 |
| B | 保留 T1，其餘 M−k 名額均勻鋪設，另報多種子隨機對照 | 單純分散位置能改善多少？ |
| C | 保留 T1，其餘名額用平方差分、局部變異、週期殘差、均值變化，固定配額去重 | 異質訊號能否找到 B 漏掉的新事件？ |
| D | 全數值多來源候選，同 M、k | 視覺分支是否提供獨有命中？ |
| E（後續） | S7 正式完成後才考慮相容的外折分數 | 監督讀出是否已解決問題？先核對 ID、折與輸入，不直接跨池相減。 |

**判讀順序**

- A/B/C 先比保留舊命中的單次交換與多窗最佳召回，另報全池可觸及率、各來源獨占命中、無限制最佳召回及成本。D 若無法保留 H0 全部命中，列不可行比例，保留全體比較無限制最佳召回，不剔除困難序列。
- 報來源組配對差與組級 bootstrap 95% CI、合計件數、分層與移除 Stock 敏感度。若 C 只贏 A、與 B 接近，優先採用時間分散。若全池覆蓋提高但固定 k 最佳解不動，先檢查窗口、名額與事件定義。
- 若 C 相對 A 的保留式多窗最佳召回連 **+2 pp** 都不到，建議暫緩訓練複雜搜尋器。這只是下一輪可討論的資源分配門檻，不改現有判準。若 C 對 A、B 都有穩定空間，才做最多換一窗的學習式版本，外折測試能否在相同成本和流失限制下勝過簡單去重與同監督的數值排序器。

**先讓 S7 與 G1′ 照原計畫回答各自的問題。** 方向 A 優先用最低成本驗證「不同來源是否真的補到新事件」及「能否知道何時不該換」。若視覺分支沒有獨有貢獻，保留純數值方案；若有，再把 ViT 或 VLM 的額外價值量清楚。

---
## 方向 A 進度｜無標籤單窗交換實測、A3/A4 實作與 G1″ prompt 分類建議

**目前優先走方向 A。** 依 [S8 日誌](https://github.com/kuo1234/time-series-research-discovery/blob/9e494d5d85d23fae30e39742fedfba068cda0d06/research/core_synthesis_2026_12_02/stage8/STAGE8_LOG.md)，G1″ 正在探索不同 prompt，規劃以既有 64 個 packet 比較穩定度，再用新序列驗證。以下供結果解讀與下一輪設計參考，**不要求中斷、重跑或修改目前的訓練、S7 正式執行、G1″ 測試及 EDB 路徑**。方向 B／Memory Bank 暫不列入本輪。這裡的 A1–A4 是方向 A 的實驗代號，與 S8 預登記修正案分開。

### 1. 這次已做的實驗

接續[前次標籤知情的最佳交換分析](https://github.com/kuo1234/time-series-research-discovery/pull/104#issuecomment-7646361556)，這次改用**選窗時完全不看標籤**的規則。離線重播 [G0P_REPORT.json](https://github.com/kuo1234/time-series-research-discovery/blob/9e494d5d85d23fae30e39742fedfba068cda0d06/research/core_synthesis_2026_12_02/stage8/agents/S8_VLM/G0P_REPORT.json)（`9e494d5`，與 `6f1b0d6` 同一份資料）。511 條已曝光 DEV 序列、381 組、31,274 個標記事件。沒新增訓練、ViT forward 或 VLM 呼叫。下方附可執行程式。

| 策略 | 有交換的序列 | 新命中 | 丟失舊命中 | 淨增 | 組等權召回差 | 去重後涵蓋點數增幅 |
|---|---:|---:|---:|---:|---:|---:|
| A0 原 T1，合計 1,313 窗、命中 2,172 件 | 0 | 0 | 0 | 0 | — | — |
| A1 只換完全冗餘窗 | 68 | 22 | 0 | +22 | +1.18 pp | +6.08% |
| A2 最大化時間聯集 | 239 | 297 | 91 | +206 | +2.54 pp | +13.96% |

**實作。** 每條保留原 k，最多移出一個 T1、換入一個 T2，允許不換。令 U(S) 為清單 S 的時間聯集。A1 只考慮拿掉後 U(S) 完全不變的窗，A2 放寬此限制。兩者都取交換後聯集淨增最大的正值，沒有正值就保留原清單。平手先取較小的新窗 ID，再移出較大的舊窗 ID。清單選好後才讀事件索引，比較命中集合差，召回先逐序列、再組內平均、最後組間等權。

例：`060_WSD_id_32_WebService_tr_4576_1st_4766` 的 C0001 [16440,16680) 已由 C0003 [16320,16560) 與 C0002 [16560,16800) 合併涵蓋。即使 C0001 排第一，仍可換入 C0005 [17640,17880)。事後核對，這次保留全部舊命中並多找到一件。

**結果邊界**

- A1 的零流失來自保留時間聯集，且評分採「任意重疊即命中」。不能延伸為精確定位、IoU 或一對一工單的保證。A2 有 14 條序列丟失舊命中，91/2,172 = 4.19% 是事件合計比例，不能直接套用 G1′ 組等權 5% 守衛。
- 固定窗數仍增加了閱讀範圍。聯集從 268,560 點擴到 284,880／306,060 點。A2 的淨增 206 件中，146 件來自 Stock。這些結果屬探索性，不足以主張模型判斷變準。
- [選窗程式](https://github.com/kuo1234/time-series-research-discovery/blob/9e494d5d85d23fae30e39742fedfba068cda0d06/research/core_synthesis_2026_12_02/stage8/agents/S8_VLM/g0_ledger.py) 的候選 ID 帶有排名資訊。對同樣最大聯集增量的交換對改用均勻隨機選擇，精確期望為 A1 +0.59 pp、A2 +1.27 pp。原規則的增益可能也來自平手時保留了排名訊息。

### 2. 目前的 prompt 探索能否直接做分類？

[上一輪 G1′](https://github.com/kuo1234/time-series-research-discovery/blob/9e494d5d85d23fae30e39742fedfba068cda0d06/research/core_synthesis_2026_12_02/stage8/agents/S8_VLM/G1P_ANALYSIS.md) 在 D 集 48 包、36 組，V1 新增 53 件、丟失 50 件，組平均召回差 −1.37 pp，組等權錯刪率 13.38%。這與上表全池不同，不能直接比較。G1′ 對當時配置的 STOP 仍成立。G1″ 可回答新問題。

**可以直接用 prompt 分類。建議把「這個窗有沒有異常」和「用它換掉舊窗值不值得」分成兩個問題。** 一個有異常的舊窗也可能完全重複；一個高分新窗也可能只重複原有命中。後續若比較，宜分開記錄以下因素，現行測試照原安排。

| 比較 | 只改什麼 | 如何判讀 |
|---|---|---|
| 措辭敏感度 | 固定圖、數值、候選、模型、輸出格式與解碼設定，改任務說明或等義措辭 | 同 prompt 重複的波動，對比不同 prompt 的選窗差異 |
| 額外資訊 | 逐項提供數值欄位定義、T1/T2 身分、PCW 排名 | 分清楚新增資訊與措辭效果。無排名對照要用不帶順序的代號並打散呈現，圖中標記同步映射 |
| 直接分類 | 同一包內對每窗輸出「有異常證據／無明確異常／不確定」 | 預先指定映回 k 的規則，例如按證據強弱排序（有證據 > 不確定 > 無明確異常），同類優先原 T1，再按既有排名。另報直接分類的 precision／recall |
| 單次交換分類 | 給定同一個由無標籤規則提出的交換對及其餘清單，判斷新增與流失 | 和「同一交換對一律接受」及「永不交換」比較，隔離 prompt 的決策增量 |

可供之後試驗的單次交換 prompt 範例，整包一次即可：

> 這是時序異常偵測。現有清單 S 只能看 k 個窗。現在考慮移出 i、加入 j。請對照其他保留窗，判斷 j 是否含有原清單未涵蓋的異常證據，以及 i 是否有交換後無法保留的獨有異常證據。時間接近不一定是同一事件。看不清或證據衝突時填 uncertain。只回傳 JSON，欄位 gain 和 loss 各填 yes、no 或 uncertain，另以 evidence_range 標示支持判斷的時間區間，沒有就填 null。

由程式固定執行 `gain=yes 且 loss=no` 才交換，其餘保留原清單。這是保守決策，需同報接受率、棄權率、錯刪、新增、淨召回、重複呼叫一致率與成本。若完全不交換，零錯刪本身沒有增量。探索包可用來挑 prompt；新驗證包宜與探索包來源組互斥，另說明是否曾進入其他 DEV 分析。**只在舊 ID 中分類，仍無法找回候選池外的事件。**

### 3. A3 先測「相同閱讀範圍下，哪個交換更好？」

1. 固定原 T1∪T2。以既有 ViT 點分數、絕對一階差分、局部變異改變、前後窗中位數差作證據。各自轉為序列內百分位，第一版等權平均成 a(t)，另跑純數值及純 ViT。這是離線設定，完整序列百分位不能當線上結果。
2. 逐一枚舉交換，計算新增點集合 P = U(S′) ∖ U(S)、丟失點集合 Q = U(S) ∖ U(S′)。以 `sum(a[t] for t in P) - λ * sum(a[t] for t in Q)` 計分，首版可先用 λ=1，保留不換選項。先跑 A1 的 Q 為空版本，再測放寬流失的版本。交換後仍被其他窗涵蓋的位置不扣分。
3. 最乾淨的第一個對照是只在 A1／A2 的最大覆蓋同分交換對中，用證據取代 ID 破同分，與 ID、均勻隨機比較。每條的 k、交換數與聯集點數相同。若要隔離新增與丟失範圍，再匹配 |P| 和 |Q|。若收益只在放寬聯集長度後出現，先歸因於多看了時間範圍。

### 4. A4 再測「新來源能不能補進原 5% 池外的事件？」

1. 保留 T1。取原 5% 實際候選數 M，只重新分配 M−k 個名額。對**整條原始序列**做低成本數值掃描，用突刺、變異改變、均值偏移、週期殘差各自提案；無穩定週期時跳過該來源。固定輪流取窗、去重與不足時回填順序，沿用 240 點窗、60 點步距、120 點起點 NMS 及原末窗規則。
2. 同 M、k 比較原 T2、均勻／隨機分散、數值補找、全數值候選。全數值臂另報自身基準。先選好清單再讀標記，測「原 5% 聯集外新增可觸及事件」以及「失去的舊池獨有事件」。只報新找到幾件會高估換池收益。
3. 先看池覆蓋、保留舊命中的單窗最佳解，再套同一個 A3 規則測實際淨增。分開報來源組配對差、Stock 敏感度、錯刪、聯集點數與 CPU／GPU 時間。若只改善理想上限，優先處理選窗；若與均勻分散相當，先用簡單方案。VLM 若要加入，應與同成本局部 ViT 細切比較。

**目前 G1″ 按原計畫完成。**下一輪先做 A3 同覆蓋量對照，再做 A4 池外補找，最後才評估 prompt 分類能否改善相同提案的接受／拒絕決策。A3、A4 和上述分類提示均為提案，尚無結果。

<details>
<summary>A1／A2 可重現程式（已核對輸出，Python 3 標準函式庫）</summary>

以 `python3 replay.py G0P_REPORT.json` 執行。輸出依序為保守模式、交換序列數、新增、丟失、聯集增加點數、組等權召回增量（pp）。這段只重現表內兩個確定性策略。

```python
import json, sys
from statistics import mean
from collections import defaultdict
rows = json.load(open(sys.argv[1], encoding="utf8"))["per_sequence"]

def choose(w, strict):
    # w maps numeric ID to (tier, start, end). No labels.
    t = {i for i in w if w[i][0] == "T1"}
    cells = {i: set(range(s,e)) for i,(_,s,e) in w.items()}
    def cover(ids):
        return set().union(*(cells[i] for i in ids))
    old = cover(t)
    candidates = []
    for i in t:
        left = cover(t-{i})
        if strict and left != old:
            continue
        for j in w.keys()-t:
            delta = len(left | cells[j]) - len(old)
            if delta > 0:
                candidates.append((delta,-j,i))
    if not candidates:
        return t,t,0
    delta, neg_j, i = max(candidates)
    return t,(t-{i}) | {-neg_j},delta

for strict in (True,False):
    plans = [choose({int(c["candidate_id"][1:]): (c["tier"],c["start"],c["end"])
                     for c in r["candidates"]}, strict) for r in rows]
    swaps = added = lost = extra = 0
    groups = defaultdict(list)
    for r,(t,u,d) in zip(rows,plans):
        ranges = {int(c["candidate_id"][1:]): c["event_index_range"]
                  for c in r["candidates"]}
        def hits(ids):
            return {e for i in ids if ranges[i]
                    for e in range(ranges[i][0],ranges[i][1]+1)}
        a,b = hits(t),hits(u)
        assert len(t)==len(u)==r["k_fixed"] and len(a)==r["h0_hit_events"]
        swaps += int(t!=u)
        added += len(b-a)
        lost += len(a-b)
        extra += d
        groups[r["group_id"]].append((len(b)-len(a))/r["event_count"])
    print(strict, swaps, added, lost, extra, 100*mean(map(mean,groups.values())))
```

</details>

---
