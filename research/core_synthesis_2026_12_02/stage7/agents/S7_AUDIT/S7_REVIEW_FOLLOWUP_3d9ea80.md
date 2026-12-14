# Stage 7 複審｜來源隔離、局部權重與 52 件共同漏報

2026-12-15 · [受審回覆](S7_REVIEW_RESPONSE_a63476b.md) · [版本 3d9ea80](https://github.com/kuo1234/time-series-research-discovery/commit/3d9ea80785b1b675314aa579a3437a74b8310b87) · [上次審查](S7_P2_P3_P4_INDEPENDENT_REVIEW_55bf91a.md) · [#115](https://github.com/kuo1234/time-series-research-discovery/issues/115) · [#111](https://github.com/kuo1234/time-series-research-discovery/issues/111)

**建議核准一次來源隔離的重跑，先凍結分組，再投入訓練。** 保留原版 P4 的 DEV 判定，PT 暫不併入。舊折上有局部權重與訊號時間對應的證據，但未證實換設備後仍勝過 B0 和 LEN。EDB 繼續封存。這次只重算已提交的 DEV 結果和候選清單，沒有開訓、改判準或讀取任何外部驗證訊號。MSAD／OE 以受審版本為準，尚未納入。

## 1. 回覆 §7 的決策

| 問題 | 建議與理由 |
|---|---|
| 要不要重切重訓 | 要。先建立可追溯的來源表，保留既有連結並取傳遞閉包。SMD 依同機器合併不同裁切。Exathlon 依高可信 trace 合併，註明推定。OPPORTUNITY 若無受試者對照，建議先從新主分析的訓練、選擇和測試一起排除，另做代理分組敏感度。檢查每一個內外折來源交集為零，先凍結再計分。 |
| 哪些臂重跑 | 若保留 P4 − P2 為主張，必須重做 Phase 1 折內選擇、P2、ROUTE、SERIES 與 LEN，沿用相同配方和種子。B0 等完全不依賴分折的輸出可先核對再重用。若要比較 MSAD 也要同折重擬合。P3、PT 暫緩。固定 OOF 重加權無法代替這一步。 |
| 要不要另開 UCR 方法 | 先不開。先把權重與分數的交互作用拆開，再決定是否值得學習向序列平均收縮的規則。不能拿資料庫名稱、真實事件數或事件長度當推論開關。 |
| 要找多少新來源 | [3W／CARE 稽核](../S7_3W_AUDIT/DATA_ELIGIBILITY_REPORT.md)的資格結論合理。150 是特定比較的量級，並非所有比較的下限。依原 286 組的配對差標準差、雙側 α=.05、真差 +.03、80% 檢定力，常態近似對 P2 約需 152 組，對 B0 約 444 組，對 LEN 約 384 組。這是分別對零差的試算，未含校正、退化守衛及來源內相關。重切後應依預定主對比重新規劃。 |
| 漏報重播 | 建議在新訓練前先完成既有 OOF 的 CPU 診斷。本文已把 PT 和 Stage 8 既有 B0 窗口接到原 52 件。P4 自己的逐窗提名與交換仍待重播。 |

## 2. 事後排除三個來源家族，局部效果還剩多少

依 [來源稽核](../S7_SOURCE_AUDIT/SOURCE_AUDIT_REPORT.md)，SMD 證據是原始標籤唯一對齊，Exathlon 為邊界近似配對，OPPORTUNITY 只有代理。建議回覆 §7 避免把 Exathlon 寫成已有官方映射。以同一批預測重算，三階段合併共 21 個比較的差值與區間均重現。

我另從計分排除所有含 SMD、Exathlon、OPPORTUNITY 任一成員的原組。共去掉 90 條指定家族及 8 條同組資料，剩 488 條、215 組。沿用 A7 的 seed 202712142355、10,000 次配對組級 bootstrap。以下為 ROUTE 減各對照的 VUS-PR。此切片是事後敏感度，模型訓練仍用原折，也可能看過這些家族。

| 對照 | Δ [95% 區間] |
|---|---:|
| P2 | +.0278 [+.0142, +.0419] |
| SERIES | +.0225 [+.0042, +.0400] |
| B0 | +.0106 [−.0136, +.0337] |
| LEN | +.0053 [−.0195, +.0288] |
| M，同一模型平均權重 | +.0382 [+.0166, +.0604] |
| SHIFT-half | +.1737 [+.1387, +.2112] |
| SHIFT-rand | +.1834 [+.1495, +.2196] |

**打亂會變差，與逐欄能勝過平均，是兩個不同問題。** 同樣排除後，TSB-SINGLE 的 124 條／81 組對 SHIFT-half 有 +.1749，但對 M 僅 +.0032 [−.0231, +.0314]。TSB-MULTI 對 M 為 +.0873 [+.0552, +.1208]，UCR 為 −.0546 [−.0898, −.0215]。這些是不同切片，沒有做正式交互作用檢定。UCR 的兩種平移結果都跨零，無法據此判定已找到錯位原因。

[局部對應檢查](../S7_P4_DIAG/LOCAL_ALIGNMENT_REPORT.md)的 586 個位移設定、36 組比較與 126 個變異彙總均可重算。原本全體 ROUTE − SHIFT-half = +.25295，可拆成 ROUTE − M 的 +.06811，以及 M − SHIFT-half 的 +.18483。後一項是錯配代價。12,306 列權重矩均符合公式，變異量無法單獨衡量專家貢獻。

**建議下一個免重訓診斷。** 對每折、每種子、每條序列，令 $w_t$ 為七路權重、$x_t$ 為七路未混合 logit，橫線為所有窗與欄的均值。原混合可精確拆成

$$
w_t^\top x_t =
\bar w^\top x_t +
(w_t-\bar w)^\top\bar x +
(w_t-\bar w)^\top(x_t-\bar x).
$$

先核對三項和重建原分數，再將第一項、第一加第二、第一加第三、完整式各自送進原 sigmoid、拼接及種子平均。第二項量出權重變動與各專家平均分數差的作用，第三項量出與當下偏離均值的交互作用。若改善來自第三項，再做專家與位置配對的診斷。這個拆解仍不能單獨證實「選對專家」。非線性評分後，不能把各項 VUS-PR 改善直接相加。

## 3. PT 命中了哪一批

[PT 結果](../S7_RUN/phase4_pt_formal/s7_p4_pt_oof_evaluation.json)的五個對照、三個指標、五種範圍共 75 組點估計與區間均重現。維持 `P4_NO_GAIN`。建議回覆 §6 將「點殘差本身沒有額外貢獻」限定於整體 VUS-PR。以相同 checkpoint 關掉點殘差後，兩者之差如下。

| ROUTE+PT − PT-column-only | 全部 586 條 | 事件長度中位數為 1 的 63 條 |
|---|---:|---:|
| VUS-PR | −.0009 [−.0055, +.0035] | +.0273 [+.0138, +.0450] |
| 點 AP | +.0254 [+.0146, +.0375] | +.1562 [+.1094, +.2086] |
| 1% 候選事件召回，逐條升／降／平 | 0／1／585 | 0／1／62 |

中位數為 1 是 [A2 已列的次要子集](../../PREREG_S7_P4.md#L70-L75)，不等於每條恰好只有一個異常點。多事件召回打平也不保證事件相同。[PT 殘差](../S7_P4/p4_pt.py#L57-L75)在每個 16 點欄內扣掉均值，候選卻以 [240 點均值排序](../S7_P1/s7_p1.py#L1552-L1579)。完整欄等權加總時會抵消，跨窗拼接、60 點步長與邊界使抵消不一定完全。這是值得核對的機制，並未證明所有失敗皆由平均造成。

延續上次的 335 條單事件資料，跨庫 raw SHA 相同時保留 UCR 側。用 B0、P1、P2、APP、gate-only、P3-RANK、P3-PATH、ROUTE、SERIES 九個方法的已選窗定義原本的命中。因為每條剛好一件，逐序列召回可判別同一事件的得失。

| 原分群 | 件數 | ROUTE+PT 命中 |
|---|---:|---:|
| ROUTE 已命中 | 257 | 250 |
| ROUTE 未中，但其餘八法有命中 | 26 | 7 |
| 九法皆未中 | 52 | **0** |

新增 7、流失 7。兩者的事件長度都沒有 1 點。組等權召回差 +0.95 個百分點，95% 區間 [−1.21, +3.67]。在這 335 條上，PT-column-only 與 ROUTE+PT 的事件命中逐條相同。這些結論限固定名義 1% 候選窗，不能延伸成 PT 對所有任務無效。

## 4. 52 件共同漏報中，只有 9 件能靠原末位規則挽回

52 件來自 24 個原組，其中 49 件為 UCR，3 件為 YAHOO。只有 12 件是單點。用 [Stage 8 A7](../../../stage8/agents/S8_DIRA/A7/DIRA_A7_REPORT.md) 已存的 **B0** 5% 池，對照 [A5](../../../stage8/agents/S8_DIRA/DIRA_A5_REPORT.md) 的相同清單。兩檔在這 52 件的池和 H0 完全一致。Stage 8 補末窗，Stage 7 不補。335 條中 1 條 K 不同，但 335 條的 B0／H0 事件命中一致，這 52 條的 K 全同。此分析只描述 B0 池，不代表 P4 池。

| 互斥分類 | 件數 | 意義 |
|---|---:|---|
| 5% 池裡沒有命中窗 | 26 | 只重排池內視窗無法挽回 |
| 池裡有，但任何相同 K、相同覆蓋點數的組合都無法命中 | 5 | 重新檢查提名與重疊結構 |
| 至少要換 3 窗 | 1 | 多換的額外空間小 |
| 至少要換 2 窗 | 4 | 同上 |
| 單換可行，但必須動到非末位 | 7 | 可以先研究如何選出可替換窗 |
| 原本末位單換已有可行解 | 9 | 原規則仍有排序空間 |

上表是事後看標籤的可行上限。用現成策略，multi 與 s16 各救回 2 件、同屬一組。raw16 與 rank16 同意才換救回 3 件、來自兩組。不能用這批特選漏報估計新策略的淨收益。例子是 UCR 051，B0 點 AP = 1，但舊 5% 池的 10 個窗都沒碰到該事件。至少有個案在點排序後丟失了證據。

**下一個 CPU 實驗先做兩個對照。** 第一，固定原池、K、聯集長度及打分函式，單獨比較只許換末位與任一位置可換。第二，固定交換規則，比較平均提名與局部峰提名，先量進池，再量是否有合法交換，最後量實際選中。沿用 #111 已有對照，先在 B0 重現，再用每個偵測器自己的 H0 與候選池重播。所有序列先產生決策再對標籤，報新增、流失、事件覆蓋與正常區段告警；特別追蹤 52 件但不據此挑參數。實際推論不得用下列診斷程式讀到的事件位置。

## 5. 證據範圍與重現

接受日誌對 A6 的更正。[小項目證據](../S7_AUDIT_FOLLOWUP/README.md)支持正式 P2 的 **19 條抽查、190 個值** 一致。原規格的選位實為 18 條，12 條是計分前另外定的子集。P4 換標籤及改 targets 前後比較是 **5 條合成序列、1 epoch、3 種子**，未驗證 586 條正式訓練的參數不變。這與同機跨折是不同問題。

本次只從已存指標、權重矩及窗口重算，未讀原始訊號、逐點模型檔或重新執行官方評估。§2 的排除、§3 的事件交叉表、§4 的可行性均屬已曝光 DEV 的事後分析。下列程式在受審版本的倉庫根目錄執行，重現 §3 事件交叉與 §4 核心計數。事件起點依單事件 ID 中的欄位及 manifest 長度還原，對 335 條的五種已存選法共 1,675 格命中核對一致。起點整體 ±1 點重算，52 件的進池與最少換窗數不變。

<details>
<summary>單事件與候選可行性重算程式（Python 3，僅標準庫）</summary>

池內起點間距至少 120，窗長 240，只有排序後的相鄰池窗可能重疊。動態規劃依序處理候選，保留每個已選窗數、重疊點數、前一窗是否選入、是否命中狀態的最少新增窗數。對 300 組小型隨機案例另以窮舉核對一致。

```python
import csv, json, math
from collections import Counter
from pathlib import Path

base = Path("research/core_synthesis_2026_12_02")
run = base / "stage7/agents/S7_RUN"
di = base / "stage8/agents/S8_DIRA"

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

with (base / "stage4/data_manifests/dev_series_v1.csv").open(encoding="utf-8") as f:
    dev = {r["id"]: r for r in csv.DictReader(f)}
p2, p3, p4 = [read(run / f"phase{j}_formal/s7_p{j}_oof_evaluation.json") for j in (2,3,4)]
pt = read(run / "phase4_pt_formal/s7_p4_pt_oof_evaluation.json")
out = {}
for obj in [p2["candidate_budget_p1"], p3["candidate_budget_p1_percent"],
            p4["candidate_budget_p1"], pt["candidate_budget_p1"]]:
    for m, val in obj.items():
        scores = {i: r["event_recall_p1"] for i,r in val["per_series"].items()}
        assert out.setdefault(m, scores) == scores
r, t, c = "P4-ROUTE", "P4-ROUTE+PT", "PT-column-only"
old = [r,"B0","P1","P2","APP","gate-only","P3-RANK","P3-PATH","P4-SERIES"]
ids = [i for i in out[r] if int(dev[i]["event_count"]) == 1]
unique = {dev[i]["sha256"]: i for i in sorted(ids, key=lambda i:i.startswith("UCR2021::"))}
ids = list(unique.values())
assert len(ids) == 335 and all(out[m][i] in (0,1) for i in ids for m in old+[t,c])
miss = [i for i in ids if not any(out[m][i] for m in old)]
print("all missed, PT hits there, PT vs R gains, losses, PT vs C changes",
      len(miss), sum(out[t][i] for i in miss), sum(out[t][i]>out[r][i] for i in ids),
      sum(out[t][i]<out[r][i] for i in ids), sum(out[t][i]!=out[c][i] for i in ids))

d7 = {z["series"]: z for z in read(di / "A7/DIRA_A7_REPORT.json")["rows"]}
d5 = {z["series"]: z for z in read(di / "DIRA_A5_REPORT.json")["rows"] if z["cohort"]=="S7diff"}
def length(pts):
    z = sorted(pts)
    return 240 + sum(min(240,b-a) for a,b in zip(z,z[1:]))
def hits(pts,b,e):
    return any(s<e and s+240>b for s in pts)
def interval(i):
    b = int(i.split("_")[-2 if i.startswith("UCR2021::") else -1])
    return b, b+int(dev[i]["event_points"])

# A sorted pool with gaps >=120 can overlap only with its immediate neighbor.
# DP state = chosen count, overlap, previous selected, event hit.
def fewest(pool,h,b,e):
    pool = sorted(pool)
    assert all(q-p>=120 for p,q in zip(pool,pool[1:]))
    k, target = len(h), 240*len(h)-length(h)
    states = {(0,0,False,False):0}
    for j,p in enumerate(pool):
        gapcost = max(0,240-p+pool[j-1]) if j else 0
        touch = hits([p],b,e)
        new = {}
        for (n,d,last,seen),cost in states.items():
            if n+len(pool)-j-1 >= k:
                key = (n,d,False,seen)
                new[key] = min(cost,new.get(key,math.inf))
            dd = d + (gapcost if last else 0)
            if n<k and dd<=target:
                key = (n+1,dd,True,seen or touch)
                new[key] = min(cost+(p not in h),new.get(key,math.inf))
        states = new
    return min(states.get((k,target,z,True),math.inf) for z in (True,False))

counts = Counter()
for i in ids:
    b,e = interval(i)
    row = d7[i]
    h,pool = row["plans"]["H0"],row["pools"]["old"]
    assert int(bool(row["H0_hits"])) == out["B0"][i]
    for key,plan in row["plans"].items():
        a = row["outcomes"][key]
        assert hits(plan,b,e)==bool((set(row["H0_hits"])|set(a["gained"]))-set(a["lost"]))
    if i not in miss:
        continue
    assert h==pool[:len(h)] and len(h)==math.ceil(((row["T"]-240)//60+1)/100)
    assert pool==d5[i]["pools"]["old"] and h==d5[i]["plans"]["H0"]
    if not hits(pool,b,e):
        counts["absent"] += 1
        continue
    end = any(hits([p],b,e) and length(h[:-1]+[p])==length(h) for p in pool[len(h):])
    assert end==bool(row["outcomes"]["old.last.multi"]["oracle"])
    counts["last"] += end
    counts["min",fewest(pool,h,b,e)] += 1
    raw,rank = [d5[i]["plans"]["old.last."+m] for m in ("raw16","rank16")]
    counts["agreement"] += int(raw==rank and hits(raw,b,e))
    counts["multi"] += hits(row["plans"]["old.last.multi"],b,e)
print(counts)
```

</details>
