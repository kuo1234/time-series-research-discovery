# Stage 7 第二次複審｜P4-A5 與 A8 候選重播

2026-12-15 · [第二份回覆](S7_REVIEW_RESPONSE_2_859d68d.md)（[73d276d](https://github.com/kuo1234/time-series-research-discovery/commit/73d276de769d6ffdca19d8f14a6999a038e3397c)） · [新增的 A.2](../S7_P4_REPLAY/REPLAY_REPORT.md)（[9692cf9](https://github.com/kuo1234/time-series-research-discovery/commit/9692cf90a61e7872d1de1ed01c78cafc2e18ff14)） · [上次複審](S7_REVIEW_FOLLOWUP_3d9ea80.md)

**建議照 [P4-A8](../../PREREG_S7_P4.md#L141-L151) 做完 A.1 與來源隔離重跑。保留原判定，EDB 繼續封存。** A5 與 A.2 公布的統計數字都能重現。最值得補的是一個免重訓對照。Vote 在選完專家後還會把分數轉成秩，這一步就能改變哪些異常進入候選清單。先把這兩個效果拆開，才知道該改選擇器還是候選產生方式。

接受[日誌更正](../../STAGE7_LOG.md#L292-L296)對 Exathlon 推定配對、PT 點 AP、P2 正式抽查及 5 條合成測試的限定。[Stage 11](../../../stage11/STAGE11_LOG.md) 的 #116 缺所需跨通道標註，開放構想受資料對應率限制。這兩項保留為證據不足。#117、#120 沿用各自的停止決定。本次未重算 Stage 11。

## 1. A.2 值得追的線索在分數轉換

[MSAD 輸出程式](../S7_P4_MSAD/run_msad.py#L169-L192)先把每個專家逐點轉秩，[Vote](../S7_P4_MSAD/msad_core.py#L313-L341)再輸出獲選專家的秩。[重播](../S7_P4_REPLAY/remote.py#L45-L100)讀取 B0 的原分數、ROUTE 的模型輸出及 Vote 的秩。對單一專家，這次的 VUS-PR 核對一致。但取 240 點平均時，先轉秩再平均可能改變窗的順序。

**直接對照**取出 Vote 恰好選 B0 的 91 條。兩邊使用同一專家，33 條的初始清單 H0 在忽略順序後依然不同，10 條命中的事件集合不同，Vote 端新增 44 件、流失 42 件。此子集由模型選擇決定，無法代表所有序列的轉秩效應。

另有兩個容易忽略的細節。

- Vote 的 `raw16` 讀到的已經是秩。平均池／峰池 × 末位／任一位共 2,344 個交換決策，與 `rank16` **逐一相同**，含不交換。B0 有 201 個決策不同，ROUTE 有 178 個。Vote 這兩欄只算一份證據。
- 同一偵測器內的交換確實固定窗數與聯集長度。跨偵測器時，ROUTE 和 Vote 有 323/586 條 H0 的聯集長度不同。另因 A.2 沿用 #111 補末窗，[原 Stage 7](../S7_P1/s7_p1.py#L1552-L1579) 只取規則格點，B0 與 ROUTE 各有 8 條的 H0 召回值與原報告不同。請分開標示兩種政策。

### 有改善訊號，但應先釐清改善來自哪裡

以下為事件召回差，單位為百分點。每條先除以該條事件總數，再組內平均、組等權。95% 區間用相同的組級抽樣計算。後兩列是本次事後比較。

| 對照 | 差值 [95% 區間] |
|---|---:|
| Vote，峰池、任一位、raw16 相對自己的 H0 | +2.224 [+.226, +4.375] |
| Vote，峰池減平均池，固定任一位、raw16 | +1.225 [+.181, +2.537] |
| ROUTE，同一個峰池減平均池對照 | −.722 [−1.744, −.027] |
| 上述提名效應的配對差，Vote 減 ROUTE | +1.946 [+.650, +3.513] |
| ROUTE H0 減 Vote H0，名義窗數相同 | +1.532 [−1.418, +4.531] |

第一列按原始件數看，15,629 件中原本命中 1,887 件，新增 187、流失 194，變成 1,880 件。**組等權召回改善與總命中減少可以同時成立。** 把序列依 Vote 選 B0 或其他專家分成兩批。計算每批貢獻時，另一批的召回差設為零，保留全部組別及原分母。兩批對 +2.224 的貢獻分別為 +1.170 與 +1.054。前者仍用 B0 就有改善，且比較的是換窗相對 Vote 自身 H0，不能把 +1.170 解釋為轉秩的單獨效應。

這些區間未校正多重比較。提名效應的配對差也包含輸入尺度、H0 和可用替換集合的差別。維持原報告「暫不統一更換策略」的建議。

### 52 件的範圍

依上次的單事件位置重建，三模型的 H0、池、合法交換與最終命中均符合存檔。Vote 的 H0 已中 4 件，僅來自 **2 個原組**，其中 UCR 234、235、236 同組。固定峰池、任一位、multi，Vote 另中 3 件且未流失，合計 7 件／5 組。ROUTE 的 32 件進池、15 件可合法換入，最後新增 0。後者值得查實際打分如何淘汰可行窗。不要在這 52 件上搜尋規則。

### 建議下一個 CPU 對照

凍結現有 OOF 專家選擇與 586 條名單。只需已存的六路逐點分數，無須重新擬合。先產生四份 H0 和決策檔並記錄 SHA，再對標籤。

| 選擇 | 原逐點分數 | 同序列逐點秩 |
|---|---|---|
| 一律 B0 | A，已存 B0 | B，補算 |
| 依既有 Vote 選擇 | C，補算獲選專家原分數 | D，已存 Vote |

1. 先看 H0。固定 #111 格點、補末窗、K、NMS 和同分規則。以 91 條選 B0 的序列作檢查，A 與 C、B 與 D 的窗應分別逐條相同。
2. 對同一尺度比較 C−A、D−B，量專家選擇的增量。對同一選擇比較 B−A、D−C，量轉秩效應。以 (D−B)−(C−A) 量兩者的交互作用。同時報實際聯集長度，跨格若不同就標成同 K 的政策比較。
3. 再把原定的平均／峰池、末位／任一位對照套回各格，同格保持聯集長度。報各自相對 H0 的召回、純正常窗率、正常段告警、新增與流失。若只有換尺度有增益，優先研究提名方式。若固定尺度後 Vote 仍有增量，再研究選擇器。這是額外診斷，不改 A8 判準，也不阻擋 B。

## 2. A5 的數字成立，論文主張需縮小

[正式表](../S7_RUN/S7_DECISION_FULL.md#L79-L101)的 8 項比較 × 全體、三層及去除 OPPORTUNITY 共 40 組 VUS-PR 差值、區間與樣本數全部重現。兩個候選池的 1,172 個 Vote 均為最高票之一，所選專家及 oracle 的 VUS-PR 和逐序列檔一致。若最高票相同，只有票數、沒有逐窗票序，無法獨立驗證最早出現者。

- **優越性未成立，等效性未驗證。** ROUTE − Vote 為 +.0166 [−.0084, +.0420]，ROUTE − MSAD-local 為 +.0472 [+.0216, +.0728]。[A5](../../PREREG_S7_P4.md#L113-L118)要求兩者同時過關。[程式](../S7_DECIDE/decide.py#L1047-L1063)回傳 `COMPARABLE_TO_MODEL_SELECTION` 符合規則。保留代碼，正文建議寫「ROUTE 優於這版 MSAD-local，對 MSAD-Vote 的差異仍不確定」。+.01 是優越性的點估計門檻，沒有預先指定等效界限。
- **ROUTE 整套流程勝過 OE。** 差值 +.0691 [+.0421, +.0959]。OE 平均六路逐點秩，ROUTE 還有 APP，使用[欄級 logit、權重混合與拼接](../S7_P4/p4_route.py#L70-L108)。若要歸因到學得的權重，可用相同 ROUTE checkpoint 的七路 logit 固定各 1/7，再走相同下游流程。這只測推論時權重的價值。
- **Vote 相對 B0 的改善值得保留。** 全體 +.0314 [+.0171, +.0467]，去除 OPPORTUNITY 後 +.0200 [+.0092, +.0314]。UCR 單層 +.0348 [−.0060, +.0749]。建議直接列數字。「最穩」需要先定義比較對象和穩定性的衡量方式。

### UCR 的問題出在哪一層

M 是同一 ROUTE checkpoint、同一組七路輸出，只把逐欄權重換成該序列的平均權重，與另訓的 SERIES 有別。以下是各模型完整計分後的配對差，點估計可相減，區間逐個重抽。

| 組等權 Δ VUS-PR | ROUTE − M | M − Vote | ROUTE − Vote |
|---|---:|---:|---:|
| 全體 286 組 | +.0681 | −.0515 | +.0166 |
| UCR 47 組 | −.0535 | −.0002 | −.0537 |
| TSB-MULTI 158 組 | +.0807 | −.0626 | +.0181 |

UCR 上 ROUTE − M 為 −.0535 [−.0891, −.0207]，47 組中有 32 組下降。M − Vote 僅 −.0002 [−.0420, +.0476]，但 M 有 30 組贏、16 組輸、1 組平，組別差值的絕對值平均達 .0749。平均接近零仍可能對不同序列做出很不同的判斷。TSB-MULTI 則是逐欄變動帶來增益，抵消了平均權重相對 Vote 的劣勢。這些層別只用來定位問題，不能把資料庫名稱或真實事件數當推論開關。

**A.1 建議**先在相同 float64 運算下驗證三項代數重建誤差 < 1e−9，另報與原始推論精度的端到端差距，核對第一項和完整式分別重現 M 和 ROUTE。再對 UCR 與 TSB-MULTI 分別看「完整 − 第一加第二」與「完整 − 第一加第三」，判斷拿掉當下分數交互項或權重偏移項會怎樣。保留四種版本的絕對分數，不加總非線性指標的邊際改善。

## 3. B 的開跑檢查與舊預測敏感度

移除 OPPORTUNITY 後有 559 條、260 個舊組。沿用[來源稽核](../S7_SOURCE_AUDIT/SOURCE_AUDIT.json)的 SMD+Ex 合併與代表 ID，得到 226 組，其中 5 組橫跨舊外折。沿用[舊雜湊](../S7_P1/s7_p1.py#L1780-L1782)試排會有 48 條換折，五折依序為 109/51、156/42、117/48、115/41、62/44（條／組）。這是依既有稽核做的預檢值，實際採不同 ID 時應重新核對並凍結。

**以下只改計分權重，所有選擇與訓練仍在舊折。** 新增比較使用 A5 的相同 bootstrap 種子。K15 是[既有的長度最近鄰](../S7_P4/routing_headroom.py#L178-L195)，沿用原順序與折重建。LEN 是原定的深度 2 長度樹。

| Δ VUS-PR | 全體 286 組 | 去 OPPORTUNITY 再合併，226 組 |
|---|---:|---:|
| ROUTE − P2 | +.0403 [+.0253, +.0559] | +.0276 [+.0145, +.0415] |
| ROUTE − SERIES | +.0336 [+.0171, +.0504] | +.0238 [+.0062, +.0405] |
| ROUTE − Vote | +.0166 [−.0084, +.0420] | −.0065 [−.0317, +.0171] |
| ROUTE − LEN | +.0230 [−.0017, +.0471] | +.0038 [−.0209, +.0268] |
| Vote − B0 | +.0314 [+.0171, +.0467] | +.0162 [+.0053, +.0275] |
| Vote − LEN | +.0064 [−.0073, +.0200] | +.0103 [−.0031, +.0232] |
| Vote − K15 | −.0139 [−.0277, −.0014] | −.0039 [−.0152, +.0064] |

[K15 曾與多種設定一起探索](../S7_P4/ROUTING_HEADROOM_ANALYSIS.md#L85-L98)，長度也可能辨識來源。只作壓力測試，不把 K15 升格為勝者。B 優先照原表重跑，可用已存結果追加同折 Vote − LEN 的配對差。

空跑時應確認新入口確實傳遞凍結名單。舊版 [P4](../S7_P4/run_p4_unattended.py#L128-L139) 與 [MSAD](../S7_P4_MSAD/run_msad.py#L47-L55) 都讀 `groups_v1` 並檢查原始筆數。[P4 與 P2 交叉核對](../S7_P4/p4_route.py#L151-L159)只接受 B0／T7。若新 Phase 1 選出其他組合，就依新收據核對實際專家輸入，不能回填舊選擇或跳過檢查。內外折隔離要涵蓋 MSAD 早停集、標準化與 Phase 1 選擇，檢查排除家族沒有透過快取或名單重新進入。這是舊入口的相容性提醒，尚無 B 完成結果可供審查。

## 4. 核對範圍與重現

只讀已提交的 DEV 資料，沒有操作訓練、讀取 EDB、重跑官方逐點評分或變動預註冊。依 [A.2 逐條紀錄](../S7_P4_REPLAY/REPLAY.json)核對兩份輸入檔 SHA、三模型各 586 條的合法交換清單與 36,918 份方案的 K 和聯集長度。重算 3 × (21 個方案 + 40 個差值) × 9 項指標，共 1,647 組摘要及區間。52 件另從 ID 及 manifest 還原位置。其他事件採存檔索引，不能據此驗證原始標籤、逐點輸出或決策實際寫入時間。

<details>
<summary>可重算程式，於 9692cf9 的倉庫根目錄用 Python 3、NumPy、pandas 執行</summary>

組別排序後配對重抽 10,000 次，A5 與舊折計分敏感度用 202712140105，A.2 用 202712151145。以下只讀取倉庫檔案。區間以目前這批 OOF 預測為條件，未包含重新訓練造成的變動。

```python
from pathlib import Path
import hashlib, json, math
import numpy as np
import pandas as pd

# 1. Reconcile the two exports and the six- and seven-expert vote receipts.
base = Path("research/core_synthesis_2026_12_02")
a = base / "stage7/agents"
r = a / "S7_RUN"
p = r / "phase1_formal"
m = r / "phase4_msad_formal"
def read(f):
    return pd.read_csv(f, float_precision="round_trip")
def js(f):
    return json.loads(f.read_bytes())
d = js(r/"S7_DECISION_FULL.json")["p4_a5"]
ms = js(m/"results.json")
e = js(r/"phase4_formal/s7_p4_oof_evaluation.json")
pt = js(r/"phase4_pt_formal/s7_p4_pt_oof_evaluation.json")
src = js(a/"S7_SOURCE_AUDIT/SOURCE_AUDIT.json")
x = read(p/"s7_a4_oof.csv").set_index("id", verify_integrity=True)
m0 = read(m/"per_series.csv").set_index("id",verify_integrity=True)
assert len(x)==586 and set(x.index)==set(m0.index)
dev = read(base/"stage4/data_manifests/dev_series_v1.csv").set_index("id")
x = x.join(dev[["family","T"]])
for c in ["group_id","fold","stratum","family"]:
    assert x[c].equals(m0.loc[x.index,c])
for name,rows in ms["per_id_metrics"].items():
    z = pd.DataFrame(rows).T.loc[x.index]
    for k in z:
        np.testing.assert_array_equal(z[k], m0.loc[x.index,name+"__"+k])
def vus(table):
    return pd.DataFrame(table).T.loc[x.index,"VUS-PR"]
for tbl in [ms["per_id_metrics"], e["per_id_metrics"], pt["per_id_metrics"]]:
    for name,rows in tbl.items():
        if name in x:
            np.testing.assert_allclose(x[name],vus(rows),rtol=0,atol=1e-12)
        x[name] = vus(rows)
x["M"] = vus(e["mean_gate_control"]["per_id_metrics"])
R,V,L,S = "P4-ROUTE","MSAD-Vote","P4-LEN","P4-SERIES"
experts = ["B0","R1a","R1b-x30","R1b-k3","R2","T7"]
sc = read(p/"s7_a4_single_components.csv")
u = sc.pivot(index="id",columns="component",values="component_VUS-PR")
x = x.join(u[experts[1:]])
for pool,names in [("MSAD",experts),("MSAD+PT",experts+["PT"])]:
    sel = ms["selections"][pool]
    idx = np.array([sel[i]["vote"] for i in x.index])
    votes = np.array([sel[i]["votes"] for i in x.index])
    ix = np.arange(len(x))
    assert np.array_equal(votes.sum(1),(x["T"]+127)//128)
    assert np.array_equal(votes[ix,idx],votes.max(1))
    np.testing.assert_allclose(x[pool+"-Vote"],x[names].values[ix,idx],atol=1e-9,rtol=0)
    np.testing.assert_allclose(x[names].max(axis=1),vus(ms["upper_bound_only"][pool]["per_id"]),atol=1e-9,rtol=0)
    x[pool] = np.array(names)[idx]
x["len_choice"] = pd.Series(e["length_choices"])
assert np.allclose(x[L],[x.at[i,c] for i,c in x.len_choice.items()])

# 2. Paired group bootstrap with the A5 seed. No refitting.
weights = {}
def pair(y,left,right,g="group_id"):
    z = (y[left]-y[right]).groupby(y[g],sort=True).mean().values
    n = len(z)
    if n not in weights:
        ids = np.random.default_rng(202712140105).integers(n,size=(10000,n))
        w = np.zeros((10000,n))
        np.add.at(w,(np.arange(10000)[:,None],ids),1/n)
        weights[n] = w
    return np.r_[z.mean(),np.quantile(weights[n]@z,[.025,.975])]
no = x[x.family!="OPPORTUNITY"].copy()
assert len(d["comparisons"]) == 8
for k,rec in d["comparisons"].items():
    assert len(rec["strata"]) == 3
    a1,a2 = k.split(" − ")
    for y,out in [(x,rec["overall"]),(no,d["sensitivity"][k])]+[
        (x[x.stratum==s],z) for s,z in rec["strata"].items()]:
        assert (len(y),y.group_id.nunique())==(out["n_series"],out["n_groups"])
        np.testing.assert_allclose(pair(y,a1,a2),[out[t] for t in ("delta","lo","hi")],rtol=0,atol=1e-12)
print("A5 verified")

# 3. Stress test the old predictions. The hypothetical hash never enters training.
merge = src["results"]["SMD+Ex"]["merged"]
no["g2"] = no.group_id.replace({k:j for j,ks in merge.items() for k in ks})
def fold(g):
    return int(hashlib.sha256((g+"|S7|20261209").encode()).hexdigest()[:8],16)%5+1
assert (x.fold==x.group_id.map(fold)).all()
no["f2"] = no.g2.map(fold)
print(no.groupby("f2").g2.agg(["size","nunique"]), (no.f2!=no.fold).sum())


# Reproduce the previously reported length-only kNN using the original OOF order.
order = experts[1:]+["B0"]
q = x[order].sub(x.B0,axis=0).values
t = np.log(x["T"].to_numpy(float))
for f in range(1,6):
    b = x.fold!=f
    z = (t-t[b].mean())/t[b].std()
    ix = np.argsort((z[~b,None]-z[b])**2,axis=1,kind="stable")[:,:15]
    w = (1/x[b].groupby("group_id").fold.transform("size")).values[ix]
    pick = (q[b][ix]*w[:,:,None]).sum(1).argmax(1)
    x.loc[~b,"K15"] = x.loc[~b,order].values[np.arange(len(pick)),pick]
no["K15"]=x["K15"]

# 4. Check both A.2 files, the budget and every admissible candidate.
root=a/"S7_P4_REPLAY"
data=js(root/"REPLAY.json")
D={}
for filename in ["decisions.jsonl","gate.jsonl"]:
    assert hashlib.sha256((root/filename).read_bytes()).hexdigest()==data["sha256"][filename]
for rec in map(json.loads,(root/"decisions.jsonl").read_bytes().splitlines()):
    D[rec["model"],rec["series"]]=rec
assert len(D)==1758 and data["groups"]==x.group_id.to_dict()
models=data["models"]
def width(h):
    a=sorted(h)
    return 240+sum(min(240,s-t) for t,s in zip(a,a[1:]))
def ci(y,g=x.group_id):
    v=y.groupby(g).mean().values
    n=len(v)
    rng=np.random.default_rng(202712151145)
    return np.r_[v.mean(),np.quantile(v[rng.integers(n,size=(10000,n))].mean(1),[.025,.975])]
def val(m,key="H0",field=0):
    def num(t):
        b,c,d,f,tp,fp=t["outcomes"][key]
        return [len(t["baseline"])+len(b)-len(c), d,f,tp,fp][field]/t[["n","normal","k","positive","negative"][field]]
    return pd.Series({i:100*num(t) for i,t in models[m]["rows"].items()})
def counts(m,k):
    return list(models[m]["arms"][k]["counts"].values())
ids=x.index[x.MSAD=="B0"]

gates={t["series"]:t for t in map(json.loads,(root/"gate.jsonl").read_bytes().splitlines())}
assert len(gates)==589
N=0
for (m,i),row in D.items():
    t=models[m]["rows"][i]
    h=row["h"]
    T=int(x.at[i,"T"])
    n=math.ceil((T-240)/60)+1
    assert T==row["T"] and t["n"]==dev.at[i,"event_count"] and t["positive"]==dev.at[i,"event_points"]
    assert t["k"]==len(h)==math.ceil(0.01*n)
    if m=="B0":
        assert gates[i]["pools"]["old"]==row["pools"]["avg"] and h==gates[i]["plans"]["H0"]
    for src,pool in row["pools"].items():
        assert pool[:len(h)]==h and len(pool)==math.ceil(n*0.05)
        assert all(0<=s<=T-240 and (s%60==0 or s==T-240) for s in pool)
        assert all(b-a>=120 for a,b in zip(sorted(pool),sorted(pool)[1:]))
        # At spacing >= 120 no point is in three windows. Compare pairwise overlaps.
        gaps=np.maximum(0,240-np.abs(np.subtract.outer(h,h))).sum(1)-240
        add=np.maximum(0,240-np.abs(np.subtract.outer(pool[len(h):],h)))
        ok=(add.sum(1)[:,None]-add)==gaps
        for scope in ["last","any"]:
            legal=np.array(pool[len(h):])[ok.any(1) if scope=="any" else ok[:,-1]].tolist()
            assert legal==row["legal"][src+"."+scope]
    assert len(t["outcomes"])==21
    for key,(g,l,d,w,tp,fp) in t["outcomes"].items():
        y=h.copy()
        if key!="H0":
            choice=row["swaps"][key]
            if choice is not None:
                j,s=choice
                assert s in row["legal"][key.rsplit(".",1)[0]] and (".last." not in key or j==len(h)-1)
                y[j]=s
            else:
                assert (g,l,d,w,tp,fp)==tuple(t["outcomes"]["H0"])
            assert set(g)<=set(t["funnel"][key.rsplit(".",1)[0]][1])
        assert set(l)<=set(t["baseline"]) and set(g).isdisjoint(t["baseline"])
        assert len(set(y))==len(h) and width(y)==width(h)==tp+fp
        if m=="B0" and key.startswith("avg.last."):
            assert y==gates[i]["plans"][key.replace("avg.","old.")]
        N+=1
print("width",N)

# 5. Reconstruct the nine fields for all arm levels and within-model contrasts.
b=np.random.default_rng(202712151145).integers(286,size=(10000,286))
mat=np.array([np.bincount(z,minlength=286) for z in b])/286
def calc(v):
    return np.stack([v.mean(0),*np.quantile(mat@v,[.025,.975],axis=0)],1)
N=0

for m,rec in models.items():
    outgroups={}
    for k,ref in rec["arms"].items():
        data1=[]
        for i in x.index:
            t=rec["rows"][i]
            g,l,d,w,tp,fp=t["outcomes"][k]
            y,z=t["funnel"].get(k.rsplit(".",1)[0],([],[]))
            data1.append([len(g),len(l),len(t["baseline"])+len(g)-len(l),d,w,len(y),len(z),tp,fp])
        assert np.array_equal(np.array(data1).sum(0),list(ref["counts"].values()))
        den=np.array([[t["n"]]*3+[t["normal"],t["k"],t["n"],t["n"],t["positive"],t["negative"]] for t in [rec["rows"][i] for i in x.index]])
        means=pd.DataFrame(100*np.array(data1)/den,index=x.index).groupby(x.group_id).mean().values
        np.testing.assert_allclose(calc(means),list(ref["percent"].values()),rtol=0,atol=1e-10)
        outgroups[k]=means
        N+=9
    for k,pairs in rec["paired_pp"].items():
        l,r1=k.split(" - ")
        delta=outgroups[l]-outgroups[r1]
        np.testing.assert_allclose(calc(delta),list(pairs.values()),rtol=0,atol=1e-10)

        N+=9
print("all summaries",N)


# 6. Extra paired diagnostics, including the contribution on IDs selecting B0.
def show(y,g="group_id"):
    for l,r0 in [(R,V),(R,"M"),("M",V),(R,"P2"),(R,S),(R,L),(V,"B0"),(V,L),(V,"K15"),(R,"K15"),("K15","B0")]:
        print(len(y),y[g].nunique(),l,r0,pair(y,l,r0,g))
for y in (x,x[x.stratum=="UCR"],x[x.stratum=="TSB-MULTI"],no):
    show(y)
show(no,"g2")
u=x[x.stratum=="UCR"].groupby("group_id")[[R,"M",V]].mean()
for v in (u[R]-u["M"],u["M"]-u[V]):
    print((v>0).sum(),(v==0).sum(),(v<0).sum(),v.abs().mean())
print("mixed folds", no.groupby("g2").fold.nunique().gt(1).sum())
for m in models:
    print(m,"different swaps",sum(t["swaps"][k]!=t["swaps"][k.replace(".raw16",".rank16")]
          for (model,i),t in D.items() if model==m for k in t["swaps"] if k.endswith(".raw16")))
    print(m,"different H0",sum(abs(len(t["baseline"])/t["n"]-e["candidate_budget_p1"][m]["per_series"][i]["event_recall_p1"])>1e-9
          for i,t in models[m]["rows"].items()) if m!=V else None)
def h(m,i):
    return set(models[m]["rows"][i]["baseline"])
print("B0 control",len(ids),sum(set(D[V,i]["h"])!=set(D["B0",i]["h"]) for i in ids),
      sum(h(V,i)!=h("B0",i) for i in ids),sum(len(h(V,i)-h("B0",i)) for i in ids),
      sum(len(h("B0",i)-h(V,i)) for i in ids))
print("different coverage",sum(width(D[V,i]["h"])!=width(D[R,i]["h"]) for i in x.index))
k="peak.any.raw16"
gain=val(V,k)-val(V)
print("Vote",counts(V,k),ci(gain),ci(gain.where(x.MSAD.eq("B0"),0)),ci(gain.where(x.MSAD.ne("B0"),0)))
print("DID",ci((val(V,k)-val(V,"avg.any.raw16"))-(val(R,k)-val(R,"avg.any.raw16"))))
print("H0",ci(val(R)-val(V)))
print("all events",sum(t["n"] for t in models[V]["rows"].values()))
print("Vote H0 groups",x.loc[[i for i in data["miss52"] if h(V,i)],["MSAD","group_id"]])
for m in models:
    for k in ["peak.any.multi","peak.any.raw16"]:
        wins=[i for i in data["miss52"] if models[m]["rows"][i]["outcomes"][k][0]]
        old=[i for i in data["miss52"] if h(m,i)]
        print(m,k,models[m]["trace52"][k],x.loc[old,"group_id"].nunique(),x.loc[old+wins,"group_id"].nunique())


# 7. Reconstruct single events only on the previously identified list.
assert len(set(data["miss52"]))==52
for i in data["miss52"]:
    assert dev.at[i,"event_count"]==1
    b=int(i.split("_")[-2 if i.startswith("UCR2021::") else -1])
    end=b+int(dev.at[i,"event_points"])
    def hit(ss):
        return any(s<end and s+240>b for s in ss)
    for m in models:
        rec=D[m,i]
        t=models[m]["rows"][i]
        assert hit(rec["h"])==bool(h(m,i))
        for key,sw in rec["swaps"].items():
            y=rec["h"].copy()
            if sw:y[sw[0]]=sw[1]
            g,l=t["outcomes"][key][:2]
            assert hit(y)==bool((h(m,i)|set(g))-set(l))
            z=key.rsplit(".",1)[0]
            for pts,truth in zip([rec["pools"][z.split(".")[0]],rec["legal"][z]],t["funnel"][z]):
                assert (hit(pts) and not hit(rec["h"]))==bool(truth)
print("52 confirmed")
```

</details>
