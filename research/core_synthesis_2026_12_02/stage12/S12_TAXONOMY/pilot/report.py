"""Run locally from the pilot directory."""
import csv, json, math
from pathlib import Path
from freeze import digest

rows=list(csv.DictReader(open('events.csv')))
toy=json.load(open('toy.json'))
official=json.load(open('../../S12_PERIOD/FIX240.json'))
assert len(rows)==11 and toy['PHASE']>max(toy['B0'],toy['RAND'])
assert digest('pilot_classes.csv')==Path('pilot_classes.sha256').read_text().split()[0]
for r in rows:
    base=official[r['id']]
    assert float(r['B0_hit'])==base['recall']
    for m in ('VUS','AUC'):
        assert math.isclose(float(r['B0_'+m]),base[m+'-PR'],abs_tol=1e-8)


def result(r,arm):
    v,a,h,p=[float(r[arm+'_'+k]) for k in ('VUS','AUC','hit','pct')]
    return f"{v:.5g} / {a:.5g} / **{'中' if h else '漏'}** / {p:.2f}"


def count(group,arm):
    return sum(int(r[arm+'_hit']) for r in group)


def pair(group):
    return '、'.join(f'{k} {count(group,k)}/{len(group)}' for k in ('PHASE','RAND'))


miss=[r for r in rows if r['hit']=='0']
hit=[r for r in rows if r['hit']=='1']
strict=[r for r in miss if r['supplement']=='0']
supp=[r for r in miss if r['supplement']=='1']
assert [len(g) for g in (strict,supp,hit)]==[4,4,3]
lines=[f"""# S12 小型試驗：限制參考窗相位能否救回漏報？

【事實】8 件 B0 漏報中救回：**{pair(miss)}**。其中嚴格族限樣本：{pair(strict)}；補充樣本：{pair(supp)}。3 件原命中仍命中：{pair(hit)}。

【事實】8 件漏報分成 5 SHORT、2 CYCLE、1 LONG。PHASE 唯一救回的是補充樣本 UCR 189（SHORT）；同來源的 UCR 081 是唯一 LONG，兩臂都沒救回。三件命中對照都是 CYCLE。這些是已曝光 DEV 的選樣描述。

【推論】這次沒有觀察到相位限制救回 CYCLE 或 LONG 的案例。唯一新增命中來自放寬族限後的 SHORT，不能用它支持相位限制能補足時間結構缺口。

## 選樣限制

依 [先寫下的規則](SELECTION.md)，559 條中測試段恰一事件且週期可靠、一致的 B0 漏報為 UCR 43、YAHOO 2；命中為 UCR 171、YAHOO 8、SMAP 4、NEK 3、NAB 2。#134 的 P₀=173、PW=170，S7 1% **已命中**，不符強制納入漏報條件，亦未排進對照。

**偏離**：按 `groups_v2.family` 每族至多 2 條，漏報最多 4 條。表中「補」4 條改用 UCR 來源 `group_id` 每組最多 2 條，故合計 8 條不滿足原 family 上限。496 與 387 同組，081 與 189 同組。未因分類或新方法結果更換樣本。全量作業已停，未讀既有分片；本試驗重算。按新指定先用 B0 命中分層；分類只使用 x、y、P₀，獨立存檔再合併三臂指標。

## 逐條結果

每格依次為測試段 **VUS-PR / AUC-PR / 1% 命中 / 事件峰百分位**。點擊 ID 看全序列、局部週期格及新奇度。灰虛線是測試起點，橘色標出事件。

|層|ID|族|P₀|分類|B0|PHASE|RAND|
|---|---|---|---:|---|---|---|---|"""]
for r in rows:
    sid=r['id']
    path=f"plots/{sid.split('::')[1][:3]}.png"
    assert Path(path).is_file()
    group='補' if r in supp else '漏' if r in strict else '中'
    cols=[group,f'[{sid}]({path})',r['family'],r['P0'],r['class']]
    lines.append('|'+'|'.join(cols+[result(r,k) for k in ('B0','PHASE','RAND')])+'|')

lines.append(f"""
## 方法與核對

- 【事實】B0 **不限相同 patch 位置**。`s7_p1.py:patch_distance_matrix` 對每個 query patch 和每個參考窗的全部 225 個 patch 算 cosine，取最大相似度轉為 (1−sim)/2。`score_patch_grid_variants` 排除起點相差 <240 的窗，逐 patch 平均最近 ⌈合法窗數×0.30⌉ 個距離。PCW 依位置中心化，並不限制 kNN 位置。
- kuo GB10，PyTorch 記憶體上限 0.25。S4 `render_views`、0.1 marker、240/60、上游 0be0fc5、S7 驗 SHA 權重，重編 225×896，取未遮罩 patch。PCW 與 `reference_ids`（最多 1500）均用全序列；三臂共享距離與官方點分數還原。重算 B0 對 store 最大點差 {max(float(r['max_error']) for r in rows):.3g}，三項 B0 指標核對 S12-PERIOD FIX240。
- PHASE 在合法窗內再限起點模 P₀ 的圓距 ≤0.1 週期；RAND 用單一 default_rng(202712161700)，按 ID、起點升序無放回等量抽窗。兩者空集共同回退 B0 共 {sum(int(r['fallback']) for r in rows)} 窗。測試段採 S7 240/60、NMS 120、1% 預算；TSB-AD generate_curve(opt,250) 與 metric_PR。峰百分位取嚴格低於峰值的測試點比例。
- [預登記](../../PREREG_S12_TAXONOMY.md) §3–4：m=⌈P₀/4⌉、P₀、3P₀，截至 [8,2000]。所有和事件重疊的窗對全序列無事件窗取 NN 再取最大；正常校準排除起點 ±m（含端點）。嚴格較小占比 ≥99% 為新奇。依 z 短、中、長、任一歐氏、皆無判斷。先全域線性換單位，還原歐氏距離；消除浮點零差（1−r ≤1e−12，或換單位後平方距離 ≤m×1e−12）。
- STUMPY 1.14.1 前處理加 CPU 對角分塊掃描，不抽樣。另用 `stumpy.stump` 將事件點標 NaN 作參考，完整重算 33 組雙版本 AB-join；與分塊峰值最大絕對差 z 5.57e−10 以內、歐氏 1.39e−8 以內。分類 SHA256 `{digest('pilot_classes.csv')}`。直接距離檢查及五種分類玩具通過。
- 合成相位測試：16 個 960 點週期，前後半分別為 1 與 4 個正弦波，交換第 9 週期兩半。三臂跑同一渲染、編碼和 PCW，交換區點分數最大值：B0 {toy['B0']:.6g}、PHASE {toy['PHASE']:.6g}、RAND {toy['RAND']:.6g}。

【推論】合成交換能檢查相位限制是否作用；真實樣本的固定 P₀ 可能隨累積漂移失準。LONG 只表示長窗首次越過門檻，不能據此認定相位錯位或估計整體收益。沒有顯著性檢定。

## 重現

在 kuo 獨立工作目錄放本目錄程式、`groups_v2.csv`、`periods.csv`、S7 `s7_p1.py`。`env.sh` 指向既有 S7 code、venv；pinned 為 open_clip_torch 3.2.0、matplotlib 3.10.7、huggingface_hub 0.36.0。長步驟用 nohup setsid。使用新空目錄避免重用中間分數。

```bash
source env.sh
g++ -O3 -ffast-math -fopenmp-simd -mcpu=native -shared -fPIC join.cpp -o join.so
python3 choose.py
python3 check.py
python3 taxonomy.py
python3 verify_ab.py
"$py" phase.py
"$py" evaluate_pilot.py
```

將輸出 CSV、SHA、toy.json、plots 帶回本目錄，`python3 report.py` 重建表格。詳見 [逐事件數值](events.csv)、[選樣](selected.csv)、[獨立 AB 核對](stumpy_ab.csv)。
""")
Path('PILOT_REPORT.md').write_text('\n'.join(lines))
