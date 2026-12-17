"""Build series.csv, results.json and REPORT.md from the collected lab outputs (CPU).

Inputs in this folder: arms.json, controls.json, check.json, priors.json, priors_pref.json
(from lab, see collect.sh); plus ../S12_PERIOD/series.csv (group, half, stratum) and
../S12_PROBES/P2.csv.  Refuses to run unless the PX-A1 corner gate passed.
"""
import csv
import json
import math

import reproduce_tables as T

HERE = T.HERE
FIX_RULE = .10          # PREREG §5: fixed threshold, fix − ppp ≥ +.10 (≈ 48% of the .207 gap)
FIX_NAMES = {"F1": "F1 每窗刻度", "F1L": "F1＋L", "L": "L-only（對照）",
             "F2": "F2（離線先驗：含另一半序列的整段窗，取自其他來源的未標記全段資料）",
             "F2-PREF": "F2-PREF（先驗只用另一半的前綴窗，事前可得）"}


def p2_group(v):
    if v is None:
        return ""
    return "0%" if v == 0 else "(0,10%]" if v <= .1 else ">10%"


def build_rows(audit):
    arms = json.loads((HERE/"arms.json").read_text())
    controls = json.loads((HERE/"controls.json").read_text())
    for sid, item in audit['constant_prefix'].items():
        if item['status'] == 'ok':
            arms[sid].update(item['scores'], const_prefix=True, iqr_zero=True)
            controls[sid] = item['control']
    period = {r["id"]: r for r in csv.DictReader((HERE.parent/"S12_PERIOD"/"series.csv").open())}
    p2 = {}
    for r in csv.DictReader((HERE.parent/"S12_PROBES"/"P2.csv").open()):
        if r["band"] == "0":
            v = float(r["normal"]) if r["normal"] not in ("", "nan") else None
            p2[r["id"]] = v if v is None or math.isfinite(v) else None
    assert set(arms) == set(period) and len(arms) == 559
    rows = []
    for sid in sorted(arms):
        a, p = arms[sid], period[sid]
        row = dict(id=sid, group_id=p["group_id"], half=p["half"], stratum=p["stratum"],
                   T=p["T"], train_end=p["train_end"], status=a["status"],
                   first=a.get("first", ""), alpha=a.get("alpha", ""),
                   alpha_f2pref=a.get("F2-PREF_alpha", ""),
                   const_prefix=a.get("const_prefix", ""), iqr_zero=a.get("iqr_zero", ""),
                   p2_normal_outside=p2.get(sid, ""), p2_group=p2_group(p2.get(sid)))
        c = controls.get(sid, {})
        row["ctrl_blocks"] = c.get("blocks", "")
        for k in T.CONTROL_COLS:
            v = c.get(k)
            row[k] = "" if v is None else repr(float(v))
        for arm in T.ARMS:
            for m in T.METRICS:
                v = a.get(arm, {}).get(m) if a["status"] == "ok" else None
                row[f"{arm}_{m}"] = "" if v is None else repr(float(v))
        rows.append(row)
    with (HERE/"series.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return T.load_rows()


def decide(res):
    allv = res["all"]
    out = {"main_sources": [f for f in "NCR" if allv[f"main {f}"]["VUS-PR"]["estimate"] <= -.05],
           "rule": f"fix − ppp ≥ +{FIX_RULE:.2f}（固定門檻）且開發半、驗證半同向"}
    fixes = {}
    for fix in ("F1", "F1L", "F2", "F2-PREF"):
        e = allv[f"{fix} − ppp"]["VUS-PR"]["estimate"]
        d, vl = (res[h][f"{fix} − ppp"]["VUS-PR"]["estimate"] for h in ("dev", "validation"))
        fixes[fix] = dict(delta=e, dev=d, validation=vl,
                          adopt=bool(e >= FIX_RULE and d > 0 and vl > 0))
    out["fixes"] = fixes
    out["label"] = ("FIX_WORTH_ONLINE" if any(f["adopt"] for f in fixes.values())
                    else "NO_CHEAP_FIX")
    return out


def gate(check):
    """PX-A1 (616984e): ppp ≤ 1e-9 vs FIX240-PREF; fff bit-identical to P1 OFF (A6000).
    The fff vs FIX240 (S7 B0, other host) difference is disclosed as gate_deviation."""
    if not check["pass"]:
        raise SystemExit("PX-A1 corner gate failed — stop and report")
    return check["gate_deviation"]


def main():
    check = json.loads((HERE/"check.json").read_text())
    deviation = gate(check)
    audit = json.loads((HERE/'calibration.json').read_text())
    rows = build_rows(audit)
    res, p2, ctrl = T.tables(rows)
    dec = decide(res)
    priors = {"F2": json.loads((HERE/"priors.json").read_text()),
              "F2-PREF": json.loads((HERE/"priors_pref.json").read_text())}
    counts = {s: sum(r["status"] == s for r in rows) for s in ("ok", "insufficient", "no_event")}
    flags = {k: sum(r[k] == "True" for r in rows if r["status"] == "ok")
             for k in ("const_prefix", "iqr_zero")}
    out = dict(calibration=audit, seed=T.SEED, replicates=T.REPS, counts=counts, prefix_flags=flags, check=check,
               gate_deviation=deviation, priors=priors, decisions=dec, comparisons=res,
               p2_groups=p2, controls=ctrl)
    (HERE/"results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False,
                                                allow_nan=False)+"\n")
    write_report(rows, res, p2, ctrl, dec, check, counts, flags, priors, audit)


fmt = T.fmt


def fmt_level(m):
    return "—" if not m["n"] else "{estimate:.4f} [{lo:.4f}, {hi:.4f}]".format(**m)


def write_report(rows, res, p2, ctrl, dec, check, counts, flags, priors, audit):
    a = res["all"]
    v = lambda c, s="all", m="VUS-PR": res[s][c][m]
    scopes6 = ("all", "dev", "validation", "UCR", "TSB-MULTI", "TSB-SINGLE")
    g = check["gate_deviation"]
    lines = ["# S12-PREFIX｜前綴代價 −.207 的 2×2×2 拆解與免訓練修正", "",
             f"預登記 `PREREG_S12_PREFIX.md`（c19f254）與修正案 PX-A1（616984e），已曝光 DEV，"
             f"屬探索性分析。共同名單 {counts['ok']} 條（八格與所有修正都可評分）；前綴合法參考不足 "
             f"{counts['insufficient']} 條、其餘測試段無事件 {counts['no_event']} 條。統計：組等權，"
             f"組級 bootstrap 10,000 次，seed {T.SEED}。", "",
             "## 核對（PX-A1）", "",
             f"【事實】ppp 對 S12-PERIOD FIX240-PREF：{check['ppp']['n']} 條，VUS-PR 最大差 "
             f"{check['ppp']['max']:.3g}，超過 1e-9 的 {check['ppp']['over_tol']} 條。fff 與同一台 A6000 "
             f"重新編碼的 S12-PROBES P1 OFF 比對 {check['fff_vs_probes_P1_OFF_points']['n']} 條，逐點完全相同的 "
             f"{check['fff_vs_probes_P1_OFF_points']['identical']} 條。核對{'通過' if check['pass'] else '未通過'}。",
             f"【事實】揭露偏離（`gate_deviation`）：原規則要求 fff 對 FIX240 的差 ≤ 1e-9，但 FIX240 是 S7 B0，"
             f"在另一台主機上計算；{g['n']} 條中有 {g['over_tol']} 條的差超過 1e-9，最大 {g['max']:.3g}。"
             "這是跨硬體的浮點差。八格與所有修正都在同一台 A6000 上計算，格與格之間的比較不受影響。", ""]
    cold = [r for r in rows if r["status"] == "insufficient"]
    by = lambda key, vals: "、".join(f"{x} {sum(r[key] == x for r in cold)}" for x in vals)
    lines += ["## 冷啟動敏感度（共同名單之外）", "",
              f"【事實】{len(cold)} 條序列因最早的測試窗合法前綴參考不足 3 個而被排除"
              f"（既定共同名單規則，同 S12-PERIOD FIX240-PREF）。按分層：{by('stratum', T.STRATA)}；"
              f"按兩半：{by('half', ('dev', 'validation'))}。這些序列在首輪無法按此規則評分，"
              "本報告的所有效應都不涵蓋它們。", "",
              "## F1 前綴校準的修正（Codex 審查 §二-1）", "",
              "【事實】原本的前綴校準只找第一個有合法參考的查詢 q0，之後一路算到前綴末端；中間合法參考為 0 的窗會被計成 0 分，混進校準分布。"
              "受影響的是開發半的 4 條：005、013、026 NAB 與 147 MSL，參考數排列為 2,1,0,0,1,2 或 3,2,1,0,1,2,3。"
              "改用逐窗遮罩，只保留合法查詢，依各窗原始起點累加分數與覆蓋次數，分母只計有效窗，只取有覆蓋的點（`calib_fix.py`）。"
              "只重建這 4 條的校準分布，再重算 F1＋L；八格與 F1 測試分數不使用這個分布，因此不受影響。", ""]
    lines += [f"【事實】四條 F1 重算最大絕對差皆為 0；其餘 {audit['unchanged']} 條可評分序列無覆寫檔或覆寫紀錄。相鄰有效窗仍覆蓋中間位置，因此四條校準點數均不變。下列分位數為 Q1／中位數／Q3，告警為 1% 預算選取的窗起點（測試段起算）。", "",
              "ID | 校準 | 點數 | 分位數 | F1＋L VUS-PR | AUC-PR | 召回 | 告警", "---|---|---|---|---|---|---|---"]
    for sid, detail in audit['targets'].items():
        for key in ('old','new'):
            d = detail[key]
            q = '／'.join(f'{x:.5f}' for x in d['quantiles'])
            lines.append(f"{sid.split('::')[1][:3]} | {key} | {d['n']} | {q} | {d['VUS-PR']:.8f} | {d['AUC-PR']:.8f} | {d['recall']:.2f} | {d['starts']}")
    lines += ['', '【事實】四條告警及召回均未改變。僅 147 的 VUS-PR 和 AUC-PR 改變，分別減少 0.000026、0.000008。', '']
    lines += ["## 主效應與交互作用（pref − full）", "",
              "對比 | 條/組 | VUS-PR | AUC-PR | 1% 事件召回", "---|---|---|---|---"]
    for c in [f"main {f}" for f in "NCR"] + \
            [f"interaction {x}" for x in ("N×C", "N×R", "C×R", "N×C×R")] + ["gap ppp − fff"]:
        m = a[c]
        lines.append(f"{c} | {m['VUS-PR']['n']}/{m['VUS-PR']['groups']} | " +
                     " | ".join(fmt(m[k]) for k in T.METRICS))
    lines += ["", "定義：主效應是另外兩個因子四種組合等權平均後的 pref − full。二因子交互作用是差中差："
              "第一因子的 pref − full，在第二因子取 pref 時減去取 full 時，再對第三因子平均。"
              "三因子交互作用是 N×C（R = pref）減 N×C（R = full）。", "",
              "## 三條路徑（每一步的差，VUS-PR）", "", "路徑 | 步驟 | VUS-PR", "---|---|---"]
    for name, seq in T.PATHS.items():
        for x, y in zip(seq, seq[1:]):
            lines.append(f"{name} | {x}→{y} | {fmt(v(f'path {name}: {x}→{y}'))}")
    lines += ["", "## 八格與修正的絕對分數（組等權平均 VUS-PR）", "",
              "臂 | " + " | ".join(scopes6), "---|" + "---|"*len(scopes6)]
    for arm in T.ARMS:
        lines.append(f"{arm} | " + " | ".join(
            f"{res[s][f'level {arm}']['VUS-PR']['estimate']:.4f}" for s in scopes6))
    lines += ["", "格名依序為 N、C、R，f 表示 full、p 表示 pref。", "",
              "## 依「測試段正常點超出前綴範圍的比例」分組（S12-PROBES P2，不放寬）", "",
              "組 | 條/組 | N 主效應 | C 主效應 | R 主效應 | ppp − fff", "---|---|---|---|---|---"]
    for grp, t in p2.items():
        m = t["main N"]["VUS-PR"]
        lines.append(f"{grp} | {m['n']}/{m['groups']} | " + " | ".join(
            fmt(t[c]["VUS-PR"]) for c in ("main N", "main C", "main R", "gap ppp − fff")))
    lines += ["", "## 修正（基準 ppp，VUS-PR）", "",
              "比較 | " + " | ".join(scopes6), "---|" + "---|"*len(scopes6)]
    for c in [f"{f} − {b}" for f in T.FIXES for b in ("ppp", "fff")] + ["F1L − F1", "F2-PREF − F2"]:
        lines.append(f"{c} | " + " | ".join(fmt(v(c, s)) for s in scopes6))
    lines += ["", "說明：" + "；".join(f"{k} = {n}" for k, n in FIX_NAMES.items()) + "。"
              "F2 的先驗來自另一半所有序列的所有窗合併（" + "、".join(
                  f"{h} {p['series']} 條" for h, p in priors["F2"].items()) +
              "），長序列的窗多，權重因此較大。F2-PREF 的先驗只用另一半序列的前綴窗（" + "、".join(
                  f"{h} {p['series']} 條／{p['prefix_windows']} 窗" for h, p in priors["F2-PREF"].items()) +
              "）。", "",
              "## F1＋L 的對照", "",
              f"【事實】共同名單中前綴為常數（原值恆定或殘差標準差為 0，L 恆為 0、無法偵測位準）的序列有 "
              f"{flags['const_prefix']} 條；IQR 為 0、改用標準差的有 {flags['iqr_zero']} 條。"
              "常數前綴序列上的分數：", "", "臂 | 條/組 | VUS-PR", "---|---|---"]
    for arm in ("ppp", "F1", "F1L", "L"):
        m = v(f"level {arm}", "const_prefix")
        lines.append(f"{arm} | {m['n']}/{m['groups']} | {fmt_level(m)}")
    lines += ["", "正常趨勢對照：測試段中不重疊的 240 點區塊，條件是區塊內沒有事件，"
              "而且區塊扣掉自身線性趨勢後的振幅不超過前綴殘差範圍的 1.1 倍。"
              "這是正常漂移的代理條件，未排除所有形狀變化；L > 0 是超界比例，不等於實際警報率。"
              "下表為逐序列比例的組等權平均。", "",
              "量 | " + " | ".join(ctrl), "---|" + "---|"*len(ctrl)]
    names = {"ctrl_L_pos": "對照點 L > 0 比例", "ctrl_L_mean": "對照點平均 L",
             "ctrl_top1_F1": "對照點進入前 1%（F1）", "ctrl_top1_F1L": "對照點進入前 1%（F1＋L）",
             "normal_L_pos": "全部正常點 L > 0", "normal_L_mean": "全部正常點平均 L",
             "event_L_pos": "事件點 L > 0"}
    for k in T.CONTROL_COLS:
        lines.append(f"{names[k]} | " + " | ".join(fmt_level(ctrl[s][k]) for s in ctrl))
    lines += ["", "AUC-PR、1% 事件召回、兩半×分層的所有對比見 `results.json`；"
              "`reproduce_tables.py --check` 由 `series.csv` 重算全部表格。", "",
              "## 兩半分報（VUS-PR）", "", "對比 | dev | validation", "---|---|---"]
    for c in [f"main {f}" for f in "NCR"] + ["gap ppp − fff"] + [f"{f} − ppp" for f in T.FIXES]:
        lines.append(f"{c} | {fmt(v(c, 'dev'))} | {fmt(v(c, 'validation'))}")
    lines += ["", "## 判讀（§5 的規則寫於結果之前）", ""]
    src = dec["main_sources"]
    lines.append("【事實】平均效應 ≤ −.05 的因子：" + ("、".join(src) if src else "無") + "。")
    lines.append(f"【事實】修正的門檻固定為「相對基準 ppp ≥ +{FIX_RULE:.2f}，且兩半都為正」。")
    for fix, d in dec["fixes"].items():
        lines.append(f"- {fix} − ppp = {d['delta']:+.4f}（dev {d['dev']:+.4f}、validation "
                     f"{d['validation']:+.4f}）→ {'達到' if d['adopt'] else '未達'}門檻。")
    lines.append(f"判定：{dec['label']}。")
    lines += ["", "【推論】前綴落差主要來自正規化與 PCW 統計。參考庫的平均效應接近零，但取決於 PCW：固定全段正規化時，只換參考庫為前綴會降 0.0839；若 PCW 先換成前綴，再換參考庫反而升 0.1812。不能把三個平均效應當成可直接相加的損失。", "",
              f"【推論】只有每窗刻度 F1 值得帶入 PR #121／#122 驗證。它仍比離線 fff 低 {-v('F1 − fff')['estimate']:.4f}，且不涵蓋冷啟動排除者。加入 L 同時改變了 F1 的分位數校準，兩者的差不能單獨歸因於 L。", "",
              "## E==0 校準比較範圍註記（2026-12-17 收表後補記）", "",
              "【事實】既有 `metrics.py compare`／`compare_calibrations()` 有兩條帶標籤路徑：四個遮罩校準目標（005 NAB、013 NAB、026 NAB、147 MSL）及常數前綴更正（531 SMAP、534 SMAP），合計六個 ID；六者在 `S12_FUSE/L/series.csv` 均標記為 E==0。compare 對遮罩目標計算舊／新校準的固定候選預算召回及 `evaluate()` 指標，對 531／534 重算 L、F1＋L 與正常趨勢對照。因此既存 `calibration.json` 和本報告六個目標表中的指標是 E==0 帶標籤後處理診斷，不是乾淨的 E==0 獨立驗證，也不是預登記 Part V 比較。140 MSL 因前綴不足在讀標籤前排除。", "",
              "【處理】此範圍偏差在收表後才由程式路徑稽核確認；保留原始輸出，不用六條的標籤指標作確認性證據或選臂依據。F1 測試點分數重算最大差為 0，屬不需標籤的分數 parity 核對，與上述帶標籤指標分開。此次更正只核對既有程式路徑、目標 ID 與 E 欄，沒有新增讀取 E==0 標籤或計算指標；不重跑 `compare`。此揭露只涉及 S12-PREFIX 校準診斷，未涉及任何 S12-FUSE Part V 候選分支或選臂；Part V 的「候選分支未參與選法」性質不受影響。後續新探索仍限 E==1／合成資料，E==0 須等 Part V 條款授權。", "",
              (HERE/"METHOD.md").read_text()]
    (HERE/"REPORT.md").write_text("\n".join(lines).rstrip()+"\n")


if __name__ == "__main__":
    main()
