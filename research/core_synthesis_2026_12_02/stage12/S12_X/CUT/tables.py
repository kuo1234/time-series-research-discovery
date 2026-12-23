#!/usr/bin/env python3
"""Opus CUT: rebuild attribution.csv and tables.md from out/*.csv (standard library only).

  python3 -B tables.py          # write out/attribution.csv, out/crop_g2.csv and tables.md
  python3 -B tables.py --check  # regenerate in memory and compare; writes nothing, exit 1 on diff
Attribution rules: PLAN.md §5.
"""
import csv
import io
import itertools
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
FACTORS = ("range", "grid", "K", "cal")
FZH = {"range": "範圍", "grid": "格點", "K": "K", "cal": "校準"}
METHODS = ("B0", "B0max", "L6", "W6", "B0+W6/mean", "B0+L6/mean")
SINGLE = ("B0", "B0max", "L6", "W6")
G2 = "G7f61bb"
SAMESET = set()


def rows(name):
    with (OUT / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def flip(code, factors):
    c = list(code)
    for f in factors:
        i = FACTORS.index(f)
        c[i] = "B" if c[i] == "A" else "A"
    return "".join(c)


def short(sid):
    return sid.split("::")[1][:3]


def attribute(h, tie_sens):
    """h: config code -> hit (int). Returns (label, detail dict)."""
    A, B = "AAAA", "BBBB"
    det = {}
    for f in FACTORS:
        fwd = h[flip(A, [f])] == h[B]     # control f at B's level: A(f:=B) vs B
        bwd = h[flip(B, [f])] == h[A]     # control f at A's level: A vs B(f:=A)
        det[f] = (int(fwd), int(bwd))
    if h[A] == h[B]:
        # stable pair: does any single-factor switch create a flip?
        ch = [f for f in FACTORS if h[flip(A, [f])] != h[A] or h[flip(B, [f])] != h[B]]
        return ("穩定" if not ch else "穩定（單因素切換會翻：" + "、".join(FZH[f] for f in ch) + "）"), det
    both = [f for f in FACTORS if det[f] == (1, 1)]
    one = [f for f in FACTORS if sum(det[f]) == 1]
    if len(both) == 1:
        lab = FZH[both[0]] + ("（另有單側：" + "、".join(FZH[f] for f in one) + "）" if one else "")
    elif len(both) > 1:
        lab = "多個充分因素：" + "、".join(FZH[f] for f in both)
    elif one:
        lab = "、".join(FZH[f] for f in one) + "（有交互）"
    else:
        lab = None
        for n in (2, 3, 4):
            for S in itertools.combinations(FACTORS, n):
                if h[flip(A, S)] == h[B] and h[flip(B, S)] == h[A]:
                    lab = "交互：" + "＋".join(FZH[f] for f in S)
                    break
            if lab:
                break
    if tie_sens:
        lab += "［同分敏感］"
    return lab, det


def build():
    arms = rows("arms.csv")
    vp = {r["early"]: r for r in rows("verify_pairs.csv")}
    vp0 = rows("verify_p0.csv")
    by = defaultdict(dict)
    for r in arms:
        by[(r["pair"], r["method"])][r["config"]] = r
    att = []
    for (pair, m), cfg in sorted(by.items(), key=lambda kv: (kv[0][0], METHODS.index(kv[0][1]))):
        assert len(cfg) == 16
        h = {c: int(r["hit"]) for c, r in cfg.items()}
        tie = any(not (r["hit"] == r["hit_late"] == r["hit_worst"]) for r in cfg.values())
        # implementation check: calibration must be a no-op for single branches
        if m in SINGLE:
            for c, r in cfg.items():
                o = cfg[flip(c, ["cal"])]
                assert r["selected"] == o["selected"], ("calibration changed single branch", pair, m, c)
        for c, r in cfg.items():  # same candidate set + same K + same calibration -> same selection
            for c2, r2 in cfg.items():
                same = all(r[f"f_{f}"] == r2[f"f_{f}"] for f in ("range", "grid", "K")) \
                    and (r["f_cal"] == r2["f_cal"] or m in SINGLE)
                if same:
                    assert r["selected"] == r2["selected"], ("same set, different windows", pair, m, c, c2)
                    SAMESET.add((pair, m, min(c, c2), max(c, c2))) if c != c2 else None
        lab, det = attribute(h, tie)
        A, B = cfg["AAAA"], cfg["BBBB"]
        p = vp[A["early"]]
        att.append({
            "pair": pair, "group": A["group"], "method": m, "c1": p["c1"], "c2": p["c2"], "rho1": p["rho1"],
            "rho2": p["rho2"], "K1": p["K1"], "K2": p["K2"], "event": f"[{p['a']},{p['b']})",
            "hit_A": h["AAAA"], "hit_B": h["BBBB"], "flip": int(h["AAAA"] != h["BBBB"]),
            **{f"A+{f}": h[flip("AAAA", [f])] for f in FACTORS},
            **{f"B-{f}": h[flip("BBBB", [f])] for f in FACTORS},
            "hits_of_16": sum(h.values()), "tie_sensitive": int(tie), "attribution": lab,
            "rank_A": A["ev_post_rank"], "rank_A+range": cfg["BAAA"]["ev_post_rank"],
            "rank_A+grid": cfg["ABAA"]["ev_post_rank"], "rank_B": B["ev_post_rank"],
            "reason_A": A["reason"], "reason_B": B["reason"],
            "top1_A": A["top1_start"], "top1_B": B["top1_start"],
            "ev_A": A["ev_start"], "ev_B": B["ev_start"],
            "kth_A": A["kth_start"], "kth_B": B["kth_start"],
            "n_above_early_only_A": A["n_above_early_only"],
        })
    # ---- §1.2 crop table (g2, cut 2046): A vs A+range (config BAAA)
    crop = []
    for r in att:
        if r["group"].startswith(G2) and r["c1"] == "2046":
            cfg = by[(r["pair"], r["method"])]
            A, C = cfg["AAAA"], cfg["BAAA"]
            crop.append({"pair": r["pair"], "method": r["method"], "K": A["K"],
                         "n_cand": f"{A['n_cand']}->{C['n_cand']}", "top3_before": A["top3"], "top3_after": C["top3"],
                         "rank_before": A["ev_post_rank"], "rank_after": C["ev_post_rank"],
                         "hit_before": A["hit"], "hit_after": C["hit"], "hit_late_after": C["hit_late"],
                         "hit_worst_after": C["hit_worst"], "reason_before": A["reason"], "reason_after": C["reason"],
                         "n_above_early_only_before": A["n_above_early_only"],
                         "late_alias_hit": cfg["BBBB"]["hit"], "late_alias_rank": cfg["BBBB"]["ev_post_rank"]})
    return arms, vp, vp0, by, att, crop


def csv_text(data):
    s = io.StringIO()
    w = csv.DictWriter(s, fieldnames=list(data[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(data)
    return s.getvalue()


def md(arms, vp, vp0, by, att, crop):
    L = []
    P = L.append
    P("# Opus CUT 表（由 `tables.py` 從 `out/*.csv` 重建，勿手改）\n")
    P(f"- 原設定重驗：109 ID × 6 方法 = {len(vp0)} 列，入選起點與 P0 `arms.csv` 相同 "
      f"{sum(int(r['same_selected']) for r in vp0)} 列；命中相同 {sum(r['hit'] == r['hit_p0'] for r in vp0)} 列；"
      f"取早／取晚／最不利命中不同 {sum(not (r['hit'] == r['hit_late'] == r['hit_worst']) for r in vp0)} 列。")
    P(f"- 31 對：標籤一致 {sum(int(r['labels_ok']) for r in vp.values())}、逐點分數逐位相同 "
      f"{sum(int(r['same_points']) for r in vp.values())}、npz SHA 相同 {sum(int(r['npz_sha_equal']) for r in vp.values())}、"
      f"兩版 usable 皆真 {sum(r['usable_early'] == r['usable_late'] == '1' for r in vp.values())}。"
      f"16 設定 × 6 方法 × 31 對 = {len(arms)} 列，同分敏感的對×方法 {sum(int(r['tie_sensitive']) for r in att)} 個。")
    t1 = [r for r in arms if int(r["top1_ties"]) > 1]
    tk = [r for r in arms if int(r["kth_ties"]) > 1]
    P(f"- 同分範圍：第一名分數有完全相等候選的臂 {len(t1)} 列（方法 {dict(Counter(r['method'] for r in t1))}，最多 "
      f"{max([int(r['top1_ties']) for r in t1] or [1])} 個並列）；第 K 窗有並列 {len(tk)} 列（{dict(Counter(r['method'] for r in tk))}）。"
      f"取早／取晚／最不利三規則的命中在全部 {len(arms)} 列一致 {sum(r['hit'] == r['hit_late'] == r['hit_worst'] for r in arms)} 列。")
    P(f"- 實作核對：同一候選集合、同 K、同校準的設定兩兩比較入選窗，全部相同（{len(SAMESET)} 組不同設定代碼的配對）；"
      "四個單支在校準切換下入選窗全部不變。\n")

    P("## T1　各方法翻轉數與歸因（單位：對＝輸入；同分取早）\n")
    P("|方法|翻轉對|A 中→B 漏|A 漏→B 中|範圍|格點|K|校準|其中另有單側因素|多個充分|有交互|交互|穩定但單因素切換會翻|")
    P("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in METHODS:
        a = [r for r in att if r["method"] == m]
        fl = [r for r in a if r["flip"]]
        c = Counter(r["attribution"].split("［")[0].split("（另有")[0] for r in fl)
        P(f"|{m}|{len(fl)}|{sum(r['hit_A'] == 1 for r in fl)}|{sum(r['hit_B'] == 1 for r in fl)}|"
          f"{c['範圍']}|{c['格點']}|{c['K']}|{c['校準']}|{sum('（另有' in r['attribution'] for r in fl)}|"
          f"{sum(v for k, v in c.items() if k.startswith('多個'))}|{sum(v for k, v in c.items() if '有交互' in k)}|"
          f"{sum(v for k, v in c.items() if k.startswith('交互'))}|"
          f"{sum(1 for r in a if not r['flip'] and r['attribution'] != '穩定')}|")
    P("")
    P("## T1b　控制單一因素後剩下的翻轉對數（/31；X 設為晚版值＝比較 A(X:=B) 與 B；X 設為早版值＝比較 A 與 B(X:=A)）\n")
    P("|方法|原翻轉|控制範圍 晚/早值|控制格點 晚/早值|控制 K 晚/早值|控制校準 晚/早值|其中在 g2 的原翻轉|")
    P("|---|---:|---|---|---|---|---:|")
    for m in METHODS:
        a = [r for r in att if r["method"] == m]
        cells = [f"{sum(r[f'A+{f}'] != r['hit_B'] for r in a)}/{sum(r['hit_A'] != r[f'B-{f}'] for r in a)}" for f in FACTORS]
        P(f"|{m}|{sum(r['flip'] for r in a)}|" + "|".join(cells) + f"|{sum(r['flip'] for r in a if r['group'].startswith(G2))}|")
    P("")
    P("## T2　單因素切換後的命中（ID 版＝62 個 ID 各在自身設定；輸入版＝31 份）\n")
    P("ID 版：早 ID 用 A 出發改一個因素、晚 ID 用 B 出發改一個因素，合計 62。輸入版列「兩版都中／任一中」。\n")
    P("|方法|原設定 ID 版 /62|輸入版 兩版都中/任一中 /31|控制範圍 ID|控制格點 ID|控制 K ID|控制校準 ID|")
    P("|---|---:|---:|---:|---:|---:|---:|")
    for m in METHODS:
        a = [r for r in att if r["method"] == m]
        base = sum(r["hit_A"] + r["hit_B"] for r in a)
        both = sum(r["hit_A"] and r["hit_B"] for r in a)
        anyh = sum(r["hit_A"] or r["hit_B"] for r in a)
        cells = [str(sum(r[f"A+{f}"] + r[f"B-{f}"] for r in a)) for f in FACTORS]
        P(f"|{m}|{base}|{both}/{anyh}|" + "|".join(cells) + "|")
    P("\n「控制 X ID」＝早 ID 的 X 改成晚版值＋晚 ID 的 X 改成早版值後的命中合計（各自只改一個因素）。\n")

    P("## T3　翻轉對逐件（同分取早；名次為事件第一個 NMS 存活窗的名次）\n")
    P("|對|組|方法|c1/c2|ρ1/ρ2|K1/K2|A/B 命中|A+範圍|A+格點|A+K|A+校準|B−範圍|B−格點|B−K|B−校準|名次 A→A+範圍→B|A 第一名/事件窗/第K窗|B 第一名/事件窗/第K窗|A 未入選原因|A 中排在事件前且只在早版範圍的入選窗|歸因|")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---:|---|")
    for r in att:
        if not r["flip"]:
            continue
        P(f"|{r['pair']}|{r['group'][:7]}|{r['method']}|{r['c1']}/{r['c2']}|{r['rho1']}/{r['rho2']}|{r['K1']}/{r['K2']}|"
          f"{r['hit_A']}/{r['hit_B']}|" + "|".join(str(r[f'A+{f}']) for f in FACTORS) + "|"
          + "|".join(str(r[f'B-{f}']) for f in FACTORS) +
          f"|{r['rank_A']}→{r['rank_A+range']}→{r['rank_B']}|{r['top1_A']}/{r['ev_A']}/{r['kth_A']}|"
          f"{r['top1_B']}/{r['ev_B']}/{r['kth_B']}|{r['reason_A'] if not r['hit_A'] else r['reason_B'] + '（B）'}|"
          f"{r['n_above_early_only_A']}|{r['attribution']}|")
    P("")
    P("## T4　穩定但單因素切換會翻的對（同分取早）\n")
    P("|對|方法|A/B 命中|A+範圍|A+格點|A+K|A+校準|B−範圍|B−格點|B−K|B−校準|16 設定中命中數|判讀|")
    P("|---|---|---|---|---|---|---|---|---|---|---|---:|---|")
    for r in att:
        if not r["flip"] and r["attribution"] != "穩定":
            P(f"|{r['pair']}|{r['method']}|{r['hit_A']}/{r['hit_B']}|" + "|".join(str(r[f'A+{f}']) for f in FACTORS) + "|"
              + "|".join(str(r[f'B-{f}']) for f in FACTORS) + f"|{r['hits_of_16']}|{r['attribution']}|")
    P("")
    P("## T5　§1.2 裁切診斷：g2 切點 2046 的 12 個 ID（**只是診斷，不能用來刪減正式測試區間**）\n")
    P("裁切＝只刪 4000 之前的候選（A+範圍）；原格點（餘數 6）、原分數、原 K=1、原校準、NMS。最後兩欄是同輸入晚切點 ID（4000）的原設定結果，作參照。\n")
    P("|ID 對|方法|候選數|原前三名起點 → 裁切後前三名|事件名次 前→後|命中 前→後|取晚/最不利(後)|原未入選原因|排在事件前且在 [2046,4000) 的入選窗|晚切點 ID 命中/名次|")
    P("|---|---|---|---|---|---|---|---|---:|---|")
    for r in crop:
        P(f"|{r['pair']}|{r['method']}|{r['n_cand']}|{r['top3_before']} → {r['top3_after']}|{r['rank_before']}→{r['rank_after']}|"
          f"{r['hit_before']}→{r['hit_after']}|{r['hit_late_after']}/{r['hit_worst_after']}|{r['reason_before']}|"
          f"{r['n_above_early_only_before']}|{r['late_alias_hit']}/{r['late_alias_rank']}|")
    P("")
    P("## T6　§1.2 摘要（12 個 ID＝12 份輸入；裁切前→後命中數；已中對照＝原設定已命中者裁切後仍中）\n")
    P("|方法|裁切前命中|裁切後命中|新增（漏→中）|流失（中→漏）|已中對照保留|同輸入晚切點 ID 原設定命中|裁切後命中但晚切點漏|晚切點中但裁切後漏|")
    P("|---|---:|---:|---:|---:|---|---:|---:|---:|")
    for m in METHODS:
        c = [r for r in crop if r["method"] == m]
        hb = sum(r["hit_before"] == "1" for r in c)
        ha = sum(r["hit_after"] == "1" for r in c)
        P(f"|{m}|{hb}|{ha}|{sum(r['hit_before'] == '0' and r['hit_after'] == '1' for r in c)}|"
          f"{sum(r['hit_before'] == '1' and r['hit_after'] == '0' for r in c)}|"
          f"{sum(r['hit_before'] == '1' and r['hit_after'] == '1' for r in c)}/{hb}|"
          f"{sum(r['late_alias_hit'] == '1' for r in c)}|"
          f"{sum(r['hit_after'] == '1' and r['late_alias_hit'] == '0' for r in c)}|"
          f"{sum(r['hit_after'] == '0' and r['late_alias_hit'] == '1' for r in c)}|")
    P("")
    s006 = [r for r in vp0 if "::006_" in r["id"]]
    P("g2 單條 #006（切點 4000，不屬任何對，不裁切）原設定命中：" + "、".join(f"{r['method']} {r['hit']}" for r in s006) + "。\n")
    ov = rows("g2_base_overlap.csv")
    cs = sorted(float(r["corr"]) for r in ov)
    cz = sorted(float(r["corr_2046_2406"]) for r in ov)
    P(f"g2 13 份輸入的兩兩原值相關（來源核對，不讀標籤、不用於任何讀出）：{len(ov)} 對，全長 Pearson r 最小 {cs[0]:.3f}、中位 "
      f"{cs[len(cs) // 2]:.3f}、最大 {cs[-1]:.3f}；在 [2046,2406) 最小 {cz[0]:.3f}、中位 {cz[len(cz) // 2]:.3f}。"
      f"逐位相同點比例最大 {max(float(r['equal_frac']) for r in ov):.3f}。\n")
    P("## T7　共同時段（A+範圍）對全部 31 個早切點 ID（含其他組已中對照）\n")
    P("|方法|早 ID 原設定命中 /31|A+範圍 命中 /31|漏→中|中→漏|晚 ID 原設定命中 /31|")
    P("|---|---:|---:|---:|---:|---:|")
    for m in METHODS:
        a = [r for r in att if r["method"] == m]
        P(f"|{m}|{sum(r['hit_A'] for r in a)}|{sum(r['A+range'] for r in a)}|"
          f"{sum(r['hit_A'] == 0 and r['A+range'] == 1 for r in a)}|{sum(r['hit_A'] == 1 and r['A+range'] == 0 for r in a)}|"
          f"{sum(r['hit_B'] for r in a)}|")
    P("")
    return "\n".join(L)


def main():
    check = "--check" in sys.argv[1:]
    arms, vp, vp0, by, att, crop = build()
    outs = {OUT / "attribution.csv": csv_text(att), OUT / "crop_g2.csv": csv_text(crop),
            HERE / "tables.md": md(arms, vp, vp0, by, att, crop)}
    if check:
        bad = [p.name for p, t in outs.items() if not p.exists() or p.read_text(encoding="utf-8") != t]
        print("CHECK", "FAIL " + ",".join(bad) if bad else "OK")
        return 1 if bad else 0
    for p, t in outs.items():
        p.write_text(t, encoding="utf-8")
    print("wrote", ", ".join(p.name for p in outs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
