#!/usr/bin/env python3
"""Rebuild every P0/P3 table from committed CSVs (standard library only).

python3 -B tables.py            # print tables.md to stdout
python3 -B tables.py --check    # assert equality with committed tables.md
Inputs: out/{verify,arms,events,ledger,gate_signals}.csv (lab, LAYER FP32 replay),
        out_archive/b_ranks.csv (11-series B archive, FP16 L6/L12h), out/b_vs_layer.csv.
"""
import argparse
import csv
import io
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
SINGLES = ["B0", "B0max", "L4", "L6", "L8", "L10", "L12", "M5", "W6"]
SECONDS = ["L4", "L6", "L8", "L10", "M5", "W6"]
FUSIONS = [f"B0+{s}/{m}" for s in SECONDS for m in ("mean", "max")]
SHORTG = {}


def rows(name, base=OUT):
    with (base / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pp(x):
    return f"{100 * x:+.2f}"


class Data:
    def __init__(self):
        self.verify = rows("verify.csv")
        self.arms = rows("arms.csv")
        self.events = rows("events.csv")
        self.ledger = rows("ledger.csv")
        self.gates = rows("gate_signals.csv")
        self.grp = {r["id"]: r["group_id"] for r in self.verify}
        self.groups = sorted(set(self.grp.values()))
        gi = {g: f"g{i + 1}" for i, g in enumerate(sorted(self.groups, key=lambda g: (-sum(
            1 for s in self.grp if self.grp[s] == g), g)))}
        self.gname = gi
        self.hit = defaultdict(dict)
        self.rank = defaultdict(dict)
        self.ev = {}
        for r in self.events:
            assert r["event_id"] == "1", "plan assumes one event per E1 series; extend if not"
            self.hit[r["system"]][r["id"]] = int(r["hit"])
            self.rank[r["system"]][r["id"]] = int(r["rank_after_nms"])
            self.ev[r["system"], r["id"]] = r
        self.arm = {(r["system"], r["id"]): r for r in self.arms}
        self.ids = sorted(self.grp)

    def short(self, sid):
        return sid.split("::")[1].split("_")[0]

    def lab(self, sid):
        return f"{self.short(sid)}({self.gname[self.grp[sid]]})"

    def grec(self, h, ids=None, drop=None):
        ids = self.ids if ids is None else ids
        gs = [g for g in self.groups if g != drop]
        return mean(mean(h[s] for s in ids if self.grp[s] == g) for g in gs
                    if any(self.grp[s] == g for s in ids))

    def delta_logo(self, h, base):
        d = {s: h[s] - base[s] for s in self.ids}
        full = self.grec(d)
        loo = [self.grec(d, drop=g) for g in self.groups]
        per_group = {g: mean(d[s] for s in self.ids if self.grp[s] == g) for g in self.groups}
        contrib = {g: per_group[g] / len(self.groups) for g in self.groups}
        gmax = max(contrib, key=lambda g: abs(contrib[g]))
        return full, min(loo), max(loo), gmax, contrib[gmax]


def t_verify(D, w):
    v = D.verify
    w("## T1　收件核對（S-LAYER，109 條）\n")
    w("|核對|通過|")
    w("|---|---:|")
    for k, lab in [("input_sha_match", "lab 原始序列 SHA = LAYER 指紋"), ("enc_starts_sha_match", "編碼起點 SHA"),
                   ("cache_sha_match", "快取 SHA = 中繼"), ("l12_parity_ok", "L12 原生 = S7 B0 store（記錄）")]:
        w(f"|{lab}|{sum(int(r[k]) for r in v)}/{len(v)}|")
    w(f"|L12 − B0 逐點最大差（重算）|{max(float(r['l12_vs_b0_max_abs_recomputed']) for r in v):.1g}|")
    lt3 = sum(sum(json.loads(r["legal_test_lt3"]).values()) for r in v)
    w(f"|測試查詢合法參考 < 3 的窗（L4–L12、M5 合計）|{lt3}|")
    w(f"|候選起點 = train_end（首窗）|{sum(int(r['cand_first']) == int(r['train_end']) for r in v)}/{len(v)}|")
    w(f"|總名額 K / 事件 / 有事件序列|{sum(int(r['K']) for r in v)} / {sum(int(r['n_events']) for r in v)} / {sum(int(r['n_events']) > 0 for r in v)}|")
    w(f"|來源組（序列數）|{', '.join(f'{D.gname[g]}={sum(1 for s in D.ids if D.grp[s] == g)}' for g in sorted(D.groups, key=lambda g: D.gname[g]))}|")
    w("")


def t_arms(D, w, systems, title):
    w(title)
    w("|系統|命中/109|組等權召回|Δ vs B0 (pp)|留一組範圍|最大單組貢獻|補回|流失|AP 序列均|完全正常入選窗|前綴 p99 超標點|超標段|")
    w("|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|")
    b = D.hit["B0"]
    for s in systems:
        h = D.hit[s]
        d, lo, hi, gm, gc = D.delta_logo(h, b)
        aps = [float(D.arm[s, i]["AP"]) for i in D.ids if D.arm[s, i]["AP"] != ""]
        ap = f"{mean(aps):.4f}" if aps else "—"
        fn = sum(int(D.arm[s, i]["fully_normal_selected"]) for i in D.ids)
        fp = sum(int(D.arm[s, i]["fp_points"]) for i in D.ids)
        sg = sum(int(D.arm[s, i]["fp_segments"]) for i in D.ids)
        rec = sum(1 for i in D.ids if h[i] and not b[i])
        lost = sum(1 for i in D.ids if b[i] and not h[i])
        w(f"|{s}|{sum(h.values())}|{100 * D.grec(h):.2f}|{pp(d)}|[{pp(lo)}, {pp(hi)}]|{D.gname[gm]} {pp(gc)}|{rec}|{lost}|{ap}|{fn}|{fp}|{sg}|")
    w("")


def pair_lists(D, a, base):
    ha, hb = D.hit[a], D.hit[base]
    rec = [i for i in D.ids if ha[i] and not hb[i]]
    lost = [i for i in D.ids if hb[i] and not ha[i]]
    return rec, lost


def t_pairs(D, w):
    w("## T3　三組逐件配對（Dot；109 條，FP32，U＝不限位置 patch）\n")
    w("對照 (i) B0 改窗內 max；(ii) 末層同讀出（U 臂對 L12＝B0；W6 的末層 PERM 在 109 條為**缺格**）；(iii) L6 U。淨差＝組等權召回差，附留一組範圍。\n")
    w("|臂|對照|補回（序列(組)）|流失|淨差 pp|留一組範圍|")
    w("|---|---|---|---|---:|---|")
    for a in ["L4", "L6", "L8", "L10", "M5", "W6", "B0max"]:
        for base in ["B0max", "L12", "L6"]:
            if a == base or (a == "W6" and base == "L12"):
                if a == "W6" and base == "L12":
                    w("|W6|L12 PERM|缺格（109 條無 L12 OM-PERM）|—|—|—|")
                continue
            rec, lost = pair_lists(D, a, base)
            d, lo, hi, _, _ = D.delta_logo(D.hit[a], D.hit[base])
            w(f"|{a}|{base}|{' '.join(D.lab(i) for i in rec) or '—'}|{' '.join(D.lab(i) for i in lost) or '—'}|{pp(d)}|[{pp(lo)}, {pp(hi)}]|")
    w("")


def types(D):
    b, bm = D.hit["B0"], D.hit["B0max"]
    t797 = defaultdict(list)
    for a in ["L4", "L6", "L8", "L10", "M5"]:
        for i in D.ids:
            if D.hit[a][i] and not b[i] and not bm[i]:
                t797[i].append(a)
    t048 = [i for i in D.ids if D.hit["W6"][i] and not D.hit["L6"][i] and not bm[i]]
    return t797, t048


def t_types(D, w):
    t797, t048 = types(D)
    w("## T4　#797 型與 #048 型（109 條，FP32）\n")
    w("- **#797 型**＝某中間層（L4/L6/L8/L10）或 M5 的 U 讀出命中、L12 U（＝B0）漏、B0 改 max 也漏。\n"
      "- **#048 型（L6 類比）**＝L6 PERM（W6）命中、L6 U 漏、B0 改 max 也漏。109 條沒有 L12 PERM/IND，末層 #048 型只能在 11 條（T6）檢。\n")
    w("|型|事件（序列(組)：救回的層）|件數|組數|留一組後最少件數|")
    w("|---|---|---:|---:|---:|")
    for name, ids, desc in [("#797 型", sorted(t797), lambda i: f"{D.lab(i)}:{'/'.join(t797[i])}"),
                            ("#048 型（L6）", t048, D.lab)]:
        gs = {D.grp[i] for i in ids}
        loo = min((sum(1 for i in ids if D.grp[i] != g) for g in D.groups), default=0)
        w(f"|{name}|{' '.join(desc(i) for i in ids) or '—'}|{len(ids)}|{len(gs)}|{loo}|")
    w("")
    w("逐件名次（NMS 後第一個事件窗名次；≤K 為命中）\n")
    show = sorted(set(t797) | set(t048) | {i for i in D.ids if D.hit["B0max"][i] != D.hit["B0"][i]
                                             or D.hit["L6"][i] != D.hit["B0"][i] or D.hit["W6"][i] != D.hit["B0"][i]})
    cols = SINGLES + ["B0+L6/mean", "B0+W6/mean", "B0+W6/max"]
    w("|序列(組)|K|" + "|".join(cols) + "|")
    w("|---|---:|" + "|".join("---:" for _ in cols) + "|")
    for i in show:
        K = D.ev["B0", i]["K"]
        cells = []
        for c in cols:
            r = D.rank[c][i]
            cells.append(f"**{r}**" if 0 < r <= int(K) else str(r))
        w(f"|{D.lab(i)}|{K}|" + "|".join(cells) + "|")
    w("")


def t_fusion(D, w):
    w("## T5　P3 融合事件帳（前綴 robust z、Part V 規則；109 條，FP32）\n")
    w("救回拆「第二支單用已中」與「融合才中」；「第二支中、融合未保留」＝B0 漏、第二支中、融合漏；「兩支都中但融合流失」＝B0 中、第二支中、融合漏。\n")
    w("|融合|保留|救回（第二支已中）|救回（融合才中）|流失|仍漏|第二支中、融合未保留|兩支都中但融合流失|")
    w("|---|---:|---:|---:|---:|---:|---|---|")
    b = D.hit["B0"]
    for f in FUSIONS:
        s = f[3:].split("/")[0]
        h, h2 = D.hit[f], D.hit[s]
        keep = sum(1 for i in D.ids if b[i] and h[i])
        r2 = [i for i in D.ids if not b[i] and h[i] and h2[i]]
        rf = [i for i in D.ids if not b[i] and h[i] and not h2[i]]
        lost = [i for i in D.ids if b[i] and not h[i]]
        still = sum(1 for i in D.ids if not b[i] and not h[i])
        nk = [i for i in D.ids if not b[i] and h2[i] and not h[i]]
        both = [i for i in D.ids if b[i] and h2[i] and not h[i]]
        w(f"|{f}|{keep}|{len(r2)}|{len(rf)} {' '.join(D.lab(i) for i in rf)}|{len(lost)} {' '.join(D.lab(i) for i in lost)}|{still}|"
          f"{len(nk)}: {' '.join(D.lab(i) for i in nk) or '—'}|{len(both)}: {' '.join(D.lab(i) for i in both) or '—'}|")
    w("")


def t_ledger(D, w):
    t797, t048 = types(D)
    w("## T6b　分差帳本（§3.3 方法；FP32；融合後第一個通過 NMS 的事件窗 − 同一融合排名第 K 窗；z 單位）\n")
    w("列：#797 型、#048 型（L6）與 W6／L6 單用已中但平均融合未保留的事件。\n")
    focus = set(t797) | set(t048)
    for s in ("W6", "L6"):
        focus |= {i for i in D.ids if not D.hit["B0"][i] and D.hit[s][i] and not D.hit[f"B0+{s}/mean"][i]}
    w("|序列(組)|融合|K|融合名次|事件窗|第 K 窗|B0 分差|第二支分差|融合分差|")
    w("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    L = {(r["system"], r["id"]): r for r in D.ledger}
    for i in sorted(focus):
        for f in ("B0+L6/mean", "B0+W6/mean"):
            r = L.get((f, i))
            if r:
                w(f"|{D.lab(i)}|{f}|{r['K']}|{r['post_fused']}|{r['event_window']}|{r['kth_window']}|"
                  f"{float(r['delta_B0']):+.4f}|{float(r['delta_second']):+.4f}|{float(r['delta_fused']):+.4f}|")
    w("")


def t_archive(D, w):
    br = rows("b_ranks.csv", HERE / "out_archive")
    bvl = rows("b_vs_layer.csv")
    w("## T6　11 條封存（S-B，L6／L12h 為 FP16 快取）與 S-LAYER FP32 同序列對照\n")
    arms = ["B0", "L12h-U", "L12h-PERM", "L12h-IND", "L12h-FIX", "L6h-U", "L6h-PERM", "L6h-IND", "L6h-FIX"]
    tab = defaultdict(dict)
    for r in br:
        tab[r["short"]][r["arm"]] = r
    sha2id = {__import__("hashlib").sha256(i.encode()).hexdigest(): i for i in D.ids}
    w("|序列|K|" + "|".join(arms) + "|FP32 L6 U|FP32 W6|B0max|")
    w("|---|---:|" + "|".join("---:" for _ in arms) + "|---:|---:|---:|")
    for sh in sorted(tab):
        sid = sha2id[tab[sh]["B0"]["id_sha256"]]
        K = tab[sh]["B0"]["K"]
        cells = [(f"**{tab[sh][a]['post']}**" if tab[sh][a]["hit"] == "1" else tab[sh][a]["post"]) for a in arms]
        extra = [(f"**{D.rank[a][sid]}**" if D.hit[a][sid] else str(D.rank[a][sid])) for a in ("L6", "W6", "B0max")]
        w(f"|{D.lab(sid)}|{K}|" + "|".join(cells) + "|" + "|".join(extra) + "|")
    w("")
    w("FP16（S-B）對 FP32（S-LAYER）同序列候選窗均分（L6 U、W6）：\n")
    w("|序列|臂|窗數|最大絕對差|FP16 名次|FP32 名次|")
    w("|---|---|---:|---:|---:|---:|")
    for r in bvl:
        w(f"|{D.lab(r['id'])}|{r['arm']}|{r['n']}|{float(r['max_abs']):.2e}|{r['post_fp16']}|{r['post_fp32']}|")
    w("")
    w("**11 條上的型別**：#048 型（末層）＝L12h PERM/IND/FIX 任一命中、L12h U 漏、B0 max 漏："
      + (" ".join(D.lab(sha2id[tab[sh]['B0']['id_sha256']]) for sh in sorted(tab)
                  if any(tab[sh][a]["hit"] == "1" for a in ("L12h-PERM", "L12h-IND", "L12h-FIX"))
                  and tab[sh]["L12h-U"]["hit"] == "0" and not D.hit["B0max"][sha2id[tab[sh]['B0']['id_sha256']]]) or "—")
      + "；#797 型（FP16）＝L6h U 命中、L12h U/PERM/IND/FIX 全漏、B0 max 漏："
      + (" ".join(D.lab(sha2id[tab[sh]['B0']['id_sha256']]) for sh in sorted(tab)
                  if tab[sh]["L6h-U"]["hit"] == "1" and all(tab[sh][a]["hit"] == "0" for a in
                                                          ("L12h-U", "L12h-PERM", "L12h-IND", "L12h-FIX"))
                  and not D.hit["B0max"][sha2id[tab[sh]['B0']['id_sha256']]]) or "—") + "。\n")


def bootstrap(D, f, base, n=10000, seed=0):
    d = {g: mean(D.hit[f][s] - D.hit[base][s] for s in D.ids if D.grp[s] == g) for g in D.groups}
    rnd = random.Random(seed)
    vals = sorted(mean(d[rnd.choice(D.groups)] for _ in D.groups) for _ in range(n))
    return mean(d.values()), vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def t_boot(D, w):
    w("## T7　主要比較（事先指定）：B0＋W6 平均 vs B0，組配對重抽 10,000 次（seed 0）\n")
    est, lo, hi = bootstrap(D, "B0+W6/mean", "B0")
    verdict = "召回增益（下界 > 0）" if lo > 0 else "未定（區間跨零或下界 = 0）"
    w(f"|估計 pp|95% 區間|判讀|\n|---:|---|---|\n|{pp(est)}|[{pp(lo)}, {pp(hi)}]|{verdict}|\n")
    w("同法、僅供參考（探索、未校正）：\n")
    w("|比較|估計 pp|95% 區間|")
    w("|---|---:|---|")
    for f, b in [("B0+L6/mean", "B0"), ("L6", "B0"), ("W6", "B0"), ("B0max", "B0"), ("L6", "B0max"),
                 ("W6", "B0max"), ("B0+W6/mean", "B0max"), ("B0+L6/mean", "B0max")]:
        e, l, h = bootstrap(D, f, b)
        w(f"|{f} vs {b}|{pp(e)}|[{pp(l)}, {pp(h)}]|")
    w("")


def auc(pos, neg):
    if not pos or not neg:
        return None
    s = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return s / (len(pos) * len(neg))


def t_gate(D, w):
    G = {(r["second"], r["id"]): r for r in D.gates}
    w("## T8　閘門（最後做；只用 ViT 輸出衍生、無來源身分的序列級訊號）\n")
    w("g1 token 近鄰支持：既有快取無近鄰距離，**缺**。g2＝第二支前綴候選窗均分的 lag-1 自相關（跨窗一致性）；"
      "g3＝第二支前綴兩半 |Δmedian|/IQR（前綴穩定性）；g4＝合法參考數最小值（109 條全 ≥ 3，資料足以評分恆真，只作回退條件）。\n")
    w("**(a) 訊號能否區分救回與流失**（固定平均／取大下 B0 漏→融合中＝救回、B0 中→融合漏＝流失；AUC＝救回訊號較大的機率）\n")
    w("|融合|救回|流失|g2 AUC|g3 AUC|")
    w("|---|---:|---:|---:|---:|")
    for f in ["B0+W6/mean", "B0+W6/max", "B0+L6/mean", "B0+L6/max", "B0+L4/mean", "B0+L4/max"]:
        s = f[3:].split("/")[0]
        rec = [i for i in D.ids if not D.hit["B0"][i] and D.hit[f][i]]
        lost = [i for i in D.ids if D.hit["B0"][i] and not D.hit[f][i]]
        cells = []
        for g in ("g2_prefix_lag1", "g3_prefix_split"):
            a = auc([float(G[s, i][g]) for i in rec if G[s, i][g] != ""],
                    [float(G[s, i][g]) for i in lost if G[s, i][g] != ""])
            cells.append("無法計算（缺流失或救回）" if a is None else f"{a:.3f}")
        w(f"|{f}|{len(rec)}|{len(lost)}|{cells[0]}|{cells[1]}|")
    w("")
    w("**(b) 留一組閘門**：在其他 8 組上，從 g2、g3 的 25/50/75 分位與方向中選使（救回−流失）最大者（同分取 50 分位、≥），套到留出組；通過用固定融合，否則 B0。對照：固定融合、永遠 B0、打亂閘門（同通過比例，200 seeds）。\n")
    w("|融合|訊號|閘門命中|閘門組等權召回|固定融合|永遠 B0|打亂閘門平均 [min, max]|通過比例|")
    w("|---|---|---:|---:|---:|---:|---|---:|")
    for f in ["B0+W6/mean", "B0+W6/max", "B0+L6/mean", "B0+L6/max"]:
        s = f[3:].split("/")[0]
        for g in ("g2_prefix_lag1", "g3_prefix_split"):
            val = {i: float(G[s, i][g]) if G[s, i][g] != "" else None for i in D.ids}
            status = {i: (D.hit[f][i] - D.hit["B0"][i]) for i in D.ids}
            passed = {}
            for held in D.groups:
                tr = [i for i in D.ids if D.grp[i] != held and val[i] is not None]
                xs = sorted(val[i] for i in tr)
                best = None
                for q in (0.5, 0.25, 0.75):
                    thr = xs[min(len(xs) - 1, int(q * len(xs)))]
                    for direction in (1, -1):
                        net = sum(status[i] for i in tr if direction * (val[i] - thr) >= 0)
                        if best is None or net > best[0]:
                            best = (net, thr, direction)
                _, thr, direction = best
                for i in D.ids:
                    if D.grp[i] == held:
                        passed[i] = val[i] is not None and direction * (val[i] - thr) >= 0
            gh = {i: D.hit[f][i] if passed[i] else D.hit["B0"][i] for i in D.ids}
            frac = sum(passed.values()) / len(D.ids)
            rnd = random.Random(0)
            sh = []
            dec = [passed[i] for i in D.ids]
            for _ in range(200):
                rnd.shuffle(dec)
                hh = {i: D.hit[f][i] if p else D.hit["B0"][i] for i, p in zip(D.ids, dec)}
                sh.append(100 * D.grec(hh))
            w(f"|{f}|{g[:2]}|{sum(gh.values())}|{100 * D.grec(gh):.2f}|{100 * D.grec(D.hit[f]):.2f}|"
              f"{100 * D.grec(D.hit['B0']):.2f}|{mean(sh):.2f} [{min(sh):.2f}, {max(sh):.2f}]|{frac:.2f}|")
    w("")


def t_lnpost(D, w):
    p = HERE / "ln_post/out/eval.csv"
    if not p.exists():
        w("## T9　ln_post 小對照：尚無輸出\n")
        return
    ev = list(csv.DictReader(p.open()))
    xm = list(csv.DictReader((HERE / "ln_post/out/xmachine.csv").open()))
    hit = defaultdict(dict)
    rank = defaultdict(dict)
    for r in ev:
        hit[r["arm"]][r["id"]] = int(r["hit"])
        rank[r["arm"]][r["id"]] = int(r["rank_after_nms"])
    ids = sorted(hit["N12"])
    K = {r["id"]: r["K"] for r in ev}
    w(f"## T9　ln_post 小對照（lab A6000 同機重算全部臂；{len(ids)} 條 E1 小樣本，名單見 `ln_post/sample.csv`）\n")
    w("N12＝encoder 原生（＝ln_post(x12)，逐元素 bit-identical 已驗）＝lab B0；X12／X6＝原始殘差流；LN6＝ln_post(x6)；"
      "前綴各自擬合 PCW＋U x30。cos-＊＝同規則、不擬合 PCW（L2 正規化後 cosine）。N12max＝lab B0 改窗內 max。\n")
    w(f"跨機（只報不混）：lab N12 vs kuo B0 逐點最大差 {max(float(r['lab_N12_vs_kuo_B0']) for r in xm):.2e}；"
      f"lab X6 vs kuo LAYER L6 {max(float(r['lab_X6_vs_kuo_L6']) for r in xm):.2e}。\n")
    arms = ["N12", "N12max", "X12", "LN6", "X6", "cos-N12", "cos-X12", "cos-LN6", "cos-X6"]
    w("|臂|命中/" + str(len(ids)) + "|對 N12 補回|對 N12 流失|")
    w("|---|---:|---|---|")
    for a in arms:
        rec = [i for i in ids if hit[a][i] and not hit["N12"][i]]
        lost = [i for i in ids if hit["N12"][i] and not hit[a][i]]
        w(f"|{a}|{sum(hit[a].values())}|{' '.join(D.lab(i) for i in rec) or '—'}|{' '.join(D.lab(i) for i in lost) or '—'}|")
    w("")
    w("**分解**（命中狀態不同的序列數；同一 28 條）\n")
    w("|比較|意義|不同件數|淨（前者−後者）|")
    w("|---|---|---:|---:|")
    for a, b, m in [("X12", "N12", "末層的 ln_post 效應"), ("LN6", "X6", "L6 的 ln_post 效應"),
                    ("X6", "X12", "深度（都未 ln_post）"), ("LN6", "N12", "深度（都經 ln_post）"),
                    ("X6", "N12", "LAYER 的 L6 vs B0（深度＋ln_post）"), ("cos-X6", "cos-N12", "無白化時 L6 vs B0"),
                    ("cos-X6", "X6", "L6 去掉 PCW"), ("cos-N12", "N12", "B0 去掉 PCW")]:
        dif = sum(1 for i in ids if hit[a][i] != hit[b][i])
        net = sum(hit[a][i] - hit[b][i] for i in ids)
        w(f"|{a} vs {b}|{m}|{dif}|{net:+d}|")
    w("")
    w("逐件名次（粗體＝命中）\n")
    w("|序列(組)|K|" + "|".join(arms) + "|")
    w("|---|---:|" + "|".join("---:" for _ in arms) + "|")
    for i in ids:
        w(f"|{D.lab(i)}|{K[i]}|" + "|".join(f"**{rank[a][i]}**" if hit[a][i] else str(rank[a][i]) for a in arms) + "|")
    w("")


def t_layer_native(D, w):
    p = OUT / "layer_crosscheck.csv"
    if not p.exists():
        w("## T10　LAYER 自身表核對：尚未收件\n")
        return
    cc = rows("layer_crosscheck.csv")
    same = [r for r in cc if r["same_calibration"] == "1"]
    mism = [r for r in same if r["layer_hit"] != r["replay_hit"]]
    b0m = sum(r["layer_b0_hit"] != r["replay_b0_hit"] for r in cc)
    d = [abs(float(r["layer_ap"]) - float(r["replay_ap"])) for r in same if r["layer_ap"] and r["replay_ap"]]
    w("## T10　LAYER 自身表核對與 LAYER 原生融合（測試段 median/IQR 校準，另表）\n")
    w(f"- 單支（同校準無關）{len(same)} 列：命中不一致 {len(mism)}；B0 命中不一致 {b0m}；"
      f"AP（LAYER 的 TSB AUC-PR vs 本重播 sklearn AP）最大差 {max(d) if d else float('nan'):.2e}（{len(d)} 列）。\n")
    w("|LAYER 原生融合|命中/109|救回|流失|本重播（前綴校準）命中|")
    w("|---|---:|---:|---:|---:|")
    by = defaultdict(list)
    for r in cc:
        if r["same_calibration"] == "0":
            by[r["system"]].append(r)
    for s in sorted(by):
        rs = by[s]
        h = sum(int(r["layer_hit"]) for r in rs)
        rec = sum(1 for r in rs if r["layer_hit"] == "1" and r["layer_b0_hit"] == "0")
        lost = sum(1 for r in rs if r["layer_hit"] == "0" and r["layer_b0_hit"] == "1")
        w(f"|{s}|{h}|{rec}|{lost}|{sum(D.hit[s].values()) if s in D.hit else '—'}|")
    w("")


def build():
    D = Data()
    buf = io.StringIO()
    w = lambda s="": buf.write(s + "\n")  # noqa: E731
    w("# Opus P0／P3 表（由 `tables.py` 自 CSV 重建；探索、已曝光 E1）\n")
    w("組代號 g1…g9 依序列數遞減（同數按 ID 雜湊排序）；粗體名次＝在 K 內命中。\n")
    t_verify(D, w)
    t_arms(D, w, SINGLES, "## T2　單支（固定 U 讀出看層別；W6＝L6 PERM；B0max＝B0 改窗內 max）\n")
    t_arms(D, w, FUSIONS, "## T2b　B0＋第二支（前綴 robust z，平均／取大）\n")
    t_pairs(D, w)
    t_types(D, w)
    t_archive(D, w)
    t_ledger(D, w)
    t_fusion(D, w)
    t_boot(D, w)
    t_gate(D, w)
    t_lnpost(D, w)
    t_layer_native(D, w)
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    text = build()
    if a.check:
        old = (HERE / "tables.md").read_text(encoding="utf-8")
        if old != text:
            sys.exit("tables.md differs from rebuild")
        print("tables.md OK")
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
