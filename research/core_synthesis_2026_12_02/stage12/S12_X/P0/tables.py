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
        self.cut = {r["id"]: int(r["train_end"]) for r in self.verify}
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
        al = rows("pr123_review6_aliases.csv", HERE.parents[1] / "reviews")
        self.sha = {r["id"]: r["input_sha256"] for r in al}
        self.pilot = {r["id"] for r in al if r["pilot_wave"] == "1"}
        assert set(self.sha) == set(self.ids) and len(set(self.sha.values())) == 78 and len(self.pilot) == 15
        self.inputs = sorted(set(self.sha.values()))
        self.g2 = next(g for g, n in self.gname.items() if n == "g2")
        self.nog2 = [i for i in self.ids if self.grp[i] != self.g2]
        self.by_input = defaultdict(list)
        for i in self.ids:
            self.by_input[self.sha[i]].append(i)

    def irec(self, h, ids=None):
        """Each input equal weight: mean over its cut points, then over inputs."""
        ids = set(self.ids if ids is None else ids)
        vals = [mean(h[i] for i in self.by_input[x] if i in ids) for x in self.inputs
                if any(i in ids for i in self.by_input[x])]
        return mean(vals), len(vals)

    def grec_sub(self, h, base, ids):
        gs = [g for g in self.groups if any(self.grp[i] == g for i in ids)]
        return mean(mean(h[i] - base[i] for i in ids if self.grp[i] == g) for g in gs)

    def inputs_where(self, pred, ids=None):
        """(#inputs where pred holds at >=1 observed cut, #inputs where it holds at all cuts)."""
        ids = set(self.ids if ids is None else ids)
        anyc = allc = 0
        for x in self.inputs:
            m = [i for i in self.by_input[x] if i in ids]
            if not m:
                continue
            v = [bool(pred(i)) for i in m]
            anyc += any(v)
            allc += all(v)
        return anyc, allc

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
    w("去重欄：每份輸入等權＝同 SHA 先在切點間平均、再平均 78 份；補回／流失輸入＝至少一切點／所有切點；扣先導＝按 SHA 扣 15 個 ID 後的 94 ID／67 輸入命中。"
      "**去 g2**（事後敏感度，CUT 發現 g2 的 13 份輸入近乎同一底圖）＝去掉 g2 的 25 個 ID 後的命中/84、8 組等權 Δ vs B0、補/失。\n")
    w("|系統|命中/109|組等權召回|Δ vs B0 (pp)|留一組範圍|最大單組貢獻|補回|流失|每份輸入等權|補回輸入（任一/全部切點）|流失輸入（任一/全部）|扣先導命中/94|去 g2 命中/84|去 g2 Δ pp|去 g2 補/失|AP 序列均|完全正常入選窗|前綴 p99 超標點|超標段|")
    w("|---|---:|---:|---:|---|---|---:|---:|---:|---|---|---:|---:|---:|---|---:|---:|---:|---:|")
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
        ra, rl = D.inputs_where(lambda i: h[i] and not b[i])
        la, ll = D.inputs_where(lambda i: b[i] and not h[i])
        npil = sum(h[i] for i in D.ids if i not in D.pilot)
        w(f"|{s}|{sum(h.values())}|{100 * D.grec(h):.2f}|{pp(d)}|[{pp(lo)}, {pp(hi)}]|{D.gname[gm]} {pp(gc)}|{rec}|{lost}|"
          f"{100 * D.irec(h)[0]:.2f}|{ra}/{rl}|{la}/{ll}|{npil}|{sum(h[i] for i in D.nog2)}|{pp(D.grec_sub(h, b, D.nog2))}|"
          f"{sum(1 for i in D.nog2 if h[i] and not b[i])}/{sum(1 for i in D.nog2 if b[i] and not h[i])}|{ap}|{fn}|{fp}|{sg}|")
    w("")


def pair_lists(D, a, base):
    ha, hb = D.hit[a], D.hit[base]
    rec = [i for i in D.ids if ha[i] and not hb[i]]
    lost = [i for i in D.ids if hb[i] and not ha[i]]
    return rec, lost


def t_pairs(D, w):
    w("## T3　三組逐件配對（Dot；109 條，FP32，U＝不限位置 patch）\n")
    w("對照 (i) B0 改窗內 max；(ii) 末層同讀出（U 臂對 L12＝B0；W6 的末層 PERM 在 109 條為**缺格**）；(iii) L6 U。淨差＝組等權召回差，附留一組範圍。\n")
    w("|臂|對照|補回（序列(組)）|流失|淨差 pp|留一組範圍|補回輸入 任一/全部切點|流失輸入 任一/全部|去 g2 補/失|去 g2 淨差 pp|")
    w("|---|---|---|---|---:|---|---|---|---|---:|")
    for a in ["L4", "L6", "L8", "L10", "M5", "W6", "B0max"]:
        for base in ["B0max", "L12", "L6"]:
            if a == base or (a == "W6" and base == "L12"):
                if a == "W6" and base == "L12":
                    w("|W6|L12 PERM|缺格（109 條無 L12 OM-PERM）|—|—|—|—|—|—|—|")
                continue
            rec, lost = pair_lists(D, a, base)
            d, lo, hi, _, _ = D.delta_logo(D.hit[a], D.hit[base])
            ha, hb = D.hit[a], D.hit[base]
            ra, rl = D.inputs_where(lambda i: ha[i] and not hb[i])
            la, ll = D.inputs_where(lambda i: hb[i] and not ha[i])
            w(f"|{a}|{base}|{' '.join(D.lab(i) for i in rec) or '—'}|{' '.join(D.lab(i) for i in lost) or '—'}|{pp(d)}|[{pp(lo)}, {pp(hi)}]|{ra}/{rl}|{la}/{ll}|"
              f"{sum(1 for i in D.nog2 if ha[i] and not hb[i])}/{sum(1 for i in D.nog2 if hb[i] and not ha[i])}|{pp(D.grec_sub(ha, hb, D.nog2))}|")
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
    for name, ids, desc in [("#797 型（逐 ID，原規則）", sorted(t797), lambda i: f"{D.lab(i)}:{'/'.join(t797[i])}"),
                            ("#048 型（L6，逐 ID）", t048, D.lab)]:
        gs = {D.grp[i] for i in ids}
        loo = min((sum(1 for i in ids if D.grp[i] != g) for g in D.groups), default=0)
        w(f"|{name}|{' '.join(desc(i) for i in ids) or '—'}|{len(ids)}|{len(gs)}|{loo}|")
    w("")
    w("**跨切點嚴格版（第六次審查 §1.1）**：同一輸入 SHA 的所有已觀察切點都成立才算；否則標「切點特定」，並列出同輸入其他切點的狀態。\n")
    w("|逐 ID 事件|同輸入的切點（ID：B0/B0max/L6/W6 名次，K）|嚴格判定|")
    w("|---|---|---|")
    def cond797(i):
        return any(D.hit[a][i] for a in ("L4", "L6", "L8", "L10", "M5")) and not D.hit["B0"][i] and not D.hit["B0max"][i]
    def cond048(i):
        return D.hit["W6"][i] and not D.hit["L6"][i] and not D.hit["B0max"][i]
    strict = {}
    for name, ids, cond in (("#797", sorted(t797), cond797), ("#048", t048, cond048)):
        for i in ids:
            sibs = D.by_input[D.sha[i]]
            cell = "；".join(f"{D.short(j)} cut={D.cut[j]}："
                            + "/".join(str(D.rank[a][j]) for a in ("B0", "B0max", "L6", "W6")) + f"，K={D.ev['B0', j]['K']}"
                            for j in sibs)
            ok = all(cond(j) for j in sibs)
            single = len(sibs) == 1
            verdict = ("成立（僅一個切點，未經第二切點檢驗）" if single and ok else "成立（所有切點）" if ok else "切點特定")
            strict.setdefault(name, set())
            if ok:
                strict[name].add(D.sha[i])
            w(f"|{name} 型 {D.lab(i)}|{cell}|{verdict}|")
    w("")
    w(f"嚴格版剩餘輸入數：#797 型 {len(strict.get('#797', ()))} 份、#048 型 {len(strict.get('#048', ()))} 份（#048／#364 為同一輸入）。"
      f"其中屬先導輸入的：{sum(1 for x in strict.get('#797', set()) | strict.get('#048', set()) if any(i in D.pilot for i in D.by_input[x]))} 份。\n")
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
    w("|融合|保留|救回（第二支已中）|救回（融合才中）|流失|仍漏|第二支中、融合未保留|兩支都中但融合流失|救回/流失 輸入（任一切點）|去 g2 救回/流失|")
    w("|---|---:|---:|---:|---:|---:|---|---|---|---|")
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
          f"{len(nk)}: {' '.join(D.lab(i) for i in nk) or '—'}|{len(both)}: {' '.join(D.lab(i) for i in both) or '—'}|"
          f"{D.inputs_where(lambda i: h[i] and not b[i])[0]}/{D.inputs_where(lambda i: b[i] and not h[i])[0]}|"
          f"{sum(1 for i in D.nog2 if h[i] and not b[i])}/{sum(1 for i in D.nog2 if b[i] and not h[i])}|")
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


def exact_percentiles(D, f, base):
    """Exact group bootstrap: all 9^9 ordered resamples by integer convolution (Fractions)."""
    from fractions import Fraction
    d = [sum(Fraction(D.hit[f][s] - D.hit[base][s]) for s in D.ids if D.grp[s] == g) /
         sum(1 for s in D.ids if D.grp[s] == g) for g in D.groups]
    n = len(d)
    dist = {Fraction(0): 1}
    for _ in range(n):
        nxt = defaultdict(int)
        for v, c in dist.items():
            for x in d:
                nxt[v + x] += c
        dist = nxt
    total = n ** n
    acc, lo, hi = 0, None, None
    for v in sorted(dist):
        acc += dist[v]
        if lo is None and acc * 40 >= total:
            lo = v / n
        if hi is None and acc * 40 >= 39 * total:
            hi = v / n
    return float(lo), float(hi), total


def t_boot(D, w):
    w("## T7　主要比較（事先指定）：B0＋W6 平均 vs B0，組配對重抽 10,000 次（seed 0）\n")
    est, lo, hi = bootstrap(D, "B0+W6/mean", "B0")
    verdict = "召回增益（下界 > 0）" if lo > 0 else "未定（區間跨零或下界 = 0）"
    elo, ehi, tot = exact_percentiles(D, "B0+W6/mean", "B0")
    w(f"|估計 pp|95% 區間（seed 0，主）|精確列舉百分位（{tot:,} 個有序重抽，並列）|判讀|\n|---:|---|---|---|\n"
      f"|{pp(est)}|[{pp(lo)}, {pp(hi)}]|[{pp(elo)}, {pp(ehi)}]|{verdict}；不採有利版本|\n")
    w(f"事後敏感度（不取代主比較）：去 g2 後 8 組等權估計 {pp(D.grec_sub(D.hit['B0+W6/mean'], D.hit['B0'], D.nog2))} pp；"
      f"每份輸入等權差 {pp(D.irec(D.hit['B0+W6/mean'])[0] - D.irec(D.hit['B0'])[0])} pp。\n")
    w("同法、僅供參考（探索、未校正）：\n")
    w("|比較|估計 pp|95% 區間（seed 0）|精確列舉|")
    w("|---|---:|---|---|")
    for f, b in [("B0+L6/mean", "B0"), ("L6", "B0"), ("W6", "B0"), ("B0max", "B0"), ("L6", "B0max"),
                 ("W6", "B0max"), ("B0+W6/mean", "B0max"), ("B0+L6/mean", "B0max")]:
        e, l, h = bootstrap(D, f, b)
        el, eh, _ = exact_percentiles(D, f, b)
        w(f"|{f} vs {b}|{pp(e)}|[{pp(l)}, {pp(h)}]|[{pp(el)}, {pp(eh)}]|")
    w("")


def auc(pos, neg):
    if not pos or not neg:
        return None
    s = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return s / (len(pos) * len(neg))


def t_gate(D, w):
    G = {(r["second"], r["id"]): r for r in D.gates}
    w("## T8　閘門（最後做；只用 ViT 輸出衍生、無來源身分的序列級訊號）\n")
    w("**第六次審查後停止**：不再調整 B0／固定平均的閘門或融合權重；本節只保留原計算作紀錄。"
      "**偏離揭露**：PLAN §7 的 g2 原定為「候選窗與左右鄰窗前綴 z 均值的最小值」，實作改成前綴相鄰窗均分 lag-1 自相關"
      "（重疊 180/240 時獨立雜訊的母體相關即約 .75，鑑別力有限）；g4 取全體編碼窗的合法參考最小值（本批與測試查詢最小值相同，全 ≥ 3，等於恆真）；g1 缺。\n")
    w("g1 token 近鄰支持：既有快取無近鄰距離，**缺**。g2＝第二支前綴候選窗均分的 lag-1 自相關（跨窗一致性）；"
      "g3＝第二支前綴兩半 |Δmedian|/IQR（前綴穩定性）；g4＝合法參考數最小值（109 條全 ≥ 3，資料足以評分恆真，只作回退條件）。\n")
    w("**(a) 訊號能否區分救回與流失**（**全池描述值**，非留組估計；B0 漏→融合中＝救回、B0 中→融合漏＝流失）。"
      "平均融合 0 流失、取大 1 流失且 9 個留出組沒有任何一組同時有救回與流失，**留組 AUC 不可估**；.857 只描述全池 7 救對 1 失。\n")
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
    w("**(b) 留一組閘門（紀錄，不作選法）**：在其他 8 組上，從 g2、g3 的 25/50/75 分位與方向中選使（救回−流失）最大者（同分取 50 分位、≥），套到留出組；通過用固定融合，否則 B0。對照：固定融合、永遠 B0、打亂閘門（同通過比例，200 seeds）。\n")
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
    w("**抽樣偏離揭露**：PLAN §6 原定「含 #797 型／L6 補回或流失事件的序列＋每組至多 1 條對照」；實際 `make_sample.py` 另納入 9 個只有 L6 與 B0max 不同的 ID。"
      "L6≠B0 的 16 個 ID 全數入樣，下表 X6／LN6 對 N12 的 15 勝 1 敗（+14）**由選樣決定，不是新增益**。28 個 ID 只有 24 份輸入。"
      "結論只用同樣本內的成對分解：**單靠 ln_post 解釋不了 L6 與 B0 的差異，PCW 與讀出幾何仍待查。**\n")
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


def t_short(D, w):
    p = OUT / "short_events.csv"
    if not p.exists():
        w("## T11　SHORT 重畫對照：尚未收件\n")
        return
    se = rows("short_events.csv")
    hit, rank, views, usable = defaultdict(dict), defaultdict(dict), defaultdict(int), defaultdict(int)
    for r in se:
        hit[r["system"]][r["id"]] = int(r["hit"])
        rank[r["system"]][r["id"]] = int(r["rank_after_nms"])
        if "/" not in r["system"]:
            views[r["system"]] += int(r["n_views"])
            usable[r["system"]] += int(r["usable"])
    T = sum(int(r["T"]) for r in D.verify)
    b0v = sum(int(r["n_views"]) for r in D.verify)
    w("## T11　SHORT 重畫分支（非單次編碼；視覺成本對照，同一評估規則重算）\n")
    w(f"B0 編碼 {b0v} 窗（每千點 {1000 * b0v / T:.2f}）。不可用序列（覆蓋或合法參考不足）：單支記漏、融合回退 B0。\n")
    w("|系統|可用序列|額外編碼窗（每千點）|命中/109|組等權 Δ vs B0 pp|留一組範圍|補回|流失|")
    w("|---|---:|---|---:|---:|---|---:|---:|")
    b = D.hit["B0"]
    for s in ["G120", "B0+G120/mean", "B0+G120/max", "G60", "B0+G60/mean", "B0+G60/max"]:
        h = hit[s]
        d, lo, hi, _, _ = D.delta_logo(h, b)
        g = s.split("+")[-1].split("/")[0]
        w(f"|{s}|{usable[g]}|{views[g]} ({1000 * views[g] / T:.2f})|{sum(h.values())}|{pp(d)}|[{pp(lo)}, {pp(hi)}]|"
          f"{sum(1 for i in D.ids if h[i] and not b[i])}|{sum(1 for i in D.ids if b[i] and not h[i])}|")
    sp = HERE / "in_short/event_results.csv"
    if sp.exists():
        sr = {(r["system"], r["id"]): r["system_hit"] for r in csv.DictReader(sp.open())}
        ks = [k for k in sr if k[0].startswith("G")]
        mm = sum(sr[k] != str(hit["B0+" + k[0]][k[1]]) for k in ks)
        w(f"\n與 SHORT 自身 `event_results.csv` 逐件核對（G120/G60 × mean/max）：{len(ks)} 列，不一致 {mm}。")
    t797, t048 = types(D)
    w("")
    w("#797 型／#048 型事件在重畫分支的名次（粗體＝命中）：\n")
    cols = ["G120", "G60", "B0+G120/mean", "B0+G60/mean"]
    w("|序列(組)|K|" + "|".join(cols) + "|")
    w("|---|---:|" + "|".join("---:" for _ in cols) + "|")
    for i in sorted(set(t797) | set(t048)):
        w(f"|{D.lab(i)}|{D.ev['B0', i]['K']}|" + "|".join(
            f"**{rank[c][i]}**" if hit[c][i] else str(rank[c][i]) for c in cols) + "|")
    w("")


def t_changes(D, w):
    old_p = HERE / "out_v1_prefixsum/arms.csv"
    w("## T0　窗均值改為逐窗 float64 直接平均後的變化，與同分敏感度\n")
    if old_p.exists():
        old = {(r["system"], r["id"]): r for r in rows("arms.csv", HERE / "out_v1_prefixsum")}
        oev = {(r["system"], r["id"]): r for r in rows("events.csv", HERE / "out_v1_prefixsum")}
        ch = [(k, old[k]["selected"], D.arm[k]["selected"]) for k in D.arm if old[k]["selected"] != D.arm[k]["selected"]]
        hc = [k for k in D.ev if oev[k]["hit"] != D.ev[k]["hit"]]
        w(f"- 前綴和版（`out_v1_prefixsum/`）對直接平均版：{len(D.arm)} 個系統×序列中，入選窗清單不同 {len(ch)} 個，命中不同 {len(hc)} 個。\n")
        if ch:
            w("|系統|序列(組)|舊入選起點|新入選起點|命中 舊→新|")
            w("|---|---|---|---|---|")
            for k, a, b in ch:
                w(f"|{k[0]}|{D.lab(k[1])}|{a}|{b}|{oev[k]['hit']}→{D.ev[k]['hit']}|")
            w("")
    tie = [(k, r) for k, r in D.ev.items() if r["hit"] != r["hit_tie_late"] or r["hit"] != r["hit_tie_adverse"]]
    nt = sum(1 for r in D.ev.values() if int(r["n_tied_with_kth"]) > 1)
    nm = sum(int(r["n_missing_windows"]) for r in D.ev.values())
    w(f"- 同分：第 K 窗分數有其他窗同分的系統×序列 {nt} 個；命中在取早／取晚／最不利三規則間不同的 {len(tie)} 個；缺值窗合計 {nm}。\n")
    if tie:
        w("|系統|序列(組)|取早|取晚|最不利|與第 K 窗同分窗數|")
        w("|---|---|---:|---:|---:|---:|")
        for k, r in sorted(tie):
            w(f"|{k[0]}|{D.lab(k[1])}|{r['hit']}|{r['hit_tie_late']}|{r['hit_tie_adverse']}|{r['n_tied_with_kth']}|")
        w("")


def load_windows():
    import gzip
    import struct
    idx = json.loads((OUT / "windows_index.json").read_text())
    raw = gzip.decompress((OUT / "windows.f64.gz").read_bytes())
    def get(sid, name):
        m = idx["records"][f"{sid}|{name}"]
        return list(struct.unpack_from(f"<{m['n']}d", raw, m["offset"])), m["first"]
    return get


def kept_order(v, first):
    order = sorted(range(len(v)), key=lambda i: (-(v[i] if v[i] == v[i] else float("-inf")), i))
    kept = []
    for i in order:
        if v[i] != v[i]:
            continue
        if all(abs(i - j) >= 2 for j in kept):
            kept.append(i)
    return [first + 60 * i for i in kept]


def union_len(starts):
    iv = sorted((s, s + 240) for s in starts)
    tot, cur = 0, None
    for a, b in iv:
        if cur is None or a > cur[1]:
            if cur:
                tot += cur[1] - cur[0]
            cur = [a, b]
        else:
            cur[1] = max(cur[1], b)
    return tot + (cur[1] - cur[0] if cur else 0)


def coverage_cap(D):
    """Writes out/coverage_cap.csv; needs out/windows.f64.gz (lab artifact). Run via coverage_cap.py."""
    get = load_windows()
    res = defaultdict(lambda: defaultdict(int))
    for i in D.ids:
        K = int(D.ev["B0", i]["K"])
        a, b = int(D.ev["B0", i]["event_start"]), int(D.ev["B0", i]["event_stop"])
        orders = {m: kept_order(*get(i, m)) for m in ("W6", "B0max")}
        cap_same = min(union_len(orders[m][:K]) for m in orders)
        for cname, cap in (("same", cap_same), ("k", 240 + 120 * (K - 1))):
            for m, o in orders.items():
                take = []
                for s0 in o:
                    if union_len(take + [s0]) > cap:
                        break
                    take.append(s0)
                pts = set()
                for s0 in take:
                    pts.update(range(s0, s0 + 240))
                res[cname, m]["win"] += len(take)
                res[cname, m]["cov"] += union_len(take)
                res[cname, m]["normal"] += len(pts) - len(pts & set(range(a, b)))
                res[cname, m]["hit"] += int(any(s0 < b and s0 + 240 > a for s0 in take))
    with (OUT / "coverage_cap.csv").open("w", newline="") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(["cap", "method", "win", "cov", "normal", "hit"])
        for (c, m), r in sorted(res.items()):
            wr.writerow([c, m, r["win"], r["cov"], r["normal"], r["hit"]])


def t_firstwin(D, w):
    w("## T12　描述性補表（事後、已曝光）：W6 對 B0max 每條第一窗與同覆蓋上限\n")
    w("第一窗＝離線分數排名第一的窗（非時間最早告警）。\n")
    w("|子集|ID／輸入|W6 第一窗中|B0max 第一窗中|W6 補|W6 失|組等權差 pp|完整 K：W6／B0max|")
    w("|---|---|---:|---:|---:|---:|---:|---|")
    for name, ids in (("全部", D.ids), ("按 SHA 扣先導", [i for i in D.ids if i not in D.pilot]),
                      ("去 g2", D.nog2), ("去 g2 且扣先導", [i for i in D.nog2 if i not in D.pilot])):
        f6 = {i: int(D.rank["W6"][i] == 1) for i in D.ids}
        fm = {i: int(D.rank["B0max"][i] == 1) for i in D.ids}
        gs = [g for g in D.groups if any(D.grp[i] == g for i in ids)]
        dg = mean(mean(f6[i] - fm[i] for i in ids if D.grp[i] == g) for g in gs)
        w(f"|{name}|{len(ids)}／{len({D.sha[i] for i in ids})}|{sum(f6[i] for i in ids)}|{sum(fm[i] for i in ids)}|"
          f"{sum(1 for i in ids if f6[i] and not fm[i])}|{sum(1 for i in ids if fm[i] and not f6[i])}|{pp(dg)}|"
          f"{sum(D.hit['W6'][i] for i in ids)}／{sum(D.hit['B0max'][i] for i in ids)}|")
    w("")
    res = defaultdict(dict)
    for r in rows("coverage_cap.csv"):
        res[r["cap"], r["method"]] = {k: int(r[k]) for k in ("win", "cov", "normal", "hit")}
    w("同覆蓋上限診斷：每條上限＝兩方法 K 窗覆蓋長度的較小值，按名次取窗、遇第一個超額窗即停（不跳窗、不看標籤）；另列只依 K 的上限 240+120(K−1)。\n")
    w("|上限|方法|實取窗|覆蓋點|其中正常點|命中|")
    w("|---|---|---:|---:|---:|---:|")
    for cname, lab in (("same", "同逐條覆蓋"), ("k", "240+120(K−1)")):
        for m in ("W6", "B0max"):
            r = res[cname, m]
            w(f"|{lab}|{m}|{r['win']}|{r['cov']}|{r['normal']}|{r['hit']}|")
    w("")


def t_length(D, w):
    w("## T13　按事件長度分列（命中/ID；輸入數為去重後）\n")
    bins = (("1 點", 1, 1), ("2–59 點", 2, 59), ("≥60 點", 60, 10 ** 9))
    L = {i: int(D.ev["B0", i]["event_stop"]) - int(D.ev["B0", i]["event_start"]) for i in D.ids}
    se = rows("short_events.csv") if (OUT / "short_events.csv").exists() else []
    sh = defaultdict(dict)
    for r in se:
        sh[r["system"]][r["id"]] = int(r["hit"])
    systems = ["B0", "B0max", "L6", "W6", "B0+W6/mean", "B0+L6/mean"] + [s for s in ("G120", "G60", "B0+G120/mean", "B0+G60/mean") if s in sh]
    w("|長度|ID／輸入|" + "|".join(systems) + "|至少一法中|")
    w("|---|---|" + "|".join("---:" for _ in systems) + "|---:|")
    allsys = list(D.hit) + list(sh)
    for lab, lo, hi in bins:
        ids = [i for i in D.ids if lo <= L[i] <= hi]
        cells = [sum((D.hit.get(s) or sh[s])[i] for i in ids) for s in systems]
        anyh = sum(1 for i in ids if any((D.hit.get(s) or sh[s]).get(i, 0) for s in allsys))
        w(f"|{lab}|{len(ids)}／{len({D.sha[i] for i in ids})}|" + "|".join(map(str, cells)) + f"|{anyh}|")
    w("")
    w("「至少一法中」是知道答案後的聯集，不是一個方法的成績；長度與來源組混雜。\n")


def build():
    D = Data()
    buf = io.StringIO()
    w = lambda s="": buf.write(s + "\n")  # noqa: E731
    w("# Opus P0／P3 表（由 `tables.py` 自 CSV 重建；探索、已曝光 E1）\n")
    w("組代號 g1…g9 依序列數遞減（同數按 ID 雜湊排序）；粗體名次＝在 K 內命中。\n")
    t_verify(D, w)
    t_changes(D, w)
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
    t_short(D, w)
    t_firstwin(D, w)
    t_length(D, w)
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
