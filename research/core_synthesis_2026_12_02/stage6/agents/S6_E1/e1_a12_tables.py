#!/usr/bin/env python3
"""Markdown tables for the S6-A12 results chapter (pure formatting of the result JSONs).

usage: e1_a12_tables.py DECOMP.json KB_PRETRAINED.json KB_RANDOM.json > tables.md
Every cell / contract / backbone is listed; nothing is selected.
"""
from __future__ import annotations

import json
import sys


def est(x, nd=4):
    if not x:
        return "—"
    lo, hi = x["ci"]
    point = x["estimate"] if "estimate" in x else x["point"]
    return f"{point:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]"


def val(x, nd=4):
    return "—" if x is None else f"{x:+.{nd}f}"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def grid_tables(d):
    cells = d["cells"]
    out = []
    for scale in ("raw", "z"):
        rows = []
        for n in cells:
            r = d["cell_results"][n]
            w, b = r["w1a"], r["w1bp_primary"]
            rows.append([
                n,
                est(w["normal_dq"][scale], 4 if scale == "raw" else 3),
                est(w["weak_dr"][scale], 4 if scale == "raw" else 3),
                est(w["normal_dr"][scale], 4 if scale == "raw" else 3),
                est(w["weak_df_minus_r1"][scale], 4 if scale == "raw" else 3),
                est(b["c_ctx"][scale], 4 if scale == "raw" else 3),
            ])
        out.append(f"#### 全部 24 個格子（{scale}；z＝該格自己的 A 臂 anchor IQR；W1a n＝40，W1b′ n＝13）\n\n" + table(
            ["格子（變體｜前處理）", "正常 ΔQ", "弱目標 ΔR", "正常重複 ΔR", "DF−R1（弱）", "C_ctx′"], rows))
    return "\n\n".join(out)


def geometry_table(d):
    rows = []
    for n in d["cells"]:
        g = d["cell_results"][n]["geometry"]
        m = lambda k: f"{g[k]['mean']:.3f}"  # noqa: E731
        rows.append([
            n, m("raw.mean_norm"), m("centered.mean_norm"), m("final.mean_norm"),
            m("raw.mean_pair_angle_deg"), m("centered.mean_pair_angle_deg"), m("final.mean_pair_angle_deg"),
            m("final.erank_centered"), m("final.participation_ratio_centered"),
        ])
    return table(["格子", "norm 原始", "norm 置中後", "norm 最終", "角度 原始(°)", "角度 置中後", "角度 最終", "有效 rank（最終，置中）", "participation ratio"], rows)


def margin_table(d):
    rows = []
    for n in d["cells"]:
        t = d["cell_results"][n]["tracking"]
        for arm in ("weak/A", "weak/B", "weak/DF_Q0"):
            if arm not in t:
                continue
            x = t[arm]
            rows.append([
                n, arm,
                est(x["margin_mean_eq"], 4), est(x["margin_mean_weighted"], 4),
                val(x["margin_positive_eq"]["estimate"], 3), val(x["margin_positive_weighted"]["estimate"], 3),
            ])
    return table(["格子", "臂", "副本−乾淨最近距離間隔（正＝副本更近；等權）", "間隔（讀出權重）", "副本較近的 patch 比例（等權）", "（權重）"], rows)


def tracking_tables(d):
    out = []
    names = list(d["contract_cells"].values())
    seen, uniq = set(), []
    for n in names:
        if n not in seen:
            seen.add(n)
            uniq.append(n)
    keys = ("k1_in_copy_window", "k3_in_copy_window", "k1_in_copy_shape", "k3_in_copy_shape")
    for arm in ("weak/B", "weak/DF_Q0", "weak/A", "normal/B"):
        rows = []
        for n in uniq:
            t = d["cell_results"][n]["tracking"].get(arm)
            if not t:
                continue
            row = [n]
            for k in keys:
                row.append(f"{t[k + '_eq']['estimate']:.3f} / {t[k + '_weighted']['estimate']:.3f}")
            row.append(f"{t['weight_mass']['estimate']:.3f}")
            rows.append(row)
        out.append(f"**{arm}**（等權 / 讀出權重加權；40 組平均；weak/A 沒有貼入事件，其「形狀內」比例只是該足跡位置被選中的機率基線；DF_Q0 為不相似異常對照）\n\n" + table(
            ["契約格子", "最近窗在副本槽（k1）", "第 3 近窗在副本槽（k3）", "最近 patch 在副本事件形狀內（k1）", "（k3）", "45 patch 的讀出權重總和"], rows))
    return "\n\n".join(out)


def decomposition_tables(d):
    out = []
    for label, ests in (("w1a", ("normal_dq", "weak_dr", "weak_df_minus_r1")), ("w1bp_primary", ("c_ctx", "c_ctx_minus_mask"))):
        c = d["decomposition"][label]["contrasts"]
        rows = []
        for name, entry in c.items():
            rows.append([name] + [est(entry[e]["raw"]) for e in ests] + [est(entry[ests[1]]["z_std"], 3)])
        out.append(f"**{label}**（raw 尺度；最後一欄為 {ests[1]} 的標準 CLIP 尺度 z_std）\n\n" + table(
            ["對比"] + list(ests) + [f"{ests[1]} z_std"], rows))
        share = d["decomposition"][label]["geometry_share_of_pipeline_total"]
        rows = []
        for k, v in share.items():
            if not v:
                continue
            rows.append([k, f"{v['geometry_effect_mean']:+.5f}", f"{v['pipeline_total_mean']:+.5f}", val(v["ratio"], 3), "—" if v["ratio_ci"] is None else f"[{v['ratio_ci'][0]:+.2f}, {v['ratio_ci'][1]:+.2f}]"])
        out.append("幾何效應占管線總效應的比例（geometry＝v(own,own)−v(a,a)；total＝v(own,own)−a）\n\n" + table(["變體/估計量", "幾何效應", "管線總效應", "比例", "比例 CI"], rows))
    return "\n\n".join(out)


def seamx_tables(d):
    out = []
    names = []
    for n in d["contract_cells"].values():
        if n not in names:
            names.append(n)
    cr = d["seam_x_remote_construction"]
    out.append(f"可構造 {cr['constructible']}／{cr['w1bp_eligible']} 組；不可構造：{cr['unconstructible'] or '無'}；接縫邊界跳躍通過 {cr['boundary_jump_ok_groups']} 組。\n")
    for subset in ("all_constructible", "seam_quality_subset"):
        for scale in ("raw", "z"):
            rows = []
            for n in names:
                sx = d["cell_results"][n].get("seam_x_remote")
                if not sx:
                    continue
                e = sx[subset]
                w = e[scale]["wave"]
                f = e[scale]["fill"]
                nd = 4 if scale == "raw" else 3
                rows.append([
                    n,
                    est(w["c_ctx_original"], nd),
                    est(w["remote_effect_seam_matching"], nd), est(w["remote_effect_seam_mismatching"], nd),
                    est(w["near_effect_remote_matching"], nd), est(w["near_effect_remote_mismatching"], nd),
                    est(w["interaction"], nd),
                    est(f["remote_main"], nd), est(e[scale]["wave_minus_fill"]["remote_main"], nd),
                ])
            if rows:
                out.append(f"**{subset}（n＝{d['cell_results'][names[0]]['seam_x_remote'][subset]['n_groups']}），{scale}**\n\n" + table(
                    ["契約格子", "原始 C_ctx′（r＝n）", "遠端效應｜接縫相容", "遠端效應｜接縫不相容", "近端/接縫效應｜遠端相容", "近端/接縫效應｜遠端不相容", "遠端×接縫交互", "遠端（只改填充值）", "遠端：波形−填充值"], rows))
    return "\n\n".join(out)


def kb_tables(kb_sets):
    out = []
    for name, e in kb_sets:
        st = e["a12_analysis"]["stratified"]
        out.append(f"##### {name}\n")
        for version in ("query_only", "symmetric"):
            for target in ("normal", "weak"):
                rows = []
                strat = st[version][target]
                est_name = f"{target}_dq"
                for sname, s in strat.items():
                    if sname.startswith("_") or "specific_reduction" not in s:
                        continue
                    x = s["specific_reduction"][est_name]
                    rows.append([
                        sname, s["n_groups"], s["n_sets"],
                        val(x["reduction_spike"]["point"], 3), val(x["reduction_control_mean"]["point"], 3), val(x["specific_reduction"]["point"], 3),
                        est(x["raw_difference"]["specific_raw_difference_control_minus_spike"], 4),
                        x["ratio_interpretation"]["status"],
                    ])
                out.append(f"{version} / {target} ΔQ\n\n" + table(["對照分層", "組", "對照集數", "尖峰縮減", "對照均縮減", "特異縮減", "raw 特異差(對照−尖峰) [CI]", "比值閘"], rows))
        assoc = st["query_only"]["normal"]["_within_group_distance_association"]
        out.append("組內控制集「與計分欄最小距離」和阻擋後 ΔQ 的 Spearman（描述）：" + json.dumps(assoc) + "\n")
    return "\n\n".join(out)


def main():
    d = json.load(open(sys.argv[1]))
    kb = []
    for path in sys.argv[2:]:
        for name, e in json.load(open(path))["backbones"].items():
            kb.append((name, e))
    print("### 1. residual × 幾何格子\n")
    print(grid_tables(d))
    print("\n### 1b. 分解對比\n")
    print(decomposition_tables(d))
    print("\n### 1c. norm、角度、有效 rank（含置中前後與白化後；40 組平均）\n")
    print(geometry_table(d))
    print("\n### 1d. 副本與乾淨的最近距離間隔\n")
    print(margin_table(d))
    print("\n### 2. 實際匹配 patch 追蹤\n")
    print(tracking_tables(d))
    print("\n### 3. 接縫 × 遠端 context\n")
    print(seamx_tables(d))
    print("\n### 4. key-block 補充（含逐組分數於 JSON 的 `a12_per_group`）\n")
    print(kb_tables(kb))


if __name__ == "__main__":
    main()
