#!/usr/bin/env python3
"""Turn the E1 result JSON(s) into the markdown tables of the report results chapter.

Pure formatting: no new estimates are computed except the S6-A8.7 ratio gate applied
to the first-run (CLS-blocking) key-block entries, whose JSON predates that gate.

usage: e1_result_tables.py MAIN.json [KB_TARGET_FIXED.json] > tables.md
"""
from __future__ import annotations

import json
import sys


def f(x, nd=3):
    return "—" if x is None else f"{x:+.{nd}f}"


def est(entry, nd=3):
    """entry: bootstrap summary dict {estimate, ci, ...}"""
    if entry is None:
        return "—"
    lo, hi = entry["ci"]
    value = entry["estimate"] if "estimate" in entry else entry["point"]
    return f"{value:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


W1A_ROWS = (
    ("normal_dq", "正常 ΔQ"),
    ("normal_dr", "正常重複 ΔR（B−A，正常目標）"),
    ("normal_i", "I（正常）"),
    ("weak_dq", "弱目標 ΔQ"),
    ("weak_dr", "弱目標 ΔR（遮蔽）"),
    ("weak_i", "I（弱）"),
    ("weak_df_minus_r1", "DF−R1（弱）"),
)


def w1a_tables(main, contract, scale):
    variants = [v for v in main["variants"] if v in main["analysis"][contract]]
    header = ["估計量"] + variants
    rows = []
    for key, label in W1A_ROWS:
        row = [label]
        for v in variants:
            s = main["analysis"][contract][v]["summary_w1a"]
            row.append(est(s[key][scale]) if key in s and scale in s[key] else "—")
        rows.append(row)
    return table(header, rows)


def w1bp_tables(main, contract, scale, subset):
    variants = [v for v in main["variants"] if v in main["analysis"][contract]]
    rows = []
    for key, label in (("c_ctx", "C_ctx′"), ("c_ctx_mask", "C_ctx′_mask"), ("c_ctx_minus_mask", "C_ctx′−C_ctx′_mask")):
        row = [label]
        for v in variants:
            s = main["analysis"][contract][v].get("summary_w1bp")
            row.append(est(s[subset][key][scale]) if s and key in s[subset] and scale in s[subset][key] else "—")
        rows.append(row)
    return table(["估計量"] + variants, rows)


def contrasts(main, contract, scale, block):
    pc = main["paired_contrasts"][contract][block]
    if pc is None:
        return "（無）"
    names = [k for k in pc if isinstance(pc[k], dict)]
    estimands = [k for k in next(iter(pc.values())) if k not in ("n_groups", "group_ids")]
    rows = []
    for name in names:
        row = [name]
        for e in estimands:
            sc = pc[name].get(e, {}).get(scale)
            row.append(est(sc) if sc else "—")
        rows.append(row)
    return table(["對比"] + estimands, rows)


def gate(none_summary, estimand):
    ci = none_summary[estimand]["raw"]["ci"]
    if estimand in ("normal_dq", "weak_dq"):
        return ci[0] > 0, "A8.7"
    return (ci[0] > 0 or ci[1] < 0), "ext"


def kb_tables(entry, none_summary, label):
    """entry: conditions[cond] of one backbone.  Returns markdown for both versions."""
    out = []
    for version in ("query_only", "symmetric"):
        rep = entry["versions"][version]["report"]
        if rep is None:
            out.append(f"{label} / {version}: 無有效組")
            continue
        sr = rep["specific_reduction"]
        rows = []
        for e in ("normal_dq", "weak_dq", "normal_dr", "weak_dr", "weak_df_minus_r1"):
            if e not in sr:
                continue
            x = sr[e]
            interp = x.get("ratio_interpretation")
            if interp is None:  # first-run JSON: apply the A8.7 gate here
                ok, rule = gate(none_summary, e)
                status = "interpreted" if ok else "not_interpreted"
            else:
                status = interp["status"]
            rd = x.get("raw_difference")
            raw_spec = est(rd["specific_raw_difference_control_minus_spike"], 4) if rd else "—（第一版 JSON 無此欄）"
            dist = x["control_set_distribution"]
            ratio = (
                f"{f(x['reduction_spike']['point'])} / {f(x['reduction_control_mean']['point'])} / "
                f"{f(x['specific_reduction']['point'])}"
                if x["reduction_spike"]["point"] is not None
                else "—"
            )
            rows.append(
                [
                    e,
                    f"{x['mean_none']:+.4f}",
                    f"{x['mean_spike_blocked']:+.4f}",
                    f"{sum(x['mean_control_blocked_by_set']) / len(x['mean_control_blocked_by_set']):+.4f}",
                    raw_spec,
                    status,
                    ratio if status == "interpreted" else f"（不解讀）{ratio}",
                    "—" if dist is None else f"{dist['min']:+.2f} … {dist['max']:+.2f}",
                ]
            )
        out.append(
            f"**{label} / {version}**（n 組＝{entry['versions'][version]['n_valid_groups']}）\n\n"
            + table(
                ["估計量", "未阻擋均值", "尖峰阻擋均值", "8 組對照均值", "raw 特異差（對照−尖峰）[CI]", "比值閘", "縮減：尖峰 / 對照均 / 特異", "8 組對照縮減 min…max"],
                rows,
            )
        )
    return "\n\n".join(out)


def main():
    main_json = json.load(open(sys.argv[1]))
    fixed = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else None
    out = []
    out.append(f"batch_size={main_json['batch_size']}; variants={main_json['variants']}\n")
    out.append("### W1b′ 分流與同號檢查（a／管線契約，預先登記）\n")
    a = main_json["analysis"]["pipeline"]["a"]
    out.append("```json\n" + json.dumps(a.get("routing"), indent=1, ensure_ascii=False)[:6000] + "\n```\n")
    out.append("```json\n" + json.dumps(a["w1bp"]["seam_sign_check"], indent=1) + "\n```\n")
    for contract in ("pipeline", "attribution"):
        for scale in ("z", "raw"):
            out.append(f"### W1a — {contract} 契約，{scale} 尺度\n\n" + w1a_tables(main_json, contract, scale) + "\n")
        for subset in ("primary", "seam_sensitivity", "all_applicable"):
            for scale in ("z", "raw"):
                out.append(
                    f"### W1b′ — {contract}，{subset}，{scale}\n\n" + w1bp_tables(main_json, contract, scale, subset) + "\n"
                )
        for block in ("w1a", "w1bp_primary"):
            out.append(f"### 變體對比 {block} — {contract}，raw\n\n" + contrasts(main_json, contract, "raw", block) + "\n")
    kb = main_json["key_block"]["backbones"]
    for name, study in kb.items():
        none = study["unblocked_summary"]
        out.append(f"### key-block 第一版（KB_TARGET 含 CLS 阻擋）— {name}\n\n" + kb_tables(study["conditions"]["KB_TARGET"], none, "含 CLS 阻擋") + "\n")
        out.append(f"### KB_S2_ALL sanity — {name}\n\n```json\n" + json.dumps({k: v for k, v in study["sanity_checks"]["KB_S2_ALL"].items() if k != "groups"}, indent=1) + "\n```\n")
    if fixed:
        for name, study in fixed["backbones"].items():
            none = study["unblocked_summary"]
            out.append(f"### key-block 修正版 KB_TARGET — {name}\n\n" + kb_tables(study["conditions"]["KB_TARGET"], none, "修正版") + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
