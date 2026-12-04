#!/usr/bin/env python3
"""Render the CONF2 machine result into preregistered audit tables/report."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE / "CONFIRM_RESULTS.json"
GROUPS = (
    "WS", "S", "W", "N0", "N1", "BEN_LVL", "BEN_AMP",
    "WS|SAME", "WS|NEAR", "WS|FAR", "S|SAME", "S|NEAR", "S|FAR",
)
SCOPE_METRICS = (
    "weak_local_ap", "weak_recall_1pct",
    "far_point_1pct", "fa_ep_per_1k_1pct",
)


def fmt(value) -> str:
    if value is None:
        return "NA"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return "NA"
    return f"{number:.6g}"


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def observed_text(value) -> str:
    if not isinstance(value, dict):
        return fmt(value)
    keys = (
        "mean", "mean_diff", "ci95_lo", "ci95_hi", "n_base",
        "n_pos", "n_neg", "passed", "total",
    )
    return "; ".join(f"{key}={fmt(value[key])}" for key in keys if key in value)


def main() -> None:
    source = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT_INPUT
    data = json.loads(source.read_text(encoding="utf-8"))
    if data.get("status") != "CONF2_EXECUTED":
        raise ValueError(f"not a completed CONF2 result: {data.get('status')}")
    evaluated = data["results"]
    hypotheses = evaluated["confirm_hypotheses"]
    h1 = hypotheses["H1"]
    h2 = hypotheses["H2"]
    h3 = hypotheses["H3"]

    selected_summary = [
        row for row in evaluated["metric_summary"]
        if row["group"] in GROUPS
    ]
    selected_per_base = [
        row for row in evaluated["per_base_metrics"]
        if row["group"] in GROUPS
    ]
    per_base_scope = [
        row for row in evaluated["per_base_metrics"]
        if str(row["group"]).startswith("SCOPE|")
    ]
    scope_summaries = [
        row for row in evaluated["metric_summary"]
        if str(row["group"]).startswith("SCOPE|")
    ]
    h1_rows = [
        row for row in evaluated["followup2_decision_rows"]
        if row["candidate"] == h1["criteria_method"]
    ]
    secondary_rows = [
        row for row in evaluated["followup2_decision_rows"]
        if row["candidate"] != h1["criteria_method"]
    ]
    h2_h3_rows = [
        {"hypothesis": hypothesis, **criterion}
        for hypothesis in ("H2", "H3")
        for criterion in hypotheses[hypothesis]["criteria"]
    ]
    write_csv(HERE / "h1_22_criteria.csv", [
        {
            "criterion": row["criterion"],
            "passed": row["passed"],
            "required": row["required"],
            "observed": observed_text(row["observed"]),
        }
        for row in h1_rows
    ])
    write_csv(HERE / "h2_h3_criteria.csv", [
        {
            "hypothesis": row["hypothesis"],
            "group": row["group"],
            "method": row["method"],
            "control": row["control"],
            "metric": row["metric"],
            "passed": row["passed"],
            "required": row["required"],
            "observed": observed_text(row["observed"]),
        }
        for row in h2_h3_rows
    ])
    write_csv(HERE / "secondary_candidate_criteria.csv", [
        {
            "candidate": row["candidate"],
            "criterion": row["criterion"],
            "passed": row["passed"],
            "required": row["required"],
            "observed": observed_text(row["observed"]),
        }
        for row in secondary_rows
    ])
    write_csv(HERE / "absolute_metric_summary.csv", selected_summary)
    write_csv(HERE / "per_base_absolute_metrics.csv", selected_per_base)
    write_csv(HERE / "per_base_scope_metrics.csv", per_base_scope)
    write_csv(HERE / "paired_deltas.csv", evaluated["paired_deltas"])
    write_csv(HERE / "thresholds_outer_lobo.csv", evaluated["thresholds"])
    write_csv(HERE / "scope_metric_summary.csv", scope_summaries)
    write_csv(HERE / "scope_checks.csv", evaluated["scope_checks"])

    failed = [row["criterion"] for row in h1_rows if not row["passed"]]
    enc = data["encode_stats"]
    runtime = data["render_gate"]["runtime"]
    ledger_rows = enc["ledger_rows"]
    ledger_path = HERE / "canonical_ledger_usage.json"
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {}
    confirm_cap = ledger.get("confirm", {})
    h2_met = "、".join(
        f'{row["metric"]}={fmt(row["observed"].get("mean_diff"))} '
        f'[{fmt(row["observed"].get("ci95_lo"))},{fmt(row["observed"].get("ci95_hi"))}]'
        for row in h2["criteria"]
        if row["observed"] is not None
    )
    h3_met = "、".join(
        f'{row["metric"]}={fmt(row["observed"].get("mean_diff"))} '
        f'[{fmt(row["observed"].get("ci95_lo"))},{fmt(row["observed"].get("ci95_hi"))}]'
        for row in h3["criteria"]
        if row["observed"] is not None
    )
    base_list = ", ".join(
        f"{row['family']}:{row['seed']}" for row in data["plan"]["base_ids"]
    )
    secondary_calls = ", ".join(
        "{} {}/{}".format(name, summary["passed"], summary["total"])
        for name, summary in evaluated["followup2_decision_summary"].items()
        if name != h1["criteria_method"]
    )

    lines = [
        "# Stage 2 CONF2 確認結果",
        "",
        "## 摘要",
        f"- 【事實】CONF2 完成：{data['n_bases']} bases、{data['n_conditions']} 條件、{data['encode_forwards_conservative']} forwards；canonical ledger 記錄 {len(ledger_rows)} 批。",
        f"- 【事實】環境：NumPy {runtime['numpy']}、Torch {runtime['torch']}、open_clip {runtime['open_clip_torch']}、Matplotlib {runtime['matplotlib']}；prereg SHA `{data['plan']['prereg_sha256']}`。",
        f"- 【事實】主要候選 H1 22 項通過 {h1.get('passed', 0)}/22；未通過：{', '.join(failed) if failed else '無'}。",
        f"- 【推論】H1：**{h1['call']}**（主候選 vs ZFUSE_NUM；依預先登記二元規則）。",
        f"- 【推論】H2（次要）：**{h2['call']}**，{h2['passed']}/{h2['total']}；差值摘要：{h2_met}。",
        f"- 【推論】H3（次要）：**{h3['call']}**，{h3['passed']}/{h3['total']}；差值摘要：{h3_met}。",
        f"- 【事實】另外兩候選 followup2 次要套表：{secondary_calls}；不改變 H1。",
        "- 【事實】BUMP16、VAR64、FREQ96 僅作 scope 描述，不進入 H1 判定；完整 scope 表見下文及 CSV。",
        f"- 【事實】Canonical confirm ledger：cap={confirm_cap.get('cap', 'NA')}、used={confirm_cap.get('used', 'NA')}、reserved={confirm_cap.get('reserved', 'NA')}、remaining={confirm_cap.get('remaining', 'NA')}。",
        "",
        "## 執行與可追溯性",
        f"- 狀態：`{data['status']}`；base IDs：{base_list}。",
        f"- 候選：{', '.join(data['plan']['candidate_methods'])}；對照：{', '.join(data['methods'][:4])}。",
        f"- Seed：base `202701010001–009`；paired bootstrap 10,000 次，seed `{data['results']['outer_lobo']['bootstrap_seed']}`。",
        f"- Canonical ledger: {len(ledger_rows)} reserve/finish batches；encode GPU seconds {fmt(enc['gpu_seconds'])}；total forwards {ledger.get('total_forwards', 'NA')}；GPU-device-hours used/reserved {fmt(ledger.get('gpu_device_hours_used_or_reserved'))}。",
        f"- Freeze SHA-256 `{data['freeze_manifest_sha256']}`；render-gate SHA-256 `{data['render_gate_sha256']}`；runner SHA-256 `{data['pipeline_sha256']}`。",
        "- token tensor 未寫入本機結果目錄；只在遠端記錄 token hashes／ledger metadata。",
        "",
        "## H1：主候選 vs ZFUSE_NUM（followup2 22 項）",
        "| 項目 | 結果 | 觀察值 | 預先登記門檻 |",
        "|---|---:|---|---|",
    ]
    for row in h1_rows:
        lines.append(
            f"| {row['criterion']} | {'PASS' if row['passed'] else 'FAIL'} | "
            f"{observed_text(row['observed'])} | {row['required']} |"
        )
    lines += [
        "",
        f"**H1 總判定：{h1['call']}（{h1.get('passed', 0)}/22）。**",
        "",
        "### 另外兩候選的 22 項套表（僅次要，不改變 H1）",
        "| 候選 | 項目 | 結果 | 觀察值 | 門檻 |",
        "|---|---|---:|---|---|",
    ]
    for row in secondary_rows:
        lines.append(
            f"| {row['candidate']} | {row['criterion']} | "
            f"{'PASS' if row['passed'] else 'FAIL'} | "
            f"{observed_text(row['observed'])} | {row['required']} |"
        )
    lines += [
        "",
        "## H2／H3 次要假說",
        "| 假說 | 比較／分層 | 指標 | 差值與 95% CI | 結果 | 判準 |",
        "|---|---|---|---|---:|---|",
    ]
    for hypothesis in ("H2", "H3"):
        for row in hypotheses[hypothesis]["criteria"]:
            obs = row["observed"] or {}
            delta = (
                f"{fmt(obs.get('mean_diff'))} "
                f"[{fmt(obs.get('ci95_lo'))},{fmt(obs.get('ci95_hi'))}] "
                f"(+{obs.get('n_pos', 0)}/-{obs.get('n_neg', 0)})"
                if obs else "缺失"
            )
            lines.append(
                f"| {hypothesis} | {row['group']}：{row['method']} vs {row['control']} | "
                f"{row['metric']} | {delta} | {'PASS' if row['passed'] else 'FAIL'} | "
                f"{row['required']} |"
            )
    lines += [
        "",
        "### H3 操作代價（描述性）",
        "| 分層 | 指標 | Primary − BASE_LMP，mean [95% CI] |",
        "|---|---|---|",
    ]
    h3_cost_metrics = (
        "strong_coverage_1pct",
        "shift128_inner64_coverage_1pct",
        "fa_ep_per_1k_1pct",
    )
    cost_rows = [
        row for row in evaluated["paired_deltas"]
        if row["method"] == h1["criteria_method"]
        and row["control"] == "BASE_LMP"
        and row["group"] in ("WS", "S")
        and row["metric"] in h3_cost_metrics
    ]
    for row in cost_rows:
        lines.append(
            f"| {row['group']} | {row['metric']} | {fmt(row['mean_diff'])} "
            f"[{fmt(row['ci95_lo'])},{fmt(row['ci95_hi'])}] |"
        )
    lines += [
        "",
        "## Scope（描述性，不作確認性結論）",
        "| Scope | 方法 | 指標 | 絕對平均 | 相對 BASE_LMP | 相對 ZFUSE_NUM |",
        "|---|---|---|---:|---:|---:|",
    ]
    scope_index = {
        (row["group"], row["method"], row["metric"]): row
        for row in scope_summaries
    }
    paired_index = {
        (row["group"], row["method"], row["control"], row["metric"]): row
        for row in evaluated["paired_deltas"]
    }
    for scope in ("BUMP16_a0.5", "VAR64_a0.06", "FREQ96_a0.1"):
        group = f"SCOPE|{scope}"
        for metric in SCOPE_METRICS:
            primary = h1["criteria_method"]
            absolute = scope_index.get((group, primary, metric), {})
            d_base = paired_index.get((group, primary, "BASE_LMP", metric), {})
            d_zfuse = paired_index.get((group, primary, "ZFUSE_NUM", metric), {})
            lines.append(
                f"| {scope} | {primary} | {metric} | {fmt(absolute.get('mean'))} | "
                f"{fmt(d_base.get('mean_diff'))} | {fmt(d_zfuse.get('mean_diff'))} |"
            )
            for control in ("BASE_LMP", "ZFUSE_NUM"):
                control_absolute = scope_index.get((group, control, metric), {})
                lines.append(
                    f"| {scope} | {control} | {metric} | "
                    f"{fmt(control_absolute.get('mean'))} | — | — |"
                )
    lines += [
        "",
        "## 所有方法絕對指標與分層",
        "以下完整彙總表包含 WS、S、W、N0、N1、BEN_LVL、BEN_AMP 與 S/WS 的 SAME、NEAR、FAR；每 base 每指標原值另見 `per_base_absolute_metrics.csv`。",
        "| 分層 | 方法 | 指標 | 絕對平均 | 95% CI | bases |",
        "|---|---|---|---:|---|---:|",
    ]
    for row in selected_summary:
        lines.append(
            f"| {row['group']} | {row['method']} | {row['metric']} | "
            f"{fmt(row['mean'])} | [{fmt(row['ci95_lo'])},{fmt(row['ci95_hi'])}] | "
            f"{row['n_base']} |"
        )
    lines += [
        "",
        "## 完整機器可讀附錄",
        "- `absolute_metric_summary.csv`：全部要求分層 × 方法 × 指標的平均及 base bootstrap CI。",
        "- `per_base_absolute_metrics.csv`：每個 base × 分層 × 方法 × 指標值。",
        "- `per_base_scope_metrics.csv`：每個 base × scope × 方法 × 指標值。",
        "- `paired_deltas.csv`：所有候選對照 paired delta、95% CI 與正／負 base 數。",
        "- `thresholds_outer_lobo.csv`：每個 held base、方法的 outer-LOBO 門檻與 gate。",
        "- `h1_22_criteria.csv`、`secondary_candidate_criteria.csv`、`h2_h3_criteria.csv`、`scope_metric_summary.csv`、`scope_checks.csv`。",
        "- `CONFIRM_RESULTS.json`：完整遠端衍生結果與 render hashes；本機副本不含 token tensor。",
        "",
        "## 事實與推論界線",
        "- 【事實】表格數值是按 frozen prereg、固定方法與 outer-LOBO 執行所得的資料摘要。",
        "- 【推論】H1/H2/H3 措辭僅按 §3 預定規則；H2/H3 為次要，多重比較限制仍適用。",
        "- Scope 僅描述；不得用於救回或推翻 H1。負結果照預先登記規則列報。",
        "",
    ]
    (HERE / "CONFIRM_RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    (HERE / "result_manifest.json").write_text(json.dumps({
        "source_json": source.name,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "status": data["status"],
        "hypotheses": {
            name: {
                "call": hypotheses[name]["call"],
                "passed": hypotheses[name].get("passed"),
                "total": hypotheses[name].get("total"),
            }
            for name in ("H1", "H2", "H3")
        },
        "n_bases": data["n_bases"],
        "n_conditions": data["n_conditions"],
        "encode_forwards": data["encode_forwards_conservative"],
        "ledger_batches": len(ledger_rows),
        "canonical_confirm": confirm_cap,
        "canonical_total_forwards": ledger.get("total_forwards"),
        "canonical_gpu_device_hours_used_or_reserved": ledger.get(
            "gpu_device_hours_used_or_reserved"
        ),
        "freeze_manifest_sha256": data["freeze_manifest_sha256"],
        "render_gate_sha256": data["render_gate_sha256"],
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
