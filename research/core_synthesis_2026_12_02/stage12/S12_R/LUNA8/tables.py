"""Build/check the deterministic LUNA8 results table using only the stdlib."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent


def recall_means(rows):
    per_id = {}
    per_group = {}
    per_sha = {}
    for row in rows:
        if int(row["events"]) == 0:
            continue
        recall = int(row["event_hits"]) / int(row["events"])
        per_id[row["id"]] = recall
        per_group.setdefault(row["group"], []).append(recall)
        per_sha.setdefault(row["input_sha256"], []).append(recall)
    return {
        "group": sum(sum(v) / len(v) for v in per_group.values()) / len(per_group),
        "id": sum(per_id.values()) / len(per_id),
        "sha": sum(sum(v) / len(v) for v in per_sha.values()) / len(per_sha),
    }


def _grouped(rows, value_fn):
    grouped = {}
    for row in rows:
        if int(row["events"]) == 0:
            continue
        grouped.setdefault(row["group"], []).append(value_fn(row))
    return {key: sum(values) / len(values) for key, values in grouped.items()}


def _bootstrap(group_values, data_dir, summary):
    keys = sorted(group_values)
    n = len(keys)
    record = summary["bootstrap_index_files"][str(n)]
    path = Path(data_dir) / record["file"]
    raw = path.read_bytes()
    expected_sha = hashlib.sha256(raw).hexdigest()
    if (
        record["groups"] != n
        or record["draws"] != summary["bootstrap_draws"]
        or record["sha256"] != expected_sha
        or record["groups_sha256"] != hashlib.sha256("\n".join(keys).encode()).hexdigest()
        or len(raw) != record["draws"] * n * 2
        or n == 0
    ):
        raise ValueError("bootstrap index file does not match paired CSV groups")
    values = [group_values[key] for key in keys]
    draws = []
    row_bytes = n * 2
    for offset in range(0, len(raw), row_bytes):
        indices = struct.unpack_from(f"<{n}H", raw, offset)
        if any(index >= n for index in indices):
            raise ValueError("bootstrap index outside group range")
        draws.append(sum(values[index] for index in indices) / n)
    draws.sort()

    def quantile(q):
        pos = (len(draws) - 1) * q
        lo, hi = math.floor(pos), math.ceil(pos)
        return draws[lo] + (draws[hi] - draws[lo]) * (pos - lo)

    return {
        "mean": sum(values) / n,
        "lower": quantile(0.025),
        "upper": quantile(0.975),
        "groups": n,
    }


def _same_number(actual, expected, label):
    if actual is None or expected is None or abs(actual - expected) > 1e-12:
        raise ValueError(f"{label}: summary differs from CSV/bootstrap reconstruction")


def _validate_event_recall(row):
    events = int(row["events"])
    if events > 0:
        _same_number(
            float(row["event_recall"]),
            int(row["event_hits"]) / events,
            f"{row['id']}/{row['system']} recall",
        )
    elif row["event_recall"]:
        raise ValueError(f"{row['id']}/{row['system']}: recall should be blank")


def _check_paired(summary, metrics, data_dir):
    by_system_id = {(row["system"], row["id"]): row for row in metrics}
    group_deltas = {}
    sha_deltas = {}
    id_deltas = {}
    strata = {}
    same_view = {}
    for sid in {row["id"] for row in metrics}:
        base = by_system_id["B0", sid]
        if not int(base["events"]):
            continue
        b0_recall = int(base["event_hits"]) / int(base["events"])
        for arm in ("S240_S120", "W480_S120"):
            row = by_system_id[arm, sid]
            delta = int(row["event_hits"]) / int(row["events"]) - b0_recall
            id_deltas.setdefault(arm, []).append(delta)
            sha_deltas.setdefault(arm, {}).setdefault(row["input_sha256"], []).append(delta)
            group_deltas.setdefault(arm, {}).setdefault(row["group"], []).append(delta)
            strata.setdefault(arm, {}).setdefault(row["stratum"], {}).setdefault(row["group"], []).append(delta)
        a = by_system_id["W480_S120", sid]
        b = by_system_id["S240_S120", sid]
        same_view.setdefault(a["group"], []).append(
            int(a["event_hits"]) / int(a["events"])
            - int(b["event_hits"]) / int(b["events"])
        )

    group_means = {
        arm: {group: sum(values) / len(values) for group, values in groups.items()}
        for arm, groups in group_deltas.items()
    }
    for arm in ("S240_S120", "W480_S120"):
        result = summary["paired_vs_B0"][arm]
        estimate = _bootstrap(group_means[arm], data_dir, summary)
        actual = result["group_equal_difference_pp"]
        for key in ("mean", "lower", "upper"):
            _same_number(actual[key], estimate[key] * 100, f"{arm} group difference {key}")
        if actual["groups"] != estimate["groups"]:
            raise ValueError(f"{arm}: paired group count mismatch")
        _same_number(
            result["id_equal_difference_pp"],
            sum(id_deltas[arm]) / len(id_deltas[arm]) * 100,
            f"{arm} ID difference",
        )
        sha_means = [sum(values) / len(values) for values in sha_deltas[arm].values()]
        _same_number(
            result["input_sha_equal_difference_pp"],
            sum(sha_means) / len(sha_means) * 100,
            f"{arm} SHA difference",
        )
        stratum_means = {
            stratum: sum(sum(v) / len(v) for v in groups.values()) / len(groups)
            for stratum, groups in strata[arm].items()
        }
        if set(stratum_means) != set(result["strata_group_equal_difference"]):
            raise ValueError(f"{arm}: stratum set mismatch")
        for stratum, value in stratum_means.items():
            _same_number(
                result["strata_group_equal_difference"][stratum],
                value * 100,
                f"{arm} {stratum} difference",
            )
        without_g2 = {
            group: value for group, value in group_means[arm].items()
            if group != result["excluding_g2"]["group_id"]
        }
        no_g2 = _bootstrap(without_g2, data_dir, summary)
        actual_no_g2 = result["excluding_g2"]["group_equal_difference_pp"]
        for key in ("mean", "lower", "upper"):
            _same_number(actual_no_g2[key], no_g2[key] * 100, f"{arm} no-g2 {key}")
        present = result["excluding_g2"]["group_id"] in {
            row["group"] for row in metrics
        }
        if result["excluding_g2"]["present_in_E0"] != present:
            raise ValueError(f"{arm}: no-g2 membership flag mismatch")

    same_means = {key: sum(values) / len(values) for key, values in same_view.items()}
    expected_same = _bootstrap(same_means, data_dir, summary)
    actual_same = summary["same_view_count_diagnostic_pp"]
    for key in ("mean", "lower", "upper"):
        _same_number(actual_same[key], expected_same[key] * 100, f"same-view {key}")
    primary = summary["paired_vs_B0"]["W480_S120"]["group_equal_difference_pp"]
    should_continue = (
        primary["mean"] >= 2
        and primary["lower"] > 0
        and all(value > -2 for value in summary["paired_vs_B0"]["W480_S120"]["strata_group_equal_difference"].values())
    )
    expected_decision = "continue_exploration" if should_continue else "lower_priority"
    if summary["decision"] != expected_decision:
        raise ValueError("decision does not match the preregistered rule")


def render(data_dir):
    data_dir = Path(data_dir)
    summary = json.loads((data_dir / "summary.json").read_text())
    with (data_dir / "series_metrics.csv").open(newline="") as f:
        metrics = list(csv.DictReader(f))
    with (data_dir / "event_hits.csv").open(newline="") as f:
        events = list(csv.DictReader(f))
    expected_arms = {"B0", "S240_S120", "W480_S120"}
    ids = {row["id"] for row in metrics}
    if (
        len(ids) != 450
        or len(metrics) != 450 * len(expected_arms)
        or len({(row["id"], row["system"]) for row in metrics}) != len(metrics)
        or {row["system"] for row in metrics} != expected_arms
        or len(events) != sum(int(row["events"]) for row in metrics if row["system"] == "B0")
        or summary.get("series_count") != 450
    ):
        raise ValueError("LUNA8 result CSV/JSON row counts or systems do not match E0")
    if len({(row["id"], row["event_index"]) for row in events}) != len(events):
        raise ValueError("duplicate event row in event_hits.csv")
    event_by_id = {}
    for event in events:
        event_by_id.setdefault(event["id"], []).append(event)
    for row in metrics:
        series_events = event_by_id.get(row["id"], [])
        if len(series_events) != int(row["events"]):
            raise ValueError(f"{row['id']}/{row['system']}: event count mismatch")
        hits = sum(int(event[row["system"]]) for event in series_events)
        if hits != int(row["event_hits"]):
            raise ValueError(f"{row['id']}/{row['system']}: event hit count mismatch")
        _validate_event_recall(row)
    eventful = [row for row in metrics if row["system"] == "B0" and int(row["events"]) > 0]
    if (
        summary.get("eventful_series") != len(eventful)
        or summary.get("group_count") != len({row["group"] for row in eventful})
    ):
        raise ValueError("summary eventful counts do not match series CSV")
    by_system = {
        arm: recall_means([row for row in metrics if row["system"] == arm])
        for arm in expected_arms
    }
    for arm in ("S240_S120", "W480_S120"):
        actual = summary["arms"][arm]
        if (
            abs(by_system[arm]["id"] - actual["id_equal_recall"]) > 1e-12
            or abs(by_system[arm]["sha"] - actual["input_sha_equal_recall"]) > 1e-12
        ):
            raise ValueError(f"{arm}: summary ID/SHA recall does not match series CSV")
        if abs(by_system[arm]["group"] - actual["group_equal_recall"]["mean"]) > 1e-12:
            raise ValueError(f"{arm}: summary group recall does not match series CSV")
        group_recall = _bootstrap(
            _grouped(
                [row for row in metrics if row["system"] == arm],
                lambda row: int(row["event_hits"]) / int(row["events"]),
            ),
            data_dir,
            summary,
        )
        for key in ("mean", "lower", "upper"):
            _same_number(
                actual["group_equal_recall"][key],
                group_recall[key],
                f"{arm} group recall {key}",
            )
    _check_paired(summary, metrics, data_dir)

    lines = [
        "# LUNA8 結果表",
        "",
        f"- 資料狀態：{summary['data_status']}",
        f"- E0 序列：{summary['series_count']}；有事件序列：{summary['eventful_series']}；事件來源組：{summary['group_count']}",
        f"- 判讀：`{summary['decision']}`",
        "",
        "## 臂表現",
        "",
        "| 臂 | 組等權事件召回 (%) | ID 等權事件召回 (%) | 輸入 SHA 等權事件召回 (%) |",
        "|---|---:|---:|---:|",
    ]
    for arm in ("B0", "S240_S120", "W480_S120"):
        if arm == "B0":
            values = by_system[arm]
            lines.append(
                f"| {arm} | {values['group']*100:.2f} | "
                f"{values['id']*100:.2f} | {values['sha']*100:.2f} |"
            )
        else:
            values = summary["arms"][arm]
            group = values["group_equal_recall"]
            lines.append(
                f"| {arm} | {group['mean']*100:.2f} "
                f"[{group['lower']*100:.2f}, {group['upper']*100:.2f}] | "
                f"{values['id_equal_recall']*100:.2f} | "
                f"{values['input_sha_equal_recall']*100:.2f} |"
            )

    lines.extend([
        "",
        "## 配對差（相對 B0，百分點）",
        "",
        "| 新臂 | 組等權差 [95% CI] | ID 等權差 | 輸入 SHA 等權差 |",
        "|---|---:|---:|---:|",
    ])
    for arm in ("S240_S120", "W480_S120"):
        delta = summary["paired_vs_B0"][arm]
        group = delta["group_equal_difference_pp"]
        lines.append(
            f"| {arm} | {group['mean']:.3f} "
            f"[{group['lower']:.3f}, {group['upper']:.3f}] | "
            f"{delta['id_equal_difference_pp']:.3f} | "
            f"{delta['input_sha_equal_difference_pp']:.3f} |"
        )
        lines.append("")
        lines.append(f"- {arm} 分層組等權差（pp）：")
        for stratum, value in sorted(delta["strata_group_equal_difference"].items()):
            lines.append(f"  - {stratum}: {value:.3f}")
    primary = summary["paired_vs_B0"]["W480_S120"]["group_equal_difference_pp"]
    same = summary["same_view_count_diagnostic_pp"]
    g2 = summary["paired_vs_B0"]["W480_S120"]["excluding_g2"]
    g2_delta = g2["group_equal_difference_pp"]
    gib = 1024 ** 3
    lines.extend([
        "",
        f"- W480/S120 − S240/S120（診斷，組等權 pp）：{same['mean']:.3f} "
        f"[{same['lower']:.3f}, {same['upper']:.3f}]",
        f"- 去 g2（{g2['group_id']}，E0 有無：{g2['present_in_E0']}）："
        f"{g2_delta['mean']:.3f} [{g2_delta['lower']:.3f}, {g2_delta['upper']:.3f}] pp",
        f"- 主要讀數重抽：seed `{summary['bootstrap_seed']}`，"
        f"{summary['bootstrap_draws']:,} 次；W480/S120 組數 {primary['groups']}。",
        "",
        f"- 全程 Python process RSS 高水位（非單臂歸因）："
        f"{summary['process_peak_rss_bytes']/gib:.2f} GiB。",
        "",
        "## 計分資源",
        "",
        "| 臂 | 視圖數 | 有效查詢視圖 | 無合法參考視圖 | CUDA stream 秒 | 臂計分牆鐘秒 | CUDA 峰值 GiB |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for arm in ("S240_S120", "W480_S120"):
        t = summary["arm_telemetry"][arm]
        lines.append(
            f"| {arm} | {t['total_views']:,} | {t['scored_query_views']:,} | "
            f"{t['zero_legal_query_views']:,} | {t['cuda_stream_seconds']:.1f} | "
            f"{t['scoring_wall_seconds']:.1f} | "
            f"{t['max_peak_cuda_allocated_bytes']/gib:.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


def check(data_dir):
    path = Path(data_dir) / "tables.md"
    try:
        expected = render(data_dir)
        return path.is_file() and path.read_text() == expected
    except (OSError, ValueError, KeyError, TypeError, struct.error, ZeroDivisionError):
        return False


def write(data_dir):
    path = Path(data_dir) / "tables.md"
    path.write_text(render(data_dir))
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=HERE / "full")
    args = parser.parse_args()
    if args.check:
        if not check(args.data_dir):
            raise SystemExit("TABLES_MISMATCH")
        print("TABLES_MATCH")
    else:
        print(write(args.data_dir))


if __name__ == "__main__":
    main()
