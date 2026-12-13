"""#114 R13 §四: report-only supplement, using saved per-series results."""
import json
import os
import select
import sys
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent
marker = "\n## R13：事後最佳與不刪除的比較"
controls = ("B0", "L2P_TOP", "RAND")


def differences(row):
    arms, results = row["arms"], row["results"]
    best = results[arms["POSTHOC"]]
    gaps = {}
    for arm in controls:
        ids = list(arms[arm].values()) if arm == "RAND" else [arms[arm]]
        gaps[arm] = {k: best[k] - mean(results[i][k] for i in ids)
                     for k in ("n_hit", "recall", "vus_pr")}
    return gaps


def supplement(report, rows):
    assert len(rows) == report["included"] == len({r["group_id"] for r in rows})
    summary = report["summary"]
    b0 = {k: summary["POSTHOC"][k] - summary["B0"][k] for k in ("hits", "recall", "vus_pr")}
    report["posthoc_minus"]["B0"] = b0
    note = "若最佳刪除只是比 TOP 少傷、卻沒有勝過完全不刪的 B0，就沒有理由增加 VLM 成本。"
    report["cost_interpretation"] = note
    lines = [marker, "", "全體：事後最佳 − B0，命中 {hits:+.3f}、組等權召回 {recall:+.6f}、"
             "VUS-PR {vus_pr:+.6f}。".format(**b0), "", note,
             "原閘門仍依相對 TOP 的總命中判定。後段標籤只用於估計上限。",
             "", "### 可比較子集逐組差（事後最佳 − 對照）", "",
             "|來源組|序列|後段事件|對照|Δ 命中|Δ 召回|Δ VUS-PR|",
             "|---|---|---:|---|---:|---:|---:|"]
    groups = {}
    audit = ["", "### 每組的實際移除量", "",
             "|來源組|選項|起點|移出 refs|剩餘 refs|排除擬合窗|PCW 實際擬合窗|",
             "|---|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        group = row["group_id"]
        starts = {c["candidate_id"]: c["start"] for c in row["candidates"]}
        valid = 0
        for cid, v in row["results"].items():
            for key in ("refs", "fit"):
                assert v[key+"_before"] - v[key+"_after"] == v[key+"_removed"]
            valid += v["refs_removed"] > 0 and v["fit_removed"] > 0
            audit.append(f"|{group}|{cid}|{starts.get(cid, '—')}|{v['refs_removed']}|"
                         f"{v['refs_after']}|{v['fit_removed']}|{v['fit_after']}|")
        if row["post_events"] and valid >= 2:
            groups[group] = differences(row)
            for arm, delta in groups[group].items():
                lines.append(f"|{group}|`{row['id']}`|{row['post_events']}|{arm}|"
                             f"{delta['n_hit']:+.3f}|{delta['recall']:+.6f}|{delta['vus_pr']:+.6f}|")
    assert len(groups) == report["comparable_groups"]
    report["comparable_posthoc_minus_by_group"] = groups
    return "\n".join(lines + audit) + "\n"


def main():
    if len(sys.argv) == 2:
        pid = int(sys.argv[1])
        assert pid == int((root/"run.pid").read_text())
        try:
            fd = os.pidfd_open(pid)
        except ProcessLookupError:
            pass
        else:
            print("Waiting for process exit:", pid, flush=True)
            select.select([fd], [], [])
            os.close(fd)
        status = json.loads((root/"STATUS.json").read_text())
        assert status["pid"] == pid and status["stage"] == "done", status
    path = root/"S10_G0A_REPORT.json"
    md = path.with_suffix(".md")
    report = json.loads(path.read_text())
    rows = [json.loads((root/r["key"]/"result.json").read_text()) for r in report["rows"]]
    assert rows == report["rows"]
    text = md.read_text().split(marker)[0].rstrip() + "\n" + supplement(report, rows)
    for target, content in [(path, json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)), (md, text)]:
        tmp = target.with_suffix(target.suffix+".r13.tmp")
        tmp.write_text(content)
        tmp.replace(target)
    print("R13 report complete", flush=True)


if __name__ == "__main__":
    main()
