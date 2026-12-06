#!/usr/bin/env python3
"""Build a normalized inventory from the committed historical evidence tables."""
from __future__ import annotations

import csv
import hashlib
import json
import platform
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RESEARCH = Path("/Users/kuo/Desktop/code/tsrd-core/research")
SOURCES = [
    ("O1", RESEARCH / "paper/appendix/evidence_rows_O1.csv"),
    ("MM_E", RESEARCH / "paper/appendix/evidence_rows_MM_E.csv"),
    ("Stage2", RESEARCH / "paper/appendix/evidence_rows_Stage2.csv"),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def short(value: object, limit: int) -> str:
    text = " ".join(str(value or "").replace("\r", " ").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def md_cell(value: object, limit: int = 500) -> str:
    return short(value, limit).replace("|", r"\|").replace("<", "&lt;").replace(">", "&gt;")


def main() -> None:
    tables = []
    for family, path in SOURCES:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        frame.insert(0, "source_inventory", family)
        tables.append(frame)
    inventory = pd.concat(tables, ignore_index=True)
    if inventory["row_id"].duplicated().any():
        raise ValueError("Evidence row IDs must be unique across source inventories")

    csv_path = HERE / "historical_experiment_inventory.csv"
    md_path = HERE / "historical_experiment_inventory.md"
    inventory.to_csv(csv_path, index=False, quoting=csv.QUOTE_ALL)

    lines = [
        "# 歷史實驗證據總表",
        "",
        "> 本表由已提交的 `research/paper/appendix/evidence_rows_*.csv` 唯讀彙整；不新增實驗、不重讀標註。完整欄位與逐字結果見同目錄 `historical_experiment_inventory.csv`。總數 103 列；包含負結果、未執行項目及合成機制測試。不同研究的 VUS 窗口、彙總和 CI 契約不相同，不可跨列直接比較 CI。",
        "",
        "| ID | 研究 | 資料、樣本與曝光狀態 | 指標／CI／群集 | 結果與重要限制 | 狀態 | 來源 |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in inventory.to_dict("records"):
        lines.append(
            "| "
            + " | ".join(
                [
                    md_cell(row["row_id"], 24),
                    md_cell(row["study"], 125),
                    md_cell(
                        f'{row["data_families_and_n"]}；{row["split_and_read_status"]}',
                        390,
                    ),
                    md_cell(row["metric_and_ci_and_cluster_unit"], 340),
                    md_cell(row["result_numbers_verbatim"], 780),
                    md_cell(row["status"], 50),
                    md_cell(row["source_files_with_commit"], 260),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## 欄位與解讀",
            "",
            "- 【事實】每列沿用原證據表的 row ID、資料／曝光狀態、指標／CI 契約、逐字結果、狀態及來源；原始字串未用來重新判定狀態。",
            "- `CONFIRMED_WITHIN_SCOPE` 僅限該列明列的資料與協定；`EXPLORATORY`、`AUDIT_ONLY`、`INCONCLUSIVE`、`HARM`、`NOT_RUN` 等保留原始標籤。",
            "- 表中 `VUS-PR` 的窗口選擇、macro／benchmark 等權方式、bootstrap 單位及信賴水準，依各列來源文件為準；未記載者不自行補推。",
            "- 行內以省略號截短的長欄位，請查 CSV 對應 row ID 的完整欄位；CSV 保留原 evidence table 全部欄位。",
            "",
        ]
    )
    md_path.write_text("\n".join(lines), encoding="utf-8")

    manifest = {
        "scope": "Read-only normalization of three committed historical evidence tables; no model execution, raw series, or new labels.",
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "seed": 20261206,
        "randomness": "none; deterministic table normalization",
        "runner_sha256": sha256(Path(__file__).resolve()),
        "row_count": int(len(inventory)),
        "source_counts": {name: int((inventory.source_inventory == name).sum()) for name, _ in SOURCES},
        "inputs": {name: {"path": str(path), "sha256": sha256(path)} for name, path in SOURCES},
        "outputs": {p.name: sha256(p) for p in (csv_path, md_path)},
    }
    (HERE / "evidence_inventory_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
