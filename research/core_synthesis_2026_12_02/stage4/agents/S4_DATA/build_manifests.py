#!/usr/bin/env python3
"""Build Stage 4 label-free grouping/dev split and historical exposure registry."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import platform
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/Users/kuo/Desktop/code/tsrd-core")
STAGE4 = ROOT / "research/core_synthesis_2026_12_02/stage4"
HERE = STAGE4 / "agents/S4_DATA"
O1 = ROOT / "research/vlm4ts_o1_temporal_scale"
STAGE3_DATA = ROOT / "research/core_synthesis_2026_12_02/stage3/agents/S3_DATA"
RAW_GROUPS = HERE / "groups_raw_v1.json"
SEED_LABEL = "S4DEV|20261206"
REGISTRY_INPUTS = set()


def read_json(path):
    REGISTRY_INPUTS.add(Path(path).resolve())
    return json.loads(Path(path).read_text(encoding="utf-8"))


def csv_dicts(path):
    path = Path(path)
    REGISTRY_INPUTS.add(path.resolve())
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def source_for(dataset, family=""):
    text = f"{dataset} {family}".lower()
    if "yahooa2" in text or "yahoo a2" in text:
        return "Yahoo benchmark A2 synthetic series"
    if "yahoo" in text:
        return "Yahoo S5 / Yahoo Anomaly Benchmark"
    if "nab" in text or "art_" in text or "exchange-" in text:
        return "Numenta Anomaly Benchmark (NAB)"
    if "msl" in text or "smap" in text:
        return "NASA MSL/SMAP (Orion bucket)"
    if "ucr" in text:
        return "UCR Time Series Anomaly Archive 2021 / TSB-AD-U UCR subset"
    if "wsd" in text:
        return "Web Service Dataset (WSD) / TSB-AD-U"
    if "smd" in text:
        return "Server Machine Dataset (SMD / OmniAnomaly)"
    if "telco" in text or "kpi" in text:
        return "TELCO KPI dataset"
    if "skab" in text or "valve1" in text:
        return "SKAB (Skoltech Anomaly Benchmark)"
    if "swat" in text:
        return "SWaT / Secure Water Treatment"
    if "seagate" in text:
        return "Seagate Soft Sensing"
    if any(key in text for key in ("daphnet", "exathlon", "ltdb", "mitdb",
                                    "svdb", "nek", "tods")):
        return "TSB-AD-U archive; source family in dataset/family field"
    return "原始來源依資料集家族欄位；須回查來源清單"


def normalize_tsb_series(value):
    value = str(value or "").strip()
    value = re.sub(r"^[XZ]_", "", value)
    if value.endswith(".csv"):
        return value
    return value + ".csv" if re.match(r"^\d{3}_", value) else value


def family_from_tsb(filename):
    m = re.match(r"\d{3}_([^_]+)", filename)
    return m.group(1) if m else "TSB-AD-U"


def infer_exposure_identity(row):
    """Normalize known historical score-table rows to dataset + series identity."""
    keys = {str(k).lower(): k for k in row}
    series_key = next((keys[k] for k in ("series", "series_id", "name", "file_name")
                       if k in keys), None)
    if not series_key:
        return None
    series = str(row.get(series_key, "") or "").strip()
    if not series:
        return None

    dataset_key = next((keys[k] for k in ("dataset", "data") if k in keys), None)
    family_key = keys.get("family")
    dataset = str(row.get(dataset_key, "") or "").strip() if dataset_key else ""
    family = str(row.get(family_key, "") or "").strip() if family_key else ""
    group_key = keys.get("group")
    group = str(row.get(group_key, "") or "").strip() if group_key else ""
    bench_key = keys.get("bench") or keys.get("benchmark")
    bench = str(row.get(bench_key, "") or "").strip() if bench_key else ""

    if dataset.startswith("TSBX_"):
        family = dataset.removeprefix("TSBX_")
        return "TSB-AD-U", normalize_tsb_series(series), family, f"TSB-AD-U / {family}"
    if dataset in {"X", "Z", "TSB-AD-U"} or series.startswith(("X_", "Z_")):
        normalized = normalize_tsb_series(series)
        family = family or family_from_tsb(normalized)
        return "TSB-AD-U", normalized, family, f"TSB-AD-U / {family}"
    if dataset.upper() == "ELB_SMD" or series.startswith("ELB_SMD_"):
        return "SMD", series, "SMD", "Server Machine Dataset (SMD / OmniAnomaly)"
    if dataset.upper() in {"YAHOOA1", "YAHOOA2", "YAHOOA3", "YAHOOA4"}:
        return dataset.upper(), series, dataset.upper(), "Yahoo S5 / Yahoo Anomaly Benchmark"
    if dataset.upper() in {"MSL", "SMAP"}:
        return dataset.upper(), series, dataset.upper(), "NASA MSL/SMAP (Orion bucket)"
    if dataset.upper() in {"NAB", "NABDEV", "NABU", "NABKC", "NABNO"}:
        return "NAB", series, "NAB", "Numenta Anomaly Benchmark (NAB)"
    if bench.upper().startswith("NAB"):
        return "NAB", series, "NAB", "Numenta Anomaly Benchmark (NAB)"
    if bench.upper() in {"A1", "A2", "A3", "A4"}:
        yahoo_dataset = f"YAHOO{bench.upper()}"
        return yahoo_dataset, series, "Yahoo", source_for(yahoo_dataset)
    if dataset.upper() == "TELCO" or series.startswith("TELCO_"):
        return "TELCO", series, "TELCO", "TELCO KPI dataset"
    if dataset.upper() == "SKAB" or "valve1" in series.lower():
        return "SKAB", series, "SKAB", "SKAB (Skoltech Anomaly Benchmark)"
    if series.startswith("ELB_NAB"):
        return "NAB", series, "NAB", "Numenta Anomaly Benchmark (NAB)"
    if series.startswith("ELB_TSBStock"):
        canonical = series.removeprefix("ELB_TSBStock_")
        canonical = normalize_tsb_series(canonical)
        return "TSB-AD-U", canonical, "Stock", "TSB-AD-U / Stock"
    if dataset and dataset.upper() not in {"A1", "A2", "A3", "A4", "P", "X", "DEV"}:
        # Keep only recognizable real-data families; synthetic cells are omitted.
        if any(token in f"{dataset} {family} {series}".lower() for token in
               ("yahoo", "nab", "msl", "smap", "ucr", "wsd", "smd",
                "seagate", "telco", "skab", "swat")):
            src = source_for(dataset, family)
            return dataset, series, family or dataset, src

    # Dataset/group columns in older score tables often contain only A3/A4.
    probe = " ".join((dataset, family, group, series))
    low = probe.lower()
    if "a1benchmark" in low or group.upper() == "A1":
        return "YAHOOA1", series, "Yahoo", source_for("Yahoo")
    if "a2benchmark" in low or group.upper() == "A2":
        return "YAHOOA2", series, "Yahoo", source_for("Yahoo")
    if "a3benchmark" in low or group.upper() == "A3":
        return "YAHOOA3", series, "Yahoo", source_for("Yahoo")
    if "a4benchmark" in low or group.upper() == "A4":
        return "YAHOOA4", series, "Yahoo", source_for("Yahoo")
    if "art_" in low or "exchange-" in low or "realknowncause" in low:
        return "NAB", series, "NAB", source_for("NAB")
    if series.startswith(("MSL_", "SMAP_")):
        dataset = series.split("_", 1)[0]
        return dataset, series, dataset, source_for(dataset)
    if series.startswith("TELCO_"):
        return "TELCO", series, "TELCO", source_for("TELCO")
    if "smd" in low or series.startswith("ELB_SMD_"):
        return "SMD", series, "SMD", source_for("SMD")
    return None


def group_manifests():
    d = read_json(RAW_GROUPS)
    rows = d["records"]
    by_group = defaultdict(list)
    for r in rows:
        by_group[r["group_id"]].append(r)

    # One family label per independent group, based only on source metadata.
    group_family = {}
    for gid, rs in by_group.items():
        families = {r["family"] for r in rs}
        if any(r["dataset"] == "UCR2021" for r in rs):
            fam = "UCR-linked-source"
        elif len(families) == 1:
            fam = next(iter(families))
        else:
            fam = "MULTI-" + "+".join(sorted(families))
        group_family[gid] = fam

    grouped = defaultdict(list)
    for gid, fam in group_family.items():
        grouped[fam].append(gid)
    split = {}
    split_hash = {}
    split_sizes = {}
    for fam, gids in sorted(grouped.items()):
        ranked = sorted(
            gids,
            key=lambda gid: hashlib.sha256(
                (gid + "|" + SEED_LABEL).encode("utf-8")
            ).hexdigest(),
        )
        n_a = int(math.floor(0.60 * len(ranked)))
        if len(ranked) >= 2:
            n_a = max(1, min(len(ranked) - 1, n_a))
        else:
            n_a = len(ranked)
        for rank, gid in enumerate(ranked):
            split[gid] = "DEV-A" if rank < n_a else "DEV-B"
            split_hash[gid] = hashlib.sha256(
                (gid + "|" + SEED_LABEL).encode("utf-8")
            ).hexdigest()
        split_sizes[fam] = {
            "groups": len(ranked),
            "DEV-A": n_a,
            "DEV-B": len(ranked) - n_a,
        }

    groups_path = HERE / "groups_v1.csv"
    with groups_path.open("w", encoding="utf-8", newline="") as f:
        fields = [
            "series_id", "dataset", "family", "group_id", "group_family",
            "source_file", "archive_member_paths", "length", "raw_sha256",
            "grouping_evidence", "corresponds_to",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in sorted(rows, key=lambda x: (x["dataset"], x["series_id"])):
            other = sorted({
                e["other"].split("_", 1)[0]
                for e in r["evidence"]
                if e["other"] != r["series_id"]
                and (e["other"].endswith(".txt") or e["other"].endswith(".csv"))
            })
            evidence = [{
                k: e[k] for k in e
            } for e in r["evidence"]]
            w.writerow({
                "series_id": r["series_id"],
                "dataset": r["dataset"],
                "family": r["family"],
                "group_id": r["group_id"],
                "group_family": group_family[r["group_id"]],
                "source_file": r["source_file"],
                "archive_member_paths": json.dumps(
                    r.get("archive_member_paths", [r["source_file"]]),
                    ensure_ascii=False, separators=(",", ":")),
                "length": r["length"],
                "raw_sha256": r["raw_sha256"],
                "grouping_evidence": json.dumps(evidence, ensure_ascii=False,
                                                separators=(",", ":")),
                "corresponds_to": ";".join(other),
            })

    split_path = HERE / "dev_split_v1.csv"
    with split_path.open("w", encoding="utf-8", newline="") as f:
        fields = [
            "series_id", "dataset", "group_id", "group_family", "split",
            "hash_sha256", "seed_rule",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in sorted(rows, key=lambda x: (x["dataset"], x["series_id"])):
            w.writerow({
                "series_id": r["series_id"],
                "dataset": r["dataset"],
                "group_id": r["group_id"],
                "group_family": group_family[r["group_id"]],
                "split": split[r["group_id"]],
                "hash_sha256": split_hash[r["group_id"]],
                "seed_rule": SEED_LABEL,
            })

    return d, group_family, split, split_sizes


def exposure_registry():
    registry = {}

    def add(dataset, series, source, round_name, levels, evidence):
        dataset = str(dataset or "UNKNOWN").strip()
        series = str(series or "").strip()
        if not series or series.lower() in {"nan", "none", "unknown"}:
            return
        key = (dataset, series)
        rec = registry.setdefault(key, {
            "dataset": dataset,
            "series_id": series,
            "original_source": source or source_for(dataset),
            "rounds": set(),
            "exposure_levels": set(),
            "evidence_paths": set(),
            "notes": set(),
        })
        if source and rec["original_source"].startswith("原始來源"):
            rec["original_source"] = source
        rec["rounds"].add(round_name)
        rec["exposure_levels"].update(levels)
        rec["evidence_paths"].add(str(evidence.relative_to(ROOT))
                                  if Path(evidence).is_relative_to(ROOT)
                                  else str(evidence))
        REGISTRY_INPUTS.add(Path(evidence).resolve())

    def round_for(path):
        s = str(path).lower()
        if "e_align" in s:
            return "O1 / E-ALIGN / Stage 1"
        if "e_confirm" in s:
            return "O1 / E-CONFIRM"
        if "e_expand" in s:
            return "O1 / E-EXPAND"
        if "e_enc" in s:
            return "O1 / E-ENC"
        if "g1" in s:
            return "O1 / G1"
        if "elayer" in s:
            return "O1 / E-LAYER"
        if "ehyb" in s:
            return "O1 / E-HYB"
        if "paper11" in s:
            return "O1 / Paper11"
        if "/mm/" in s:
            return "O1 / MM"
        if "ppm" in s:
            return "O1 / PPM"
        if "i65" in s:
            return "O1 / #65"
        if "i44" in s or "i46" in s or "i48" in s:
            return "O1 / Stage 2 / #44-48"
        return "O1 / historical results"

    # Canonical per-series score/result tables throughout O1. Do not infer
    # exposure from synthetic fixtures or from aggregate feature-only tables.
    for path in sorted(O1.rglob("*per_series*.csv")):
        if any(part in str(path).lower() for part in (
            "/syn1/", "/mm1/", "/p1_masking_design/", "/ectx/",
            "/ppm/dev/",
        )):
            continue
        try:
            for row in csv_dicts(path):
                identity = infer_exposure_identity(row)
                if not identity:
                    continue
                dataset_id, name, family, src = identity
                raw_name = next((row.get(k) for k in
                                 ("series", "series_id", "name", "file_name")
                                 if row.get(k)), "")
                keys = {str(k).lower() for k in row}
                has_label_metrics = bool(keys & {
                    "label_points", "events", "labeled", "vus", "ap",
                    "vus|orig", "ap|orig", "tp", "fn", "fp",
                })
                levels = {"已評分", "已讀標註", "曾納入方法／基線比較"} \
                    if has_label_metrics else {"原始數值讀取"}
                if has_label_metrics and "elayer" in str(path).lower():
                    levels.add("曾納入選模／方法比較")
                if has_label_metrics:
                    levels.add("已渲染")
                add(dataset_id, name, src, round_for(path), levels, path)
                if str(raw_name).startswith("ELB_TSBStock_"):
                    registry[(dataset_id, name)]["notes"].add(
                        f"歷史結果使用別名 {raw_name}；已對應至 TSB-AD-U archive member")
        except (UnicodeDecodeError, csv.Error):
            continue

    # R1–R6/#95–#103 reread the exposed Yahoo/NAB cohort (no CONFIRM).
    i96 = ROOT / "research/i96_r1_temporal_refinement_2026_11_27/results/real"
    for path in sorted(i96.glob("*.csv*")):
        try:
            for row in csv_dicts(path):
                identity = infer_exposure_identity(row)
                if not identity:
                    continue
                dataset, series, family, src = identity
                add(dataset, series, src,
                    "R1–R6 / #95–#103 / i96",
                    {"已渲染或評分", "已讀標註", "曾納入方法／基線比較"},
                    path)
        except (UnicodeDecodeError, csv.Error):
            continue

    # PR #99 / i98 R2 replays the already-exposed Yahoo A3/A4 and NAB cohort.
    # Several result schemas call their identifier "unit" rather than "series".
    i98 = ROOT.parent / "tsrd-i98/research/i98_r2_wavelet_temporal_adapter"
    for path in (
        i98 / "results/real/eval.csv.gz",
        i98 / "results/real_prefix/eval.csv.gz",
        i98 / "results/interaction_real/eval.csv.gz",
        i98 / "reviews/rejudge1/results/eval_real.csv.gz",
        i98 / "reviews/erratum1/results/replay_eval_real.csv.gz",
    ):
        if not path.exists():
            continue
        try:
            for row in csv_dicts(path):
                if not row.get("series") and row.get("unit"):
                    row["series"] = row["unit"]
                identity = infer_exposure_identity(row)
                if not identity:
                    continue
                dataset, series, family, src = identity
                add(dataset, series, src, "#99 / i98 R2",
                    {"已渲染", "已評分", "已讀標註",
                     "曾納入方法／基線比較"}, path)
        except (UnicodeDecodeError, csv.Error):
            continue

    # PR #101 / i100 R6-B includes label-aware real/semi-synthetic diagnostics
    # on already-exposed Yahoo benchmark series. These add provenance, not new
    # source identities; synthetic fixture tables are deliberately excluded.
    i100 = ROOT.parent / "tsrd-i100/research/i100_r6b_calibration_shift_2026_11_30"
    for path in (
        i100 / "results/real_semisyn_rows.csv.gz",
        i100 / "reviews/erratum1/results/e1_real_added_fp_rows.csv.gz",
    ):
        if not path.exists():
            continue
        try:
            for row in csv_dicts(path):
                identity = infer_exposure_identity(row)
                if not identity:
                    continue
                dataset, series, family, src = identity
                add(dataset, series, src, "#101 / i100 R6-B",
                    {"已渲染", "已評分", "已讀標註",
                     "曾納入方法／基線比較"}, path)
        except (UnicodeDecodeError, csv.Error):
            continue

    # PR #103 / i102 result tables are keyed by synthetic fixture bases rather
    # than real-source series. Hash these reviewed tables to document why they
    # do not add real-data identities to this registry.
    i102 = ROOT.parent / "tsrd-i102/research/i102_temporal_evidence_attribution_2026_12_01"
    for path in (
        i102 / "results/phase1/rows.csv.gz",
        i102 / "results/phase2/eval.csv.gz",
        i102 / "results/i1/i1_rows.csv.gz",
    ):
        if path.exists():
            REGISTRY_INPUTS.add(path.resolve())

    # TSB-AD-U EVA and Tuning lists are the source of the historical exposure
    # boundary. Per-series result CSVs above add exact scoring evidence.
    eva_path = O1 / "mm/p0_holdout_audit/TSB-AD-U-Eva.csv"
    tuning_path = O1 / "mm/p0_holdout_audit/TSB-AD-U-Tuning.csv"
    for list_path, round_name, levels, note in (
        (eva_path, "EVIDENCE_MAP §3 / TSB-AD-U Eva",
         {"已讀標註"}, "帳本彙總曝光；僅有分數明細的列另標『已評分』"),
        (tuning_path, "EVIDENCE_MAP §3 / TSB-AD-U Tuning",
         {"已讀標註", "用於選模"}, "Tuning 分割曾作模型選擇資料"),
    ):
        if not list_path.exists():
            continue
        with list_path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                name = row.get("file_name") or next(iter(row.values()))
                if not name:
                    continue
                family = family_from_tsb(name)
                add("TSB-AD-U", name, f"TSB-AD-U / {family}",
                    round_name, levels, list_path)
                registry[("TSB-AD-U", name)]["notes"].add(note)

    # P3 UCR/WSD ids are intentionally recoverable only through the frozen
    # source-id mapping; map src_id onto TSB-AD-U's filename without reading labels.
    frozen = O1 / "mm/p0_holdout_audit/out/p0_frozen_list.csv"
    eva_full = O1 / "mm/p0_holdout_audit/TSB-AD-U-Eva-Full.csv"
    all_names = []
    if eva_full.exists():
        with eva_full.open(encoding="utf-8-sig", newline="") as f:
            all_names = [r.get("file_name", "") for r in csv.DictReader(f)]
    names_by_family_id = defaultdict(list)
    for name in all_names:
        m = re.match(r"\d{3}_(.+?)_id_(\d+)_", name)
        if m:
            names_by_family_id[(m.group(1), int(m.group(2)))].append(name)
    selected_oids = set()
    p3_path = O1 / "mm/p3_holdout_run/out/p3_per_series_arm.csv"
    if p3_path.exists():
        for row in csv_dicts(p3_path):
            if row.get("arm") == "M0":
                selected_oids.add((row.get("family", ""), row.get("oid", "")))
    if frozen.exists():
        for row in csv_dicts(frozen):
            fam, oid = row.get("family", ""), row.get("oid", "")
            if (fam, oid) not in selected_oids:
                continue
            try:
                src_id = int(row.get("src_id", ""))
            except ValueError:
                continue
            t_family = "UCR" if fam == "UCR" else "WSD"
            matches = names_by_family_id.get((t_family, src_id), [])
            for name in matches:
                add("TSB-AD-U", name, f"TSB-AD-U / {t_family}",
                    "MM-3 / P3 UCR-WSD",
                    {"已讀標註", "已評分", "曾納入方法／基線比較"},
                    p3_path)

    # E-ENC manifest includes every Z member opened, including any member that
    # was later excluded from scoring; source data hash is the evidence.
    ee_manifest = O1 / "e_enc/results/data_manifest.json"
    if ee_manifest.exists():
        manifest = read_json(ee_manifest)
        for key in manifest.get("inputs", {}):
            if not key.startswith("tsbadu/"):
                continue
            name = Path(key).name
            family = family_from_tsb(name)
            rec = registry.get(("TSB-AD-U", name))
            if rec:
                rec["rounds"].add("O1 / E-ENC")
                rec["exposure_levels"].update({"已渲染或評分", "已讀標註"})
                rec["evidence_paths"].add(str(
                    ee_manifest.relative_to(ROOT)))
            else:
                add("TSB-AD-U", name, f"TSB-AD-U / {family}",
                    "O1 / E-ENC", {"原始數值讀取"},
                    ee_manifest)
                registry[("TSB-AD-U", name)]["notes"].add(
                    "manifest 記錄已讀取來源成員；未在 ee_per_series 結果列中，故不推定已評分/讀標註")

    # Stage 3's CONF3 bases: 29 UCR anomalies scored/read after freeze;
    # UCR train and Seagate normal bases are raw-value/render only.
    semi = read_json(STAGE3_DATA / "manifest_conf3_semi.json")
    ucr_confirm = read_json(STAGE3_DATA / "manifest_conf3_ucr.json")
    s3_report = STAGE3_DATA / "S3_DATA_REPORT.md"
    scored_ucr = {b["source_file"] for b in ucr_confirm.get("bases", [])}
    for b in ucr_confirm.get("bases", []):
        name = b["source_file"]
        add("UCR2021", name, "UCR Time Series Anomaly Archive 2021",
            "Stage 3 / CONF3_UCR",
            {"已渲染或評分", "已讀標註"},
            STAGE3_DATA / "manifest_conf3_ucr.json")
    for b in semi.get("bases", []):
        if str(b.get("source_file", "")).endswith(".txt"):
            name = Path(b["source_file"]).name
            add("UCR2021", name, "UCR Time Series Anomaly Archive 2021",
                "Stage 3 / CONF3_SEMI",
                {"原始數值讀取", "已渲染"},
                STAGE3_DATA / "manifest_conf3_semi.json")
            registry[("UCR2021", name)]["notes"].add(
                "用 UCR train 正常前綴合成條件；未讀原始檔標註")
        elif b.get("channel"):
            name = f"{Path(b['source_file']).name}::{b['channel']}"
            add("Seagate Soft Sensing", name, "Seagate Soft Sensing",
                "Stage 3 / CONF3_SEMI",
                {"原始數值讀取", "已渲染"},
                STAGE3_DATA / "manifest_conf3_semi.json")
            registry[("Seagate Soft Sensing", name)]["notes"].add(
                "只取 sensor_data/anonymized.csv 指定 sensor 欄；歷史程式未讀 label/measurement")

    # SMD B0v3 audit records the complete 784-channel prefiltered list without
    # requiring raw labels/data to be reopened. Preserve the 720 quota rejects
    # as label-presence-screened only, distinct from scored channels.
    smd_audit = O1 / "elayer/resultsB/b0v3_audit.json"
    if smd_audit.exists():
        audit = read_json(smd_audit)
        for c in audit.get("candidates", []):
            if c.get("source") != "SMD":
                continue
            name = str(c.get("name", "")).strip()
            status = c.get("status", "")
            if not name:
                continue
            if status == "ELIGIBLE":
                levels = {"已渲染", "已評分", "已讀標註", "曾納入選模／方法比較"}
            elif status == "NOT_SELECTED_QUOTA":
                levels = {"標籤存在性預篩"}
            elif status == "DUP_READ":
                levels = {"原始數值去重讀取", "標籤存在性預篩"}
            else:
                levels = {"候選資格預篩"}
            add("SMD", name, source_for("SMD"), "E-LAYER B0v3 / E-HYB A",
                levels, smd_audit)
            registry[("SMD", name)]["notes"].add(
                f"B0v3 status={status}; label-presence screen is not point-label scoring")
            if status == "NOT_SELECTED_QUOTA":
                registry[("SMD", name)]["notes"].add(
                    "未渲染、未評分、未讀逐點標籤；依來源帳本記錄僅做標籤存在性預篩")

    # Source ledger states one fully read SKAB file and 48 SWaT cases, but
    # does not expose a complete series-level inventory here. Keep explicit
    # aggregate rows rather than inventing per-file IDs.
    eligibility = ROOT / "research/ecause_2026_11_14/audits/SOURCE_ELIGIBILITY.md"
    if eligibility.exists():
        add("SKAB", "valve1/1.csv", source_for("SKAB"), "歷史來源稽核",
            {"已讀標註", "曾納入排除決策"}, eligibility)
        add("SWaT", "48 labeled normal/event cases (aggregate)", source_for("SWaT"),
            "HOLDOUT_AUDIT / SOURCE_ELIGIBILITY",
            {"已讀標註", "探索性比較"}, eligibility)

    # Combine duplicate exposure rows, preserving strongest level and evidence.
    out = HERE / "exposure_registry_v1.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        fields = [
            "dataset", "series_id", "original_source", "research_rounds",
            "exposure_levels", "evidence_paths", "notes",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for _, r in sorted(registry.items()):
            w.writerow({
                "dataset": r["dataset"],
                "series_id": r["series_id"],
                "original_source": r["original_source"],
                "research_rounds": "; ".join(sorted(r["rounds"])),
                "exposure_levels": "; ".join(sorted(r["exposure_levels"])),
                "evidence_paths": "; ".join(sorted(r["evidence_paths"])),
                "notes": "; ".join(sorted(r["notes"])),
            })
    counts = Counter(r["dataset"] for r in registry.values())
    levels = Counter()
    for r in registry.values():
        levels.update(r["exposure_levels"])
    return {
        "rows": len(registry),
        "datasets": dict(sorted(counts.items())),
        "exposure_level_rows": dict(sorted(levels.items())),
        "path": out,
    }


def main():
    d, group_family, split, split_sizes = group_manifests()
    exposure = exposure_registry()
    groups = defaultdict(list)
    for r in d["records"]:
        groups[r["group_id"]].append(r)
    cross_groups = [
        rs for rs in groups.values()
        if len({r["dataset"] for r in rs}) > 1
    ]
    cross_ucr = set()
    cross_tsb = set()
    for rs in cross_groups:
        ds = {r["dataset"] for r in rs}
        if "UCR2021" in ds and "TSB-AD-U" in ds:
            cross_ucr.update(r["series_id"] for r in rs
                             if r["dataset"] == "UCR2021")
            cross_tsb.update(r["series_id"] for r in rs
                             if r["dataset"] == "TSB-AD-U")
    split_counts = Counter()
    for gid, arm in split.items():
        split_counts[arm] += 1
    dataset_split = defaultdict(Counter)
    for r in d["records"]:
        dataset_split[r["dataset"]][split[r["group_id"]]] += 1
    output_files = [
        HERE / "groups_v1.csv",
        HERE / "dev_split_v1.csv",
        HERE / "exposure_registry_v1.csv",
        RAW_GROUPS,
    ]
    build_script = Path(__file__).resolve()
    scan_script = HERE / "scan_groups.py"
    summary = {
        "groups": d["counts"],
        "grouping_method": d["method"],
        "group_count_by_family": split_sizes,
        "group_split_totals": dict(split_counts),
        "series_split_by_dataset": {
            k: dict(v) for k, v in sorted(dataset_split.items())
        },
        "cross_dataset_groups": len(cross_groups),
        "cross_UCR_TSB_matched_UCR_series": len(cross_ucr),
        "cross_UCR_TSB_matched_TSB_series": len(cross_tsb),
        "cross_UCR_TSB_group_examples": [
            sorted((r["dataset"], r["series_id"])
                   for r in rs
                   if r["dataset"] in {"UCR2021", "TSB-AD-U"})
            for rs in cross_groups
            if "UCR2021" in {r["dataset"] for r in rs}
            and "TSB-AD-U" in {r["dataset"] for r in rs}
        ][:20],
        "exposure_registry": {
            **exposure,
            "path": str(exposure["path"].relative_to(ROOT)),
        },
        "input_zip_sha256": d["input_sha256"],
        "reproducibility": {
            "split_seed_rule": SEED_LABEL,
            "split_assignment": "within group_family, sort SHA256(group_id + '|' + seed_rule); first floor(60%) => DEV-A, rest => DEV-B; singleton families remain DEV-A",
            "python": platform.python_version(),
            "numpy": __import__("numpy").__version__,
            "build_script_sha256": hashlib.sha256(build_script.read_bytes()).hexdigest(),
            "scan_script_sha256": hashlib.sha256(scan_script.read_bytes()).hexdigest(),
            "historical_evidence_inputs_sha256": {
                str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p):
                    hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(REGISTRY_INPUTS)
                if p.exists() and p.is_file()
            },
            "outputs_sha256": {
                str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in output_files
                if p.exists() and p.is_file()
            },
        },
    }
    p = HERE / "first_part_summary.json"
    p.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                 encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
