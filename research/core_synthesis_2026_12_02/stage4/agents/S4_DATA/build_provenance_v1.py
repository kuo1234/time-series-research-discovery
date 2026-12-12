#!/usr/bin/env python3
"""Build provenance_v1.csv from source documentation and label-blind metadata only."""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
GROUPS = HERE / "groups_v1.csv"
OUTPUT = HERE / "provenance_v1.csv"

UCR_URL = "https://www.cs.ucr.edu/~eamonn/time_series_data_2018/"
UCR_PAPER = "https://arxiv.org/abs/2009.13807"
TSB_URL = "https://thedatumorg.github.io/TSB-AD/"
TSB_CODE = "https://github.com/TheDatumOrg/TSB-AD"
YAHOO_URL = "https://webscope.sandbox.yahoo.com/catalog.php?datatype=s&did=70"
YAHOO_DOCS = "; ".join(
    f"https://rdrr.io/cran/harbinger/man/A{i}Benchmark.html" for i in range(1, 5)
)
NAB_URL = "https://github.com/numenta/NAB/blob/master/data/README.md"
NAB_PINNED = "ea702d75cc2258d9d7dd35ca8e5e2539d71f3140"
MCM_URL = (
    "https://github.com/microsoft/cloud-monitoring-dataset/tree/"
    "6a07a53c2fac495fb6831811df4c980d6c04bd10"
)
INCART_URL = "https://physionet.org/content/incartdb/1.0.0/"

FIELDS = [
    "row_key",
    "benchmark",
    "source_family_or_subgroup",
    "coverage_unit",
    "series_count",
    "source_group_count",
    "anomaly_origin_class",
    "source_and_anomaly_semantics",
    "official_time_axis_and_sampling",
    "label_curation_and_mapping",
    "member_or_filename_metadata",
    "evidence_urls",
    "confidence_and_gaps",
]


def row(**values: object) -> dict[str, str]:
    return {field: str(values.get(field, "")) for field in FIELDS}


def ucr_stem(filename: str) -> str:
    """Return a basename-derived source stem without encoded interval numbers."""
    stem = Path(filename).stem
    stem = re.sub(r"^\d+_UCR_Anomaly_", "", stem, flags=re.IGNORECASE)
    stem = re.sub(r"^(DISTORTED|NOISE)", "", stem, flags=re.IGNORECASE)
    stem = re.sub(r"_\d+_\d+_\d+$", "", stem)
    return stem or "未辨識 stem"


def load_groups() -> list[dict[str, str]]:
    with GROUPS.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    groups = load_groups()
    output: list[dict[str, str]] = []

    # UCR2021: use the pre-existing source-connected group IDs and filenames only.
    ucr_groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for item in groups:
        if item["dataset"] == "UCR2021":
            ucr_groups[item["group_id"]].append(item)
    for group_id, members in sorted(ucr_groups.items()):
        stems = sorted({ucr_stem(item["series_id"]) for item in members})
        output.append(
            row(
                row_key=f"UCR2021:{group_id}",
                benchmark="UCR Anomaly Archive 2021",
                source_family_or_subgroup="; ".join(stems),
                coverage_unit="UCR 來源連通群（依既有 groups_v1.csv）",
                series_count=len(members),
                source_group_count=1,
                anomaly_origin_class="mixed_or_unresolved",
                source_and_anomaly_semantics=(
                    "名稱僅依 archive basename stem；官方 archive／原論文指出資料跨醫療、"
                    "生物、氣象、工業等領域，且整體多數異常為人工構造；"
                    "未找到足以逐群確認原始記錄、自然/注入異常與事件原因的官方 crosswalk。"
                ),
                official_time_axis_and_sampling=(
                    "archive 以樣本順序表示；逐序列原生 timestamp、單位與取樣率未見於"
                    "官方 archive 頁或目前 metadata。"
                ),
                label_curation_and_mapping=(
                    "UCR archive 的一般任務描述為正常前綴後的一個異常；"
                    "此為 archive-level 說明，不據此推定本 group 的異常語意或來源。"
                ),
                member_or_filename_metadata=(
                    f"group_id={group_id}; members={len(members)}; "
                    f"source_stems={'; '.join(stems)}"
                ),
                evidence_urls=f"{UCR_URL}; {UCR_PAPER}",
                confidence_and_gaps=(
                    "group 覆蓋來自既有 metadata；stem 是檔名線索，不等於已核實原始資料集。"
                ),
            )
        )

    # TSB-AD-U rows are built from family/group metadata. No Label or Data column is read.
    tsb = [item for item in groups if item["dataset"] == "TSB-AD-U"]
    by_family: dict[str, list[dict[str, str]]] = defaultdict(list)
    for item in tsb:
        by_family[item["family"]].append(item)

    family_evidence: dict[str, tuple[str, str, str, str, str]] = {
        "CATSv2": (
            "synthetic_or_injected",
            "模擬複雜動態系統的 commands、外部刺激與 telemetry；原始 CATSv2 文件稱含注入異常。",
            "原生時間單位/取樣間隔未在 TSB 成員 metadata 證實；TSB 序列以樣本索引表示。",
            "原來源稱 Controlled Anomalies Time Series；TSB-AD-U 到原始標註的逐序列轉換未核實。",
            "https://zenodo.org/records/8338435",
        ),
        "Daphnet": (
            "annotated_real_signal",
            "帕金森氏症患者實驗室步行活動的 wearable acceleration；原始標籤描述 freezing of gait (FoG)。",
            "UCI 原始資料取樣率 64 Hz；TSB 成員未保留可核對的原始 timestamp。",
            "原資料為 FoG/activity annotation，不等同通用機械異常；TSB 標籤轉換細節未核實。",
            "https://archive.ics.uci.edu/dataset/245/daphnet+freezing+of+gait",
        ),
        "Exathlon": (
            "mixed_or_unresolved",
            "Spark cluster 約 2.5 個月真實 trace；source paper 描述異常應用執行及 root-cause/effect intervals。",
            "原始採集粒度依 metric；TSB 檔不保留原始 timestamp/cadence，不能據系列長度換算時間。",
            "事件區間語意見 Exathlon 文件；TSB curated series 與原始事件區間逐檔對應未核實。",
            "https://github.com/exathlonbenchmark/exathlon",
        ),
        "IOPS": (
            "mixed_or_unresolved",
            "IOPS competition 的 web-service performance indicators 與 machine-health metrics。",
            "TSB-U 成員未提供原生時間戳或可確認的固定取樣間隔；來源各 series cadence 未定。",
            "TSB benchmark 將其列為 sequence anomalies；原始事件原因/標註者及轉換規則未能由來源文件逐檔確認。",
            "https://github.com/iopsai/iops",
        ),
        "LTDB": (
            "annotated_real_signal",
            "PhysioNet 長時程 ECG；來源庫含經人工審閱的 beat annotations。",
            "PhysioNet 原始取樣率 128 Hz；TSB 成員為衍生的一維序列，原生時間軸未隨檔案提供。",
            "原始 beat annotations 不等同 TSB 序列異常標籤；benchmark 的逐檔映射未核實。",
            "https://physionet.org/content/ltdb/1.0.0/",
        ),
        "MGAB": (
            "synthetic_or_injected",
            "Mackey–Glass 混沌序列；原始 benchmark 透過刪除片段並拼接兩端構造難以目視辨認的異常。",
            "原始生成索引/時間範圍為 0–100000 附近；TSB 摘要以樣本索引呈現，未保留實際物理時間。",
            "原始 MGAB 明確記錄人工構造異常；TSB 的 9 條 curated series 對應原始文件未逐條核實。",
            "https://github.com/MarkusThill/MGAB",
        ),
        "MITDB": (
            "annotated_real_signal",
            "Beth Israel Hospital 受試者 Holter ECG；臨床心律/beat reference annotations。",
            "PhysioNet 原始記錄約 30 分鐘，兩導程、360 samples/s/channel。",
            "原資料註記經自動初標及專家審閱；TSB benchmark label 對原始 annotation 的轉換未核實。",
            "https://physionet.org/content/mitdb/1.0.0/",
        ),
        "MSL": (
            "annotated_real_signal",
            "Mars Science Laboratory / Curiosity rover telemetry。",
            "TSB 成員不含原始 timestamp；官方 TSB dataset summary 未列統一取樣率。",
            "異常區間是 telemetry benchmark labels；逐通道故障原因與標記流程未由所引來源逐條確認。",
            "https://github.com/khundman/telemanom",
        ),
        "NEK": (
            "mixed_or_unresolved",
            "TSB 文件稱為真實生產網路設備資料；此批 9 條 curated series 的設備/事件 crosswalk 未提供。",
            "官方 benchmark/source overview 未確認每筆 cadence；TSB 檔案以樣本索引表示。",
            "TSB label 是 benchmark anomaly annotations；物理/網路事件語意及標記流程未核實。",
            "https://github.com/CSTCloudOps/datasets",
        ),
        "OPPORTUNITY": (
            "annotated_real_signal",
            "穿戴式、物件與環境 motion sensors；原始用途為日常活動辨識。",
            "UCI 原始資料為 30 Hz；TSB 一維衍生檔未保留 timestamp。",
            "原始 ground truth 是活動/姿態標籤，不天然等同異常；TSB anomaly 轉換規則未核實。",
            "https://archive.ics.uci.edu/dataset/226/opportunity+activity+recognition",
        ),
        "Power": (
            "mixed_or_unresolved",
            "荷蘭研究設施 1997 年用電需求。",
            "原始研究資料常以 15 分鐘粒度描述（35040 點/年）；TSB 成員未攜帶時間戳。",
            "TSB 將系列列為 sequence anomaly；異常事件與原始標記依據未由來源文件逐點核實。",
            "https://link.springer.com/article/10.1007/s10115-006-0034-6",
        ),
        "SED": (
            "mixed_or_unresolved",
            "NASA Rotary Dynamics Laboratory 的實體引擎圓盤模擬器量測；並非純數值生成序列。",
            "來源描述約 3000 rpm；若按官方資料定義，一次/轉記錄，TSB 子檔原生時間座標未保留。",
            "NASA source describes disk-defect/crack context；TSB 三條 curated series 與原始 fault runs 的對應未核實。",
            "https://data.nasa.gov/dataset/disk-defect-data; https://helios2.mi.parisdescartes.fr/~themisp/SAND/",
        ),
        "SMAP": (
            "annotated_real_signal",
            "NASA Soil Moisture Active Passive 衛星遙測；原始 anomaly benchmark 基於 telemetry channel。",
            "原生 cadence 依通道/任務；TSB 成員未保存可核對 timestamp 或固定取樣率。",
            "benchmark anomaly windows 為遙測異常標籤；物理事件及標註流程不由 TSB 摘要逐條說明。",
            "https://github.com/khundman/telemanom",
        ),
        "SMD": (
            "mixed_or_unresolved",
            "大型網路公司的伺服器指標；原始資料跨 28 台機器、約五週。",
            "TSB 成員以樣本序列提供，來源文件未在此處確認統一 cadence。",
            "benchmark 提供 anomaly labels；逐機器事件成因與 label construction 不在該來源 summary 中明確。",
            "https://github.com/NetManAIOps/OmniAnomaly",
        ),
        "SVDB": (
            "annotated_real_signal",
            "PhysioNet MIT-BIH Supraventricular Arrhythmia ECG。",
            "PhysioNet 原始記錄約 30 分鐘、128 samples/s；TSB 衍生序列無原始時間戳。",
            "原始 ECG/beat reference annotation 與 TSB anomaly labels 的具體轉換未核實。",
            "https://physionet.org/content/svdb/1.0.0/",
        ),
        "SWaT": (
            "synthetic_or_injected",
            "實體水處理 testbed；攻擊情境為受控實驗中施加的 cyber-physical attacks。",
            "原始 testbed 約 1 Hz；TSB 一維序列未攜帶原始時間戳，個別 channel 間隔未再核實。",
            "異常語意是攻擊下的異常行為；TSB 系列與原始 attack windows 的映射未核實。",
            "https://www.sutd.edu.sg/itrust/itrust-labs/datasets/dataset-characteristics/swat/",
        ),
        "Stock": (
            "mixed_or_unresolved",
            "股票交易/金融市場 trace；TSB overview 稱來源資料涵蓋一個交易日的交易記錄。",
            "原始交易事件可能為事件時間；TSB 成員無時間戳，固定 cadence 不適用/未證實。",
            "TSB anomaly labels 的金融事件語意及原始標記依據未核實。",
            "https://wrds-www.wharton.upenn.edu/",
        ),
        "TAO": (
            "mixed_or_unresolved",
            "TSB benchmark 命名為 TAO，對應熱帶大氣海洋觀測來源；精確 buoy/channel crosswalk 未建立。",
            "TSB overview 未提供該三條 curated series 的 native time coordinate 或 sampling cadence。",
            "來源文件不足以將 TSB labels 解讀成特定海洋/氣象事件或自然異常。",
            "https://thedatumorg.github.io/TSB-AD/",
        ),
        "TODS": (
            "synthetic_or_injected",
            "合成 anomalous series；TODS benchmark source description 列 global、contextual、shapelet、seasonal、trend 等類型。",
            "TSB 成員長度由 manifest 記錄；benchmark sample index 不是已核實的物理時間單位。",
            "異常型態是合成/設計類別；本次不讀任何 anomaly labels 或資料值。",
            "https://github.com/datamllab/tods/tree/benchmark",
        ),
        "WSD": (
            "mixed_or_unresolved",
            "大型網路公司的真實 web-service KPI。",
            "TSB/UAD 成員檔不提供原生 timestamp；來源 cadence 依 KPI，未在本次逐條文件中確認。",
            "benchmark anomaly labels 的專家來源、事故映射及逐 KPI 事件語意未核實。",
            "https://github.com/alumik/AnoTransfer-data",
        ),
    }

    # Families with a stable source description get one row per TSB family.
    for family, members in sorted(by_family.items()):
        if family in {"NAB", "YAHOO", "UCR"}:
            continue
        origin, semantics, timeline, labels, source_url = family_evidence[family]
        output.append(
            row(
                row_key=f"TSB-AD-U:{family}",
                benchmark="TSB-AD-U",
                source_family_or_subgroup=family,
                coverage_unit="TSB-AD-U source family",
                series_count=len(members),
                source_group_count=len({item["group_id"] for item in members}),
                anomaly_origin_class=origin,
                source_and_anomaly_semantics=semantics,
                official_time_axis_and_sampling=timeline,
                label_curation_and_mapping=labels,
                member_or_filename_metadata=(
                    f"groups_v1.csv: family={family}; "
                    f"series={len(members)}; "
                    f"distinct source-connected group_id={len({item['group_id'] for item in members})}"
                ),
                evidence_urls=f"{TSB_URL}; {source_url}",
                confidence_and_gaps=(
                    "Counts describe the local TSB-AD-U manifest, not source-corpus totals; "
                    "TSB source paper cautions users to consult original data sources."
                ),
            )
        )

    # TSB UCR family is separate from the 49 original UCR2021 groups above.
    members = by_family["UCR"]
    output.append(
        row(
            row_key="TSB-AD-U:UCR",
            benchmark="TSB-AD-U",
            source_family_or_subgroup="UCR (TSB curated subset)",
            coverage_unit="TSB-AD-U source family",
            series_count=len(members),
            source_group_count=len({item["group_id"] for item in members}),
            anomaly_origin_class="mixed_or_unresolved",
            source_and_anomaly_semantics=(
                "TSB 官方摘要指出 UCR 跨多個應用領域且大多數異常人工構造；"
                "當前資料僅記錄 228 條 curated member，逐條自然/人工異常來源不明。"
            ),
            official_time_axis_and_sampling=(
                "UCR/TSB 序列以樣本順序表示；逐系列 native timestamps、單位與取樣率未核實。"
            ),
            label_curation_and_mapping=(
                "TSB-AD-U 的 curated labels；不將 UCR archive-level 描述外推為逐序列語意。"
            ),
            member_or_filename_metadata=(
                f"groups_v1.csv: 228 TSB members; "
                f"{len({item['group_id'] for item in members})} connected groups"
            ),
            evidence_urls=f"{TSB_URL}; {UCR_URL}; {UCR_PAPER}",
            confidence_and_gaps=(
                "和 UCR2021 49 組分列；UCR↔TSB 成員連結另見 groups_v1.csv，"
                "不得將兩個 benchmark 當獨立來源。"
            ),
        )
    )

    # NAB: split by the domain tag actually present in TSB filenames. This is
    # deliberately not equated with NAB's original folder taxonomy.
    nab_members = by_family["NAB"]
    nab_domains: dict[str, list[dict[str, str]]] = defaultdict(list)
    for item in nab_members:
        match = re.search(r"_NAB_id_\d+_([^_]+)_", item["series_id"])
        nab_domains[match.group(1) if match else "UNRESOLVED"].append(item)
    for domain, members in sorted(nab_domains.items()):
        synthetic_tag = domain == "Synthetic"
        output.append(
            row(
                row_key=f"TSB-AD-U:NAB:{domain}",
                benchmark="TSB-AD-U",
                source_family_or_subgroup=f"NAB / TSB filename domain={domain}",
                coverage_unit="TSB filename-domain partition",
                series_count=len(members),
                source_group_count=len({item["group_id"] for item in members}),
                anomaly_origin_class=(
                    "synthetic_or_injected" if synthetic_tag else "mixed_or_unresolved"
                ),
                source_and_anomaly_semantics=(
                    (
                        "TSB filename domain 標為 Synthetic；視為合成來源線索，"
                        "但原始 NAB file path 與生成方式未 crosswalk。"
                    )
                    if synthetic_tag
                    else (
                        f"TSB filename domain 標為 {domain}；"
                        "不能據此映射到 NAB 官方 realAWSCloudwatch/realKnownCause 等子資料夾。"
                    )
                ),
                official_time_axis_and_sampling=(
                    "NAB 原始資料為有序 timestamped single-valued metrics，頻率因來源而異；"
                    "TSB 轉存成 sample-index series，未保留逐列 timestamp。"
                ),
                label_curation_and_mapping=(
                    "NAB 官方 anomaly windows；此 TSB 子集與原始窗口/資料夾的逐檔對應未確認。"
                ),
                member_or_filename_metadata=(
                    f"TSB filename-domain={domain}; series={len(members)}; "
                    f"connected groups={len({item['group_id'] for item in members})}"
                ),
                evidence_urls=f"{TSB_URL}; {NAB_URL}",
                confidence_and_gaps=(
                    "子列按可見的 TSB filename domain 分開；"
                    "非官方 NAB 原始子集分類，不應誤讀為已完成 raw-path crosswalk。"
                ),
            )
        )

    # NAB's own corpus folders are also listed separately. Their file counts
    # come from a pinned Git tree inventory; no CSV values or labels are read.
    nab_original_subsets = [
        (
            "artificialNoAnomaly",
            5,
            "synthetic_or_injected",
            "NAB 官方定義為人工生成、但不含異常的 control series。",
            "人工生成的正常控制資料；此子集不應當作含異常的驗證來源。",
            "timestamp/metric cadence 未由該資料夾 README 統一規定。",
        ),
        (
            "artificialWithAnomaly",
            6,
            "synthetic_or_injected",
            "NAB 官方定義為人工生成並含多種異常型態的 series。",
            "synthetic anomalies；逐檔生成型態與參數不在資料夾 README 中逐一列明。",
            "timestamp/metric cadence 未由該資料夾 README 統一規定。",
        ),
        (
            "realAWSCloudwatch",
            17,
            "observed_real_or_operational",
            "Amazon CloudWatch 的 AWS server metrics，例如 CPU utilization、network bytes、disk reads。",
            "真實雲端營運量測；逐檔異常原因/標註來源未在 README 統一說明。",
            "原始資料有序且 timestamped；採樣間隔依 metric，未宣告統一 cadence。",
        ),
        (
            "realAdExchange",
            6,
            "observed_real_or_operational",
            "線上廣告點擊率與 CPC/CPM；官方說明其中一檔為無異常。",
            "真實廣告流量；有異常的逐檔原因未在資料夾 README 完整說明。",
            "原始資料有序且 timestamped；採樣間隔依 metric，未宣告統一 cadence。",
        ),
        (
            "realKnownCause",
            7,
            "observed_real_or_operational",
            "已知成因的真實案例，包括辦公室溫度、AWS 服務/設定、設備故障、NYC taxi 事件與 rogue-agent 使用者變化。",
            "NAB 說明此子集 known-cause、非 hand-labeling；來源事件包括系統故障/設定、計畫停機及外部事件。",
            "NYC taxi 聚合為 30 分鐘 buckets；其餘各 metric 的 timestamp cadence 不一。",
        ),
        (
            "realTraffic",
            7,
            "observed_real_or_operational",
            "Minnesota Twin Cities Metro 交通感測器資料，含 occupancy、speed、travel time。",
            "真實交通量測；異常窗口與實際交通事件逐檔對應未在 README 完整列出。",
            "原始資料有序且 timestamped；採樣間隔依交通感測器/metric。",
        ),
        (
            "realTweets",
            10,
            "observed_real_or_operational",
            "大型上市公司 Twitter mentions count。",
            "真實社群提及量；benchmark anomaly windows 的逐檔語意未在 README 列明。",
            "官方說明每 5 分鐘計數。",
        ),
    ]
    for subset, count, origin, provenance, semantics, timeline in nab_original_subsets:
        output.append(
            row(
                row_key=f"NAB:official:{subset}",
                benchmark="Numenta Anomaly Benchmark (NAB)",
                source_family_or_subgroup=subset,
                coverage_unit="NAB 官方原始 corpus 子資料夾",
                series_count=count,
                source_group_count="",
                anomaly_origin_class=origin,
                source_and_anomaly_semantics=f"{provenance} {semantics}",
                official_time_axis_and_sampling=timeline,
                label_curation_and_mapping=(
                    "NAB data files are ordered, timestamped single-valued metrics; "
                    "NAB ground-truth windows were not opened or analyzed."
                ),
                member_or_filename_metadata=(
                    f"pinned Git tree {NAB_PINNED}: data/{subset}/ contains {count} CSV filenames"
                ),
                evidence_urls=(
                    f"https://github.com/numenta/NAB/blob/{NAB_PINNED}/data/README.md; "
                    f"https://github.com/numenta/NAB/tree/{NAB_PINNED}/data/{subset}"
                ),
                confidence_and_gaps=(
                    "Pinned raw-corpus folder is provenance evidence only; "
                    "the TSB-AD-U NAB members cannot be crosswalked to this folder from available filenames."
                ),
            )
        )

    # Yahoo: preserve A1-A4 as distinct source categories, while making the
    # absent TSB-to-Webscope crosswalk explicit.
    yahoo_members = by_family["YAHOO"]
    yahoo_domains: dict[str, int] = defaultdict(int)
    for item in yahoo_members:
        match = re.search(r"_YAHOO_id_\d+_([^_]+)_", item["series_id"])
        yahoo_domains[match.group(1) if match else "UNRESOLVED"] += 1
    output.append(
        row(
            row_key="TSB-AD-U:YAHOO:curated",
            benchmark="TSB-AD-U",
            source_family_or_subgroup="YAHOO (TSB curated; A1–A4 crosswalk unresolved)",
            coverage_unit="TSB-AD-U source family",
            series_count=len(yahoo_members),
            source_group_count=len({item["group_id"] for item in yahoo_members}),
            anomaly_origin_class="mixed_or_unresolved",
            source_and_anomaly_semantics=(
                "TSB member filename domains: "
                + ", ".join(f"{name}={count}" for name, count in sorted(yahoo_domains.items()))
                + "; these tags do not identify Webscope A1/A2/A3/A4."
            ),
            official_time_axis_and_sampling=(
                "Yahoo source files are ordered series; official fixed sampling interval "
                "was not confirmed. TSB files do not retain native timestamps."
            ),
            label_curation_and_mapping=(
                "The 259 local curated members cannot be assigned to S5 A1–A4 from current filenames."
            ),
            member_or_filename_metadata=(
                f"groups_v1.csv: {len(yahoo_members)} series; "
                f"{len({item['group_id'] for item in yahoo_members})} connected groups"
            ),
            evidence_urls=f"{TSB_URL}; {YAHOO_URL}; {YAHOO_DOCS}",
            confidence_and_gaps=(
                "TSB filename fields expose only broad domain tags; no per-member A-partition crosswalk found."
            ),
        )
    )
    yahoo_categories = [
        (
            "A1",
            67,
            "observed_real_or_operational",
            "Yahoo Webscope S5 的 real-world series；binary anomaly labels。"
            "異常事件成因與逐列標記細節未由可得官方文件確認。",
        ),
        (
            "A2",
            100,
            "synthetic_or_injected",
            "synthetic series；次級文件稱用於 stress-test。精確生成/注入程序未核實。",
        ),
        (
            "A3",
            100,
            "synthetic_or_injected",
            "synthetic series with outliers（Harbinger 文件描述）；精確生成程序未核實。",
        ),
        (
            "A4",
            100,
            "synthetic_or_injected",
            "synthetic series with anomalies and change points（Harbinger 文件描述）；"
            "精確生成程序未核實。",
        ),
    ]
    for category, count, origin, semantics in yahoo_categories:
        output.append(
            row(
                row_key=f"Yahoo-Webscope-S5:{category}",
                benchmark="Yahoo Webscope S5",
                source_family_or_subgroup=category,
                coverage_unit="官方 S5 partition（不是已映射的 TSB 子集）",
                series_count=count,
                source_group_count="",
                anomaly_origin_class=origin,
                source_and_anomaly_semantics=semantics,
                official_time_axis_and_sampling=(
                    "公開文件未能確認統一取樣間隔；資料值按序列次序排列。"
                ),
                label_curation_and_mapping=(
                    "A1–A4 分類與 anomaly labels 見來源說明；"
                    "此處不讀任何 label 欄/標註值；和 TSB-AD-U 259 條 member 的映射未知。"
                ),
                member_or_filename_metadata=(
                    f"已出版的 S5 類別總數（TSB curated per-category count unavailable）; A={category}"
                ),
                evidence_urls=f"{YAHOO_URL}; {YAHOO_DOCS}; {TSB_URL}",
                confidence_and_gaps=(
                    "A1–A4 各 67/100/100/100 為已出版的 benchmark-level 統計；"
                    "不代表本地 TSB subset 的類別數。"
                ),
            )
        )

    # INCART is intentionally reported at the patient-group aggregate level;
    # the record-to-patient mapping is retained remotely and is not reopened here.
    output.append(
        row(
            row_key="INCART:v1.0.0",
            benchmark="PhysioNet INCART",
            source_family_or_subgroup="INCART v1.0.0",
            coverage_unit="75 records / 32 patient-Holter groups (aggregate; IDs omitted)",
            series_count=75,
            source_group_count=32,
            anomaly_origin_class="annotated_real_signal",
            source_and_anomaly_semantics=(
                "聖彼得堡 Holter ECG。原生標註為 beat annotations，"
                "不是原生 point-anomaly ground truth；本研究轉換規則另見 frozen protocol。"
            ),
            official_time_axis_and_sampling=(
                "官方資料：每筆約 30 分鐘、12 導程、257 Hz；本地 label-free 取得裁切為 77,100 samples。"
            ),
            label_curation_and_mapping=(
                "PhysioBank beat definitions 自動初標後人工校正；標註仍 sealed，未讀取內容。"
            ),
            member_or_filename_metadata=(
                "record-to-patient metadata 已用於既有 group 建立；本次不重開診斷 metadata；"
                "僅列 75 records / 32 groups。"
            ),
            evidence_urls=(
                f"{INCART_URL}; {INCART_URL}README; "
                "https://archive.physionet.org/physiobank/annotations.shtml"
            ),
            confidence_and_gaps=(
                "patient-level non-overlap with DEV remains unverified; see confirm_incart_report_v1.md."
            ),
        )
    )

    # MCM: the nine repository source directories are metadata-only groups.
    mcm_domains = [
        ("application-crash-rate-1", 9),
        ("application-crash-rate-2", 10),
        ("consumer-purchase-rate", 6),
        ("data-ingress-rate", 5),
        ("ecommerce-api-incoming-rps", 1),
        ("middle-tier-api-dependency-latency", 23),
        ("mongodb-application-rps", 4),
        ("mongodb-machine-rps", 1),
        ("service-unavailable", 1),
    ]
    for domain, count in mcm_domains:
        output.append(
            row(
                row_key=f"MCM:{domain}",
                benchmark="Microsoft Cloud Monitoring Dataset",
                source_family_or_subgroup=domain,
                coverage_unit="pinned repository data directory / upstream domain",
                series_count=count,
                source_group_count=1,
                anomaly_origin_class="observed_real_or_operational",
                source_and_anomaly_semantics=(
                    "Microsoft production service/client telemetry。"
                    "本地 pinned-tree 稽核為 60 CSV/9 domains；repository README 的舊摘要為 67/8，"
                    "版本統計不一致。"
                ),
                official_time_axis_and_sampling=(
                    "ISO-8601 timestamps；官方說明每分鐘或每小時，視 series 而定。"
                    "既有 label-free 稽核觀察到各序列 median interval 落在 60–3600 秒；"
                    "未據此推定本 domain 的單一固定 cadence。"
                ),
                label_curation_and_mapping=(
                    "官方 README 稱 anomaly time points 由 domain experts 標記或協助審閱；"
                    "部分 series 無 anomaly labels。標註欄未讀取。"
                ),
                member_or_filename_metadata=(
                    f"pinned commit data/{domain}/; {count} CSV (Git tree filenames only)"
                ),
                evidence_urls=f"{MCM_URL}; https://raw.githubusercontent.com/microsoft/cloud-monitoring-dataset/6a07a53c2fac495fb6831811df4c980d6c04bd10/README.md",
                confidence_and_gaps=(
                    "Pinned tree path/count is filename metadata; local label-free report: "
                    "60 files, 56 passed integrity checks, 9 upstream groups. "
                    "No label content read."
                ),
            )
        )

    output.sort(key=lambda item: item["row_key"])
    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)

    print(f"wrote {len(output)} rows to {OUTPUT}")
    print(f"UCR2021 groups: {len(ucr_groups)}")
    print(f"TSB-AD-U families: {len(by_family)}; series: {len(tsb)}")
    print(f"MCM groups: {len(mcm_domains)}; files: {sum(n for _, n in mcm_domains)}")


if __name__ == "__main__":
    main()
