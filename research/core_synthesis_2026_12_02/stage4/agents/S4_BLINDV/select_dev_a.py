#!/usr/bin/env python3
"""Deterministic, group-disjoint DEV-A pilot selection for S4_BLINDV."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

STAGE4 = Path(__file__).resolve().parents[2]
MANIFESTS = STAGE4 / "data_manifests"
OUT = Path(__file__).resolve().parent / "selection_dev_a.csv"

# UCR: all DEV-A source groups with T <= 50,000 and a nonempty event.
UCR_IDS = [
    "UCR2021::004_UCR_Anomaly_DISTORTEDBIDMC1_2500_5400_5600",
    "UCR2021::205_UCR_Anomaly_CHARISfive_9812_28995_29085",
    "UCR2021::207_UCR_Anomaly_CHARISten_3165_26929_26989",
    "UCR2021::024_UCR_Anomaly_DISTORTEDInternalBleeding10_3200_4526_4556",
    "UCR2021::026_UCR_Anomaly_DISTORTEDInternalBleeding15_1700_5684_5854",
    "UCR2021::032_UCR_Anomaly_DISTORTEDInternalBleeding4_1000_4675_5033",
    "UCR2021::034_UCR_Anomaly_DISTORTEDInternalBleeding6_1500_3474_3629",
    "UCR2021::035_UCR_Anomaly_DISTORTEDInternalBleeding8_2500_5865_5974",
    "UCR2021::212_UCR_Anomaly_Italianpowerdemand_8913_29480_29504",
    "UCR2021::037_UCR_Anomaly_DISTORTEDLab2Cmac011215EPG1_5000_17210_17260",
    "UCR2021::043_UCR_Anomaly_DISTORTEDMesoplodonDensirostris_10000_19280_19440",
    "UCR2021::104_UCR_Anomaly_NOISEapneaecg4_6000_16000_16100",
    "UCR2021::107_UCR_Anomaly_NOISEinsectEPG3_5200_7000_7050",
    "UCR2021::058_UCR_Anomaly_DISTORTEDapneaecg_10000_12240_12308",
    "UCR2021::056_UCR_Anomaly_DISTORTEDapneaecg3_5000_11111_11211",
    "UCR2021::075_UCR_Anomaly_DISTORTEDqtdbSel100MLII_4000_13400_13800",
    "UCR2021::248_UCR_Anomaly_weallwalk_2000_4702_4707",
]

# TSB-AD-U: preselected across source families / event scales.  All IDs are
# present in the frozen DEV-A split; one series per source group is enforced.
TSB_IDS = [
    "TSBADU::169_Daphnet_id_1_HumanActivity_tr_9693_1st_20732",
    "TSBADU::811_Exathlon_id_2_Facility_tr_10766_1st_12590",
    "TSBADU::267_IOPS_id_8_WebService_tr_1534_1st_1882",
    "TSBADU::142_MSL_id_3_Sensor_tr_1525_1st_4575",
    "TSBADU::006_NAB_id_6_Traffic_tr_2579_1st_5839",
    "TSBADU::282_NEK_id_6_WebService_tr_500_1st_64",
    "TSBADU::848_OPPORTUNITY_id_7_HumanActivity_tr_1477_1st_1577",
    "TSBADU::178_SMD_id_1_Facility_tr_6000_1st_10609",
    "TSBADU::149_Stock_id_1_Finance_tr_500_1st_7",
    "TSBADU::287_TODS_id_1_Synthetic_tr_500_1st_11",
    "TSBADU::302_Power_id_1_Facility_tr_7685_1st_7785",
    "TSBADU::234_SED_id_1_Medical_tr_3740_1st_3840",
    "TSBADU::275_IOPS_id_16_WebService_tr_1482_1st_1582",
    "TSBADU::541_SMAP_id_11_Sensor_tr_1832_1st_5300",
    "TSBADU::669_YAHOO_id_119_WebService_tr_500_1st_21",
    "TSBADU::075_WSD_id_47_WebService_tr_3296_1st_3468",
]


def main() -> None:
    split = pd.read_csv(MANIFESTS / "dev_split_v1.csv")
    split = split.loc[split["split"].eq("DEV-A"),
                      ["series_id", "group_id", "group_family", "split"]]
    manifest = pd.read_csv(MANIFESTS / "dev_series_v1.csv")
    frame = manifest.merge(split, left_on="source_file", right_on="series_id",
                           how="inner", validate="one_to_one")
    ids = UCR_IDS + TSB_IDS
    selected = frame.loc[frame["id"].isin(ids)].copy()

    missing = sorted(set(ids) - set(selected["id"]))
    if missing:
        raise ValueError(f"selection IDs missing from DEV-A manifest: {missing}")
    if selected["group_id"].duplicated().any():
        dup = selected.loc[selected["group_id"].duplicated(False), ["id", "group_id"]]
        raise ValueError(f"selection is not group-disjoint:\n{dup.to_string(index=False)}")
    if (selected["T"] > 50_000).any() or (selected["event_count"] == 0).any():
        raise ValueError("selection exceeded length bound or contains no event")

    selected["planned_views"] = ((selected["T"] - 240) // 60 + 1).clip(lower=0)
    selected["selection_basis"] = selected["dataset"].map({
        "UCR-Archive-2021": "DEV-A UCR source group; T<=50000; annotated event",
        "TSB-AD-U": "DEV-A family/event-scale pilot; one series per source group",
    })
    columns = [
        "id", "dataset", "family", "group_id", "group_family", "split", "T",
        "train_end", "event_count", "event_len_min", "event_len_median",
        "event_len_max", "planned_views", "sha256", "source_file", "selection_basis",
    ]
    selected.sort_values(["dataset", "group_family", "id"])[columns].to_csv(OUT, index=False)
    print({
        "n_series": len(selected),
        "n_groups": selected["group_id"].nunique(),
        "by_dataset": selected.groupby("dataset").size().to_dict(),
        "by_family": selected.groupby("group_family").size().to_dict(),
        "one_representation_forwards": int(selected["planned_views"].sum()),
        "three_representation_forward_ceiling": int(3 * selected["planned_views"].sum()),
        "output": str(OUT),
    })


if __name__ == "__main__":
    main()
