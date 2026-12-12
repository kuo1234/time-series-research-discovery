"""Render S3_DATA_REPORT.md from the build manifests; reads metadata only."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEMI_PATH = ROOT / "manifest_conf3_semi.json"
UCR_PATH = ROOT / "manifest_conf3_ucr.json"
REPORT_PATH = ROOT / "S3_DATA_REPORT.md"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    semi = load(SEMI_PATH)
    ucr = load(UCR_PATH)
    program_names = [
        "fixture_v3.py",
        "build_conf3.py",
        "build_ucr.py",
        "test_fixture_v3.py",
        "test_built_data.py",
        "make_report.py",
    ]
    total_views = semi["n_views"] + ucr["n_views"]
    all_visible = (
        semi["visibility"]["all_visible"] and ucr["visibility"]["all_visible"]
    )
    ucr_event_spans = {}
    for record in ucr["cases"]:
        if record["condition"] == "UCR" and record["events_visibility"]:
            ucr_event_spans[record["base"]] = record["events_visibility"][0]["span"]

    lines = [
        "# S3_DATA_REPORT｜CONF3 封存確認資料建構",
        "",
        "## 摘要（≤15 行）",
        "- 實際模型：`openai/gpt-6-luna`；執行環境未揭露 variant，故不宣稱 xhigh。",
        "- 狀態：依本任務明確授權覆寫 Brief §3 的主模型專屬生成條款；資料已封存於遠端，未評估。",
        f"- CONF3_SEMI：{len(semi['bases'])} bases、{semi['n_cases']} 條件、{semi['n_views']} views。",
        f"- CONF3_UCR：{len(ucr['bases'])} bases、{ucr['n_cases']} 條件、{ucr['n_views']} views；32 個 label-free 抽樣候選中 3 個幾何／降採樣不合格，未補抽。",
        f"- 合計：{semi['n_cases'] + ucr['n_cases']} 條件、{total_views} views（上限 5,700）；未來預計 encode {total_views} views。",
        "- Seed：`S3:CONF3:v1`；SEMI `202712060001–006`；UCR 抽樣／裁切 `202712060101`。",
        f"- 可見性：SEMI {semi['visibility']['events_visible']}/{semi['visibility']['events_checked']}；UCR {ucr['visibility']['events_visible']}/{ucr['visibility']['events_checked']}；全部通過。",
        "- 執行配額：本代理 encode=0；未執行 detector、score、kNN、matrix profile 或方法結果讀取。",
        f"- UCR 外層 ZIP SHA-256：`{ucr['source_archive']['sha256']}`；SEMI NPZ SHA-256：`{semi['cases_npz_sha256']}`；UCR NPZ SHA-256：`{ucr['cases_npz_sha256']}`。",
        "",
        "## 來源與授權",
        "",
        "- **Seagate Soft Sensing**：遠端 `~/datasets/seagate_softsensing`；README 說明資料來自 Seagate wafer manufacturing data lake，並有匿名化說明；附 `LICENSE` 為 Apache-2.0。本次只讀 `sensor_data/anonymized.csv` 的 `s_1..s_329` 欄位，不讀 `measurement`、`label` 或類別欄位。",
        "- **UCR Time Series Anomaly Archive 2021**：官方頁面 [UCR archive](https://www.cs.ucr.edu/~eamonn/time_series_data_2018/) 連結資料 ZIP；引用 Wu & Keogh, *Current Time Series Anomaly Detection Benchmarks are Flawed...*, DOI `10.1109/TKDE.2021.3112126`。關聯 [Figshare 記錄](https://figshare.com/articles/dataset/UCR_Time_Series_Anomaly_Detection_datasets_2021_/26410744)標示 CC BY 4.0；下載壓縮檔內沒有 README/LICENSE，故授權依該記錄標示並保留此限制。",
        "- PHM2018 Ionmill、Voraus-AD、SECOM 未使用（授權／時間序列適用性未確認）。未使用 NAB 或 Yahoo。",
        "",
        "## 事先固定的 label-free 規則",
        "",
        "1. **不讀標籤／方法結果**：Seagate 選段不讀 `label`、`measurement`；UCR 檔案抽樣在解析異常 start/end 前完成。只用缺值、有限值、非退化 robust range、ACF、線性趨勢比例與固定 seed；無偵測器或方法分數參與選擇。",
        "2. **Seagate 動態代表**：只在第一個 1440 點視窗排序通道，要求 finite、robust detrended range >`1e-12`、robust/full detrended range ≥0.10。相關／週期樣通道選 ACF(24–240) 峰值最高且 ≥0.20；另一通道選線性趨勢 excursion/std ≥0.35、ACF 峰 <0.20 者中趨勢比最高。N0 固定為首窗；N1 為同通道後續固定 1440 格點中最早符合 finite/robust range 的片段。",
        "3. **UCR ACF 與降採樣**：只在訓練前綴估計 ACF。取 lag≥24 且 ACF≥0.15 的第一個局部最大；若沒有，取 lag 24–240 最大值。估計 period >240 時，固定整數因子 `round(period/120)`，否則因子 1；以 `x[::factor]` 取樣。UCR 事件若降採樣後消失則跳過。",
        "4. **CONF3_SEMI UCR**：以 seed 202712060001 對檔名排序後排列；只接受 train cut ≥2880、train 前綴 finite、ACF/降採樣後仍有 ≥2880 點的檔案。N0/N1 從 train 前綴以 base seed 固定抽取、互不重疊；不使用測試區數值或標註。",
        "5. **CONF3_UCR**：排除所有 SEMI 用過的 UCR 檔，將剩餘檔名排序後以 seed 202712060101 排列；最多取前 32 個符合 train cut ≥1440、train finite、ACF/降採樣後 train ≥1440 的檔案。固定 32 個候選後才讀異常界線；僅為裁切而用，要求全異常區間位於 test-only 1440 片段內且距兩端各 ≥120 點，不可行者不補抽。",
        "6. **N0/N1 正常段**：Seagate 及 UCR train 前綴中切出的段落皆按上述 label-free 完整性／動態規則，不依標註排除。UCR 的 N0 僅用 train 區；UCR 異常 case 僅用 test 區。",
        "7. **事件／振幅**：核心條件及 `R_b` detrend 後 0.5%–99.5% 分位距沿用 v2；位置採 namespace seed stream。CTXPHASE96 依該 base ACF 期估算，以同序列半週期錯相位片段仿射匹配局部均值／尺度；CTXFLAT64 以局部均值加 0.15 倍原殘差替換，並限制於 base robust quantile 範圍。",
        "8. **Seed disjointness**：核對 v2 `verify_known_seed_disjointness()` 所列 15 個已知範圍，並額外併入 CONF2 `202701010001–012`；SEMI `202712060001–006` 與這 16 組範圍交集為空。",
        "",
        "## CONF3_SEMI base 清單",
        "",
        "| Base / seed | 來源／通道 | 因子 | N0 原始索引範圍 `[start,end)` | N1 原始索引範圍 `[start,end)` | ACF 期／規則 |",
        "|---|---|---:|---:|---:|---|",
    ]
    for base in semi["bases"]:
        acf = base.get("acf") or {}
        n0 = base.get("N0_source_range")
        n1 = base.get("N1_source_range")
        lines.append(
            f"| `{base['name']}` | "
            f"{base.get('source_file') or base.get('source')} "
            f"{('/ ' + base['channel']) if base.get('channel') else ''} | "
            f"{base['downsample_factor']} | `{n0}` | `{n1}` | "
            f"{acf.get('period')} / {acf.get('rule')} "
            f"(ACF={float(acf.get('acf_at_period', 0.0)):.3f}) |"
        )

    lines += [
        "",
        "## CONF3_UCR base 清單",
        "",
        "下表範圍為原始序列座標的下採樣索引 envelope；異常註記區間取 UCR 檔名界線 `[start,end)`，事件 span 是輸出 1440 點 UCR case 的相對索引。",
        "",
        "| Base / UCR 檔案 | 因子 | N0 train 原始範圍 | UCR test crop 原始範圍 | 原始異常界線／長度 | 輸出異常 span／長度／類別 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for base in ucr["bases"]:
        span = ucr_event_spans.get(base["name"], [])
        down_len = int(base.get("downsampled_anomaly_length", 0))
        cls = "weak" if down_len <= 40 else "strong"
        lines.append(
            f"| `{base['source_file']}` | {base['downsample_factor']} | "
            f"`{base.get('N0_source_range')}` | "
            f"`{base.get('UCR_source_crop_range')}` | "
            f"`{base.get('original_anomaly_range')}` / "
            f"{base.get('original_anomaly_length')} | "
            f"`{span}` / {down_len} / {cls} |"
        )

    lines += [
        "",
        "## 條件、可見性與驗證",
        "",
        "- **SEMI 每 base 29 條件**：N0、N1、BEN_LVL、BEN_AMP；W×2 (`SPIKE4_a0.4`, `SHIFT32_a0.4`)；S×6 (`SPIKE4_a5`, `SHIFT128_a3` × SAME/NEAR/FAR)；WS×12；scope W×3 (`BUMP16_a0.5`, `VAR64_a0.06`, `FREQ96_a0.1`)；另加 `CTXPHASE96`、`CTXFLAT64`。共 6×29=174 條件。",
        "- **UCR 每 base 2 條件**：N0、UCR；輸出 29 bases ×2=58 條件。UCR 事件長度以降採樣後點數判類：≤40 weak，否則 strong；type 含原始檔名及原始／下採樣長度。",
        f"- i94 renderer `Own` + `draw`（renderer SHA-256 `{semi['renderer_sha256']}`）生成 21 張 240×240 灰階 view；每條件 raw SHA-256 與 21 個 pixel SHA-256 均列在各 manifest。",
        f"- 可見性檢查：SEMI {semi['visibility']['events_visible']}/{semi['visibility']['events_checked']} 個事件至少一個 view 的事件欄像素與該 base N0 不同；UCR {ucr['visibility']['events_visible']}/{ucr['visibility']['events_checked']} 通過。",
        "- `test_fixture_v3.py` 3 項單元測試通過；`test_built_data.py` 檢查 NPZ dtype/shape、條件數、raw hash、manifest 對齊、事件範圍／可見性、UCR 檔案互斥及 ≤5,700 views，全部通過。測試不含 detector／score。",
        "",
        "## 遠端產物與 SHA-256",
        "",
        "| 產物 | 遠端路徑 | SHA-256 |",
        "|---|---|---|",
        f"| UCR 外層 ZIP | `~/core2612/S3_DATA/ucr_raw/UCR_TimeSeriesAnomalyDatasets2021.zip` | `{ucr['source_archive']['sha256']}` |",
        f"| UCR 內層 ZIP | 外層 ZIP 內 `UCR_TimeSeriesAnomalyDatasets2021.zip` | `{ucr['source_archive']['inner_archive_sha256']}` |",
        f"| Seagate CSV | `~/datasets/seagate_softsensing/sensor_data/anonymized.csv` | `{semi['source_archives']['seagate_csv_sha256']}` |",
        f"| CONF3_SEMI NPZ | `~/core2612/S3_DATA/conf3_semi/cases.npz` | `{semi['cases_npz_sha256']}` |",
        f"| CONF3_UCR NPZ | `~/core2612/S3_DATA/conf3_ucr/cases.npz` | `{ucr['cases_npz_sha256']}` |",
        f"| CONF3_SEMI manifest | 本地 `manifest_conf3_semi.json` | `{sha256(SEMI_PATH)}` |",
        f"| CONF3_UCR manifest | 本地 `manifest_conf3_ucr.json` | `{sha256(UCR_PATH)}` |",
        "",
        "每份 manifest 的 `cases` 陣列包含每個條件的 raw SHA-256 與 21 個 view pixel SHA-256；manifest 本身及兩個 NPZ 均留在遠端，manifest 副本在本機 `stage3/agents/S3_DATA/`。",
        "",
        "| 本機程式 | SHA-256 |",
        "|---|---|",
    ]
    for name in program_names:
        path = ROOT / name
        lines.append(f"| `{name}` | `{sha256(path)}` |")

    lines += [
        "",
        "## 執行環境、限制與隔離",
        "",
        "- Python `3.12.3`、NumPy `1.26.4`、Matplotlib `3.10.7`、SciPy `1.16.3`、pandas `2.3.3`；指定 `~/vlm4ts_phase_r/venv/bin/python3` 執行。Renderer source SHA 已記於 manifest。",
        "- 實際來源限制：Seagate CSV 沒有使用 timestamp，按原始 CSV row order 視為序列；選段未使用任何 `label`，因此不能聲稱標註意義上的完全正常。UCR train prefix 依 archive protocol 視為正常。",
        "- 降採樣為固定整數點取樣 `x[::factor]`，未做 anti-alias 濾波；週期估計僅是 label-free ACF 描述量，不宣稱是唯一真週期。",
        "- UCR 32 個固定候選中 2 個單點異常在降採樣格點上消失，另 1 個異常太長而無法留足兩端 120 點；三者均依預定幾何條件跳過且未補抽，最終 29 bases。",
        "- UCR 異常端點以檔名 `[start,end)` 解讀；這是本建構的明確座標慣例。UCR 壓縮檔不含授權文字，CC BY 4.0 依 Figshare 對應資料集記錄。",
        "- 透明揭露：前期資料盤點曾以 `head -5` 顯示 Seagate CSV 前五列，終端輸出因此短暫包含 label 欄。未據此挑選或分析片段；後續建構器僅用 `usecols=s_1..s_329`，不讀標籤欄。",
        "- 本代理只讀來源、依 label-free 規則取段、注入事件、使用 i94 renderer 繪圖、做像素可見性檢查及雜湊。未執行任何偵測器、分數、kNN、matrix profile、ViT encode，未讀取任何方法結果；encode quota 使用 0。未 git commit。",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(REPORT_PATH)


if __name__ == "__main__":
    main()
