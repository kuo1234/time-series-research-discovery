# PPM — patch-phase memory for ViT4TS (exploratory; read data reused by owner decision 2026-11-05)

Question: can a training-free, zero-shot change inside ViT4TS improve contextual anomalies without hurting Yahoo point
anomalies? And can it make the E-HYB H_max fusion non-inferior where it previously failed on NAB/SMD?

| Path | Content |
|---|---|
| `PPM_PRERUN.md` | Pre-run record, pushed before the six-group run: candidates, comparators, rule, labels and disclosures. |
| `run/ppm_stageA.py`, `run/SHA256SUMS_PRERUN` | Six-group Stage A runner and the hashes taken at seal time. |
| `PPM_A_RESULT.md`, `results/` | Stage A results: `ppm_A_result.json`, `ppm_A_per_series.csv` and `stage1.json` (parity, periods). |
| `addendum/PPM_A_ADDENDUM_1.md` | Append-only addendum: ELB_SMD estimand sensitivity and the label-free NABU phase diagnostic (Reviewer 6660730641). |
| `confirm_p0/P0_EXTERNAL_CONFIRM.md` | Desk-only P0 for external confirmation: ESA-ADB is not eligible for unchanged PPM; TELCO is proposed for P0b. |
| `telco/` | External confirmation on TELCO (owner-provided, CC BY 4.0): P0b audit, pre-run `PPM_TELCO_PRERUN.md` (sealed before labels), result `PPM_TELCO_RESULT.md`. |
| `telco/PPM_TELCO_ADDENDUM_1.md` | Append-only TELCO corrections (Reviewer 6663102912): P0b gap fill, scope and dependence, raw-baseline qualification, worst cases. |
| `integration/` | PPM × window-kNN complementarity assessment (Reviewer/owner 6664975559): decomposition, geometry, zero-encode synthetic controls, novelty boundary, Phase I–III design. |
| `dev/` | Ad-hoc dev run on A3 and NABDEV that motivated the candidates. It also holds the rejected post-processing arms (ASH, VG). |
| `synthetic/` | Synthetic diagnostics: point-vs-contextual trade-off, layer readout, patch-blur FWHM, gradient saliency, and phase attribution controls. |

Data hygiene: Yahoo/NAB raw values and per-point score vectors stay on kuo (`$RUN/ppm_20261105/`, `$RUN/ash_20261105/`).
Only per-series metrics are committed. Yahoo data are cited as Yahoo Webscope S5 (Yahoo Research).
Overlap with prior work:
- Window-level phase-conditioned memory (MM PH_k3_ovl / PCWK), overlap-excluded window kNN (MM AP_k3_ovl) and E-HYB H_max
  are reused as comparators.
- PaDiM-style position-specific memory is image-AD prior art.
- The defensible delta is patch-level phase admissibility on rendered time series, isolated against random
  (cardinality-matched) and window-level controls.
