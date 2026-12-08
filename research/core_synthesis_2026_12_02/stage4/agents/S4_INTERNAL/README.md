# S4_INTERNAL

Stage 4 frozen OpenCLIP ViT internal-signal exploration. The pre-registration is in `PREREGISTRATION.md`; literature distinctions and sources are in `LITERATURE_NOTES.md`.

## Reproduction

`select_pilot.py` samples only from the DEV-A `e20_list.csv`, stratified by MULTI/UCR/NONUCR and by group. The resulting fixed sample and SHA manifest are `pilot_sample.csv` and `pilot_selection_manifest.json`.

`run_internal.py` is executed on `kuo` using the shared read-only Stage 4 lab/encoder. It extracts residual-stream patch features at layers 4/8/12 and layer-12 attention statistics in one forward per rendered window. The original 40-row pilot outputs were complete remotely and reused; the local delivery includes per-series metrics, not the large per-window arrays. `summarize_pilot.py` runs group-paired bootstrap and fixed-rank analyses.

The selected preprocessing and image renderer are the shared lab implementation (`Own`, 240-point windows, stride 60, 240×240 grayscale line plots); all model inference is frozen. The pilot used CPU at `nice -n 10`, one encoder thread, and a two-worker spawn pool for TSB-AD metrics. The toy used `run_toys_gpu.sh` with a detached `nohup setsid` launch, `gpu_slot4.lock`, NVIDIA GB10, per-process memory fraction 0.08, `nice -n 10`, and the same thread limits; `monitor_toys_gpu.sh` recorded background status. `run_internal_executed.py` preserves the exact successful toy-run source; `run_internal.py` additionally fixes future ledger device/timing metadata. `execution_metadata.json` documents a failed 0-forward preflight and the hard-coded CPU metadata in the executed toy runner. The model is OpenCLIP ViT-B-16-plus-240, LAION-400M e31, weights SHA prefix `8fb26589`.

No run or array uses DEV-B, INCART, MCM, or Stage 1 CONFIRM. No code is committed or pushed.
