# AUDIT-1 Job0 預檢（label-free，唯讀；2026-11-04，ssh:kuo）

只列出檔案 sha、軟體版本、checkout 狀態與 token 檔數；沒有讀取任何標籤、token 內容、影像或分數。

## 軟體版本（`$RUN/venv`）
python, numpy, scipy, pandas, torch, matplotlib, Pillow, scikit-learn, TSB-AD(__version__):
`3.12.3 1.26.4 1.16.3 2.3.3 2.13.0+cu130 3.10.7 12.0.0 1.7.2 ? <site-packages>/TSB_AD/__init__.py`
（TSB-AD 套件沒有 `__version__`；以 `evaluation/metrics.py` 的 sha 固定。）

## 檔案 sha256
```
ea28f2da6a2722de4b4f5841ad959c719177f1b6dba5f9dc5aa80cc66085c6b3  VLM4TS/src/preprocessing/preprocess.py
ea28f2da6a2722de4b4f5841ad959c719177f1b6dba5f9dc5aa80cc66085c6b3  e_confirm/VLM4TS/src/preprocessing/preprocess.py
1a71411ce0a9ccfe67fb758161ed6060d4544cb5c62dc892134d80af1f25efc3  VLM4TS/src/models/model_utils.py
1bc86c8475c303c9232e96d3aaa0812ecd3908f3ddec391ec7caf962044626ae  VLM4TS/src/evaluation/evaluation_utils.py
8f3074fdacdcd07f46364e8b72fe7ea8a2d587fcc5d457ab6d3e85419e35b6b2  e_confirm_scripts/ec_sets.py
8ba0d15b7859f47e012c3e070a82b82ea74ac4e4a0cde51b51738e89870c70a8  e_confirm_scripts/g1_pilot_metrics.py
13957d15d3ebb2b743a4bebfa3a68af31e82a58ecc568557b4081ad90e38094d  <site-packages>/TSB_AD/evaluation/metrics.py
```

## 上游 checkout（`$RUN/VLM4TS`、`$RUN/e_confirm/VLM4TS`）
```
0be0fc57112debc488b646202884547465d4a0fa
 M src/evaluation/evaluation.py
 M src/models/vision_inference.py
 M src/models/vision_inference_subproc.py
?? data/raw/
?? results/
?? src/evaluation/__pycache__/
?? src/models/__pycache__/
?? src/preprocessing/__pycache__/
0be0fc57112debc488b646202884547465d4a0fa
 M src/evaluation/evaluation.py
 M src/models/vision_inference.py
 M src/models/vision_inference_subproc.py
?? data/raw/
?? results/
?? src/preprocessing/__pycache__/
```
兩者 HEAD = 0be0fc5；修改只在 `evaluation/evaluation.py`、`models/vision_inference*.py`（Phase R 中性修補），與 `preprocess.py`／`model_utils.py`／`evaluation_utils.py` 無關。

## 其他
- `mmd_tokens_w240/*/*.pt` 共 145 檔（5.2 GB）；逐檔 sha 在 L0 P1 對 manifest 驗證。
- 既有 claim 檔中沒有 `audit1_l0.claim`／`audit1_l1.claim`。
- 機器：20 核、121 GB RAM；CPU job 設 `CUDA_VISIBLE_DEVICES=""`。
