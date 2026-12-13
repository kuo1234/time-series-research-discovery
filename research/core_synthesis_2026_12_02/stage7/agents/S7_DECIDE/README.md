# S7 決策總表

Python 3.10+、NumPy。從 `research/core_synthesis_2026_12_02/` 執行；以下路徑請換成本機副本。只讀輸入，Markdown 印到 stdout，另可指定 Markdown 與 JSON 輸出。

```sh
python3 -B stage7/agents/S7_DECIDE/decide.py \
  --p2 P2/evaluation/s7_p2_oof_evaluation.json \
  --p3 P3/s7_p3_oof_evaluation.json \
  --p4 P4/s7_p4_oof_evaluation.json \
  --pt P4/PT/s7_p4_pt_oof_evaluation.json \
  --msad msad/per_series.csv --incart incart.json \
  --gates P2=P2/gate_means/P2.npz \
  --gates P4-ROUTE=P4/gate_weights.npz \
  --gates P4-SERIES=P4/P4-SERIES/gate_weights.npz \
  --md-out report.md --json-out report.json
```

`--pt`、`--msad`、`--incart`、`--gates` 可省略。預設 `--phase1` 讀 `stage7/agents/S7_RUN/phase1_formal/s7_a4_result.json`，`--manifest` 讀 `stage4/data_manifests/dev_series_v1.csv`，`--headroom` 讀 `stage7/agents/S7_P4/ROUTING_HEADROOM_ANALYSIS.json`。合成試跑請明確覆寫這三個路徑。`--records` 可提供含 `id,group_id,stratum` 的 CSV 或 JSON 列陣列，預設使用 Phase 1 `outer.oof`。

## 如何讀表

- 核對 P2、P3 兩臂、ROUTE、PT 的主要與必報對比。預設從 `per_id_metrics[方法][id]["VUS-PR"]` 重算組內平均、組等權、10,000 次來源組 bootstrap 與百分位 CI；P3 用中心化雙尾 p，兩臂 Holm step-down，調整後 p ≤ .05 通過。先判全體或 UCR 傷害。`--no-recompute` 僅略過原始對比與 raw p 的逐序列重算，仍核對門檻、Holm、P2 的 P1/B0 對 Phase 1 `combo_VUS-PR`/`B0_VUS-PR`（絕對容差 1e-9），仍算敏感度與 A5。
- `STOP`（exit 2）：必要輸入缺失、不合法或核對失敗，見問題清單；`BLOCKED`（exit 0）：無路徑成立；`SELECTED`（exit 0）：按 RANK → PATH → ROUTE → P2 → P1 取首個合格系統。表中列出每條路徑的 (a) EFFECTIVE、(b) 對 B0 達組合門檻、(c) 對 B0 的 UCR 雙守衛、(d) INCART。P1 另要求至少 POSITIVE_SMALL 且全池組合非 B0。工具不驗證首次執行收據、訓練或解封資格。
- P2 不含 P5 EGR 的 `novelty8`。P4-A1 次要「贏」以 CI 下界 > 0 解讀。A3 `mean_gate_control` 在 ROUTE − P2 ≥ .02 時觸發；A6 `series_window_mean_control` 一律執行。表列正式臂減推論對照的 VUS-PR、AUC-PR；缺對照會警示。PT 不進 EDB。
- 依 manifest 的 `family` 排除 OPPORTUNITY（預期 27 條），保留原外折預測，使用各比較原 seed 重抽。EFFECTIVE 或 POSITIVE_SMALL 且排除後 Δ < .01 標 `GAIN_CONCENTRATED_SINGLE_FAMILY`，等於 .01 不標。缺逐序列值標 `SENSITIVITY_UNAVAILABLE` 並列所需檔；P2 缺值另會阻斷 OOF 核對。oracle 比例用未四捨五入的整序列 oracle，最近鄰用 T、k=15。這些都是描述性分析。

## INCART

`--incart` 是以 `P2`、`P3-RANK`、`P3-PATH`、`P4-ROUTE` 為鍵的 JSON。可只提供部分；省略檔案時讀各評估的 `incart_transfer`（P3 以臂為鍵）。合成格式例：

```json
{"P2":{"contrast":"P2 - P1","unit":"patient","full_pool_final_model":true,
       "seeds":[20261208,20261209,20261210],"vs_B0":-0.01,
       "p5_db_bootstrap":{"left":"P2","right":"P1","difference":-0.01,"n_units":40}}}
```

由 D-B 評估端確認同批合格記錄、排除單類、病人內平均再病人等權、全池模型三種子平均。P3、ROUTE 對照皆為 P2。`difference` 或 `point_estimate` 可在項目內或 `p5_db_bootstrap` 內；並存須一致。Δ ≥ −.020 通過。缺資料或缺模型／種子確認為 `NOT_MET_UNAVAILABLE`，不以零代填。`vs_B0` 是另報的相對 B0 差值。

## MSAD 與閘門

`--msad` 可重複，接受 `S7_P4_MSAD/msad_eval.py:write_per_series` 的寬 CSV（`id,group_id,fold,stratum,family,MSAD-Vote__VUS-PR,...`）、長 CSV（`id,method,VUS-PR`）或 `{"per_id_metrics":{"MSAD-Vote":{"s1":{"VUS-PR":0.5}}}}`。提供 MSAD-Vote、MSAD-Avg3、MSAD-local、OE、OE+PT、P2+PT；與 P2/P4/PT 按 ID 配對。A5 八項比較使用 seed 202712140105，另報去 OPPORTUNITY，不進 Holm 或 EDB。

ROUTE 對 Vote 和 local 都 ≥ .01 且 CI 下界 > 0 才標 `BEATS_MODEL_SELECTION`。預登記未量化「不如」；工具採任一 Δ ≤ −.01 為 `BELOW_MODEL_SELECTION`，其餘 `COMPARABLE_TO_MODEL_SELECTION`。ROUTE − OE 下界 ≤ 0 標 `GATE_NOT_BETTER_THAN_AVERAGE`。缺基準不作勝出主張。

`--gates 臂名=檔案.npz` 可重複，鍵為序列 ID，值為專家向量或逐欄矩陣（末軸為專家，順序見 `GATE_NAMES`）。也辨識 JSON `per_id_gate_weights` 等逐 ID 權重。按族序列等權；只有分層摘要時需提供 NPZ，只有序列均值時不能推回序列內變異。

## 合成測試

```sh
python3 -B -m unittest discover -s stage7/agents/S7_DECIDE -p 'test_decide.py'
```

測試自行產生資料與 CLI 暫存檔，不使用正式結果。
