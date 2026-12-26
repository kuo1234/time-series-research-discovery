## M2 vs N0｜CPU v1 補查（已曝光、事後分析）

兩範圍穩定領先：VUS_NONE, VUS_BI。兩種誤報均穩定降低：False；未見漏報代價：True；短事件觀察值保留：False；短事件覆蓋／精確定位穩定改善：True / False。整體警報品質改善門檻：False。未通過不等於兩法相同。

NONE 為無平滑。其餘主比較為雙向離線平滑、未合併。F1-max 每來源獨立用標籤選 α，不能當固定操作點。作者 TP 允許重複命中；MATCH 為一對一。FP_SEGMENTS 用每萬點，其他率左右為 0–1、差為 pp。區間依來源整群配對重抽 10,000 次，逐項未校正。U279 是去舊重疊旗標的敏感度範圍。

### U350（350 檔，23 來源）

|指標|M2|N0|差 [95% CI]，pp 或段/萬點|刪一最低／最高|狀態|
|---|---:|---:|---:|---:|---|
|VUS_NONE|0.677520|0.519128|+15.839 [+8.082, +22.524]|+11.811 / +17.513|STABLE_GAIN|
|VUS_BI|0.615070|0.520151|+9.492 [+4.107, +13.986]|+7.168 / +10.386|STABLE_GAIN|
|AUTHOR_F1MAX_BI|0.582613|0.512821|+6.979 [+0.323, +13.571]|+4.902 / +9.115|STABLE_GAIN|
|MATCH_F1MAX_BI|0.435557|0.386494|+4.906 [-1.511, +11.345]|+2.971 / +6.947|INCONCLUSIVE|
|F1_FIXED|0.514672|0.447859|+6.681 [-2.151, +14.306]|+4.590 / +9.922|INCONCLUSIVE|
|FP_SEGMENTS|0.528624|0.854058|-0.325 [-0.650, -0.118]|-0.417 / -0.248|STABLE_REDUCTION|
|FP_POINTS|0.085806|0.080360|+0.545 [-0.252, +1.161]|+0.267 / +0.670|NOT_MET|
|FN_RATE|0.815551|0.835173|-1.962 [-5.624, -0.749]|-3.324 / -1.585|STABLE_REDUCTION|
|MISSED_ALL_RATE|0.040000|0.125714|-8.571 [-15.922, -0.429]|-9.464 / -4.286|STABLE_REDUCTION|

固定 α=.1，M2 / N0：完全誤報段 960/1551，誤標正常點 1488905/1394394，FN 13300/13620，全漏檔 14/44。

|警報預算|事件|N|覆蓋 M2/N0（得/失）|峰命中 M2/N0（得/失）|
|---|---|---:|---:|---:|
|fixed|one|11536|1312/1121（452/261）|17/11（16/10）|
|fixed|two60|2104|595/488（185/78）|248/124（167/43）|
|fixed|short|13640|1907/1609（637/339）|265/135（183/53）|
|fixed|dense|13193|1690/1453（546/309）|119/85（73/39）|
|fixed|long|2668|1101/1079（200/178）|455/407（140/92）|
|matched_points|one|11536|1170/1121（342/293）|18/11（17/10）|
|matched_points|two60|2104|573/488（173/88）|245/124（163/42）|
|matched_points|short|13640|1743/1609（515/381）|263/135（180/52）|
|matched_points|dense|13193|1527/1453（424/350）|116/85（72/41）|
|matched_points|long|2668|1084/1079（180/175）|452/407（132/87）|

短事件保護退步格：無。C=覆蓋，P=精確峰命中。
- N0：密集相鄰短事件對 13026，共段 1217、雙覆蓋 1241、雙峰命中 8；合併失去第二峰 17。固定該法區間，用 N0 / M2 選峰的短事件命中為 135 / 208，一段一峰上限 371。
- M2：密集相鄰短事件對 13026，共段 1458、雙覆蓋 1478、雙峰命中 5；合併失去第二峰 25。固定該法區間，用 N0 / M2 選峰的短事件命中為 171 / 265，一段一峰上限 425。

### U279（279 檔，21 來源）

|指標|M2|N0|差 [95% CI]，pp 或段/萬點|刪一最低／最高|狀態|
|---|---:|---:|---:|---:|---|
|VUS_NONE|0.650503|0.498909|+15.159 [+5.829, +23.380]|+9.535 / +17.229|STABLE_GAIN|
|VUS_BI|0.580623|0.495612|+8.501 [+2.160, +13.972]|+5.056 / +9.520|STABLE_GAIN|
|AUTHOR_F1MAX_BI|0.568363|0.499448|+6.891 [-0.506, +14.149]|+4.602 / +9.236|INCONCLUSIVE|
|MATCH_F1MAX_BI|0.409839|0.367810|+4.203 [-2.737, +11.150]|+2.039 / +6.413|INCONCLUSIVE|
|F1_FIXED|0.523815|0.466817|+5.700 [-3.760, +14.023]|+3.351 / +9.216|INCONCLUSIVE|
|FP_SEGMENTS|0.471687|0.748329|-0.277 [-0.552, -0.075]|-0.354 / -0.185|STABLE_REDUCTION|
|FP_POINTS|0.086134|0.080480|+0.565 [-0.232, +1.173]|+0.288 / +0.700|NOT_MET|
|FN_RATE|0.820701|0.839711|-1.901 [-5.472, -0.677]|-3.194 / -1.512|STABLE_REDUCTION|
|MISSED_ALL_RATE|0.046595|0.139785|-9.319 [-17.784, +0.000]|-10.569 / -3.828|INCONCLUSIVE|

固定 α=.1，M2 / N0：完全誤報段 844/1339，誤標正常點 1472665/1376000，FN 13297/13605，全漏檔 13/39。

|警報預算|事件|N|覆蓋 M2/N0（得/失）|峰命中 M2/N0（得/失）|
|---|---|---:|---:|---:|
|fixed|one|11499|1277/1096（442/261）|6/10（6/10）|
|fixed|two60|2083|574/469（183/78）|236/114（163/41）|
|fixed|short|13582|1851/1565（625/339）|242/124（169/51）|
|fixed|dense|13163|1661/1429（541/309）|110/80（67/37）|
|fixed|long|2620|1054/1032（200/178）|409/362（138/91）|
|matched_points|one|11499|1134/1096（331/293）|6/10（6/10）|
|matched_points|two60|2083|552/469（171/88）|233/114（159/40）|
|matched_points|short|13582|1686/1565（502/381）|239/124（165/50）|
|matched_points|dense|13163|1497/1429（418/350）|106/80（65/39）|
|matched_points|long|2620|1037/1032（180/175）|406/362（130/86）|

短事件保護退步格：fixed/one/P、matched_points/one/P。C=覆蓋，P=精確峰命中。
- N0：密集相鄰短事件對 13009，共段 1208、雙覆蓋 1228、雙峰命中 7；合併失去第二峰 16。固定該法區間，用 N0 / M2 選峰的短事件命中為 124 / 190，一段一峰上限 336。
- M2：密集相鄰短事件對 13009，共段 1447、雙覆蓋 1461、雙峰命中 4；合併失去第二峰 23。固定該法區間，用 N0 / M2 選峰的短事件命中為 159 / 242，一段一峰上限 380。

## Reproduction and limitations

Plan 160ce69cc8974f44d693905e8699e7a142f9a519, protocol.json unchanged. CPU only, offline. All inputs already exposed; no training, retuning, new predictions from CLIP or VLM. No change to previous M2 decision. TSB-AD and dependency digests in freeze.json. Implementation ID: 046e0045e9f78ff18f6f0fa51c20ad18968ba8876c38ab627daec335ce198185. Original release tags in protocol.json. Source archives do not redistribute labels, indexed raw signals, absolute event bounds, private paths or point scores.

Set V = original T01 work tree (pred, tables, scores, RULES_SEALED, code), S = T02 work tree, M = sealed M2 run350, E = its export directory (sibling public_dev1 contains historical prediction manifests). Supply original U_WORK bundles/roster/score files, NF and V2 drivers, original evaluation utilities, TSB_SRC, U_DATA and Python via the T01 environment as specified by code/env.sh. Work in a new directory with empty private, logs, out, code, protocol.json. Sealed upstream modules are required separately; see T01 RULES_SEALED.txt. Use source code/env.sh then "$PY" code/<stage>.py for seal, replay, paired, events, aggregate, extra, tests, finish and package, in order. Redirect stdout to logs/<stage>.log, aggregate to aggregate1.log. replay ran concurrently with the independent event pipeline following prediction seal. See errors.csv for first run correction (prior version hash for incident provenance only). Times UTC; bootstrap seed 0 for rank, 4218402 sensitivity and nonrank, PCG64, 10000 whole-source draws. The prediction adapter and inputs were frozen first; evaluation/aggregation code was recorded separately by stage, not a single pre-run implementation commit. A one-file schema smoke test was overwritten by the full label-free freeze. One official rank process per file (pool 10), prediction pool 8, event pool 6, BLAS/OMP 1. Run logs omit private paths.

historical_pairs = original full-precision NONE comparisons. direct_per_file = official replay or verified original score cache (U/T01/T02/M); identical_Bi for CAP240 copies only when spans coincide. direct_pairs and drop_one: M2 minus N0 and ablations. left/right absolute proportion except FP_rate per 10000; delta, lo, hi and drop extrema in unit column. win/near/loss are files with ±0.005 band. For same-arm smooth contrasts the suffix :0/:1 means unmerged/merged. Interaction compares changes Bi minus NONE. Source_metrics contains VUS; other source/ALL results in f1_by_source, risk, event_summary, dense, shift, peak_swap and distance. Sensitivity splits in sensitivity.csv, other sensitivities keyed by seed/smooth/rule/merged in direct_pairs. Left/right rates use new denominators each draw. Zero denominators absent (except historical F1 rule, zero flagged). Insufficient draws or undefined deletions cannot confirm stability. FP segment rate and outside point rate are distinct. FN guard checks absolute counts, no CI required for the guard. No inference about pure-normal files without denominators. F1-max is source pooled over files then maximized over three thresholds independently by arm; ALL precision/recall/F1 are source means, counts are totals. peak_swap.author_F1 is pooled only to check invariance; risk and F1 are unchanged on fixed bounds. K means matched points, not equal false positives. Legacy H peaks isolated. gap near <60, mid 60–239, isolated >=240 or no neighbor. No peak distance if uncovered. Event IDs and alarm IDs are within-file ordinal only. transition.csv.gz holds per-file counts for all budgets; events.csv.gz includes anonymous Bi event transitions; dense/shift/peak_swap .csv.gz are per-file counterparts of aggregate tables. Shift uses common 200 offsets from protocol.json. Short P <= relaxed one-peak capacity <= C. Sources with no eligible events remain in resampling. Decision flags are per-claim, not an overall score. All intervals exploratory without multiplicity correction.
