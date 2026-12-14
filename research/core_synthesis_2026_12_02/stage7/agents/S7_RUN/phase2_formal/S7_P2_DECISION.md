# S7 決策總表（decide.py）

## Phase 1

- 外折組合 − B0：+0.0004 [-0.0010, +0.0017]；UCR +0.0018、TSB-MULTI +0.0000、TSB-SINGLE +0.0004
- 判定（重算）NO_ZERO_SHOT_GAIN；結果檔 NO_ZERO_SHOT_GAIN；最終組合 B0

## P2（監督式閘控讀出）

> 揭露：P2 的閘門不含 P5 EGR 的 novelty8 輸入（各專家逐欄的 y 平均與最大值）；P2 是「P5 EGR 架構、不含 novelty8」，不能與 P5 的 +.100 直接比較；P3、P4 建在同一 P2 架構上，P3 − P2、P4 − P2 仍是同架構比較（STAGE7_LOG.md 2026-12-14 00:50 審查，agents/S7_AUDIT/P2_PRE_RESULT_AUDIT.md）

| 比較 | 全體 Δ [95% CI] | UCR | TSB-MULTI | TSB-SINGLE |
|---|---|---|---|---|
| **主要** P2 − P1 | +0.0073 [-0.0179, +0.0311] | -0.0529 [-0.0938, -0.0137] | +0.0138 [-0.0146, +0.0405] | +0.0117 [-0.0382, +0.0585] |
| P2 − B0（次要） | +0.0077 [-0.0174, +0.0315] | -0.0511 [-0.0917, -0.0121] | +0.0138 [-0.0146, +0.0404] | +0.0121 [-0.0380, +0.0584] |
| P2 − APP（次要） | +0.0983 [+0.0750, +0.1223] | +0.1831 [+0.1177, +0.2478] | +0.1095 [+0.0800, +0.1408] | +0.0648 [+0.0238, +0.1047] |
| P2 − gate-only（次要） | +0.0230 [-0.0034, +0.0487] | -0.0986 [-0.1431, -0.0568] | +0.0302 [+0.0007, +0.0576] | +0.0374 [-0.0143, +0.0872] |
| P2 − P1，拿掉 OPPORTUNITY（27 條；n=559，260 組） | -0.0144 [-0.0370, +0.0084] | — | — | — |

- 判定（依預登記重算）：**READOUT_NO_GAIN**；結果檔：READOUT_NO_GAIN；核對：OK
- 與 Phase 1 outer.oof 逐序列比對（P1/B0，容差 1e-09）：**CONSISTENT**
- 主張範圍：未偵測到相對 Phase 1 的增益（不代表等效）；限定為已曝光 DEV 上的巢狀估計；新意不在讀出層本身；UCR 雙重守衛不是正式非劣性檢定；INCART 是已曝光資料，不是外部驗證；P2 為「P5 EGR 架構、不含 novelty8」
- 閘門權重：P2 結果檔的閘門權重（gate_weights）只有全體／分層彙總，沒有逐序列值；按資料族彙整需要 gate npz（用 --gates 提供）

## P3（兩臂 Holm 家族）

- 結果檔未提供

## P4-ROUTE

- 結果檔未提供

## 描述性指標（組等權）

| 臂 | AP (AUC-PR) | 1% 事件召回 | 長事件召回 |
|---|---|---|---|
| P2 | 0.5384 | 0.6263 | 0.5524639277213353 |
| APP | 0.4344 | 0.4997 | 0.3854359348758641 |
| gate-only | 0.4971 | 0.6292 | 0.5559175150903165 |

## 閘門權重按資料族（只報告）

### P2
| 資料族 | n | P1 | B0 | APP |
|---|---|---|---|---|
| UCR | 70 | 0.417 | 0.349 | 0.234 |
| SMD | 33 | 0.244 | 0.253 | 0.503 |
| Exathlon | 30 | 0.366 | 0.298 | 0.335 |
| YAHOO | 30 | 0.266 | 0.320 | 0.414 |
| OPPORTUNITY | 27 | 0.362 | 0.313 | 0.324 |
| NAB | 23 | 0.337 | 0.319 | 0.344 |
| WSD | 20 | 0.363 | 0.305 | 0.332 |
| SVDB | 18 | 0.498 | 0.296 | 0.206 |
| SMAP | 17 | 0.292 | 0.302 | 0.406 |
| IOPS | 15 | 0.363 | 0.289 | 0.348 |
| TODS | 13 | 0.540 | 0.309 | 0.151 |
| STAFFIIIDatabase | 9 | 0.400 | 0.255 | 0.345 |
| ECG4 | 8 | 0.464 | 0.394 | 0.142 |
| MGAB | 8 | 0.400 | 0.307 | 0.294 |
| NEK | 8 | 0.261 | 0.253 | 0.485 |
| Stock | 8 | 0.058 | 0.112 | 0.830 |
| MITDB | 7 | 0.470 | 0.356 | 0.175 |
| MSL | 7 | 0.290 | 0.263 | 0.447 |
| mit14134longtermecg | 6 | 0.442 | 0.319 | 0.239 |
| mit14157longtermecg | 6 | 0.384 | 0.398 | 0.218 |
| CHARISfive | 5 | 0.540 | 0.314 | 0.147 |
| mit14046longtermecg | 5 | 0.713 | 0.158 | 0.130 |
| ECG3 | 4 | 0.475 | 0.386 | 0.139 |
| CHARISten | 3 | 0.455 | 0.339 | 0.206 |
| Italianpowerdemand | 3 | 0.243 | 0.452 | 0.305 |
| taichidbS0715Master | 3 | 0.290 | 0.116 | 0.593 |
| weallwalk | 3 | 0.337 | 0.298 | 0.366 |
| 1sddb40 | 2 | 0.742 | 0.156 | 0.102 |
| 2sddb40 | 2 | 0.741 | 0.158 | 0.102 |
| 3sddb40 | 2 | 0.743 | 0.155 | 0.102 |
| BIDMC1 | 2 | 0.540 | 0.241 | 0.220 |
| CIMIS44AirTemperature1 | 2 | 0.453 | 0.358 | 0.190 |
| CIMIS44AirTemperature2 | 2 | 0.450 | 0.358 | 0.192 |
| CIMIS44AirTemperature3 | 2 | 0.453 | 0.357 | 0.190 |
| CIMIS44AirTemperature4 | 2 | 0.446 | 0.362 | 0.192 |
| CIMIS44AirTemperature5 | 2 | 0.444 | 0.362 | 0.194 |
| CIMIS44AirTemperature6 | 2 | 0.446 | 0.362 | 0.192 |
| ECG1 | 2 | 0.560 | 0.276 | 0.165 |
| ECG2 | 2 | 0.547 | 0.278 | 0.174 |
| GP711MarkerLFM5z1 | 2 | 0.506 | 0.343 | 0.151 |
| GP711MarkerLFM5z2 | 2 | 0.516 | 0.339 | 0.145 |
| GP711MarkerLFM5z3 | 2 | 0.503 | 0.346 | 0.151 |
| GP711MarkerLFM5z4 | 2 | 0.496 | 0.347 | 0.157 |
| GP711MarkerLFM5z5 | 2 | 0.519 | 0.337 | 0.144 |
| InternalBleeding10 | 2 | 0.514 | 0.345 | 0.141 |
| InternalBleeding14 | 2 | 0.545 | 0.330 | 0.124 |
| InternalBleeding15 | 2 | 0.464 | 0.338 | 0.197 |
| InternalBleeding16 | 2 | 0.510 | 0.351 | 0.139 |
| InternalBleeding17 | 2 | 0.536 | 0.337 | 0.128 |
| InternalBleeding18 | 2 | 0.533 | 0.338 | 0.130 |
| InternalBleeding19 | 2 | 0.507 | 0.352 | 0.142 |
| InternalBleeding20 | 2 | 0.469 | 0.366 | 0.165 |
| InternalBleeding4 | 2 | 0.346 | 0.374 | 0.280 |
| InternalBleeding5 | 2 | 0.465 | 0.340 | 0.196 |
| InternalBleeding6 | 2 | 0.412 | 0.385 | 0.203 |
| InternalBleeding8 | 2 | 0.361 | 0.405 | 0.234 |
| InternalBleeding9 | 2 | 0.435 | 0.398 | 0.168 |
| Lab2Cmac011215EPG1 | 2 | 0.262 | 0.377 | 0.361 |
| Lab2Cmac011215EPG2 | 2 | 0.223 | 0.378 | 0.399 |
| Lab2Cmac011215EPG3 | 2 | 0.259 | 0.384 | 0.358 |
| Lab2Cmac011215EPG4 | 2 | 0.263 | 0.385 | 0.352 |
| Lab2Cmac011215EPG5 | 2 | 0.236 | 0.381 | 0.383 |
| Lab2Cmac011215EPG6 | 2 | 0.290 | 0.399 | 0.310 |
| MesoplodonDensirostris | 2 | 0.421 | 0.398 | 0.180 |
| PowerDemand1 | 2 | 0.213 | 0.452 | 0.335 |
| PowerDemand2 | 2 | 0.212 | 0.452 | 0.337 |
| PowerDemand3 | 2 | 0.180 | 0.470 | 0.350 |
| PowerDemand4 | 2 | 0.185 | 0.469 | 0.346 |
| SED | 2 | 0.528 | 0.336 | 0.136 |
| TAO | 2 | 0.080 | 0.073 | 0.847 |
| TkeepFifthMARS | 2 | 0.393 | 0.385 | 0.221 |
| TkeepFirstMARS | 2 | 0.402 | 0.385 | 0.213 |
| TkeepForthMARS | 2 | 0.476 | 0.362 | 0.162 |
| TkeepSecondMARS | 2 | 0.424 | 0.376 | 0.200 |
| TkeepThirdMARS | 2 | 0.432 | 0.373 | 0.195 |
| WalkingAceleration1 | 2 | 0.283 | 0.447 | 0.270 |
| WalkingAceleration5 | 2 | 0.273 | 0.455 | 0.272 |
| apneaecg | 2 | 0.348 | 0.370 | 0.282 |
| apneaecg2 | 2 | 0.362 | 0.373 | 0.265 |
| apneaecg3 | 2 | 0.265 | 0.350 | 0.385 |
| apneaecg4 | 2 | 0.497 | 0.242 | 0.260 |
| gait1 | 2 | 0.365 | 0.354 | 0.281 |
| gait2 | 2 | 0.369 | 0.354 | 0.277 |
| gait3 | 2 | 0.370 | 0.353 | 0.276 |
| gaitHunt1 | 2 | 0.328 | 0.373 | 0.299 |
| gaitHunt2 | 2 | 0.331 | 0.373 | 0.296 |
| gaitHunt3 | 2 | 0.329 | 0.372 | 0.298 |
| insectEPG1 | 2 | 0.110 | 0.358 | 0.531 |
| insectEPG2 | 2 | 0.115 | 0.352 | 0.533 |
| insectEPG3 | 2 | 0.116 | 0.345 | 0.540 |
| insectEPG4 | 2 | 0.114 | 0.362 | 0.523 |
| insectEPG5 | 2 | 0.121 | 0.331 | 0.548 |
| ltstdbs30791AI | 2 | 0.392 | 0.396 | 0.212 |
| ltstdbs30791AS | 2 | 0.483 | 0.226 | 0.291 |
| ltstdbs30791ES | 2 | 0.587 | 0.298 | 0.115 |
| park3m | 2 | 0.287 | 0.393 | 0.320 |
| resperation1 | 2 | 0.454 | 0.378 | 0.168 |
| resperation10 | 2 | 0.462 | 0.377 | 0.160 |
| resperation11 | 2 | 0.463 | 0.377 | 0.160 |
| resperation2 | 2 | 0.457 | 0.379 | 0.164 |
| resperation3 | 2 | 0.458 | 0.379 | 0.163 |
| resperation4 | 2 | 0.458 | 0.379 | 0.164 |
| resperation9 | 2 | 0.457 | 0.377 | 0.166 |
| s20101m | 2 | 0.567 | 0.327 | 0.107 |
| s20101mML2 | 2 | 0.383 | 0.367 | 0.251 |
| sddb49 | 2 | 0.353 | 0.403 | 0.243 |
| sel840mECG1 | 2 | 0.426 | 0.385 | 0.189 |
| sel840mECG2 | 2 | 0.469 | 0.400 | 0.131 |
| tilt12744mtable | 2 | 0.466 | 0.366 | 0.168 |
| tilt12754table | 2 | 0.448 | 0.335 | 0.217 |
| tilt12755mtable | 2 | 0.438 | 0.377 | 0.185 |
| tiltAPB1 | 2 | 0.433 | 0.351 | 0.216 |
| tiltAPB2 | 2 | 0.431 | 0.351 | 0.217 |
| tiltAPB3 | 2 | 0.428 | 0.351 | 0.220 |
| tiltAPB4 | 2 | 0.430 | 0.352 | 0.219 |
| CATSv2 | 1 | 0.094 | 0.216 | 0.690 |
| Daphnet | 1 | 0.415 | 0.248 | 0.337 |
| Fantasia | 1 | 0.848 | 0.088 | 0.064 |
| LTDB | 1 | 0.659 | 0.196 | 0.145 |
| NOISE1sddb40 | 1 | 0.553 | 0.251 | 0.196 |
| NOISEBIDMC1 | 1 | 0.459 | 0.224 | 0.317 |
| NOISECIMIS44AirTemperature4 | 1 | 0.456 | 0.352 | 0.192 |
| NOISEECG4 | 1 | 0.418 | 0.400 | 0.182 |
| NOISEGP711MarkerLFM5z3 | 1 | 0.436 | 0.310 | 0.254 |
| NOISEInternalBleeding16 | 1 | 0.358 | 0.350 | 0.292 |
| NOISEInternalBleeding6 | 1 | 0.230 | 0.379 | 0.391 |
| NOISELab2Cmac011215EPG1 | 1 | 0.262 | 0.375 | 0.362 |
| NOISELab2Cmac011215EPG4 | 1 | 0.249 | 0.379 | 0.373 |
| NOISEMesoplodonDensirostris | 1 | 0.332 | 0.410 | 0.257 |
| NOISETkeepThirdMARS | 1 | 0.383 | 0.379 | 0.238 |
| NOISEapneaecg4 | 1 | 0.654 | 0.181 | 0.165 |
| NOISEgait3 | 1 | 0.454 | 0.249 | 0.296 |
| NOISEgaitHunt2 | 1 | 0.453 | 0.271 | 0.276 |
| NOISEinsectEPG3 | 1 | 0.188 | 0.384 | 0.428 |
| Power | 1 | 0.471 | 0.339 | 0.190 |
| SWaT | 1 | 0.136 | 0.192 | 0.672 |
- 每族各專家的平均權重（序列等權）；只有逐序列平均，無法算逐欄權重在序列內的變異

## INCART 守衛（A9）

| 路徑 | 狀態 | 說明 |
|---|---|---|
| P2 | NOT_MET_UNAVAILABLE | 未提供 INCART 轉移結果（A9：定義與結果齊備前一律 NOT_MET_UNAVAILABLE） |
| P3-RANK | NOT_MET_UNAVAILABLE | 未提供 INCART 轉移結果（A9：定義與結果齊備前一律 NOT_MET_UNAVAILABLE） |
| P3-PATH | NOT_MET_UNAVAILABLE | 未提供 INCART 轉移結果（A9：定義與結果齊備前一律 NOT_MET_UNAVAILABLE） |
| P4-ROUTE | NOT_MET_UNAVAILABLE | 未提供 INCART 轉移結果（A9：定義與結果齊備前一律 NOT_MET_UNAVAILABLE） |

## EDB 選擇表（A8 順序：STOP → P3-RANK → P3-PATH → P4-ROUTE → P2 → P1 → BLOCKED）

| 順序 | 路徑 | (a) | (b) | (c) | (d) | 列判定 |
|---|---|---|---|---|---|---|
| 0 | 停止（前置缺失／無法驗證／不合法） | | | | | **觸發** |
| 1 | P3-RANK | MISSING：P3 結果缺失（含 Holm） | MISSING：P3 結果缺失（含 Holm） | MISSING：P3 結果缺失（含 Holm） | NOT_MET_UNAVAILABLE：未提供 INCART 轉移結果（A9：定義與結果齊備前一律 NOT_MET_UNAVAILABLE） | NOT_MET |
| 2 | P3-PATH | MISSING：P3 結果缺失（含 Holm） | MISSING：P3 結果缺失（含 Holm） | MISSING：P3 結果缺失（含 Holm） | NOT_MET_UNAVAILABLE：未提供 INCART 轉移結果（A9：定義與結果齊備前一律 NOT_MET_UNAVAILABLE） | NOT_MET |
| 3 | P4-ROUTE | MISSING：P4 結果缺失 | MISSING：P4 結果缺失 | MISSING：P4 結果缺失 | NOT_MET_UNAVAILABLE：未提供 INCART 轉移結果（A9：定義與結果齊備前一律 NOT_MET_UNAVAILABLE） | NOT_MET |
| 4 | P2 | NOT_MET：重算判定 READOUT_NO_GAIN | NOT_MET：− B0 = +0.0077 [-0.0174, +0.0315]；UCR -0.0511、TSB-MULTI +0.0138、TSB-SINGLE +0.0121 | NOT_MET：UCR − B0 = -0.0511，CI 下界 -0.0917 | NOT_MET_UNAVAILABLE：未提供 INCART 轉移結果（A9：定義與結果齊備前一律 NOT_MET_UNAVAILABLE） | NOT_MET |
| 5 | P1 | NOT_MET：Phase 1 判定 NO_ZERO_SHOT_GAIN（需至少 POSITIVE_SMALL） | NOT_MET：最終組合 = B0 |  |  | NOT_MET |
| 6 | BLOCKED | | | | |  |

**EDB：停止**；第 0 列：前置結果缺失、無法驗證或輸入不合法 → 停止（不當成負結果，也不人工填入通過）

## 問題清單

- **INFO** [Phase1] D-4「第一次完整執行」無法由結果檔核對，沿用 Phase 1 正式執行紀錄
- **ERROR** [P3] P3 結果缺失
- **ERROR** [P4] P4 結果缺失
