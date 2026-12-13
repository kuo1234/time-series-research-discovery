# S9-FPS 小試｜#113｜kuo 2026-12-13

官方 whole-series VUS-PR，組等權。每組一條；三層等額，總平均不按 589 條的母體比例加權。

|分層|組|B0|ZCA-only|FP|FPRAND|FPPC|FP − ZCA-only（主要）|FP − FPRAND|FP − B0|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|全部|24|0.50527|0.50050|0.50162|0.50053|0.50544|+0.00112|+0.00109|-0.00365|
|UCR|8|0.30443|0.26847|0.26881|0.26875|0.30518|+0.00034|+0.00006|-0.03562|
|TSB-SINGLE|8|0.58621|0.57590|0.57579|0.57587|0.58335|-0.00011|-0.00008|-0.01042|
|TSB-MULTI|8|0.62517|0.65713|0.66026|0.65699|0.62778|+0.00313|+0.00327|+0.03510|

## 判讀

FP − ZCA-only 衡量投影增量，FP − FPRAND 檢查是否優於同秩降維。FPPC 只報告。小試僅判斷方向與成本，不作顯著性、等價性或可移植性推論。

## 設計與檢查

- S7_P1.build_cohort_metadata：600 條依來源組排除 11 條，剩 589。Python Random(20261213113)，依 UCR、TSB-SINGLE、TSB-MULTI 順序，從排序後未用組均勻抽 8 組，再從組內排序 ID 抽一條。只沿用名冊分層，未用點標籤或分數選樣。
- `possub.py`、原 6 測試來自 `claude-duet/s9-fixed-positional-subspace` bfb8b85 `stage9/agents/S9_FPS/`。補共享方向與零模板停止測試，8/8 通過。
- 讀取 S7_P1_READINESS_20261210.t5r60v 的 S7_P1 與 stage4/harness。S7 renderer、32 張一批 float32 P；逐條對照 Stage 7 store 原始資料、影像與 token 摘要。先三層各一條 B0 點分數通過才擴批；24 條最大點分數絕對差 0，最大 VUS-PR 差 0（容差 1e−6，相同向量共用評估）。
- 空框及 19 個線高 .05–.95；共享位置模板 SVD 90% 規則得 s=15，移除模板能量 90.135%、線高殘差能量 26.047%，不是位置訊號占比。
- B0 逐位置置中；ZCA-only 不置中；FP 固定投影；FPRAND 同秩 QR（202712130902）；FPPC 投影再置中。各自重估 λ=.1 ZCA，同一 S7 reference_ids、B0 排除帶及 x30，以 s4_metrics.evaluate_one 評估。

## 成本

GPU 階段合計 5326.4 秒（1.480 小時），含 probe 0.52 秒、序列 forward 322.9 秒。採 CUDA 同步前後經過時間，計分含 PCW/ZCA、傳輸、暫存與讀出，非 GPU 核心忙碌時間。每條合計含渲染、投影、五臂與 CPU 評估，平均 261.3 秒，中位 44.0 秒；不含模型載入與排隊。

|組|序列|T|forward 秒|GPU 階段秒|CPU 評估秒|合計秒|
|---|---|---:|---:|---:|---:|---:|
|G79bab158ebeb|`UCR2021::156_UCR_Anomaly_TkeepFifthMARS_3500_5988_6085`|11334|2.55|13.52|2.16|17.85|
|G395d1b78a975|`TSBADU::005_NAB_id_5_Traffic_tr_594_1st_1645`|2379|0.41|1.80|0.41|2.62|
|G0431fc5b0cd7|`TSBADU::170_MITDB_id_1_Medical_tr_17675_1st_17775`|500000|105.74|2046.24|360.14|2504.29|
|Ge9a0edf0181b|`UCR2021::243_UCR_Anomaly_tilt12744mtable_100000_203355_203400`|250001|59.89|1171.07|38.37|1267.78|
|G4c5f3276cbee|`TSBADU::183_SMD_id_6_Facility_tr_5925_1st_17580`|23703|5.83|41.51|3.46|50.84|
|G19bdc1a905a7|`TSBADU::810_Exathlon_id_1_Facility_tr_10766_1st_12590`|43066|10.08|111.43|1.35|124.19|
|G886823867f9b|`UCR2021::087_UCR_Anomaly_DISTORTEDsel840mECG1_17000_51370_51740`|60000|13.96|203.43|8.08|226.49|
|G128925e38e53|`TSBADU::211_SMD_id_34_Facility_tr_5925_1st_17580`|23703|5.16|38.80|0.44|45.57|
|G5e7d32a7053d|`TSBADU::271_IOPS_id_12_WebService_tr_500_1st_341`|8784|1.45|9.42|30.50|42.44|
|G944ce074e7cb|`UCR2021::144_UCR_Anomaly_InternalBleeding9_4200_6599_6681`|7501|1.47|7.85|3.27|13.14|
|G3c48c8ba7cf1|`TSBADU::014_NAB_id_14_WebService_tr_500_1st_1045`|1537|0.41|1.45|0.44|2.23|
|G9a1ad4ee3893|`TSBADU::245_SVDB_id_9_Medical_tr_12607_1st_12707`|180400|46.53|854.34|139.46|1034.92|
|Gb57fa3c7a482|`UCR2021::042_UCR_Anomaly_DISTORTEDLab2Cmac011215EPG6_7000_12190_12420`|29859|7.05|62.16|1.23|71.41|
|G173c008469fe|`TSBADU::058_WSD_id_30_WebService_tr_1136_1st_1236`|18236|4.22|26.13|0.43|31.64|
|Gdf179c0c91e1|`TSBADU::302_Power_id_1_Facility_tr_7685_1st_7785`|35040|7.94|80.40|7.30|97.75|
|G7b9db2e09c2b|`UCR2021::073_UCR_Anomaly_DISTORTEDpark3m_60000_72150_72495`|90000|20.54|405.51|7.06|435.63|
|Gdd32211a4486|`TSBADU::579_YAHOO_id_29_WebService_tr_500_1st_1342`|1680|0.28|1.41|0.42|2.21|
|Ge01fcbcef0ea|`TSBADU::549_SMAP_id_19_Sensor_tr_1998_1st_2098`|8579|1.88|8.27|3.11|13.20|
|Gdfbacc53f195|`UCR2021::208_UCR_Anomaly_CHARISten_5130_27929_27989`|40870|8.37|88.37|1.72|100.63|
|G8453500139c8|`TSBADU::806_YAHOO_id_256_Synthetic_tr_500_1st_893`|1421|0.43|1.55|1.93|3.85|
|Gf8ca34eefe7f|`TSBADU::074_WSD_id_46_WebService_tr_990_1st_1090`|18236|2.92|21.80|4.18|30.80|
|Gf7752f880542|`UCR2021::057_UCR_Anomaly_DISTORTEDapneaecg4_6000_16000_16100`|38269|9.14|90.17|1.54|101.62|
|G803756b44ce4|`TSBADU::867_OPPORTUNITY_id_26_HumanActivity_tr_808_1st_908`|9057|1.79|9.26|2.88|14.20|
|Gf90eeb207538|`TSBADU::846_OPPORTUNITY_id_5_HumanActivity_tr_2085_1st_2185`|22194|4.82|30.02|1.47|36.40|

kuo `~/core2612/S9_FPS_PILOT/`：`pilot.log`、`metrics.log`、各 ID 對應的 24 字元目錄內 `P.npy` 與各臂點分數。
