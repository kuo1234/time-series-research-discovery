# Stage 2 CONF2 確認結果

## 摘要
- 【事實】CONF2 完成：9 bases、243 條件、5103 forwards；canonical ledger 記錄 243 批。
- 【事實】環境：NumPy 1.26.4、Torch 2.13.0+cu130、open_clip 3.2.0、Matplotlib 3.10.7；prereg SHA `e126d04a7ddf4643ecd9879d850b31645f3d9d08c9183f3e6a295b34557143fe`。
- 【事實】主要候選 H1 22 項通過 20/22；未通過：WS shift128_inner64_coverage_1pct, WS strong_coverage_1pct。
- 【推論】H1：**Not reproduced**（主候選 vs ZFUSE_NUM；依預先登記二元規則）。
- 【推論】H2（次要）：**Not supported**，2/4；差值摘要：weak_local_ap=0.101805 [0.0523088,0.156236]、far_point_1pct=-0.0062082 [-0.00898944,-0.0033395]、fa_ep_per_1k_1pct=0.199331 [0.0450103,0.353652]、strong_coverage_1pct=-0.057147 [-0.0931749,-0.0234375]。
- 【推論】H3（次要）：**Supported**，3/3；差值摘要：weak_local_ap=0.182638 [0.0677703,0.29008]、vus_pr=0.100273 [0.0339949,0.169485]、far_point_1pct=-0.0346761 [-0.049404,-0.0227778]。
- 【事實】另外兩候選 followup2 次要套表：PRESERVE_VIEWEX_DET_TRIM_NUM 15/22, SCALE_SAFE_VIEWEX_DET_TRIM_NUM 10/22；不改變 H1。
- 【事實】BUMP16、VAR64、FREQ96 僅作 scope 描述，不進入 H1 判定；完整 scope 表見下文及 CSV。
- 【事實】Canonical confirm ledger：cap=5739、used=5103、reserved=0、remaining=636。

## 執行與可追溯性
- 狀態：`CONF2_EXECUTED`；base IDs：ARMA21_T:202701010001, DUALDRIFT:202701010002, SMOOTH_SV:202701010003, ARMA21_T:202701010004, DUALDRIFT:202701010005, SMOOTH_SV:202701010006, ARMA21_T:202701010007, DUALDRIFT:202701010008, SMOOTH_SV:202701010009。
- 候選：STITCHED_PRESERVE_DET_TRIM_NUM, PRESERVE_VIEWEX_DET_TRIM_NUM, SCALE_SAFE_VIEWEX_DET_TRIM_NUM；對照：BASE_LMP, BASE_P, NUM_knn1_m4, ZFUSE_NUM。
- Seed：base `202701010001–009`；paired bootstrap 10,000 次，seed `202701010000`。
- Canonical ledger: 243 reserve/finish batches；encode GPU seconds 25.933；total forwards 8884；GPU-device-hours used/reserved 0.452176。
- Freeze SHA-256 `a3bfd39cc26fea6b618308de736bcc18be92e3b0e60b8b92d00aa9f802d11a6b`；render-gate SHA-256 `fb6bca21f92d402a99c793fce2b1b4e99b88cc7ea6be25fe9284964f27ae516b`；runner SHA-256 `3fd372949dc9413e07bf57014f035da06769edcb25ea31e4f30ed41bd9b4fa6a`。
- token tensor 未寫入本機結果目錄；只在遠端記錄 token hashes／ledger metadata。

## H1：主候選 vs ZFUSE_NUM（followup2 22 項）
| 項目 | 結果 | 觀察值 | 預先登記門檻 |
|---|---:|---|---|
| WS shift128_inner64_coverage_1pct | FAIL | mean_diff=0.0451389; ci95_lo=0.00289352; ci95_hi=0.113426; n_base=9; n_pos=3; n_neg=0 | mean difference >= 0.1; 95% CI lower > 0 |
| WS strong_coverage_1pct | FAIL | mean_diff=0.0185909; ci95_lo=0.00130208; ci95_hi=0.0485388; n_base=9; n_pos=3; n_neg=0 | mean difference >= 0.03; 95% CI lower > 0 |
| WS weak_local_ap | PASS | mean_diff=0; ci95_lo=0; ci95_hi=0; n_base=9; n_pos=0; n_neg=0 | 95% CI lower >= -0.02 |
| WS vus_pr | PASS | mean_diff=0.00422407; ci95_lo=0.000458193; ci95_hi=0.00958827; n_base=9; n_pos=3; n_neg=0 | 95% CI lower >= -0.02 |
| WS far_point_1pct | PASS | mean_diff=0; ci95_lo=0; ci95_hi=0; n_base=9; n_pos=0; n_neg=0 | 95% CI upper <= 0.01 |
| WS fa_ep_per_1k_1pct | PASS | mean_diff=0; ci95_lo=0; ci95_hi=0; n_base=9; n_pos=0; n_neg=0 | 95% CI upper <= 0.25 |
| S strong_coverage_1pct | PASS | mean_diff=0.0162037; ci95_lo=0.000289352; ci95_hi=0.0454282; n_base=9; n_pos=3; n_neg=0 | 95% CI lower >= -0.05 |
| S shift128_inner64_coverage_1pct | PASS | mean_diff=0.0387731; ci95_lo=0; ci95_hi=0.104745; n_base=9; n_pos=2; n_neg=0 | 95% CI lower >= -0.05 |
| N0 far_point_1pct | PASS | mean_diff=0; ci95_lo=0; ci95_hi=0; n_base=9; n_pos=0; n_neg=0 | full 95% CI in [-0.005, 0.005] |
| N0 fa_ep_per_1k_1pct | PASS | mean_diff=0; ci95_lo=0; ci95_hi=0; n_base=9; n_pos=0; n_neg=0 | full 95% CI in [-0.25, 0.25] |
| N0 candidate mean FAR | PASS | mean=0.00887346; ci95_lo=0.0066358; ci95_hi=0.0112654; n_base=9 | candidate mean <= 0.02 |
| N1 far_point_1pct | PASS | mean_diff=0; ci95_lo=0; ci95_hi=0; n_base=9; n_pos=0; n_neg=0 | full 95% CI in [-0.005, 0.005] |
| N1 fa_ep_per_1k_1pct | PASS | mean_diff=0; ci95_lo=0; ci95_hi=0; n_base=9; n_pos=0; n_neg=0 | full 95% CI in [-0.25, 0.25] |
| N1 candidate mean FAR | PASS | mean=0.0117284; ci95_lo=0.00709877; ci95_hi=0.0161265; n_base=9 | candidate mean <= 0.02 |
| BEN_LVL far_point_1pct | PASS | mean_diff=0; ci95_lo=0; ci95_hi=0; n_base=9; n_pos=0; n_neg=0 | 95% CI upper <= 0.01 |
| BEN_LVL fa_ep_per_1k_1pct | PASS | mean_diff=0; ci95_lo=0; ci95_hi=0; n_base=9; n_pos=0; n_neg=0 | 95% CI upper <= 0.5 |
| BEN_LVL candidate mean FAR | PASS | mean=0.0111111; ci95_lo=0.00686728; ci95_hi=0.0158951; n_base=9 | candidate mean <= 0.05 |
| BEN_LVL candidate episodes | PASS | mean=1.38889; ci95_lo=0.925926; ci95_hi=1.85185; n_base=9 | candidate mean <= 3.5 episodes/1k |
| BEN_AMP far_point_1pct | PASS | mean_diff=0; ci95_lo=0; ci95_hi=0; n_base=9; n_pos=0; n_neg=0 | 95% CI upper <= 0.01 |
| BEN_AMP fa_ep_per_1k_1pct | PASS | mean_diff=0; ci95_lo=0; ci95_hi=0; n_base=9; n_pos=0; n_neg=0 | 95% CI upper <= 0.5 |
| BEN_AMP candidate mean FAR | PASS | mean=0.00671296; ci95_lo=0.0029321; ci95_hi=0.0118056; n_base=9 | candidate mean <= 0.05 |
| BEN_AMP candidate episodes | PASS | mean=1.00309; ci95_lo=0.462963; ci95_hi=1.62037; n_base=9 | candidate mean <= 3.5 episodes/1k |

**H1 總判定：Not reproduced（20/22）。**

### 另外兩候選的 22 項套表（僅次要，不改變 H1）
| 候選 | 項目 | 結果 | 觀察值 | 門檻 |
|---|---|---:|---|---|
| PRESERVE_VIEWEX_DET_TRIM_NUM | WS shift128_inner64_coverage_1pct | FAIL | mean_diff=0.0196759; ci95_lo=-0.0801649; ci95_hi=0.122114; n_base=9; n_pos=5; n_neg=3 | mean difference >= 0.1; 95% CI lower > 0 |
| PRESERVE_VIEWEX_DET_TRIM_NUM | WS strong_coverage_1pct | FAIL | mean_diff=-0.0249566; ci95_lo=-0.0695891; ci95_hi=0.0248119; n_base=9; n_pos=3; n_neg=6 | mean difference >= 0.03; 95% CI lower > 0 |
| PRESERVE_VIEWEX_DET_TRIM_NUM | WS weak_local_ap | PASS | mean_diff=0.101805; ci95_lo=0.0523088; ci95_hi=0.156236; n_base=9; n_pos=9; n_neg=0 | 95% CI lower >= -0.02 |
| PRESERVE_VIEWEX_DET_TRIM_NUM | WS vus_pr | FAIL | mean_diff=-0.0185876; ci95_lo=-0.0669; ci95_hi=0.0251487; n_base=9; n_pos=5; n_neg=4 | 95% CI lower >= -0.02 |
| PRESERVE_VIEWEX_DET_TRIM_NUM | WS far_point_1pct | PASS | mean_diff=-0.0062082; ci95_lo=-0.00898944; ci95_hi=-0.0033395; n_base=9; n_pos=1; n_neg=8 | 95% CI upper <= 0.01 |
| PRESERVE_VIEWEX_DET_TRIM_NUM | WS fa_ep_per_1k_1pct | FAIL | mean_diff=0.199331; ci95_lo=0.0450103; ci95_hi=0.353652; n_base=9; n_pos=6; n_neg=2 | 95% CI upper <= 0.25 |
| PRESERVE_VIEWEX_DET_TRIM_NUM | S strong_coverage_1pct | FAIL | mean_diff=-0.0409433; ci95_lo=-0.0886863; ci95_hi=0.00969329; n_base=9; n_pos=3; n_neg=6 | 95% CI lower >= -0.05 |
| PRESERVE_VIEWEX_DET_TRIM_NUM | S shift128_inner64_coverage_1pct | FAIL | mean_diff=-0.00868056; ci95_lo=-0.111111; ci95_hi=0.0931713; n_base=9; n_pos=6; n_neg=3 | 95% CI lower >= -0.05 |
| PRESERVE_VIEWEX_DET_TRIM_NUM | N0 far_point_1pct | PASS | mean_diff=-9.63735e-20; ci95_lo=-0.000231481; ci95_hi=0.000231481; n_base=9; n_pos=1; n_neg=1 | full 95% CI in [-0.005, 0.005] |
| PRESERVE_VIEWEX_DET_TRIM_NUM | N0 fa_ep_per_1k_1pct | PASS | mean_diff=0; ci95_lo=0; ci95_hi=0; n_base=9; n_pos=0; n_neg=0 | full 95% CI in [-0.25, 0.25] |
| PRESERVE_VIEWEX_DET_TRIM_NUM | N0 candidate mean FAR | PASS | mean=0.00887346; ci95_lo=0.00648148; ci95_hi=0.0114198; n_base=9 | candidate mean <= 0.02 |
| PRESERVE_VIEWEX_DET_TRIM_NUM | N1 far_point_1pct | PASS | mean_diff=0.000308642; ci95_lo=-0.00123457; ci95_hi=0.00193094; n_base=9; n_pos=3; n_neg=2 | full 95% CI in [-0.005, 0.005] |
| PRESERVE_VIEWEX_DET_TRIM_NUM | N1 fa_ep_per_1k_1pct | FAIL | mean_diff=0.231481; ci95_lo=0; ci95_hi=0.694444; n_base=9; n_pos=1; n_neg=0 | full 95% CI in [-0.25, 0.25] |
| PRESERVE_VIEWEX_DET_TRIM_NUM | N1 candidate mean FAR | PASS | mean=0.012037; ci95_lo=0.00694444; ci95_hi=0.0171296; n_base=9 | candidate mean <= 0.02 |
| PRESERVE_VIEWEX_DET_TRIM_NUM | BEN_LVL far_point_1pct | PASS | mean_diff=0; ci95_lo=0; ci95_hi=0; n_base=9; n_pos=0; n_neg=0 | 95% CI upper <= 0.01 |
| PRESERVE_VIEWEX_DET_TRIM_NUM | BEN_LVL fa_ep_per_1k_1pct | PASS | mean_diff=0; ci95_lo=0; ci95_hi=0; n_base=9; n_pos=0; n_neg=0 | 95% CI upper <= 0.5 |
| PRESERVE_VIEWEX_DET_TRIM_NUM | BEN_LVL candidate mean FAR | PASS | mean=0.0111111; ci95_lo=0.00686728; ci95_hi=0.0158951; n_base=9 | candidate mean <= 0.05 |
| PRESERVE_VIEWEX_DET_TRIM_NUM | BEN_LVL candidate episodes | PASS | mean=1.38889; ci95_lo=0.925926; ci95_hi=1.85185; n_base=9 | candidate mean <= 3.5 episodes/1k |
| PRESERVE_VIEWEX_DET_TRIM_NUM | BEN_AMP far_point_1pct | PASS | mean_diff=-7.71605e-05; ci95_lo=-0.000694444; ci95_hi=0.000462963; n_base=9; n_pos=1; n_neg=1 | 95% CI upper <= 0.01 |
| PRESERVE_VIEWEX_DET_TRIM_NUM | BEN_AMP fa_ep_per_1k_1pct | PASS | mean_diff=0.0771605; ci95_lo=0; ci95_hi=0.231481; n_base=9; n_pos=1; n_neg=0 | 95% CI upper <= 0.5 |
| PRESERVE_VIEWEX_DET_TRIM_NUM | BEN_AMP candidate mean FAR | PASS | mean=0.0066358; ci95_lo=0.00308642; ci95_hi=0.0111883; n_base=9 | candidate mean <= 0.05 |
| PRESERVE_VIEWEX_DET_TRIM_NUM | BEN_AMP candidate episodes | PASS | mean=1.08025; ci95_lo=0.540123; ci95_hi=1.69753; n_base=9 | candidate mean <= 3.5 episodes/1k |
| SCALE_SAFE_VIEWEX_DET_TRIM_NUM | WS shift128_inner64_coverage_1pct | FAIL | mean_diff=0.205729; ci95_lo=-0.188657; ci95_hi=0.5625; n_base=9; n_pos=6; n_neg=3 | mean difference >= 0.1; 95% CI lower > 0 |
| SCALE_SAFE_VIEWEX_DET_TRIM_NUM | WS strong_coverage_1pct | FAIL | mean_diff=0.062283; ci95_lo=-0.10236; ci95_hi=0.209131; n_base=9; n_pos=6; n_neg=3 | mean difference >= 0.03; 95% CI lower > 0 |
| SCALE_SAFE_VIEWEX_DET_TRIM_NUM | WS weak_local_ap | FAIL | mean_diff=-0.0455797; ci95_lo=-0.0829725; ci95_hi=-0.00580095; n_base=9; n_pos=3; n_neg=6 | 95% CI lower >= -0.02 |
| SCALE_SAFE_VIEWEX_DET_TRIM_NUM | WS vus_pr | FAIL | mean_diff=-0.0247162; ci95_lo=-0.0561929; ci95_hi=0.00896308; n_base=9; n_pos=3; n_neg=6 | 95% CI lower >= -0.02 |
| SCALE_SAFE_VIEWEX_DET_TRIM_NUM | WS far_point_1pct | FAIL | mean_diff=0.0151518; ci95_lo=0.000576194; ci95_hi=0.0287429; n_base=9; n_pos=6; n_neg=3 | 95% CI upper <= 0.01 |
| SCALE_SAFE_VIEWEX_DET_TRIM_NUM | WS fa_ep_per_1k_1pct | PASS | mean_diff=-0.237912; ci95_lo=-0.552984; ci95_hi=0.0514403; n_base=9; n_pos=2; n_neg=7 | 95% CI upper <= 0.25 |
| SCALE_SAFE_VIEWEX_DET_TRIM_NUM | S strong_coverage_1pct | FAIL | mean_diff=0.0435475; ci95_lo=-0.122978; ci95_hi=0.191844; n_base=9; n_pos=6; n_neg=3 | 95% CI lower >= -0.05 |
| SCALE_SAFE_VIEWEX_DET_TRIM_NUM | S shift128_inner64_coverage_1pct | FAIL | mean_diff=0.171875; ci95_lo=-0.239583; ci95_hi=0.540509; n_base=9; n_pos=6; n_neg=3 | 95% CI lower >= -0.05 |
| SCALE_SAFE_VIEWEX_DET_TRIM_NUM | N0 far_point_1pct | FAIL | mean_diff=-0.00787037; ci95_lo=-0.0107253; ci95_hi=-0.00532407; n_base=9; n_pos=0; n_neg=9 | full 95% CI in [-0.005, 0.005] |
| SCALE_SAFE_VIEWEX_DET_TRIM_NUM | N0 fa_ep_per_1k_1pct | FAIL | mean_diff=-1.00309; ci95_lo=-1.38889; ci95_hi=-0.617284; n_base=9; n_pos=0; n_neg=8 | full 95% CI in [-0.25, 0.25] |
| SCALE_SAFE_VIEWEX_DET_TRIM_NUM | N0 candidate mean FAR | PASS | mean=0.00100309; ci95_lo=0; ci95_hi=0.00239198; n_base=9 | candidate mean <= 0.02 |
| SCALE_SAFE_VIEWEX_DET_TRIM_NUM | N1 far_point_1pct | FAIL | mean_diff=0.0128086; ci95_lo=-0.00609568; ci95_hi=0.0344136; n_base=9; n_pos=3; n_neg=6 | full 95% CI in [-0.005, 0.005] |
| SCALE_SAFE_VIEWEX_DET_TRIM_NUM | N1 fa_ep_per_1k_1pct | FAIL | mean_diff=-1.23457; ci95_lo=-1.69753; ci95_hi=-0.848765; n_base=9; n_pos=0; n_neg=9 | full 95% CI in [-0.25, 0.25] |
| SCALE_SAFE_VIEWEX_DET_TRIM_NUM | N1 candidate mean FAR | FAIL | mean=0.024537; ci95_lo=0.00154321; ci95_hi=0.0486883; n_base=9 | candidate mean <= 0.02 |
| SCALE_SAFE_VIEWEX_DET_TRIM_NUM | BEN_LVL far_point_1pct | PASS | mean_diff=-0.00902778; ci95_lo=-0.0136574; ci95_hi=-0.00478395; n_base=9; n_pos=0; n_neg=8 | 95% CI upper <= 0.01 |
| SCALE_SAFE_VIEWEX_DET_TRIM_NUM | BEN_LVL fa_ep_per_1k_1pct | PASS | mean_diff=-1.08025; ci95_lo=-1.69753; ci95_hi=-0.540123; n_base=9; n_pos=0; n_neg=7 | 95% CI upper <= 0.5 |
| SCALE_SAFE_VIEWEX_DET_TRIM_NUM | BEN_LVL candidate mean FAR | PASS | mean=0.00208333; ci95_lo=0.000540123; ci95_hi=0.0037037; n_base=9 | candidate mean <= 0.05 |
| SCALE_SAFE_VIEWEX_DET_TRIM_NUM | BEN_LVL candidate episodes | PASS | mean=0.308642; ci95_lo=0.0771605; ci95_hi=0.540123; n_base=9 | candidate mean <= 3.5 episodes/1k |
| SCALE_SAFE_VIEWEX_DET_TRIM_NUM | BEN_AMP far_point_1pct | PASS | mean_diff=-0.00640432; ci95_lo=-0.0115741; ci95_hi=-0.00262346; n_base=9; n_pos=0; n_neg=7 | 95% CI upper <= 0.01 |
| SCALE_SAFE_VIEWEX_DET_TRIM_NUM | BEN_AMP fa_ep_per_1k_1pct | PASS | mean_diff=-0.925926; ci95_lo=-1.54321; ci95_hi=-0.385802; n_base=9; n_pos=0; n_neg=6 | 95% CI upper <= 0.5 |
| SCALE_SAFE_VIEWEX_DET_TRIM_NUM | BEN_AMP candidate mean FAR | PASS | mean=0.000308642; ci95_lo=0; ci95_hi=0.000925926; n_base=9 | candidate mean <= 0.05 |
| SCALE_SAFE_VIEWEX_DET_TRIM_NUM | BEN_AMP candidate episodes | PASS | mean=0.0771605; ci95_lo=0; ci95_hi=0.231481; n_base=9 | candidate mean <= 3.5 episodes/1k |

## H2／H3 次要假說
| 假說 | 比較／分層 | 指標 | 差值與 95% CI | 結果 | 判準 |
|---|---|---|---|---:|---|
| H2 | WS：PRESERVE_VIEWEX_DET_TRIM_NUM vs STITCHED_PRESERVE_DET_TRIM_NUM | weak_local_ap | 0.101805 [0.0523088,0.156236] (+9/-0) | PASS | paired 95% CI lower > 0 |
| H2 | WS：PRESERVE_VIEWEX_DET_TRIM_NUM vs STITCHED_PRESERVE_DET_TRIM_NUM | far_point_1pct | -0.0062082 [-0.00898944,-0.0033395] (+1/-8) | PASS | paired 95% CI upper <= +0.01 |
| H2 | WS：PRESERVE_VIEWEX_DET_TRIM_NUM vs STITCHED_PRESERVE_DET_TRIM_NUM | fa_ep_per_1k_1pct | 0.199331 [0.0450103,0.353652] (+6/-2) | FAIL | paired 95% CI upper <= +0.25 |
| H2 | S：PRESERVE_VIEWEX_DET_TRIM_NUM vs STITCHED_PRESERVE_DET_TRIM_NUM | strong_coverage_1pct | -0.057147 [-0.0931749,-0.0234375] (+1/-7) | FAIL | paired 95% CI lower >= -0.05 |
| H3 | WS：STITCHED_PRESERVE_DET_TRIM_NUM vs BASE_LMP | weak_local_ap | 0.182638 [0.0677703,0.29008] (+7/-2) | PASS | paired 95% CI lower > 0 |
| H3 | WS：STITCHED_PRESERVE_DET_TRIM_NUM vs BASE_LMP | vus_pr | 0.100273 [0.0339949,0.169485] (+8/-1) | PASS | paired 95% CI lower > 0 |
| H3 | WS：STITCHED_PRESERVE_DET_TRIM_NUM vs BASE_LMP | far_point_1pct | -0.0346761 [-0.049404,-0.0227778] (+0/-9) | PASS | paired 95% CI upper < 0 |

### H3 操作代價（描述性）
| 分層 | 指標 | Primary − BASE_LMP，mean [95% CI] |
|---|---|---|
| S | fa_ep_per_1k_1pct | 0.758745 [0.411523,1.11883] |
| S | shift128_inner64_coverage_1pct | -0.543403 [-0.758102,-0.308449] |
| S | strong_coverage_1pct | -0.215567 [-0.302083,-0.121383] |
| WS | fa_ep_per_1k_1pct | 0.585134 [0.334362,0.855195] |
| WS | shift128_inner64_coverage_1pct | -0.578125 [-0.787912,-0.345486] |
| WS | strong_coverage_1pct | -0.235171 [-0.319661,-0.140119] |

## Scope（描述性，不作確認性結論）
| Scope | 方法 | 指標 | 絕對平均 | 相對 BASE_LMP | 相對 ZFUSE_NUM |
|---|---|---|---:|---:|---:|
| BUMP16_a0.5 | STITCHED_PRESERVE_DET_TRIM_NUM | weak_local_ap | 0.52675 | -0.155775 | 0 |
| BUMP16_a0.5 | BASE_LMP | weak_local_ap | 0.682525 | — | — |
| BUMP16_a0.5 | ZFUSE_NUM | weak_local_ap | 0.52675 | — | — |
| BUMP16_a0.5 | STITCHED_PRESERVE_DET_TRIM_NUM | weak_recall_1pct | 0.666667 | 0.444444 | 0 |
| BUMP16_a0.5 | BASE_LMP | weak_recall_1pct | 0.222222 | — | — |
| BUMP16_a0.5 | ZFUSE_NUM | weak_recall_1pct | 0.666667 | — | — |
| BUMP16_a0.5 | STITCHED_PRESERVE_DET_TRIM_NUM | far_point_1pct | 0.00812816 | 0.00118371 | 0 |
| BUMP16_a0.5 | BASE_LMP | far_point_1pct | 0.00694444 | — | — |
| BUMP16_a0.5 | ZFUSE_NUM | far_point_1pct | 0.00812816 | — | — |
| BUMP16_a0.5 | STITCHED_PRESERVE_DET_TRIM_NUM | fa_ep_per_1k_1pct | 1.08025 | 0.694444 | 0 |
| BUMP16_a0.5 | BASE_LMP | fa_ep_per_1k_1pct | 0.385802 | — | — |
| BUMP16_a0.5 | ZFUSE_NUM | fa_ep_per_1k_1pct | 1.08025 | — | — |
| VAR64_a0.06 | STITCHED_PRESERVE_DET_TRIM_NUM | weak_local_ap | 0.334818 | 0.0919305 | 0 |
| VAR64_a0.06 | BASE_LMP | weak_local_ap | 0.242888 | — | — |
| VAR64_a0.06 | ZFUSE_NUM | weak_local_ap | 0.334818 | — | — |
| VAR64_a0.06 | STITCHED_PRESERVE_DET_TRIM_NUM | weak_recall_1pct | 0.444444 | 0.444444 | 0 |
| VAR64_a0.06 | BASE_LMP | weak_recall_1pct | 0 | — | — |
| VAR64_a0.06 | ZFUSE_NUM | weak_recall_1pct | 0.444444 | — | — |
| VAR64_a0.06 | STITCHED_PRESERVE_DET_TRIM_NUM | far_point_1pct | 0.00825163 | 0.000980392 | 0 |
| VAR64_a0.06 | BASE_LMP | far_point_1pct | 0.00727124 | — | — |
| VAR64_a0.06 | ZFUSE_NUM | far_point_1pct | 0.00825163 | — | — |
| VAR64_a0.06 | STITCHED_PRESERVE_DET_TRIM_NUM | fa_ep_per_1k_1pct | 1.00309 | 0.617284 | 0 |
| VAR64_a0.06 | BASE_LMP | fa_ep_per_1k_1pct | 0.385802 | — | — |
| VAR64_a0.06 | ZFUSE_NUM | fa_ep_per_1k_1pct | 1.00309 | — | — |
| FREQ96_a0.1 | STITCHED_PRESERVE_DET_TRIM_NUM | weak_local_ap | 0.230721 | -0.00791009 | 0 |
| FREQ96_a0.1 | BASE_LMP | weak_local_ap | 0.238631 | — | — |
| FREQ96_a0.1 | ZFUSE_NUM | weak_local_ap | 0.230721 | — | — |
| FREQ96_a0.1 | STITCHED_PRESERVE_DET_TRIM_NUM | weak_recall_1pct | 0.111111 | 0.111111 | 0 |
| FREQ96_a0.1 | BASE_LMP | weak_recall_1pct | 0 | — | — |
| FREQ96_a0.1 | ZFUSE_NUM | weak_recall_1pct | 0.111111 | — | — |
| FREQ96_a0.1 | STITCHED_PRESERVE_DET_TRIM_NUM | far_point_1pct | 0.00853414 | 0.00175703 | 0 |
| FREQ96_a0.1 | BASE_LMP | far_point_1pct | 0.00677711 | — | — |
| FREQ96_a0.1 | ZFUSE_NUM | far_point_1pct | 0.00853414 | — | — |
| FREQ96_a0.1 | STITCHED_PRESERVE_DET_TRIM_NUM | fa_ep_per_1k_1pct | 1.00309 | 0.694444 | 0 |
| FREQ96_a0.1 | BASE_LMP | fa_ep_per_1k_1pct | 0.308642 | — | — |
| FREQ96_a0.1 | ZFUSE_NUM | fa_ep_per_1k_1pct | 1.00309 | — | — |

## 所有方法絕對指標與分層
以下完整彙總表包含 WS、S、W、N0、N1、BEN_LVL、BEN_AMP 與 S/WS 的 SAME、NEAR、FAR；每 base 每指標原值另見 `per_base_absolute_metrics.csv`。
| 分層 | 方法 | 指標 | 絕對平均 | 95% CI | bases |
|---|---|---|---:|---|---:|
| BEN_AMP | BASE_LMP | fa_ep_per_1k_1pct | 0.848765 | [0.385802,1.46605] | 9 |
| BEN_AMP | BASE_LMP | far_point_1pct | 0.0141975 | [0.00408951,0.0267747] | 9 |
| BEN_AMP | BASE_LMP | far_point_halo_1pct | 0.0141975 | [0.00408951,0.0267747] | 9 |
| BEN_AMP | BASE_P | fa_ep_per_1k_1pct | 0.385802 | [0.0771605,0.694444] | 9 |
| BEN_AMP | BASE_P | far_point_1pct | 0.00493827 | [0.00131173,0.00933642] | 9 |
| BEN_AMP | BASE_P | far_point_halo_1pct | 0.00493827 | [0.00131173,0.00933642] | 9 |
| BEN_AMP | NUM_knn1_m4 | fa_ep_per_1k_1pct | 2.08333 | [1.00116,3.24074] | 9 |
| BEN_AMP | NUM_knn1_m4 | far_point_1pct | 0.0155093 | [0.0054784,0.0277006] | 9 |
| BEN_AMP | NUM_knn1_m4 | far_point_halo_1pct | 0.0155093 | [0.0054784,0.0277006] | 9 |
| BEN_AMP | PRESERVE_VIEWEX_DET_TRIM_NUM | fa_ep_per_1k_1pct | 1.08025 | [0.540123,1.69753] | 9 |
| BEN_AMP | PRESERVE_VIEWEX_DET_TRIM_NUM | far_point_1pct | 0.0066358 | [0.00308642,0.0111883] | 9 |
| BEN_AMP | PRESERVE_VIEWEX_DET_TRIM_NUM | far_point_halo_1pct | 0.0066358 | [0.00308642,0.0111883] | 9 |
| BEN_AMP | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | fa_ep_per_1k_1pct | 0.0771605 | [0,0.231481] | 9 |
| BEN_AMP | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | far_point_1pct | 0.000308642 | [0,0.000925926] | 9 |
| BEN_AMP | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | far_point_halo_1pct | 0.000308642 | [0,0.000925926] | 9 |
| BEN_AMP | STITCHED_PRESERVE_DET_TRIM_NUM | fa_ep_per_1k_1pct | 1.00309 | [0.462963,1.62037] | 9 |
| BEN_AMP | STITCHED_PRESERVE_DET_TRIM_NUM | far_point_1pct | 0.00671296 | [0.0029321,0.0118056] | 9 |
| BEN_AMP | STITCHED_PRESERVE_DET_TRIM_NUM | far_point_halo_1pct | 0.00671296 | [0.0029321,0.0118056] | 9 |
| BEN_AMP | ZFUSE_NUM | fa_ep_per_1k_1pct | 1.00309 | [0.462963,1.62037] | 9 |
| BEN_AMP | ZFUSE_NUM | far_point_1pct | 0.00671296 | [0.0029321,0.0118056] | 9 |
| BEN_AMP | ZFUSE_NUM | far_point_halo_1pct | 0.00671296 | [0.0029321,0.0118056] | 9 |
| BEN_LVL | BASE_LMP | fa_ep_per_1k_1pct | 1.54321 | [0.771605,2.70062] | 9 |
| BEN_LVL | BASE_LMP | far_point_1pct | 0.0455247 | [0.0280093,0.0649691] | 9 |
| BEN_LVL | BASE_LMP | far_point_halo_1pct | 0.0455247 | [0.0280093,0.0649691] | 9 |
| BEN_LVL | BASE_P | fa_ep_per_1k_1pct | 1.23457 | [0.694444,1.92901] | 9 |
| BEN_LVL | BASE_P | far_point_1pct | 0.0203704 | [0.0111111,0.0296296] | 9 |
| BEN_LVL | BASE_P | far_point_halo_1pct | 0.0203704 | [0.0111111,0.0296296] | 9 |
| BEN_LVL | NUM_knn1_m4 | fa_ep_per_1k_1pct | 0.540123 | [0.231481,0.848765] | 9 |
| BEN_LVL | NUM_knn1_m4 | far_point_1pct | 0.00270062 | [0.00123457,0.00424383] | 9 |
| BEN_LVL | NUM_knn1_m4 | far_point_halo_1pct | 0.00270062 | [0.00123457,0.00424383] | 9 |
| BEN_LVL | PRESERVE_VIEWEX_DET_TRIM_NUM | fa_ep_per_1k_1pct | 1.38889 | [0.925926,1.85185] | 9 |
| BEN_LVL | PRESERVE_VIEWEX_DET_TRIM_NUM | far_point_1pct | 0.0111111 | [0.00686728,0.0158951] | 9 |
| BEN_LVL | PRESERVE_VIEWEX_DET_TRIM_NUM | far_point_halo_1pct | 0.0111111 | [0.00686728,0.0158951] | 9 |
| BEN_LVL | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | fa_ep_per_1k_1pct | 0.308642 | [0.0771605,0.540123] | 9 |
| BEN_LVL | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | far_point_1pct | 0.00208333 | [0.000540123,0.0037037] | 9 |
| BEN_LVL | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | far_point_halo_1pct | 0.00208333 | [0.000540123,0.0037037] | 9 |
| BEN_LVL | STITCHED_PRESERVE_DET_TRIM_NUM | fa_ep_per_1k_1pct | 1.38889 | [0.925926,1.85185] | 9 |
| BEN_LVL | STITCHED_PRESERVE_DET_TRIM_NUM | far_point_1pct | 0.0111111 | [0.00686728,0.0158951] | 9 |
| BEN_LVL | STITCHED_PRESERVE_DET_TRIM_NUM | far_point_halo_1pct | 0.0111111 | [0.00686728,0.0158951] | 9 |
| BEN_LVL | ZFUSE_NUM | fa_ep_per_1k_1pct | 1.38889 | [0.925926,1.85185] | 9 |
| BEN_LVL | ZFUSE_NUM | far_point_1pct | 0.0111111 | [0.00686728,0.0158951] | 9 |
| BEN_LVL | ZFUSE_NUM | far_point_halo_1pct | 0.0111111 | [0.00686728,0.0158951] | 9 |
| N0 | BASE_LMP | fa_ep_per_1k_1pct | 0.308642 | [0.0771605,0.617284] | 9 |
| N0 | BASE_LMP | far_point_1pct | 0.00640432 | [0.000925926,0.0146605] | 9 |
| N0 | BASE_LMP | far_point_halo_1pct | 0.00640432 | [0.000925926,0.0146605] | 9 |
| N0 | BASE_P | fa_ep_per_1k_1pct | 0.308642 | [0.0771605,0.617284] | 9 |
| N0 | BASE_P | far_point_1pct | 0.00540123 | [0.000925926,0.0117284] | 9 |
| N0 | BASE_P | far_point_halo_1pct | 0.00540123 | [0.000925926,0.0117284] | 9 |
| N0 | NUM_knn1_m4 | fa_ep_per_1k_1pct | 1.85185 | [0.540123,3.39699] | 9 |
| N0 | NUM_knn1_m4 | far_point_1pct | 0.0114969 | [0.00354938,0.0204475] | 9 |
| N0 | NUM_knn1_m4 | far_point_halo_1pct | 0.0114969 | [0.00354938,0.0204475] | 9 |
| N0 | PRESERVE_VIEWEX_DET_TRIM_NUM | fa_ep_per_1k_1pct | 1.15741 | [0.848765,1.46605] | 9 |
| N0 | PRESERVE_VIEWEX_DET_TRIM_NUM | far_point_1pct | 0.00887346 | [0.00648148,0.0114198] | 9 |
| N0 | PRESERVE_VIEWEX_DET_TRIM_NUM | far_point_halo_1pct | 0.00887346 | [0.00648148,0.0114198] | 9 |
| N0 | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | fa_ep_per_1k_1pct | 0.154321 | [0,0.385802] | 9 |
| N0 | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | far_point_1pct | 0.00100309 | [0,0.00239198] | 9 |
| N0 | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | far_point_halo_1pct | 0.00100309 | [0,0.00239198] | 9 |
| N0 | STITCHED_PRESERVE_DET_TRIM_NUM | fa_ep_per_1k_1pct | 1.15741 | [0.848765,1.46605] | 9 |
| N0 | STITCHED_PRESERVE_DET_TRIM_NUM | far_point_1pct | 0.00887346 | [0.0066358,0.0112654] | 9 |
| N0 | STITCHED_PRESERVE_DET_TRIM_NUM | far_point_halo_1pct | 0.00887346 | [0.0066358,0.0112654] | 9 |
| N0 | ZFUSE_NUM | fa_ep_per_1k_1pct | 1.15741 | [0.848765,1.46605] | 9 |
| N0 | ZFUSE_NUM | far_point_1pct | 0.00887346 | [0.0066358,0.0112654] | 9 |
| N0 | ZFUSE_NUM | far_point_halo_1pct | 0.00887346 | [0.0066358,0.0112654] | 9 |
| N1 | BASE_LMP | fa_ep_per_1k_1pct | 0.694444 | [0.231481,1.15741] | 9 |
| N1 | BASE_LMP | far_point_1pct | 0.0167438 | [0.00601852,0.0280093] | 9 |
| N1 | BASE_LMP | far_point_halo_1pct | 0.0167438 | [0.00601852,0.0280093] | 9 |
| N1 | BASE_P | fa_ep_per_1k_1pct | 0.925926 | [0.462963,1.38889] | 9 |
| N1 | BASE_P | far_point_1pct | 0.0162809 | [0.00733025,0.0256173] | 9 |
| N1 | BASE_P | far_point_halo_1pct | 0.0162809 | [0.00733025,0.0256173] | 9 |
| N1 | NUM_knn1_m4 | fa_ep_per_1k_1pct | 1.77469 | [0.771605,2.85494] | 9 |
| N1 | NUM_knn1_m4 | far_point_1pct | 0.0108796 | [0.00493827,0.0171296] | 9 |
| N1 | NUM_knn1_m4 | far_point_halo_1pct | 0.0108796 | [0.00493827,0.0171296] | 9 |
| N1 | PRESERVE_VIEWEX_DET_TRIM_NUM | fa_ep_per_1k_1pct | 1.77469 | [1.08025,2.5463] | 9 |
| N1 | PRESERVE_VIEWEX_DET_TRIM_NUM | far_point_1pct | 0.012037 | [0.00694444,0.0171296] | 9 |
| N1 | PRESERVE_VIEWEX_DET_TRIM_NUM | far_point_halo_1pct | 0.012037 | [0.00694444,0.0171296] | 9 |
| N1 | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | fa_ep_per_1k_1pct | 0.308642 | [0.0771605,0.540123] | 9 |
| N1 | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | far_point_1pct | 0.024537 | [0.00154321,0.0486883] | 9 |
| N1 | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | far_point_halo_1pct | 0.024537 | [0.00154321,0.0486883] | 9 |
| N1 | STITCHED_PRESERVE_DET_TRIM_NUM | fa_ep_per_1k_1pct | 1.54321 | [1.00309,2.08333] | 9 |
| N1 | STITCHED_PRESERVE_DET_TRIM_NUM | far_point_1pct | 0.0117284 | [0.00709877,0.0161265] | 9 |
| N1 | STITCHED_PRESERVE_DET_TRIM_NUM | far_point_halo_1pct | 0.0117284 | [0.00709877,0.0161265] | 9 |
| N1 | ZFUSE_NUM | fa_ep_per_1k_1pct | 1.54321 | [1.00309,2.08333] | 9 |
| N1 | ZFUSE_NUM | far_point_1pct | 0.0117284 | [0.00709877,0.0161265] | 9 |
| N1 | ZFUSE_NUM | far_point_halo_1pct | 0.0117284 | [0.00709877,0.0161265] | 9 |
| S | BASE_LMP | event_outside_far_1pct | 0.0449128 | [0.0346955,0.0564418] | 9 |
| S | BASE_LMP | event_outside_far_1pct:FAR_121_239 | 0.0141097 | [0,0.0308512] | 9 |
| S | BASE_LMP | event_outside_far_1pct:FAR_17_32 | 0.738426 | [0.653935,0.819444] | 9 |
| S | BASE_LMP | event_outside_far_1pct:FAR_240_1440 | 0.00182832 | [0,0.00548496] | 9 |
| S | BASE_LMP | event_outside_far_1pct:FAR_33_60 | 0.188703 | [0.103477,0.290013] | 9 |
| S | BASE_LMP | event_outside_far_1pct:FAR_61_120 | 0.0458333 | [0.00694444,0.0922878] | 9 |
| S | BASE_LMP | event_outside_far_1pct:FAR_9_16 | 1 | [1,1] | 9 |
| S | BASE_LMP | fa_ep_per_1k_1pct | 0.167181 | [0,0.385802] | 9 |
| S | BASE_LMP | far_point_1pct | 0.0449128 | [0.0346955,0.0564418] | 9 |
| S | BASE_LMP | far_point_halo_1pct | 0.0018325 | [0,0.0054975] | 9 |
| S | BASE_LMP | shift128_inner64_coverage_1pct | 0.946181 | [0.891782,1] | 9 |
| S | BASE_LMP | strong_coverage_1pct | 0.986545 | [0.972946,1] | 9 |
| S | BASE_LMP | strong_local_ap | 0.974533 | [0.953712,0.992637] | 9 |
| S | BASE_LMP | strong_recall_1pct | 1 | [1,1] | 9 |
| S | BASE_P | event_outside_far_1pct | 0.0188982 | [0.0164396,0.0216378] | 9 |
| S | BASE_P | event_outside_far_1pct:FAR_121_239 | 0.00131648 | [0,0.00394945] | 9 |
| S | BASE_P | event_outside_far_1pct:FAR_17_32 | 0.207176 | [0.162037,0.247685] | 9 |
| S | BASE_P | event_outside_far_1pct:FAR_240_1440 | 0.00177242 | [0,0.00531725] | 9 |
| S | BASE_P | event_outside_far_1pct:FAR_33_60 | 0.0248016 | [0.00462963,0.0515873] | 9 |
| S | BASE_P | event_outside_far_1pct:FAR_61_120 | 0.00200617 | [0,0.00601852] | 9 |
| S | BASE_P | event_outside_far_1pct:FAR_9_16 | 0.956019 | [0.917824,0.983796] | 9 |
| S | BASE_P | fa_ep_per_1k_1pct | 0.128601 | [0.0257202,0.282922] | 9 |
| S | BASE_P | far_point_1pct | 0.0188982 | [0.0164396,0.0216378] | 9 |
| S | BASE_P | far_point_halo_1pct | 0.00177644 | [0,0.00532931] | 9 |
| S | BASE_P | shift128_inner64_coverage_1pct | 0.630787 | [0.384838,0.866913] | 9 |
| S | BASE_P | strong_coverage_1pct | 0.8886 | [0.814091,0.959201] | 9 |
| S | BASE_P | strong_local_ap | 0.965116 | [0.939694,0.988268] | 9 |
| S | BASE_P | strong_recall_1pct | 1 | [1,1] | 9 |
| S | NUM_knn1_m4 | event_outside_far_1pct | 0.00785664 | [0.00227915,0.0142094] | 9 |
| S | NUM_knn1_m4 | event_outside_far_1pct:FAR_121_239 | 0.00708061 | [0.00108932,0.0147837] | 9 |
| S | NUM_knn1_m4 | event_outside_far_1pct:FAR_17_32 | 0.00231481 | [0,0.00694444] | 9 |
| S | NUM_knn1_m4 | event_outside_far_1pct:FAR_240_1440 | 0.00871143 | [0.00287272,0.0153671] | 9 |
| S | NUM_knn1_m4 | event_outside_far_1pct:FAR_33_60 | 0.00330688 | [0,0.00793651] | 9 |
| S | NUM_knn1_m4 | event_outside_far_1pct:FAR_61_120 | 0.00617284 | [0,0.0126543] | 9 |
| S | NUM_knn1_m4 | event_outside_far_1pct:FAR_9_16 | 0.00578704 | [0,0.0173611] | 9 |
| S | NUM_knn1_m4 | fa_ep_per_1k_1pct | 1.27315 | [0.334362,2.39198] | 9 |
| S | NUM_knn1_m4 | far_point_1pct | 0.00785664 | [0.00227915,0.0142094] | 9 |
| S | NUM_knn1_m4 | far_point_halo_1pct | 0.00870737 | [0.00287866,0.0153476] | 9 |
| S | NUM_knn1_m4 | shift128_inner64_coverage_1pct | 0.0115741 | [0,0.025463] | 9 |
| S | NUM_knn1_m4 | strong_coverage_1pct | 0.544126 | [0.536024,0.554253] | 9 |
| S | NUM_knn1_m4 | strong_local_ap | 0.814201 | [0.777309,0.856011] | 9 |
| S | NUM_knn1_m4 | strong_recall_1pct | 1 | [1,1] | 9 |
| S | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct | 0.00918963 | [0.00568557,0.0127315] | 9 |
| S | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_121_239 | 0.00673646 | [0.00358988,0.0099315] | 9 |
| S | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_17_32 | 0.0445602 | [0.0138889,0.0815972] | 9 |
| S | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_240_1440 | 0.00709928 | [0.0043101,0.00992498] | 9 |
| S | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_33_60 | 0.0152116 | [0.00562169,0.025463] | 9 |
| S | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_61_120 | 0.00925926 | [0.00339506,0.0158951] | 9 |
| S | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_9_16 | 0.0810185 | [0.0405093,0.123843] | 9 |
| S | PRESERVE_VIEWEX_DET_TRIM_NUM | fa_ep_per_1k_1pct | 1.27315 | [0.874486,1.65895] | 9 |
| S | PRESERVE_VIEWEX_DET_TRIM_NUM | far_point_1pct | 0.00918963 | [0.00568557,0.0127315] | 9 |
| S | PRESERVE_VIEWEX_DET_TRIM_NUM | far_point_halo_1pct | 0.00709118 | [0.00431625,0.00991426] | 9 |
| S | PRESERVE_VIEWEX_DET_TRIM_NUM | shift128_inner64_coverage_1pct | 0.355324 | [0.151027,0.590307] | 9 |
| S | PRESERVE_VIEWEX_DET_TRIM_NUM | strong_coverage_1pct | 0.713831 | [0.626013,0.81424] | 9 |
| S | PRESERVE_VIEWEX_DET_TRIM_NUM | strong_local_ap | 0.883783 | [0.835201,0.936719] | 9 |
| S | PRESERVE_VIEWEX_DET_TRIM_NUM | strong_recall_1pct | 1 | [1,1] | 9 |
| S | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct | 0.0286961 | [0.0136374,0.0436611] | 9 |
| S | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_121_239 | 0.0181078 | [0,0.0425671] | 9 |
| S | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_17_32 | 0.354745 | [0.179977,0.521412] | 9 |
| S | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_240_1440 | 0.000467592 | [0,0.00140277] | 9 |
| S | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_33_60 | 0.224868 | [0.11045,0.335979] | 9 |
| S | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_61_120 | 0.0439815 | [0.00941358,0.0854938] | 9 |
| S | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_9_16 | 0.387731 | [0.207176,0.560185] | 9 |
| S | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | fa_ep_per_1k_1pct | 0.488683 | [0.257202,0.720165] | 9 |
| S | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | far_point_1pct | 0.0286961 | [0.0136374,0.0436611] | 9 |
| S | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | far_point_halo_1pct | 0.000468625 | [0,0.00140588] | 9 |
| S | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | shift128_inner64_coverage_1pct | 0.53588 | [0.318287,0.740162] | 9 |
| S | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | strong_coverage_1pct | 0.798322 | [0.706453,0.884842] | 9 |
| S | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | strong_local_ap | 0.936871 | [0.908667,0.964458] | 9 |
| S | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | strong_recall_1pct | 1 | [1,1] | 9 |
| S | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct | 0.0152614 | [0.0105318,0.0197075] | 9 |
| S | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_121_239 | 0.00543178 | [0.00316214,0.00787911] | 9 |
| S | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_17_32 | 0.152778 | [0.0821759,0.215278] | 9 |
| S | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_240_1440 | 0.00485968 | [0.00276788,0.00700012] | 9 |
| S | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_33_60 | 0.0191799 | [0.00429894,0.037037] | 9 |
| S | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_61_120 | 0.00941358 | [0.00216049,0.0174383] | 9 |
| S | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_9_16 | 0.532407 | [0.393519,0.655093] | 9 |
| S | STITCHED_PRESERVE_DET_TRIM_NUM | fa_ep_per_1k_1pct | 0.925926 | [0.617284,1.22171] | 9 |
| S | STITCHED_PRESERVE_DET_TRIM_NUM | far_point_1pct | 0.0152614 | [0.0105318,0.0197075] | 9 |
| S | STITCHED_PRESERVE_DET_TRIM_NUM | far_point_halo_1pct | 0.00486929 | [0.00277291,0.00701369] | 9 |
| S | STITCHED_PRESERVE_DET_TRIM_NUM | shift128_inner64_coverage_1pct | 0.402778 | [0.185185,0.661473] | 9 |
| S | STITCHED_PRESERVE_DET_TRIM_NUM | strong_coverage_1pct | 0.770978 | [0.683301,0.871821] | 9 |
| S | STITCHED_PRESERVE_DET_TRIM_NUM | strong_local_ap | 0.957005 | [0.932036,0.978791] | 9 |
| S | STITCHED_PRESERVE_DET_TRIM_NUM | strong_recall_1pct | 1 | [1,1] | 9 |
| S | ZFUSE_NUM | event_outside_far_1pct | 0.0152614 | [0.0105318,0.0197075] | 9 |
| S | ZFUSE_NUM | event_outside_far_1pct:FAR_121_239 | 0.00543178 | [0.00316214,0.00787911] | 9 |
| S | ZFUSE_NUM | event_outside_far_1pct:FAR_17_32 | 0.152778 | [0.0821759,0.215278] | 9 |
| S | ZFUSE_NUM | event_outside_far_1pct:FAR_240_1440 | 0.00485968 | [0.00276788,0.00700012] | 9 |
| S | ZFUSE_NUM | event_outside_far_1pct:FAR_33_60 | 0.0191799 | [0.00429894,0.037037] | 9 |
| S | ZFUSE_NUM | event_outside_far_1pct:FAR_61_120 | 0.00941358 | [0.00216049,0.0174383] | 9 |
| S | ZFUSE_NUM | event_outside_far_1pct:FAR_9_16 | 0.532407 | [0.393519,0.655093] | 9 |
| S | ZFUSE_NUM | fa_ep_per_1k_1pct | 0.925926 | [0.617284,1.22171] | 9 |
| S | ZFUSE_NUM | far_point_1pct | 0.0152614 | [0.0105318,0.0197075] | 9 |
| S | ZFUSE_NUM | far_point_halo_1pct | 0.00486929 | [0.00277291,0.00701369] | 9 |
| S | ZFUSE_NUM | shift128_inner64_coverage_1pct | 0.364005 | [0.161458,0.601866] | 9 |
| S | ZFUSE_NUM | strong_coverage_1pct | 0.754774 | [0.67462,0.846354] | 9 |
| S | ZFUSE_NUM | strong_local_ap | 0.956963 | [0.931994,0.978748] | 9 |
| S | ZFUSE_NUM | strong_recall_1pct | 1 | [1,1] | 9 |
| S|FAR | BASE_LMP | event_outside_far_1pct | 0.0548193 | [0.0367315,0.0755039] | 9 |
| S|FAR | BASE_LMP | event_outside_far_1pct:FAR_121_239 | 0.0278479 | [0,0.072601] | 9 |
| S|FAR | BASE_LMP | event_outside_far_1pct:FAR_17_32 | 0.765625 | [0.663194,0.855903] | 9 |
| S|FAR | BASE_LMP | event_outside_far_1pct:FAR_240_1440 | 0.00201954 | [0,0.00605862] | 9 |
| S|FAR | BASE_LMP | event_outside_far_1pct:FAR_33_60 | 0.276427 | [0.164683,0.395125] | 9 |
| S|FAR | BASE_LMP | event_outside_far_1pct:FAR_61_120 | 0.0851852 | [0.00787037,0.185197] | 9 |
| S|FAR | BASE_LMP | event_outside_far_1pct:FAR_9_16 | 1 | [1,1] | 9 |
| S|FAR | BASE_LMP | fa_ep_per_1k_1pct | 0.231481 | [0,0.540123] | 9 |
| S|FAR | BASE_LMP | far_point_1pct | 0.0548193 | [0.0367315,0.0755039] | 9 |
| S|FAR | BASE_LMP | far_point_halo_1pct | 0.00202416 | [0,0.00607248] | 9 |
| S|FAR | BASE_LMP | shift128_inner64_coverage_1pct | 0.975694 | [0.927083,1] | 9 |
| S|FAR | BASE_LMP | strong_coverage_1pct | 0.993924 | [0.981771,1] | 9 |
| S|FAR | BASE_LMP | strong_local_ap | 0.974442 | [0.95174,0.994449] | 9 |
| S|FAR | BASE_LMP | strong_recall_1pct | 1 | [1,1] | 9 |
| S|FAR | BASE_P | event_outside_far_1pct | 0.0221797 | [0.0175246,0.0283358] | 9 |
| S|FAR | BASE_P | event_outside_far_1pct:FAR_121_239 | 0 | [0,0] | 9 |
| S|FAR | BASE_P | event_outside_far_1pct:FAR_17_32 | 0.282986 | [0.184028,0.383681] | 9 |
| S|FAR | BASE_P | event_outside_far_1pct:FAR_240_1440 | 0.00161124 | [0,0.00483371] | 9 |
| S|FAR | BASE_P | event_outside_far_1pct:FAR_33_60 | 0.0555556 | [0,0.125992] | 9 |
| S|FAR | BASE_P | event_outside_far_1pct:FAR_61_120 | 0.00601852 | [0,0.0180556] | 9 |
| S|FAR | BASE_P | event_outside_far_1pct:FAR_9_16 | 0.958333 | [0.90625,1] | 9 |
| S|FAR | BASE_P | fa_ep_per_1k_1pct | 0.154321 | [0.0385802,0.308642] | 9 |
| S|FAR | BASE_P | far_point_1pct | 0.0221797 | [0.0175246,0.0283358] | 9 |
| S|FAR | BASE_P | far_point_halo_1pct | 0.00161486 | [0,0.00484457] | 9 |
| S|FAR | BASE_P | shift128_inner64_coverage_1pct | 0.711806 | [0.444444,0.96875] | 9 |
| S|FAR | BASE_P | strong_coverage_1pct | 0.919271 | [0.84375,0.992188] | 9 |
| S|FAR | BASE_P | strong_local_ap | 0.963393 | [0.938757,0.987838] | 9 |
| S|FAR | BASE_P | strong_recall_1pct | 1 | [1,1] | 9 |
| S|FAR | NUM_knn1_m4 | event_outside_far_1pct | 0.00620979 | [0.00187793,0.0112678] | 9 |
| S|FAR | NUM_knn1_m4 | event_outside_far_1pct:FAR_121_239 | 0.00583567 | [0,0.014239] | 9 |
| S|FAR | NUM_knn1_m4 | event_outside_far_1pct:FAR_17_32 | 0.00694444 | [0,0.0208333] | 9 |
| S|FAR | NUM_knn1_m4 | event_outside_far_1pct:FAR_240_1440 | 0.00571653 | [0.00182821,0.0105097] | 9 |
| S|FAR | NUM_knn1_m4 | event_outside_far_1pct:FAR_33_60 | 0.00297619 | [0,0.00892857] | 9 |
| S|FAR | NUM_knn1_m4 | event_outside_far_1pct:FAR_61_120 | 0.00972222 | [0,0.0199074] | 9 |
| S|FAR | NUM_knn1_m4 | event_outside_far_1pct:FAR_9_16 | 0.0173611 | [0,0.0520833] | 9 |
| S|FAR | NUM_knn1_m4 | fa_ep_per_1k_1pct | 0.964506 | [0.270062,1.77469] | 9 |
| S|FAR | NUM_knn1_m4 | far_point_1pct | 0.00620979 | [0.00187793,0.0112678] | 9 |
| S|FAR | NUM_knn1_m4 | far_point_halo_1pct | 0.00572658 | [0.00183098,0.0105268] | 9 |
| S|FAR | NUM_knn1_m4 | shift128_inner64_coverage_1pct | 0.0138889 | [0,0.0347222] | 9 |
| S|FAR | NUM_knn1_m4 | strong_coverage_1pct | 0.543837 | [0.532986,0.558594] | 9 |
| S|FAR | NUM_knn1_m4 | strong_local_ap | 0.80197 | [0.762562,0.840543] | 9 |
| S|FAR | NUM_knn1_m4 | strong_recall_1pct | 1 | [1,1] | 9 |
| S|FAR | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct | 0.0104781 | [0.00568835,0.0159569] | 9 |
| S|FAR | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_121_239 | 0.0107447 | [0.00420858,0.0187024] | 9 |
| S|FAR | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_17_32 | 0.0659722 | [0.00868056,0.152778] | 9 |
| S|FAR | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_240_1440 | 0.00576112 | [0.00285293,0.0091337] | 9 |
| S|FAR | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_33_60 | 0.0228175 | [0.00396825,0.0456349] | 9 |
| S|FAR | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_61_120 | 0.0106481 | [0,0.0222222] | 9 |
| S|FAR | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_9_16 | 0.145833 | [0.03125,0.28125] | 9 |
| S|FAR | PRESERVE_VIEWEX_DET_TRIM_NUM | fa_ep_per_1k_1pct | 1.27315 | [0.925926,1.62037] | 9 |
| S|FAR | PRESERVE_VIEWEX_DET_TRIM_NUM | far_point_1pct | 0.0104781 | [0.00568835,0.0159569] | 9 |
| S|FAR | PRESERVE_VIEWEX_DET_TRIM_NUM | far_point_halo_1pct | 0.00576991 | [0.00285766,0.00914594] | 9 |
| S|FAR | PRESERVE_VIEWEX_DET_TRIM_NUM | shift128_inner64_coverage_1pct | 0.467014 | [0.206554,0.739583] | 9 |
| S|FAR | PRESERVE_VIEWEX_DET_TRIM_NUM | strong_coverage_1pct | 0.790799 | [0.682281,0.901042] | 9 |
| S|FAR | PRESERVE_VIEWEX_DET_TRIM_NUM | strong_local_ap | 0.923527 | [0.870984,0.970072] | 9 |
| S|FAR | PRESERVE_VIEWEX_DET_TRIM_NUM | strong_recall_1pct | 1 | [1,1] | 9 |
| S|FAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct | 0.0312627 | [0.0142574,0.0488885] | 9 |
| S|FAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_121_239 | 0.0290693 | [0,0.0699666] | 9 |
| S|FAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_17_32 | 0.354167 | [0.171875,0.534722] | 9 |
| S|FAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_240_1440 | 0 | [0,0] | 9 |
| S|FAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_33_60 | 0.240079 | [0.0972222,0.385913] | 9 |
| S|FAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_61_120 | 0.0680556 | [0.00925926,0.135197] | 9 |
| S|FAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_9_16 | 0.357639 | [0.166667,0.552083] | 9 |
| S|FAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | fa_ep_per_1k_1pct | 0.385802 | [0.154321,0.617284] | 9 |
| S|FAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | far_point_1pct | 0.0312627 | [0.0142574,0.0488885] | 9 |
| S|FAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | far_point_halo_1pct | 0 | [0,0] | 9 |
| S|FAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | shift128_inner64_coverage_1pct | 0.390625 | [0.109375,0.680556] | 9 |
| S|FAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | strong_coverage_1pct | 0.72092 | [0.588108,0.855903] | 9 |
| S|FAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | strong_local_ap | 0.948448 | [0.913801,0.980398] | 9 |
| S|FAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | strong_recall_1pct | 1 | [1,1] | 9 |
| S|FAR | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct | 0.0158997 | [0.00916321,0.0230705] | 9 |
| S|FAR | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_121_239 | 0.0107447 | [0.00466853,0.0186954] | 9 |
| S|FAR | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_17_32 | 0.168403 | [0.0763889,0.277778] | 9 |
| S|FAR | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_240_1440 | 0.00432862 | [0.00204764,0.00695685] | 9 |
| S|FAR | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_33_60 | 0.0178571 | [0,0.0446429] | 9 |
| S|FAR | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_61_120 | 0.0101852 | [0,0.0203704] | 9 |
| S|FAR | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_9_16 | 0.524306 | [0.288194,0.760417] | 9 |
| S|FAR | STITCHED_PRESERVE_DET_TRIM_NUM | fa_ep_per_1k_1pct | 1.04167 | [0.733025,1.35031] | 9 |
| S|FAR | STITCHED_PRESERVE_DET_TRIM_NUM | far_point_1pct | 0.0158997 | [0.00916321,0.0230705] | 9 |
| S|FAR | STITCHED_PRESERVE_DET_TRIM_NUM | far_point_halo_1pct | 0.00433504 | [0.0020514,0.00696487] | 9 |
| S|FAR | STITCHED_PRESERVE_DET_TRIM_NUM | shift128_inner64_coverage_1pct | 0.467014 | [0.206597,0.741319] | 9 |
| S|FAR | STITCHED_PRESERVE_DET_TRIM_NUM | strong_coverage_1pct | 0.805122 | [0.700955,0.911024] | 9 |
| S|FAR | STITCHED_PRESERVE_DET_TRIM_NUM | strong_local_ap | 0.960574 | [0.937446,0.982376] | 9 |
| S|FAR | STITCHED_PRESERVE_DET_TRIM_NUM | strong_recall_1pct | 1 | [1,1] | 9 |
| S|FAR | ZFUSE_NUM | event_outside_far_1pct | 0.0158997 | [0.00916321,0.0230705] | 9 |
| S|FAR | ZFUSE_NUM | event_outside_far_1pct:FAR_121_239 | 0.0107447 | [0.00466853,0.0186954] | 9 |
| S|FAR | ZFUSE_NUM | event_outside_far_1pct:FAR_17_32 | 0.168403 | [0.0763889,0.277778] | 9 |
| S|FAR | ZFUSE_NUM | event_outside_far_1pct:FAR_240_1440 | 0.00432862 | [0.00204764,0.00695685] | 9 |
| S|FAR | ZFUSE_NUM | event_outside_far_1pct:FAR_33_60 | 0.0178571 | [0,0.0446429] | 9 |
| S|FAR | ZFUSE_NUM | event_outside_far_1pct:FAR_61_120 | 0.0101852 | [0,0.0203704] | 9 |
| S|FAR | ZFUSE_NUM | event_outside_far_1pct:FAR_9_16 | 0.524306 | [0.288194,0.760417] | 9 |
| S|FAR | ZFUSE_NUM | fa_ep_per_1k_1pct | 1.04167 | [0.733025,1.35031] | 9 |
| S|FAR | ZFUSE_NUM | far_point_1pct | 0.0158997 | [0.00916321,0.0230705] | 9 |
| S|FAR | ZFUSE_NUM | far_point_halo_1pct | 0.00433504 | [0.0020514,0.00696487] | 9 |
| S|FAR | ZFUSE_NUM | shift128_inner64_coverage_1pct | 0.368056 | [0.140625,0.628472] | 9 |
| S|FAR | ZFUSE_NUM | strong_coverage_1pct | 0.760851 | [0.665788,0.865451] | 9 |
| S|FAR | ZFUSE_NUM | strong_local_ap | 0.960574 | [0.937446,0.982376] | 9 |
| S|FAR | ZFUSE_NUM | strong_recall_1pct | 1 | [1,1] | 9 |
| S|NEAR | BASE_LMP | event_outside_far_1pct | 0.0459159 | [0.0345324,0.0579125] | 9 |
| S|NEAR | BASE_LMP | event_outside_far_1pct:FAR_121_239 | 0.0144813 | [0,0.0434439] | 9 |
| S|NEAR | BASE_LMP | event_outside_far_1pct:FAR_17_32 | 0.756944 | [0.644097,0.855903] | 9 |
| S|NEAR | BASE_LMP | event_outside_far_1pct:FAR_240_1440 | 0.00175309 | [0,0.00525926] | 9 |
| S|NEAR | BASE_LMP | event_outside_far_1pct:FAR_33_60 | 0.188492 | [0.0892857,0.308532] | 9 |
| S|NEAR | BASE_LMP | event_outside_far_1pct:FAR_61_120 | 0.0490741 | [0,0.0981481] | 9 |
| S|NEAR | BASE_LMP | event_outside_far_1pct:FAR_9_16 | 1 | [1,1] | 9 |
| S|NEAR | BASE_LMP | fa_ep_per_1k_1pct | 0.192901 | [0,0.462963] | 9 |
| S|NEAR | BASE_LMP | far_point_1pct | 0.0459159 | [0.0345324,0.0579125] | 9 |
| S|NEAR | BASE_LMP | far_point_halo_1pct | 0.00175707 | [0,0.0052712] | 9 |
| S|NEAR | BASE_LMP | shift128_inner64_coverage_1pct | 0.916667 | [0.819444,1] | 9 |
| S|NEAR | BASE_LMP | strong_coverage_1pct | 0.979167 | [0.954861,1] | 9 |
| S|NEAR | BASE_LMP | strong_local_ap | 0.965955 | [0.931441,0.994497] | 9 |
| S|NEAR | BASE_LMP | strong_recall_1pct | 1 | [1,1] | 9 |
| S|NEAR | BASE_P | event_outside_far_1pct | 0.0184894 | [0.014626,0.0226867] | 9 |
| S|NEAR | BASE_P | event_outside_far_1pct:FAR_121_239 | 0.00394945 | [0,0.0118483] | 9 |
| S|NEAR | BASE_P | event_outside_far_1pct:FAR_17_32 | 0.1875 | [0.109375,0.267361] | 9 |
| S|NEAR | BASE_P | event_outside_far_1pct:FAR_240_1440 | 0.00187769 | [0,0.00563307] | 9 |
| S|NEAR | BASE_P | event_outside_far_1pct:FAR_33_60 | 0.0178571 | [0,0.0436508] | 9 |
| S|NEAR | BASE_P | event_outside_far_1pct:FAR_61_120 | 0 | [0,0] | 9 |
| S|NEAR | BASE_P | event_outside_far_1pct:FAR_9_16 | 0.961806 | [0.916667,0.993056] | 9 |
| S|NEAR | BASE_P | fa_ep_per_1k_1pct | 0.154321 | [0.0385802,0.308642] | 9 |
| S|NEAR | BASE_P | far_point_1pct | 0.0184894 | [0.014626,0.0226867] | 9 |
| S|NEAR | BASE_P | far_point_halo_1pct | 0.00188195 | [0,0.00564585] | 9 |
| S|NEAR | BASE_P | shift128_inner64_coverage_1pct | 0.546875 | [0.255208,0.840278] | 9 |
| S|NEAR | BASE_P | strong_coverage_1pct | 0.858941 | [0.768663,0.948351] | 9 |
| S|NEAR | BASE_P | strong_local_ap | 0.950906 | [0.901878,0.989026] | 9 |
| S|NEAR | BASE_P | strong_recall_1pct | 1 | [1,1] | 9 |
| S|NEAR | NUM_knn1_m4 | event_outside_far_1pct | 0.00917304 | [0.00250971,0.0170056] | 9 |
| S|NEAR | NUM_knn1_m4 | event_outside_far_1pct:FAR_121_239 | 0.0109711 | [0.00326797,0.0205415] | 9 |
| S|NEAR | NUM_knn1_m4 | event_outside_far_1pct:FAR_17_32 | 0 | [0,0] | 9 |
| S|NEAR | NUM_knn1_m4 | event_outside_far_1pct:FAR_240_1440 | 0.00967285 | [0.00284157,0.0175551] | 9 |
| S|NEAR | NUM_knn1_m4 | event_outside_far_1pct:FAR_33_60 | 0 | [0,0] | 9 |
| S|NEAR | NUM_knn1_m4 | event_outside_far_1pct:FAR_61_120 | 0.0087963 | [0,0.0212963] | 9 |
| S|NEAR | NUM_knn1_m4 | event_outside_far_1pct:FAR_9_16 | 0 | [0,0] | 9 |
| S|NEAR | NUM_knn1_m4 | fa_ep_per_1k_1pct | 1.50463 | [0.347222,2.89352] | 9 |
| S|NEAR | NUM_knn1_m4 | far_point_1pct | 0.00917304 | [0.00250971,0.0170056] | 9 |
| S|NEAR | NUM_knn1_m4 | far_point_halo_1pct | 0.00962712 | [0.00284751,0.0174555] | 9 |
| S|NEAR | NUM_knn1_m4 | shift128_inner64_coverage_1pct | 0.00694444 | [0,0.0208333] | 9 |
| S|NEAR | NUM_knn1_m4 | strong_coverage_1pct | 0.544271 | [0.53776,0.551649] | 9 |
| S|NEAR | NUM_knn1_m4 | strong_local_ap | 0.814756 | [0.753607,0.876576] | 9 |
| S|NEAR | NUM_knn1_m4 | strong_recall_1pct | 1 | [1,1] | 9 |
| S|NEAR | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct | 0.00880632 | [0.00569753,0.0119833] | 9 |
| S|NEAR | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_121_239 | 0.00876441 | [0.00289626,0.0150058] | 9 |
| S|NEAR | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_17_32 | 0.015625 | [0,0.046875] | 9 |
| S|NEAR | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_240_1440 | 0.0075064 | [0.0046832,0.0101598] | 9 |
| S|NEAR | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_33_60 | 0.0109127 | [0,0.0248016] | 9 |
| S|NEAR | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_61_120 | 0.00972222 | [0.00231481,0.0180556] | 9 |
| S|NEAR | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_9_16 | 0.0520833 | [0.0104167,0.107639] | 9 |
| S|NEAR | PRESERVE_VIEWEX_DET_TRIM_NUM | fa_ep_per_1k_1pct | 1.35031 | [0.848765,1.81327] | 9 |
| S|NEAR | PRESERVE_VIEWEX_DET_TRIM_NUM | far_point_1pct | 0.00880632 | [0.00569753,0.0119833] | 9 |
| S|NEAR | PRESERVE_VIEWEX_DET_TRIM_NUM | far_point_halo_1pct | 0.00752209 | [0.00469362,0.0101825] | 9 |
| S|NEAR | PRESERVE_VIEWEX_DET_TRIM_NUM | shift128_inner64_coverage_1pct | 0.263889 | [0.100694,0.479167] | 9 |
| S|NEAR | PRESERVE_VIEWEX_DET_TRIM_NUM | strong_coverage_1pct | 0.657552 | [0.588108,0.754774] | 9 |
| S|NEAR | PRESERVE_VIEWEX_DET_TRIM_NUM | strong_local_ap | 0.85357 | [0.77962,0.924878] | 9 |
| S|NEAR | PRESERVE_VIEWEX_DET_TRIM_NUM | strong_recall_1pct | 1 | [1,1] | 9 |
| S|NEAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct | 0.0327483 | [0.0144311,0.052084] | 9 |
| S|NEAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_121_239 | 0.0252541 | [0,0.0661491] | 9 |
| S|NEAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_17_32 | 0.329861 | [0.144097,0.532986] | 9 |
| S|NEAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_240_1440 | 0.000463929 | [0,0.00139179] | 9 |
| S|NEAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_33_60 | 0.279762 | [0.109127,0.464286] | 9 |
| S|NEAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_61_120 | 0.0421296 | [0.00694444,0.0916667] | 9 |
| S|NEAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_9_16 | 0.440972 | [0.201389,0.673611] | 9 |
| S|NEAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | fa_ep_per_1k_1pct | 0.617284 | [0.231481,1.04167] | 9 |
| S|NEAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | far_point_1pct | 0.0327483 | [0.0144311,0.052084] | 9 |
| S|NEAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | far_point_halo_1pct | 0.0004649 | [0,0.0013947] | 9 |
| S|NEAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | shift128_inner64_coverage_1pct | 0.597222 | [0.331597,0.840278] | 9 |
| S|NEAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | strong_coverage_1pct | 0.825087 | [0.710059,0.928396] | 9 |
| S|NEAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | strong_local_ap | 0.913517 | [0.83948,0.975484] | 9 |
| S|NEAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | strong_recall_1pct | 1 | [1,1] | 9 |
| S|NEAR | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct | 0.014056 | [0.00895629,0.0195672] | 9 |
| S|NEAR | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_121_239 | 0.00555064 | [0.00131648,0.0104007] | 9 |
| S|NEAR | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_17_32 | 0.128472 | [0.0503472,0.215278] | 9 |
| S|NEAR | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_240_1440 | 0.00438776 | [0.00218014,0.00667684] | 9 |
| S|NEAR | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_33_60 | 0.0248016 | [0,0.0644841] | 9 |
| S|NEAR | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_61_120 | 0.00694444 | [0,0.0199074] | 9 |
| S|NEAR | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_9_16 | 0.496528 | [0.347222,0.631944] | 9 |
| S|NEAR | STITCHED_PRESERVE_DET_TRIM_NUM | fa_ep_per_1k_1pct | 0.848765 | [0.462963,1.23457] | 9 |
| S|NEAR | STITCHED_PRESERVE_DET_TRIM_NUM | far_point_1pct | 0.014056 | [0.00895629,0.0195672] | 9 |
| S|NEAR | STITCHED_PRESERVE_DET_TRIM_NUM | far_point_halo_1pct | 0.00439705 | [0.00218478,0.00669088] | 9 |
| S|NEAR | STITCHED_PRESERVE_DET_TRIM_NUM | shift128_inner64_coverage_1pct | 0.350694 | [0.116319,0.611111] | 9 |
| S|NEAR | STITCHED_PRESERVE_DET_TRIM_NUM | strong_coverage_1pct | 0.741753 | [0.639312,0.851997] | 9 |
| S|NEAR | STITCHED_PRESERVE_DET_TRIM_NUM | strong_local_ap | 0.942541 | [0.900813,0.982025] | 9 |
| S|NEAR | STITCHED_PRESERVE_DET_TRIM_NUM | strong_recall_1pct | 1 | [1,1] | 9 |
| S|NEAR | ZFUSE_NUM | event_outside_far_1pct | 0.014056 | [0.00895629,0.0195672] | 9 |
| S|NEAR | ZFUSE_NUM | event_outside_far_1pct:FAR_121_239 | 0.00555064 | [0.00131648,0.0104007] | 9 |
| S|NEAR | ZFUSE_NUM | event_outside_far_1pct:FAR_17_32 | 0.128472 | [0.0503472,0.215278] | 9 |
| S|NEAR | ZFUSE_NUM | event_outside_far_1pct:FAR_240_1440 | 0.00438776 | [0.00218014,0.00667684] | 9 |
| S|NEAR | ZFUSE_NUM | event_outside_far_1pct:FAR_33_60 | 0.0248016 | [0,0.0644841] | 9 |
| S|NEAR | ZFUSE_NUM | event_outside_far_1pct:FAR_61_120 | 0.00694444 | [0,0.0199074] | 9 |
| S|NEAR | ZFUSE_NUM | event_outside_far_1pct:FAR_9_16 | 0.496528 | [0.347222,0.631944] | 9 |
| S|NEAR | ZFUSE_NUM | fa_ep_per_1k_1pct | 0.848765 | [0.462963,1.23457] | 9 |
| S|NEAR | ZFUSE_NUM | far_point_1pct | 0.014056 | [0.00895629,0.0195672] | 9 |
| S|NEAR | ZFUSE_NUM | far_point_halo_1pct | 0.00439705 | [0.00218478,0.00669088] | 9 |
| S|NEAR | ZFUSE_NUM | shift128_inner64_coverage_1pct | 0.333333 | [0.112847,0.574653] | 9 |
| S|NEAR | ZFUSE_NUM | strong_coverage_1pct | 0.737413 | [0.638455,0.842448] | 9 |
| S|NEAR | ZFUSE_NUM | strong_local_ap | 0.942416 | [0.900795,0.981805] | 9 |
| S|NEAR | ZFUSE_NUM | strong_recall_1pct | 1 | [1,1] | 9 |
| S|SAME | BASE_LMP | event_outside_far_1pct | 0.034003 | [0.0279686,0.0403949] | 9 |
| S|SAME | BASE_LMP | event_outside_far_1pct:FAR_121_239 | 0 | [0,0] | 9 |
| S|SAME | BASE_LMP | event_outside_far_1pct:FAR_17_32 | 0.692708 | [0.576389,0.795139] | 9 |
| S|SAME | BASE_LMP | event_outside_far_1pct:FAR_240_1440 | 0.00171234 | [0,0.00513702] | 9 |
| S|SAME | BASE_LMP | event_outside_far_1pct:FAR_33_60 | 0.10119 | [0.030754,0.185541] | 9 |
| S|SAME | BASE_LMP | event_outside_far_1pct:FAR_61_120 | 0.00324074 | [0,0.00972222] | 9 |
| S|SAME | BASE_LMP | event_outside_far_1pct:FAR_9_16 | 1 | [1,1] | 9 |
| S|SAME | BASE_LMP | fa_ep_per_1k_1pct | 0.0771605 | [0,0.231481] | 9 |
| S|SAME | BASE_LMP | far_point_1pct | 0.034003 | [0.0279686,0.0403949] | 9 |
| S|SAME | BASE_LMP | far_point_halo_1pct | 0.00171627 | [0,0.00514882] | 9 |
| S|SAME | BASE_LMP | shift128_inner64_coverage_1pct | 0.946181 | [0.838542,1] | 9 |
| S|SAME | BASE_LMP | strong_coverage_1pct | 0.986545 | [0.959635,1] | 9 |
| S|SAME | BASE_LMP | strong_local_ap | 0.983201 | [0.967892,0.994977] | 9 |
| S|SAME | BASE_LMP | strong_recall_1pct | 1 | [1,1] | 9 |
| S|SAME | BASE_P | event_outside_far_1pct | 0.0160256 | [0.0130273,0.0196482] | 9 |
| S|SAME | BASE_P | event_outside_far_1pct:FAR_121_239 | 0 | [0,0] | 9 |
| S|SAME | BASE_P | event_outside_far_1pct:FAR_17_32 | 0.151042 | [0.0763889,0.239583] | 9 |
| S|SAME | BASE_P | event_outside_far_1pct:FAR_240_1440 | 0.00182832 | [0,0.00548496] | 9 |
| S|SAME | BASE_P | event_outside_far_1pct:FAR_33_60 | 0.000992063 | [0,0.00297619] | 9 |
| S|SAME | BASE_P | event_outside_far_1pct:FAR_61_120 | 0 | [0,0] | 9 |
| S|SAME | BASE_P | event_outside_far_1pct:FAR_9_16 | 0.947917 | [0.916667,0.979167] | 9 |
| S|SAME | BASE_P | fa_ep_per_1k_1pct | 0.0771605 | [0,0.231481] | 9 |
| S|SAME | BASE_P | far_point_1pct | 0.0160256 | [0.0130273,0.0196482] | 9 |
| S|SAME | BASE_P | far_point_halo_1pct | 0.0018325 | [0,0.0054975] | 9 |
| S|SAME | BASE_P | shift128_inner64_coverage_1pct | 0.633681 | [0.399306,0.85421] | 9 |
| S|SAME | BASE_P | strong_coverage_1pct | 0.887587 | [0.810764,0.956163] | 9 |
| S|SAME | BASE_P | strong_local_ap | 0.98105 | [0.9643,0.994388] | 9 |
| S|SAME | BASE_P | strong_recall_1pct | 1 | [1,1] | 9 |
| S|SAME | NUM_knn1_m4 | event_outside_far_1pct | 0.0081871 | [0.00253386,0.0146829] | 9 |
| S|SAME | NUM_knn1_m4 | event_outside_far_1pct:FAR_121_239 | 0.00443511 | [0,0.0105042] | 9 |
| S|SAME | NUM_knn1_m4 | event_outside_far_1pct:FAR_17_32 | 0 | [0,0] | 9 |
| S|SAME | NUM_knn1_m4 | event_outside_far_1pct:FAR_240_1440 | 0.0107449 | [0.00347794,0.0191506] | 9 |
| S|SAME | NUM_knn1_m4 | event_outside_far_1pct:FAR_33_60 | 0.00694444 | [0,0.0208333] | 9 |
| S|SAME | NUM_knn1_m4 | event_outside_far_1pct:FAR_61_120 | 0 | [0,0] | 9 |
| S|SAME | NUM_knn1_m4 | event_outside_far_1pct:FAR_9_16 | 0 | [0,0] | 9 |
| S|SAME | NUM_knn1_m4 | fa_ep_per_1k_1pct | 1.35031 | [0.385802,2.50772] | 9 |
| S|SAME | NUM_knn1_m4 | far_point_1pct | 0.0081871 | [0.00253386,0.0146829] | 9 |
| S|SAME | NUM_knn1_m4 | far_point_halo_1pct | 0.0107684 | [0.00348563,0.0191925] | 9 |
| S|SAME | NUM_knn1_m4 | shift128_inner64_coverage_1pct | 0.0138889 | [0,0.0416667] | 9 |
| S|SAME | NUM_knn1_m4 | strong_coverage_1pct | 0.544271 | [0.536024,0.55816] | 9 |
| S|SAME | NUM_knn1_m4 | strong_local_ap | 0.825878 | [0.756298,0.898403] | 9 |
| S|SAME | NUM_knn1_m4 | strong_recall_1pct | 1 | [1,1] | 9 |
| S|SAME | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct | 0.00828443 | [0.00479033,0.0122833] | 9 |
| S|SAME | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_121_239 | 0.00070028 | [0,0.00210084] | 9 |
| S|SAME | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_17_32 | 0.0520833 | [0.0104167,0.0972222] | 9 |
| S|SAME | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_240_1440 | 0.00803032 | [0.00473009,0.0114378] | 9 |
| S|SAME | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_33_60 | 0.0119048 | [0,0.0277778] | 9 |
| S|SAME | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_61_120 | 0.00740741 | [0.00231481,0.0148148] | 9 |
| S|SAME | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_9_16 | 0.0451389 | [0,0.107639] | 9 |
| S|SAME | PRESERVE_VIEWEX_DET_TRIM_NUM | fa_ep_per_1k_1pct | 1.19599 | [0.810185,1.58179] | 9 |
| S|SAME | PRESERVE_VIEWEX_DET_TRIM_NUM | far_point_1pct | 0.00828443 | [0.00479033,0.0122833] | 9 |
| S|SAME | PRESERVE_VIEWEX_DET_TRIM_NUM | far_point_halo_1pct | 0.00798153 | [0.00471969,0.01133] | 9 |
| S|SAME | PRESERVE_VIEWEX_DET_TRIM_NUM | shift128_inner64_coverage_1pct | 0.335069 | [0.0972222,0.614583] | 9 |
| S|SAME | PRESERVE_VIEWEX_DET_TRIM_NUM | strong_coverage_1pct | 0.693142 | [0.585069,0.819444] | 9 |
| S|SAME | PRESERVE_VIEWEX_DET_TRIM_NUM | strong_local_ap | 0.874251 | [0.812105,0.939341] | 9 |
| S|SAME | PRESERVE_VIEWEX_DET_TRIM_NUM | strong_recall_1pct | 1 | [1,1] | 9 |
| S|SAME | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct | 0.0220772 | [0.00765024,0.0378708] | 9 |
| S|SAME | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_121_239 | 0 | [0,0] | 9 |
| S|SAME | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_17_32 | 0.380208 | [0.178819,0.585069] | 9 |
| S|SAME | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_240_1440 | 0.000938845 | [0,0.00281654] | 9 |
| S|SAME | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_33_60 | 0.154762 | [0.00595238,0.314484] | 9 |
| S|SAME | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_61_120 | 0.0217593 | [0,0.0435185] | 9 |
| S|SAME | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_9_16 | 0.364583 | [0.135417,0.597222] | 9 |
| S|SAME | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | fa_ep_per_1k_1pct | 0.462963 | [0.270062,0.694444] | 9 |
| S|SAME | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | far_point_1pct | 0.0220772 | [0.00765024,0.0378708] | 9 |
| S|SAME | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | far_point_halo_1pct | 0.000940976 | [0,0.00282293] | 9 |
| S|SAME | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | shift128_inner64_coverage_1pct | 0.619792 | [0.376736,0.838542] | 9 |
| S|SAME | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | strong_coverage_1pct | 0.848958 | [0.763889,0.933171] | 9 |
| S|SAME | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | strong_local_ap | 0.948649 | [0.919055,0.977348] | 9 |
| S|SAME | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | strong_recall_1pct | 1 | [1,1] | 9 |
| S|SAME | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct | 0.0158285 | [0.0111941,0.0208485] | 9 |
| S|SAME | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_121_239 | 0 | [0,0] | 9 |
| S|SAME | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_17_32 | 0.161458 | [0.0833333,0.244792] | 9 |
| S|SAME | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_240_1440 | 0.00586267 | [0.00332747,0.00844351] | 9 |
| S|SAME | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_33_60 | 0.014881 | [0,0.0367063] | 9 |
| S|SAME | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_61_120 | 0.0111111 | [0.00231481,0.0199074] | 9 |
| S|SAME | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_9_16 | 0.576389 | [0.413194,0.746528] | 9 |
| S|SAME | STITCHED_PRESERVE_DET_TRIM_NUM | fa_ep_per_1k_1pct | 0.887346 | [0.578704,1.23457] | 9 |
| S|SAME | STITCHED_PRESERVE_DET_TRIM_NUM | far_point_1pct | 0.0158285 | [0.0111941,0.0208485] | 9 |
| S|SAME | STITCHED_PRESERVE_DET_TRIM_NUM | far_point_halo_1pct | 0.00587579 | [0.00333476,0.00846279] | 9 |
| S|SAME | STITCHED_PRESERVE_DET_TRIM_NUM | shift128_inner64_coverage_1pct | 0.390625 | [0.137153,0.697917] | 9 |
| S|SAME | STITCHED_PRESERVE_DET_TRIM_NUM | strong_coverage_1pct | 0.766059 | [0.65408,0.883681] | 9 |
| S|SAME | STITCHED_PRESERVE_DET_TRIM_NUM | strong_local_ap | 0.9679 | [0.950799,0.98521] | 9 |
| S|SAME | STITCHED_PRESERVE_DET_TRIM_NUM | strong_recall_1pct | 1 | [1,1] | 9 |
| S|SAME | ZFUSE_NUM | event_outside_far_1pct | 0.0158285 | [0.0111941,0.0208485] | 9 |
| S|SAME | ZFUSE_NUM | event_outside_far_1pct:FAR_121_239 | 0 | [0,0] | 9 |
| S|SAME | ZFUSE_NUM | event_outside_far_1pct:FAR_17_32 | 0.161458 | [0.0833333,0.244792] | 9 |
| S|SAME | ZFUSE_NUM | event_outside_far_1pct:FAR_240_1440 | 0.00586267 | [0.00332747,0.00844351] | 9 |
| S|SAME | ZFUSE_NUM | event_outside_far_1pct:FAR_33_60 | 0.014881 | [0,0.0367063] | 9 |
| S|SAME | ZFUSE_NUM | event_outside_far_1pct:FAR_61_120 | 0.0111111 | [0.00231481,0.0199074] | 9 |
| S|SAME | ZFUSE_NUM | event_outside_far_1pct:FAR_9_16 | 0.576389 | [0.413194,0.746528] | 9 |
| S|SAME | ZFUSE_NUM | fa_ep_per_1k_1pct | 0.887346 | [0.578704,1.23457] | 9 |
| S|SAME | ZFUSE_NUM | far_point_1pct | 0.0158285 | [0.0111941,0.0208485] | 9 |
| S|SAME | ZFUSE_NUM | far_point_halo_1pct | 0.00587579 | [0.00333476,0.00846279] | 9 |
| S|SAME | ZFUSE_NUM | shift128_inner64_coverage_1pct | 0.390625 | [0.137153,0.697917] | 9 |
| S|SAME | ZFUSE_NUM | strong_coverage_1pct | 0.766059 | [0.65408,0.883681] | 9 |
| S|SAME | ZFUSE_NUM | strong_local_ap | 0.9679 | [0.950799,0.98521] | 9 |
| S|SAME | ZFUSE_NUM | strong_recall_1pct | 1 | [1,1] | 9 |
| W | BASE_LMP | fa_ep_per_1k_1pct | 0.308642 | [0.0771605,0.617284] | 9 |
| W | BASE_LMP | far_point_1pct | 0.0078761 | [0.000989108,0.0169556] | 9 |
| W | BASE_LMP | far_point_halo_1pct | 0.0100898 | [0.00147736,0.0231238] | 9 |
| W | BASE_LMP | weak_coverage_1pct | 0.201389 | [0.03125,0.440972] | 9 |
| W | BASE_LMP | weak_local_ap | 0.685902 | [0.559655,0.830998] | 9 |
| W | BASE_LMP | weak_local_contrast_iqr | 0.0161583 | [0.0130405,0.0199848] | 9 |
| W | BASE_LMP | weak_recall_1pct | 0.333333 | [0.111111,0.555556] | 9 |
| W | BASE_P | fa_ep_per_1k_1pct | 0.308642 | [0.0771605,0.617284] | 9 |
| W | BASE_P | far_point_1pct | 0.00561143 | [0.000949198,0.0122879] | 9 |
| W | BASE_P | far_point_halo_1pct | 0.00837647 | [0.00141749,0.0183413] | 9 |
| W | BASE_P | weak_coverage_1pct | 0.128472 | [0,0.300347] | 9 |
| W | BASE_P | weak_local_ap | 0.64723 | [0.504059,0.809469] | 9 |
| W | BASE_P | weak_local_contrast_iqr | 0.0268297 | [0.0192454,0.0350621] | 9 |
| W | BASE_P | weak_recall_1pct | 0.166667 | [0,0.388889] | 9 |
| W | NUM_knn1_m4 | fa_ep_per_1k_1pct | 1.69753 | [0.424383,3.24171] | 9 |
| W | NUM_knn1_m4 | far_point_1pct | 0.0105804 | [0.00299858,0.0193109] | 9 |
| W | NUM_knn1_m4 | far_point_halo_1pct | 0.0139039 | [0.00406236,0.0256314] | 9 |
| W | NUM_knn1_m4 | weak_coverage_1pct | 0.0538194 | [0,0.114583] | 9 |
| W | NUM_knn1_m4 | weak_local_ap | 0.555279 | [0.433655,0.667785] | 9 |
| W | NUM_knn1_m4 | weak_local_contrast_iqr | 0.606502 | [0.446633,0.784991] | 9 |
| W | NUM_knn1_m4 | weak_recall_1pct | 0.222222 | [0,0.444444] | 9 |
| W | PRESERVE_VIEWEX_DET_TRIM_NUM | fa_ep_per_1k_1pct | 0.964506 | [0.810185,1.11883] | 9 |
| W | PRESERVE_VIEWEX_DET_TRIM_NUM | far_point_1pct | 0.00765373 | [0.0058446,0.00938619] | 9 |
| W | PRESERVE_VIEWEX_DET_TRIM_NUM | far_point_halo_1pct | 0.00699955 | [0.0041047,0.0100071] | 9 |
| W | PRESERVE_VIEWEX_DET_TRIM_NUM | weak_coverage_1pct | 0.272569 | [0.104167,0.467014] | 9 |
| W | PRESERVE_VIEWEX_DET_TRIM_NUM | weak_local_ap | 0.669456 | [0.553852,0.786571] | 9 |
| W | PRESERVE_VIEWEX_DET_TRIM_NUM | weak_local_contrast_iqr | 7.67792 | [4.6253,11.3109] | 9 |
| W | PRESERVE_VIEWEX_DET_TRIM_NUM | weak_recall_1pct | 0.611111 | [0.333333,0.833333] | 9 |
| W | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | fa_ep_per_1k_1pct | 0.115741 | [0,0.270062] | 9 |
| W | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | far_point_1pct | 0.000831827 | [0,0.00201655] | 9 |
| W | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | far_point_halo_1pct | 0.00124316 | [0,0.00301108] | 9 |
| W | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | weak_coverage_1pct | 0.0833333 | [0,0.208333] | 9 |
| W | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | weak_local_ap | 0.669456 | [0.553852,0.786571] | 9 |
| W | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | weak_local_contrast_iqr | 7.67792 | [4.6253,11.3109] | 9 |
| W | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | weak_recall_1pct | 0.111111 | [0,0.277778] | 9 |
| W | STITCHED_PRESERVE_DET_TRIM_NUM | fa_ep_per_1k_1pct | 0.964506 | [0.810185,1.15741] | 9 |
| W | STITCHED_PRESERVE_DET_TRIM_NUM | far_point_1pct | 0.00761382 | [0.005879,0.00930637] | 9 |
| W | STITCHED_PRESERVE_DET_TRIM_NUM | far_point_halo_1pct | 0.0069978 | [0.00411346,0.00994735] | 9 |
| W | STITCHED_PRESERVE_DET_TRIM_NUM | weak_coverage_1pct | 0.274306 | [0.102431,0.472222] | 9 |
| W | STITCHED_PRESERVE_DET_TRIM_NUM | weak_local_ap | 0.669456 | [0.553852,0.786571] | 9 |
| W | STITCHED_PRESERVE_DET_TRIM_NUM | weak_local_contrast_iqr | 7.67792 | [4.6253,11.3109] | 9 |
| W | STITCHED_PRESERVE_DET_TRIM_NUM | weak_recall_1pct | 0.555556 | [0.333333,0.777778] | 9 |
| W | ZFUSE_NUM | fa_ep_per_1k_1pct | 0.964506 | [0.810185,1.15741] | 9 |
| W | ZFUSE_NUM | far_point_1pct | 0.00761382 | [0.005879,0.00930637] | 9 |
| W | ZFUSE_NUM | far_point_halo_1pct | 0.0069978 | [0.00411346,0.00994735] | 9 |
| W | ZFUSE_NUM | weak_coverage_1pct | 0.274306 | [0.102431,0.472222] | 9 |
| W | ZFUSE_NUM | weak_local_ap | 0.669456 | [0.553852,0.786571] | 9 |
| W | ZFUSE_NUM | weak_local_contrast_iqr | 7.67792 | [4.6253,11.3109] | 9 |
| W | ZFUSE_NUM | weak_recall_1pct | 0.555556 | [0.333333,0.777778] | 9 |
| WS | BASE_LMP | event_outside_far_1pct | 0.0481575 | [0.0367267,0.0620681] | 9 |
| WS | BASE_LMP | event_outside_far_1pct:FAR_121_239 | 0.0184335 | [0.000292398,0.0392975] | 9 |
| WS | BASE_LMP | event_outside_far_1pct:FAR_17_32 | 0.769387 | [0.682581,0.851852] | 9 |
| WS | BASE_LMP | event_outside_far_1pct:FAR_240_1440 | 0.00177034 | [0,0.00522709] | 9 |
| WS | BASE_LMP | event_outside_far_1pct:FAR_33_60 | 0.199429 | [0.107606,0.309164] | 9 |
| WS | BASE_LMP | event_outside_far_1pct:FAR_61_120 | 0.0577502 | [0.00857294,0.120255] | 9 |
| WS | BASE_LMP | event_outside_far_1pct:FAR_9_16 | 1 | [1,1] | 9 |
| WS | BASE_LMP | fa_ep_per_1k_1pct | 0.154321 | [0.0257202,0.327932] | 9 |
| WS | BASE_LMP | far_point_1pct | 0.0481575 | [0.0367267,0.0620681] | 9 |
| WS | BASE_LMP | far_point_halo_1pct | 0.00223882 | [0,0.00671645] | 9 |
| WS | BASE_LMP | joint_recall_1pct | 0.361111 | [0.194444,0.537037] | 9 |
| WS | BASE_LMP | shift128_inner64_coverage_1pct | 0.945891 | [0.891782,1] | 9 |
| WS | BASE_LMP | strong_coverage_1pct | 0.986473 | [0.972946,1] | 9 |
| WS | BASE_LMP | strong_local_ap | 0.974721 | [0.95415,0.992983] | 9 |
| WS | BASE_LMP | strong_recall_1pct | 1 | [1,1] | 9 |
| WS | BASE_LMP | vus_pr | 0.525054 | [0.498243,0.551918] | 9 |
| WS | BASE_LMP | weak_coverage_1pct | 0.279225 | [0.139468,0.428537] | 9 |
| WS | BASE_LMP | weak_local_ap | 0.361212 | [0.305529,0.418928] | 9 |
| WS | BASE_LMP | weak_local_contrast_iqr | 0.012046 | [0.00881435,0.0155053] | 9 |
| WS | BASE_LMP | weak_recall_1pct | 0.361111 | [0.194444,0.537037] | 9 |
| WS | BASE_P | event_outside_far_1pct | 0.0198573 | [0.0172484,0.0225756] | 9 |
| WS | BASE_P | event_outside_far_1pct:FAR_121_239 | 0.00184504 | [0,0.00467936] | 9 |
| WS | BASE_P | event_outside_far_1pct:FAR_17_32 | 0.212963 | [0.167245,0.257523] | 9 |
| WS | BASE_P | event_outside_far_1pct:FAR_240_1440 | 0.00179185 | [0,0.00535541] | 9 |
| WS | BASE_P | event_outside_far_1pct:FAR_33_60 | 0.0311034 | [0.00859788,0.0606636] | 9 |
| WS | BASE_P | event_outside_far_1pct:FAR_61_120 | 0.00279402 | [0.000324886,0.00694444] | 9 |
| WS | BASE_P | event_outside_far_1pct:FAR_9_16 | 0.95544 | [0.918981,0.983218] | 9 |
| WS | BASE_P | fa_ep_per_1k_1pct | 0.135031 | [0.0385802,0.289352] | 9 |
| WS | BASE_P | far_point_1pct | 0.0198573 | [0.0172484,0.0225756] | 9 |
| WS | BASE_P | far_point_halo_1pct | 0.00228885 | [0,0.00686654] | 9 |
| WS | BASE_P | joint_recall_1pct | 0.240741 | [0.0925926,0.388889] | 9 |
| WS | BASE_P | shift128_inner64_coverage_1pct | 0.62037 | [0.368916,0.863166] | 9 |
| WS | BASE_P | strong_coverage_1pct | 0.885778 | [0.810545,0.957827] | 9 |
| WS | BASE_P | strong_local_ap | 0.964542 | [0.939986,0.986838] | 9 |
| WS | BASE_P | strong_recall_1pct | 1 | [1,1] | 9 |
| WS | BASE_P | vus_pr | 0.550522 | [0.51125,0.589645] | 9 |
| WS | BASE_P | weak_coverage_1pct | 0.167824 | [0.0561343,0.300058] | 9 |
| WS | BASE_P | weak_local_ap | 0.470915 | [0.366313,0.583703] | 9 |
| WS | BASE_P | weak_local_contrast_iqr | 0.0241836 | [0.0178596,0.0310767] | 9 |
| WS | BASE_P | weak_recall_1pct | 0.240741 | [0.0925926,0.388889] | 9 |
| WS | NUM_knn1_m4 | event_outside_far_1pct | 0.00716311 | [0.00188635,0.0133436] | 9 |
| WS | NUM_knn1_m4 | event_outside_far_1pct:FAR_121_239 | 0.00719659 | [0.000729653,0.0152545] | 9 |
| WS | NUM_knn1_m4 | event_outside_far_1pct:FAR_17_32 | 0.00231481 | [0,0.00694444] | 9 |
| WS | NUM_knn1_m4 | event_outside_far_1pct:FAR_240_1440 | 0.00775078 | [0.00228694,0.0139369] | 9 |
| WS | NUM_knn1_m4 | event_outside_far_1pct:FAR_33_60 | 0.00231481 | [0,0.00562169] | 9 |
| WS | NUM_knn1_m4 | event_outside_far_1pct:FAR_61_120 | 0.00555556 | [0,0.0114198] | 9 |
| WS | NUM_knn1_m4 | event_outside_far_1pct:FAR_9_16 | 0.00578704 | [0,0.0173611] | 9 |
| WS | NUM_knn1_m4 | fa_ep_per_1k_1pct | 1.12526 | [0.270062,2.17978] | 9 |
| WS | NUM_knn1_m4 | far_point_1pct | 0.00716311 | [0.00188635,0.0133436] | 9 |
| WS | NUM_knn1_m4 | far_point_halo_1pct | 0.00892682 | [0.0026599,0.016384] | 9 |
| WS | NUM_knn1_m4 | joint_recall_1pct | 0.12963 | [0,0.268519] | 9 |
| WS | NUM_knn1_m4 | shift128_inner64_coverage_1pct | 0.0115741 | [0,0.025463] | 9 |
| WS | NUM_knn1_m4 | strong_coverage_1pct | 0.543475 | [0.53588,0.552879] | 9 |
| WS | NUM_knn1_m4 | strong_local_ap | 0.821399 | [0.785587,0.861963] | 9 |
| WS | NUM_knn1_m4 | strong_recall_1pct | 1 | [1,1] | 9 |
| WS | NUM_knn1_m4 | vus_pr | 0.479728 | [0.389698,0.574891] | 9 |
| WS | NUM_knn1_m4 | weak_coverage_1pct | 0.0303819 | [0,0.0633681] | 9 |
| WS | NUM_knn1_m4 | weak_local_ap | 0.545982 | [0.410623,0.671246] | 9 |
| WS | NUM_knn1_m4 | weak_local_contrast_iqr | 0.465335 | [0.373174,0.582344] | 9 |
| WS | NUM_knn1_m4 | weak_recall_1pct | 0.12963 | [0,0.268519] | 9 |
| WS | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct | 0.00727318 | [0.00411182,0.010426] | 9 |
| WS | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_121_239 | 0.00557904 | [0.00295813,0.0083636] | 9 |
| WS | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_17_32 | 0.0341435 | [0.0104167,0.0636574] | 9 |
| WS | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_240_1440 | 0.00516941 | [0.00269974,0.00779519] | 9 |
| WS | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_33_60 | 0.0149443 | [0.00661376,0.0236688] | 9 |
| WS | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_61_120 | 0.0100301 | [0.00393925,0.0167731] | 9 |
| WS | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_9_16 | 0.0607639 | [0.0295139,0.0949074] | 9 |
| WS | PRESERVE_VIEWEX_DET_TRIM_NUM | fa_ep_per_1k_1pct | 0.938786 | [0.604424,1.27315] | 9 |
| WS | PRESERVE_VIEWEX_DET_TRIM_NUM | far_point_1pct | 0.00727318 | [0.00411182,0.010426] | 9 |
| WS | PRESERVE_VIEWEX_DET_TRIM_NUM | far_point_halo_1pct | 0.00573796 | [0.00309381,0.00849115] | 9 |
| WS | PRESERVE_VIEWEX_DET_TRIM_NUM | joint_recall_1pct | 0.490741 | [0.259259,0.75] | 9 |
| WS | PRESERVE_VIEWEX_DET_TRIM_NUM | shift128_inner64_coverage_1pct | 0.342303 | [0.152488,0.565126] | 9 |
| WS | PRESERVE_VIEWEX_DET_TRIM_NUM | strong_coverage_1pct | 0.707755 | [0.62623,0.804111] | 9 |
| WS | PRESERVE_VIEWEX_DET_TRIM_NUM | strong_local_ap | 0.88761 | [0.840836,0.937286] | 9 |
| WS | PRESERVE_VIEWEX_DET_TRIM_NUM | strong_recall_1pct | 1 | [1,1] | 9 |
| WS | PRESERVE_VIEWEX_DET_TRIM_NUM | vus_pr | 0.602515 | [0.495303,0.715177] | 9 |
| WS | PRESERVE_VIEWEX_DET_TRIM_NUM | weak_coverage_1pct | 0.264757 | [0.098669,0.457755] | 9 |
| WS | PRESERVE_VIEWEX_DET_TRIM_NUM | weak_local_ap | 0.645655 | [0.506011,0.776783] | 9 |
| WS | PRESERVE_VIEWEX_DET_TRIM_NUM | weak_local_contrast_iqr | 8.15968 | [4.03049,13.2851] | 9 |
| WS | PRESERVE_VIEWEX_DET_TRIM_NUM | weak_recall_1pct | 0.490741 | [0.259259,0.75] | 9 |
| WS | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct | 0.0286332 | [0.013444,0.0436998] | 9 |
| WS | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_121_239 | 0.0198683 | [0,0.0467383] | 9 |
| WS | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_17_32 | 0.349537 | [0.179109,0.514475] | 9 |
| WS | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_240_1440 | 0.000630947 | [0,0.0015468] | 9 |
| WS | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_33_60 | 0.239473 | [0.119374,0.353505] | 9 |
| WS | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_61_120 | 0.04391 | [0.00991309,0.0844817] | 9 |
| WS | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_9_16 | 0.375579 | [0.198495,0.545732] | 9 |
| WS | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | fa_ep_per_1k_1pct | 0.501543 | [0.270062,0.720165] | 9 |
| WS | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | far_point_1pct | 0.0286332 | [0.013444,0.0436998] | 9 |
| WS | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | far_point_halo_1pct | 0.000729176 | [0,0.00175574] | 9 |
| WS | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | joint_recall_1pct | 0.259259 | [0.111111,0.425926] | 9 |
| WS | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | shift128_inner64_coverage_1pct | 0.528356 | [0.320602,0.725694] | 9 |
| WS | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | strong_coverage_1pct | 0.794994 | [0.706451,0.880208] | 9 |
| WS | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | strong_local_ap | 0.938013 | [0.910534,0.964511] | 9 |
| WS | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | strong_recall_1pct | 1 | [1,1] | 9 |
| WS | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | vus_pr | 0.596387 | [0.511092,0.691304] | 9 |
| WS | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | weak_coverage_1pct | 0.118634 | [0.0240162,0.233218] | 9 |
| WS | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | weak_local_ap | 0.49827 | [0.350788,0.648828] | 9 |
| WS | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | weak_local_contrast_iqr | 15.749 | [7.99534,24.9687] | 9 |
| WS | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | weak_recall_1pct | 0.259259 | [0.111111,0.425926] | 9 |
| WS | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct | 0.0134814 | [0.00949367,0.0171992] | 9 |
| WS | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_121_239 | 0.00408939 | [0.00178054,0.00677851] | 9 |
| WS | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_17_32 | 0.120081 | [0.0668403,0.171296] | 9 |
| WS | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_240_1440 | 0.0039448 | [0.0020793,0.00588259] | 9 |
| WS | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_33_60 | 0.016369 | [0.00644703,0.0272817] | 9 |
| WS | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_61_120 | 0.0115595 | [0.00343648,0.0202031] | 9 |
| WS | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_9_16 | 0.496528 | [0.361097,0.608796] | 9 |
| WS | STITCHED_PRESERVE_DET_TRIM_NUM | fa_ep_per_1k_1pct | 0.739455 | [0.462963,1.01595] | 9 |
| WS | STITCHED_PRESERVE_DET_TRIM_NUM | far_point_1pct | 0.0134814 | [0.00949367,0.0171992] | 9 |
| WS | STITCHED_PRESERVE_DET_TRIM_NUM | far_point_halo_1pct | 0.00444202 | [0.0023335,0.00662105] | 9 |
| WS | STITCHED_PRESERVE_DET_TRIM_NUM | joint_recall_1pct | 0.472222 | [0.240741,0.740741] | 9 |
| WS | STITCHED_PRESERVE_DET_TRIM_NUM | shift128_inner64_coverage_1pct | 0.367766 | [0.155664,0.625] | 9 |
| WS | STITCHED_PRESERVE_DET_TRIM_NUM | strong_coverage_1pct | 0.751302 | [0.664421,0.853662] | 9 |
| WS | STITCHED_PRESERVE_DET_TRIM_NUM | strong_local_ap | 0.958098 | [0.933606,0.97916] | 9 |
| WS | STITCHED_PRESERVE_DET_TRIM_NUM | strong_recall_1pct | 1 | [1,1] | 9 |
| WS | STITCHED_PRESERVE_DET_TRIM_NUM | vus_pr | 0.625327 | [0.548945,0.71148] | 9 |
| WS | STITCHED_PRESERVE_DET_TRIM_NUM | weak_coverage_1pct | 0.272569 | [0.111104,0.462391] | 9 |
| WS | STITCHED_PRESERVE_DET_TRIM_NUM | weak_local_ap | 0.54385 | [0.419168,0.662446] | 9 |
| WS | STITCHED_PRESERVE_DET_TRIM_NUM | weak_local_contrast_iqr | 6.05316 | [3.32671,9.34542] | 9 |
| WS | STITCHED_PRESERVE_DET_TRIM_NUM | weak_recall_1pct | 0.472222 | [0.240741,0.740741] | 9 |
| WS | ZFUSE_NUM | event_outside_far_1pct | 0.0134814 | [0.00949367,0.0171992] | 9 |
| WS | ZFUSE_NUM | event_outside_far_1pct:FAR_121_239 | 0.00408939 | [0.00178054,0.00677851] | 9 |
| WS | ZFUSE_NUM | event_outside_far_1pct:FAR_17_32 | 0.120081 | [0.0668403,0.171296] | 9 |
| WS | ZFUSE_NUM | event_outside_far_1pct:FAR_240_1440 | 0.0039448 | [0.0020793,0.00588259] | 9 |
| WS | ZFUSE_NUM | event_outside_far_1pct:FAR_33_60 | 0.016369 | [0.00644703,0.0272817] | 9 |
| WS | ZFUSE_NUM | event_outside_far_1pct:FAR_61_120 | 0.0115595 | [0.00343648,0.0202031] | 9 |
| WS | ZFUSE_NUM | event_outside_far_1pct:FAR_9_16 | 0.496528 | [0.361097,0.608796] | 9 |
| WS | ZFUSE_NUM | fa_ep_per_1k_1pct | 0.739455 | [0.462963,1.01595] | 9 |
| WS | ZFUSE_NUM | far_point_1pct | 0.0134814 | [0.00949367,0.0171992] | 9 |
| WS | ZFUSE_NUM | far_point_halo_1pct | 0.00444202 | [0.0023335,0.00662105] | 9 |
| WS | ZFUSE_NUM | joint_recall_1pct | 0.472222 | [0.240741,0.740741] | 9 |
| WS | ZFUSE_NUM | shift128_inner64_coverage_1pct | 0.322627 | [0.132523,0.549769] | 9 |
| WS | ZFUSE_NUM | strong_coverage_1pct | 0.732711 | [0.655959,0.823208] | 9 |
| WS | ZFUSE_NUM | strong_local_ap | 0.958016 | [0.933521,0.979052] | 9 |
| WS | ZFUSE_NUM | strong_recall_1pct | 1 | [1,1] | 9 |
| WS | ZFUSE_NUM | vus_pr | 0.621103 | [0.547966,0.703483] | 9 |
| WS | ZFUSE_NUM | weak_coverage_1pct | 0.272569 | [0.111104,0.462391] | 9 |
| WS | ZFUSE_NUM | weak_local_ap | 0.54385 | [0.419168,0.662446] | 9 |
| WS | ZFUSE_NUM | weak_local_contrast_iqr | 6.05316 | [3.32671,9.34542] | 9 |
| WS | ZFUSE_NUM | weak_recall_1pct | 0.472222 | [0.240741,0.740741] | 9 |
| WS|FAR | BASE_LMP | event_outside_far_1pct | 0.0560454 | [0.0380808,0.0784965] | 9 |
| WS|FAR | BASE_LMP | event_outside_far_1pct:FAR_121_239 | 0.032197 | [0,0.0784933] | 9 |
| WS|FAR | BASE_LMP | event_outside_far_1pct:FAR_17_32 | 0.768229 | [0.664931,0.853299] | 9 |
| WS|FAR | BASE_LMP | event_outside_far_1pct:FAR_240_1440 | 0.00185423 | [0,0.00531085] | 9 |
| WS|FAR | BASE_LMP | event_outside_far_1pct:FAR_33_60 | 0.264459 | [0.15682,0.383929] | 9 |
| WS|FAR | BASE_LMP | event_outside_far_1pct:FAR_61_120 | 0.0847222 | [0.00601852,0.189583] | 9 |
| WS|FAR | BASE_LMP | event_outside_far_1pct:FAR_9_16 | 1 | [1,1] | 9 |
| WS|FAR | BASE_LMP | fa_ep_per_1k_1pct | 0.154321 | [0.0192901,0.347222] | 9 |
| WS|FAR | BASE_LMP | far_point_1pct | 0.0560454 | [0.0380808,0.0784965] | 9 |
| WS|FAR | BASE_LMP | far_point_halo_1pct | 0.00272432 | [0,0.00817296] | 9 |
| WS|FAR | BASE_LMP | joint_recall_1pct | 0.166667 | [0.0555556,0.305556] | 9 |
| WS|FAR | BASE_LMP | shift128_inner64_coverage_1pct | 0.975694 | [0.927083,1] | 9 |
| WS|FAR | BASE_LMP | strong_coverage_1pct | 0.993924 | [0.981771,1] | 9 |
| WS|FAR | BASE_LMP | strong_local_ap | 0.974418 | [0.951689,0.994352] | 9 |
| WS|FAR | BASE_LMP | strong_recall_1pct | 1 | [1,1] | 9 |
| WS|FAR | BASE_LMP | vus_pr | 0.481732 | [0.458117,0.502697] | 9 |
| WS|FAR | BASE_LMP | weak_coverage_1pct | 0.128472 | [0.0147569,0.280382] | 9 |
| WS|FAR | BASE_LMP | weak_local_ap | 0.640594 | [0.522083,0.766723] | 9 |
| WS|FAR | BASE_LMP | weak_local_contrast_iqr | 0.0160749 | [0.0121973,0.0201837] | 9 |
| WS|FAR | BASE_LMP | weak_recall_1pct | 0.166667 | [0.0555556,0.305556] | 9 |
| WS|FAR | BASE_P | event_outside_far_1pct | 0.0230113 | [0.0183129,0.0297457] | 9 |
| WS|FAR | BASE_P | event_outside_far_1pct:FAR_121_239 | 0.00102881 | [0,0.00308642] | 9 |
| WS|FAR | BASE_P | event_outside_far_1pct:FAR_17_32 | 0.269965 | [0.172743,0.375] | 9 |
| WS|FAR | BASE_P | event_outside_far_1pct:FAR_240_1440 | 0.00171145 | [0,0.00507397] | 9 |
| WS|FAR | BASE_P | event_outside_far_1pct:FAR_33_60 | 0.0666899 | [0.0106383,0.151733] | 9 |
| WS|FAR | BASE_P | event_outside_far_1pct:FAR_61_120 | 0.00601852 | [0,0.0180556] | 9 |
| WS|FAR | BASE_P | event_outside_far_1pct:FAR_9_16 | 0.954861 | [0.902778,0.993056] | 9 |
| WS|FAR | BASE_P | fa_ep_per_1k_1pct | 0.192901 | [0.0385802,0.366512] | 9 |
| WS|FAR | BASE_P | far_point_1pct | 0.0230113 | [0.0183129,0.0297457] | 9 |
| WS|FAR | BASE_P | far_point_halo_1pct | 0.00263563 | [0,0.00790688] | 9 |
| WS|FAR | BASE_P | joint_recall_1pct | 0.194444 | [0.0555556,0.334028] | 9 |
| WS|FAR | BASE_P | shift128_inner64_coverage_1pct | 0.677083 | [0.381076,0.955729] | 9 |
| WS|FAR | BASE_P | strong_coverage_1pct | 0.907986 | [0.824653,0.985677] | 9 |
| WS|FAR | BASE_P | strong_local_ap | 0.962437 | [0.938443,0.986455] | 9 |
| WS|FAR | BASE_P | strong_recall_1pct | 1 | [1,1] | 9 |
| WS|FAR | BASE_P | vus_pr | 0.521526 | [0.484411,0.557679] | 9 |
| WS|FAR | BASE_P | weak_coverage_1pct | 0.125 | [0.0121528,0.283854] | 9 |
| WS|FAR | BASE_P | weak_local_ap | 0.665571 | [0.533273,0.8008] | 9 |
| WS|FAR | BASE_P | weak_local_contrast_iqr | 0.030276 | [0.0224093,0.0385644] | 9 |
| WS|FAR | BASE_P | weak_recall_1pct | 0.194444 | [0.0555556,0.334028] | 9 |
| WS|FAR | NUM_knn1_m4 | event_outside_far_1pct | 0.00555723 | [0.00153993,0.0102451] | 9 |
| WS|FAR | NUM_knn1_m4 | event_outside_far_1pct:FAR_121_239 | 0.00595238 | [0,0.0145892] | 9 |
| WS|FAR | NUM_knn1_m4 | event_outside_far_1pct:FAR_17_32 | 0.00694444 | [0,0.0208333] | 9 |
| WS|FAR | NUM_knn1_m4 | event_outside_far_1pct:FAR_240_1440 | 0.0049548 | [0.00144242,0.00930733] | 9 |
| WS|FAR | NUM_knn1_m4 | event_outside_far_1pct:FAR_33_60 | 0.00297619 | [0,0.00892857] | 9 |
| WS|FAR | NUM_knn1_m4 | event_outside_far_1pct:FAR_61_120 | 0.00787037 | [0,0.0189815] | 9 |
| WS|FAR | NUM_knn1_m4 | event_outside_far_1pct:FAR_9_16 | 0.0173611 | [0,0.0520833] | 9 |
| WS|FAR | NUM_knn1_m4 | fa_ep_per_1k_1pct | 0.829475 | [0.231481,1.5625] | 9 |
| WS|FAR | NUM_knn1_m4 | far_point_1pct | 0.00555723 | [0.00153993,0.0102451] | 9 |
| WS|FAR | NUM_knn1_m4 | far_point_halo_1pct | 0.00687049 | [0.00200318,0.0132866] | 9 |
| WS|FAR | NUM_knn1_m4 | joint_recall_1pct | 0.111111 | [0,0.222222] | 9 |
| WS|FAR | NUM_knn1_m4 | shift128_inner64_coverage_1pct | 0.0138889 | [0,0.0347222] | 9 |
| WS|FAR | NUM_knn1_m4 | strong_coverage_1pct | 0.542969 | [0.532986,0.556424] | 9 |
| WS|FAR | NUM_knn1_m4 | strong_local_ap | 0.803326 | [0.762998,0.842909] | 9 |
| WS|FAR | NUM_knn1_m4 | strong_recall_1pct | 1 | [1,1] | 9 |
| WS|FAR | NUM_knn1_m4 | vus_pr | 0.467294 | [0.394381,0.541013] | 9 |
| WS|FAR | NUM_knn1_m4 | weak_coverage_1pct | 0.0269097 | [0,0.0572917] | 9 |
| WS|FAR | NUM_knn1_m4 | weak_local_ap | 0.531214 | [0.386356,0.664064] | 9 |
| WS|FAR | NUM_knn1_m4 | weak_local_contrast_iqr | 0.437729 | [0.350084,0.545046] | 9 |
| WS|FAR | NUM_knn1_m4 | weak_recall_1pct | 0.111111 | [0,0.222222] | 9 |
| WS|FAR | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct | 0.00868168 | [0.00469892,0.0131398] | 9 |
| WS|FAR | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_121_239 | 0.00922743 | [0.00326797,0.0174115] | 9 |
| WS|FAR | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_17_32 | 0.0486111 | [0.00520833,0.116319] | 9 |
| WS|FAR | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_240_1440 | 0.00426027 | [0.00197491,0.00692284] | 9 |
| WS|FAR | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_33_60 | 0.0220154 | [0.00434819,0.0430387] | 9 |
| WS|FAR | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_61_120 | 0.012037 | [0,0.024537] | 9 |
| WS|FAR | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_9_16 | 0.116319 | [0.0243056,0.225694] | 9 |
| WS|FAR | PRESERVE_VIEWEX_DET_TRIM_NUM | fa_ep_per_1k_1pct | 0.945216 | [0.675154,1.19599] | 9 |
| WS|FAR | PRESERVE_VIEWEX_DET_TRIM_NUM | far_point_1pct | 0.00868168 | [0.00469892,0.0131398] | 9 |
| WS|FAR | PRESERVE_VIEWEX_DET_TRIM_NUM | far_point_halo_1pct | 0.00495844 | [0.00239544,0.0078116] | 9 |
| WS|FAR | PRESERVE_VIEWEX_DET_TRIM_NUM | joint_recall_1pct | 0.472222 | [0.222222,0.75] | 9 |
| WS|FAR | PRESERVE_VIEWEX_DET_TRIM_NUM | shift128_inner64_coverage_1pct | 0.431424 | [0.199653,0.685764] | 9 |
| WS|FAR | PRESERVE_VIEWEX_DET_TRIM_NUM | strong_coverage_1pct | 0.772569 | [0.672309,0.878261] | 9 |
| WS|FAR | PRESERVE_VIEWEX_DET_TRIM_NUM | strong_local_ap | 0.91983 | [0.86818,0.965516] | 9 |
| WS|FAR | PRESERVE_VIEWEX_DET_TRIM_NUM | strong_recall_1pct | 1 | [1,1] | 9 |
| WS|FAR | PRESERVE_VIEWEX_DET_TRIM_NUM | vus_pr | 0.628511 | [0.531805,0.732527] | 9 |
| WS|FAR | PRESERVE_VIEWEX_DET_TRIM_NUM | weak_coverage_1pct | 0.242188 | [0.0815972,0.44273] | 9 |
| WS|FAR | PRESERVE_VIEWEX_DET_TRIM_NUM | weak_local_ap | 0.670229 | [0.522764,0.807328] | 9 |
| WS|FAR | PRESERVE_VIEWEX_DET_TRIM_NUM | weak_local_contrast_iqr | 6.84093 | [3.95954,10.2721] | 9 |
| WS|FAR | PRESERVE_VIEWEX_DET_TRIM_NUM | weak_recall_1pct | 0.472222 | [0.222222,0.75] | 9 |
| WS|FAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct | 0.0307353 | [0.0142716,0.0480499] | 9 |
| WS|FAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_121_239 | 0.0289097 | [0,0.0696473] | 9 |
| WS|FAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_17_32 | 0.341146 | [0.167535,0.514757] | 9 |
| WS|FAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_240_1440 | 0.000171116 | [0,0.000513347] | 9 |
| WS|FAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_33_60 | 0.228175 | [0.0927579,0.366071] | 9 |
| WS|FAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_61_120 | 0.0652778 | [0.00648148,0.130556] | 9 |
| WS|FAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_9_16 | 0.331597 | [0.149306,0.510417] | 9 |
| WS|FAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | fa_ep_per_1k_1pct | 0.424383 | [0.173611,0.694444] | 9 |
| WS|FAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | far_point_1pct | 0.0307353 | [0.0142716,0.0480499] | 9 |
| WS|FAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | far_point_halo_1pct | 0.000247647 | [0,0.000742942] | 9 |
| WS|FAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | joint_recall_1pct | 0.0833333 | [0,0.194444] | 9 |
| WS|FAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | shift128_inner64_coverage_1pct | 0.367188 | [0.0972222,0.644965] | 9 |
| WS|FAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | strong_coverage_1pct | 0.712891 | [0.586806,0.844835] | 9 |
| WS|FAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | strong_local_ap | 0.945185 | [0.912256,0.976585] | 9 |
| WS|FAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | strong_recall_1pct | 1 | [1,1] | 9 |
| WS|FAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | vus_pr | 0.580203 | [0.486292,0.683616] | 9 |
| WS|FAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | weak_coverage_1pct | 0.0512153 | [0,0.121528] | 9 |
| WS|FAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | weak_local_ap | 0.67981 | [0.532683,0.815557] | 9 |
| WS|FAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | weak_local_contrast_iqr | 7.13394 | [4.15553,10.6561] | 9 |
| WS|FAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | weak_recall_1pct | 0.0833333 | [0,0.194444] | 9 |
| WS|FAR | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct | 0.0126643 | [0.00778743,0.0181711] | 9 |
| WS|FAR | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_121_239 | 0.00759344 | [0.00186741,0.0160109] | 9 |
| WS|FAR | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_17_32 | 0.0972222 | [0.0355903,0.177951] | 9 |
| WS|FAR | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_240_1440 | 0.00316072 | [0.00150841,0.00500145] | 9 |
| WS|FAR | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_33_60 | 0.0128968 | [0,0.0322421] | 9 |
| WS|FAR | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_61_120 | 0.0104167 | [0,0.0210648] | 9 |
| WS|FAR | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_9_16 | 0.494792 | [0.302083,0.690972] | 9 |
| WS|FAR | STITCHED_PRESERVE_DET_TRIM_NUM | fa_ep_per_1k_1pct | 0.733025 | [0.540123,0.925926] | 9 |
| WS|FAR | STITCHED_PRESERVE_DET_TRIM_NUM | far_point_1pct | 0.0126643 | [0.00778743,0.0181711] | 9 |
| WS|FAR | STITCHED_PRESERVE_DET_TRIM_NUM | far_point_halo_1pct | 0.00368202 | [0.00191441,0.00563707] | 9 |
| WS|FAR | STITCHED_PRESERVE_DET_TRIM_NUM | joint_recall_1pct | 0.388889 | [0.138889,0.694444] | 9 |
| WS|FAR | STITCHED_PRESERVE_DET_TRIM_NUM | shift128_inner64_coverage_1pct | 0.414931 | [0.175326,0.677951] | 9 |
| WS|FAR | STITCHED_PRESERVE_DET_TRIM_NUM | strong_coverage_1pct | 0.77908 | [0.682503,0.881727] | 9 |
| WS|FAR | STITCHED_PRESERVE_DET_TRIM_NUM | strong_local_ap | 0.958336 | [0.935953,0.980254] | 9 |
| WS|FAR | STITCHED_PRESERVE_DET_TRIM_NUM | strong_recall_1pct | 1 | [1,1] | 9 |
| WS|FAR | STITCHED_PRESERVE_DET_TRIM_NUM | vus_pr | 0.609592 | [0.536477,0.696644] | 9 |
| WS|FAR | STITCHED_PRESERVE_DET_TRIM_NUM | weak_coverage_1pct | 0.225694 | [0.0677083,0.423611] | 9 |
| WS|FAR | STITCHED_PRESERVE_DET_TRIM_NUM | weak_local_ap | 0.618928 | [0.474442,0.758021] | 9 |
| WS|FAR | STITCHED_PRESERVE_DET_TRIM_NUM | weak_local_contrast_iqr | 6.50141 | [3.76606,9.74898] | 9 |
| WS|FAR | STITCHED_PRESERVE_DET_TRIM_NUM | weak_recall_1pct | 0.388889 | [0.138889,0.694444] | 9 |
| WS|FAR | ZFUSE_NUM | event_outside_far_1pct | 0.0126643 | [0.00778743,0.0181711] | 9 |
| WS|FAR | ZFUSE_NUM | event_outside_far_1pct:FAR_121_239 | 0.00759344 | [0.00186741,0.0160109] | 9 |
| WS|FAR | ZFUSE_NUM | event_outside_far_1pct:FAR_17_32 | 0.0972222 | [0.0355903,0.177951] | 9 |
| WS|FAR | ZFUSE_NUM | event_outside_far_1pct:FAR_240_1440 | 0.00316072 | [0.00150841,0.00500145] | 9 |
| WS|FAR | ZFUSE_NUM | event_outside_far_1pct:FAR_33_60 | 0.0128968 | [0,0.0322421] | 9 |
| WS|FAR | ZFUSE_NUM | event_outside_far_1pct:FAR_61_120 | 0.0104167 | [0,0.0210648] | 9 |
| WS|FAR | ZFUSE_NUM | event_outside_far_1pct:FAR_9_16 | 0.494792 | [0.302083,0.690972] | 9 |
| WS|FAR | ZFUSE_NUM | fa_ep_per_1k_1pct | 0.733025 | [0.540123,0.925926] | 9 |
| WS|FAR | ZFUSE_NUM | far_point_1pct | 0.0126643 | [0.00778743,0.0181711] | 9 |
| WS|FAR | ZFUSE_NUM | far_point_halo_1pct | 0.00368202 | [0.00191441,0.00563707] | 9 |
| WS|FAR | ZFUSE_NUM | joint_recall_1pct | 0.388889 | [0.138889,0.694444] | 9 |
| WS|FAR | ZFUSE_NUM | shift128_inner64_coverage_1pct | 0.30816 | [0.117188,0.53125] | 9 |
| WS|FAR | ZFUSE_NUM | strong_coverage_1pct | 0.732205 | [0.65191,0.823568] | 9 |
| WS|FAR | ZFUSE_NUM | strong_local_ap | 0.958336 | [0.935953,0.980254] | 9 |
| WS|FAR | ZFUSE_NUM | strong_recall_1pct | 1 | [1,1] | 9 |
| WS|FAR | ZFUSE_NUM | vus_pr | 0.601924 | [0.534184,0.681674] | 9 |
| WS|FAR | ZFUSE_NUM | weak_coverage_1pct | 0.225694 | [0.0677083,0.423611] | 9 |
| WS|FAR | ZFUSE_NUM | weak_local_ap | 0.618928 | [0.474442,0.758021] | 9 |
| WS|FAR | ZFUSE_NUM | weak_local_contrast_iqr | 6.50141 | [3.76606,9.74898] | 9 |
| WS|FAR | ZFUSE_NUM | weak_recall_1pct | 0.388889 | [0.138889,0.694444] | 9 |
| WS|NEAR | BASE_LMP | event_outside_far_1pct | 0.0513835 | [0.037391,0.0673435] | 9 |
| WS|NEAR | BASE_LMP | event_outside_far_1pct:FAR_121_239 | 0.0231034 | [0.000877193,0.057047] | 9 |
| WS|NEAR | BASE_LMP | event_outside_far_1pct:FAR_17_32 | 0.768229 | [0.650174,0.873264] | 9 |
| WS|NEAR | BASE_LMP | event_outside_far_1pct:FAR_240_1440 | 0.00172409 | [0,0.00517227] | 9 |
| WS|NEAR | BASE_LMP | event_outside_far_1pct:FAR_33_60 | 0.210813 | [0.102183,0.33631] | 9 |
| WS|NEAR | BASE_LMP | event_outside_far_1pct:FAR_61_120 | 0.0708333 | [0.00509259,0.147917] | 9 |
| WS|NEAR | BASE_LMP | event_outside_far_1pct:FAR_9_16 | 1 | [1,1] | 9 |
| WS|NEAR | BASE_LMP | fa_ep_per_1k_1pct | 0.212191 | [0.0192901,0.482253] | 9 |
| WS|NEAR | BASE_LMP | far_point_1pct | 0.0513835 | [0.037391,0.0673435] | 9 |
| WS|NEAR | BASE_LMP | far_point_halo_1pct | 0.00211595 | [0,0.00634786] | 9 |
| WS|NEAR | BASE_LMP | joint_recall_1pct | 0.305556 | [0.111111,0.5] | 9 |
| WS|NEAR | BASE_LMP | shift128_inner64_coverage_1pct | 0.905382 | [0.796875,1] | 9 |
| WS|NEAR | BASE_LMP | strong_coverage_1pct | 0.976345 | [0.949219,1] | 9 |
| WS|NEAR | BASE_LMP | strong_local_ap | 0.966292 | [0.933156,0.994994] | 9 |
| WS|NEAR | BASE_LMP | strong_recall_1pct | 1 | [1,1] | 9 |
| WS|NEAR | BASE_LMP | vus_pr | 0.500989 | [0.462405,0.539755] | 9 |
| WS|NEAR | BASE_LMP | weak_coverage_1pct | 0.21875 | [0.0833333,0.364583] | 9 |
| WS|NEAR | BASE_LMP | weak_local_ap | 0.1414 | [0.112673,0.172481] | 9 |
| WS|NEAR | BASE_LMP | weak_local_contrast_iqr | 0.0128845 | [0.00979432,0.0163663] | 9 |
| WS|NEAR | BASE_LMP | weak_recall_1pct | 0.305556 | [0.111111,0.5] | 9 |
| WS|NEAR | BASE_P | event_outside_far_1pct | 0.0189091 | [0.0147325,0.0234789] | 9 |
| WS|NEAR | BASE_P | event_outside_far_1pct:FAR_121_239 | 0.00450632 | [0,0.0130093] | 9 |
| WS|NEAR | BASE_P | event_outside_far_1pct:FAR_17_32 | 0.189236 | [0.113715,0.267361] | 9 |
| WS|NEAR | BASE_P | event_outside_far_1pct:FAR_240_1440 | 0.00184438 | [0,0.00553315] | 9 |
| WS|NEAR | BASE_P | event_outside_far_1pct:FAR_33_60 | 0.0173611 | [0,0.0510913] | 9 |
| WS|NEAR | BASE_P | event_outside_far_1pct:FAR_61_120 | 0 | [0,0] | 9 |
| WS|NEAR | BASE_P | event_outside_far_1pct:FAR_9_16 | 0.960069 | [0.914931,0.994792] | 9 |
| WS|NEAR | BASE_P | fa_ep_per_1k_1pct | 0.135031 | [0.0192901,0.308642] | 9 |
| WS|NEAR | BASE_P | far_point_1pct | 0.0189091 | [0.0147325,0.0234789] | 9 |
| WS|NEAR | BASE_P | far_point_halo_1pct | 0.00226145 | [0,0.00678434] | 9 |
| WS|NEAR | BASE_P | joint_recall_1pct | 0.222222 | [0.0833333,0.361111] | 9 |
| WS|NEAR | BASE_P | shift128_inner64_coverage_1pct | 0.539931 | [0.252604,0.823785] | 9 |
| WS|NEAR | BASE_P | strong_coverage_1pct | 0.857205 | [0.767578,0.944661] | 9 |
| WS|NEAR | BASE_P | strong_local_ap | 0.950374 | [0.90288,0.988316] | 9 |
| WS|NEAR | BASE_P | strong_recall_1pct | 1 | [1,1] | 9 |
| WS|NEAR | BASE_P | vus_pr | 0.531657 | [0.479709,0.581543] | 9 |
| WS|NEAR | BASE_P | weak_coverage_1pct | 0.164931 | [0.0451389,0.303819] | 9 |
| WS|NEAR | BASE_P | weak_local_ap | 0.328709 | [0.219412,0.451123] | 9 |
| WS|NEAR | BASE_P | weak_local_contrast_iqr | 0.0266063 | [0.020528,0.0335473] | 9 |
| WS|NEAR | BASE_P | weak_recall_1pct | 0.222222 | [0.0833333,0.361111] | 9 |
| WS|NEAR | NUM_knn1_m4 | event_outside_far_1pct | 0.00835988 | [0.0020189,0.0158427] | 9 |
| WS|NEAR | NUM_knn1_m4 | event_outside_far_1pct:FAR_121_239 | 0.0114357 | [0.00218896,0.0226541] | 9 |
| WS|NEAR | NUM_knn1_m4 | event_outside_far_1pct:FAR_17_32 | 0 | [0,0] | 9 |
| WS|NEAR | NUM_knn1_m4 | event_outside_far_1pct:FAR_240_1440 | 0.00843973 | [0.00229601,0.0156919] | 9 |
| WS|NEAR | NUM_knn1_m4 | event_outside_far_1pct:FAR_33_60 | 0 | [0,0] | 9 |
| WS|NEAR | NUM_knn1_m4 | event_outside_far_1pct:FAR_61_120 | 0.0087963 | [0,0.0212963] | 9 |
| WS|NEAR | NUM_knn1_m4 | event_outside_far_1pct:FAR_9_16 | 0 | [0,0] | 9 |
| WS|NEAR | NUM_knn1_m4 | fa_ep_per_1k_1pct | 1.33102 | [0.270062,2.66204] | 9 |
| WS|NEAR | NUM_knn1_m4 | far_point_1pct | 0.00835988 | [0.0020189,0.0158427] | 9 |
| WS|NEAR | NUM_knn1_m4 | far_point_halo_1pct | 0.00956112 | [0.00251223,0.0178006] | 9 |
| WS|NEAR | NUM_knn1_m4 | joint_recall_1pct | 0.138889 | [0,0.277778] | 9 |
| WS|NEAR | NUM_knn1_m4 | shift128_inner64_coverage_1pct | 0.00694444 | [0,0.0208333] | 9 |
| WS|NEAR | NUM_knn1_m4 | strong_coverage_1pct | 0.543403 | [0.537326,0.550781] | 9 |
| WS|NEAR | NUM_knn1_m4 | strong_local_ap | 0.823092 | [0.762615,0.883775] | 9 |
| WS|NEAR | NUM_knn1_m4 | strong_recall_1pct | 1 | [1,1] | 9 |
| WS|NEAR | NUM_knn1_m4 | vus_pr | 0.484592 | [0.384106,0.588291] | 9 |
| WS|NEAR | NUM_knn1_m4 | weak_coverage_1pct | 0.0329861 | [0,0.0694444] | 9 |
| WS|NEAR | NUM_knn1_m4 | weak_local_ap | 0.571882 | [0.430443,0.702095] | 9 |
| WS|NEAR | NUM_knn1_m4 | weak_local_contrast_iqr | 0.492763 | [0.390134,0.627749] | 9 |
| WS|NEAR | NUM_knn1_m4 | weak_recall_1pct | 0.138889 | [0,0.277778] | 9 |
| WS|NEAR | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct | 0.00627097 | [0.00336694,0.00916829] | 9 |
| WS|NEAR | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_121_239 | 0.00704285 | [0.00257122,0.0122329] | 9 |
| WS|NEAR | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_17_32 | 0.00520833 | [0,0.015625] | 9 |
| WS|NEAR | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_240_1440 | 0.00496522 | [0.00246196,0.00756077] | 9 |
| WS|NEAR | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_33_60 | 0.00793651 | [0,0.0188492] | 9 |
| WS|NEAR | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_61_120 | 0.0113426 | [0.0025463,0.0212963] | 9 |
| WS|NEAR | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_9_16 | 0.0295139 | [0.00520833,0.0659722] | 9 |
| WS|NEAR | PRESERVE_VIEWEX_DET_TRIM_NUM | fa_ep_per_1k_1pct | 0.906636 | [0.462963,1.33102] | 9 |
| WS|NEAR | PRESERVE_VIEWEX_DET_TRIM_NUM | far_point_1pct | 0.00627097 | [0.00336694,0.00916829] | 9 |
| WS|NEAR | PRESERVE_VIEWEX_DET_TRIM_NUM | far_point_halo_1pct | 0.00591527 | [0.00296424,0.0089262] | 9 |
| WS|NEAR | PRESERVE_VIEWEX_DET_TRIM_NUM | joint_recall_1pct | 0.472222 | [0.222222,0.75] | 9 |
| WS|NEAR | PRESERVE_VIEWEX_DET_TRIM_NUM | shift128_inner64_coverage_1pct | 0.262153 | [0.107639,0.475694] | 9 |
| WS|NEAR | PRESERVE_VIEWEX_DET_TRIM_NUM | strong_coverage_1pct | 0.659288 | [0.593316,0.754774] | 9 |
| WS|NEAR | PRESERVE_VIEWEX_DET_TRIM_NUM | strong_local_ap | 0.858546 | [0.787341,0.927649] | 9 |
| WS|NEAR | PRESERVE_VIEWEX_DET_TRIM_NUM | strong_recall_1pct | 1 | [1,1] | 9 |
| WS|NEAR | PRESERVE_VIEWEX_DET_TRIM_NUM | vus_pr | 0.586901 | [0.473584,0.702365] | 9 |
| WS|NEAR | PRESERVE_VIEWEX_DET_TRIM_NUM | weak_coverage_1pct | 0.257812 | [0.09375,0.449653] | 9 |
| WS|NEAR | PRESERVE_VIEWEX_DET_TRIM_NUM | weak_local_ap | 0.681064 | [0.50442,0.837559] | 9 |
| WS|NEAR | PRESERVE_VIEWEX_DET_TRIM_NUM | weak_local_contrast_iqr | 6.87018 | [3.90782,10.4571] | 9 |
| WS|NEAR | PRESERVE_VIEWEX_DET_TRIM_NUM | weak_recall_1pct | 0.472222 | [0.222222,0.75] | 9 |
| WS|NEAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct | 0.0332045 | [0.0146807,0.0528097] | 9 |
| WS|NEAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_121_239 | 0.0306952 | [0,0.0793735] | 9 |
| WS|NEAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_17_32 | 0.324653 | [0.136285,0.53125] | 9 |
| WS|NEAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_240_1440 | 0.000608907 | [0,0.00147878] | 9 |
| WS|NEAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_33_60 | 0.273313 | [0.108631,0.450397] | 9 |
| WS|NEAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_61_120 | 0.0430556 | [0.00833333,0.0916667] | 9 |
| WS|NEAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_9_16 | 0.425347 | [0.204861,0.638889] | 9 |
| WS|NEAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | fa_ep_per_1k_1pct | 0.597994 | [0.212191,1.06096] | 9 |
| WS|NEAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | far_point_1pct | 0.0332045 | [0.0146807,0.0528097] | 9 |
| WS|NEAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | far_point_halo_1pct | 0.000735348 | [0,0.00178303] | 9 |
| WS|NEAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | joint_recall_1pct | 0.138889 | [0,0.333333] | 9 |
| WS|NEAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | shift128_inner64_coverage_1pct | 0.595486 | [0.333333,0.837674] | 9 |
| WS|NEAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | strong_coverage_1pct | 0.821398 | [0.705507,0.926866] | 9 |
| WS|NEAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | strong_local_ap | 0.914287 | [0.841812,0.975125] | 9 |
| WS|NEAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | strong_recall_1pct | 1 | [1,1] | 9 |
| WS|NEAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | vus_pr | 0.551987 | [0.452579,0.658994] | 9 |
| WS|NEAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | weak_coverage_1pct | 0.0789931 | [0,0.18316] | 9 |
| WS|NEAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | weak_local_ap | 0.37854 | [0.204165,0.563148] | 9 |
| WS|NEAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | weak_local_contrast_iqr | 7.36724 | [4.21868,11.2203] | 9 |
| WS|NEAR | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | weak_recall_1pct | 0.138889 | [0,0.333333] | 9 |
| WS|NEAR | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct | 0.0123456 | [0.00751037,0.0172773] | 9 |
| WS|NEAR | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_121_239 | 0.00467471 | [0,0.00966234] | 9 |
| WS|NEAR | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_17_32 | 0.0972222 | [0.0338542,0.165799] | 9 |
| WS|NEAR | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_240_1440 | 0.0037616 | [0.00159399,0.00602177] | 9 |
| WS|NEAR | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_33_60 | 0.0223214 | [0.00496032,0.0431548] | 9 |
| WS|NEAR | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_61_120 | 0.00949074 | [0,0.0233796] | 9 |
| WS|NEAR | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_9_16 | 0.435764 | [0.288194,0.569444] | 9 |
| WS|NEAR | STITCHED_PRESERVE_DET_TRIM_NUM | fa_ep_per_1k_1pct | 0.752315 | [0.327932,1.19599] | 9 |
| WS|NEAR | STITCHED_PRESERVE_DET_TRIM_NUM | far_point_1pct | 0.0123456 | [0.00751037,0.0172773] | 9 |
| WS|NEAR | STITCHED_PRESERVE_DET_TRIM_NUM | far_point_halo_1pct | 0.00458515 | [0.001945,0.00736483] | 9 |
| WS|NEAR | STITCHED_PRESERVE_DET_TRIM_NUM | joint_recall_1pct | 0.444444 | [0.194444,0.722222] | 9 |
| WS|NEAR | STITCHED_PRESERVE_DET_TRIM_NUM | shift128_inner64_coverage_1pct | 0.296007 | [0.0850694,0.552083] | 9 |
| WS|NEAR | STITCHED_PRESERVE_DET_TRIM_NUM | strong_coverage_1pct | 0.712891 | [0.617405,0.821832] | 9 |
| WS|NEAR | STITCHED_PRESERVE_DET_TRIM_NUM | strong_local_ap | 0.945057 | [0.904,0.981128] | 9 |
| WS|NEAR | STITCHED_PRESERVE_DET_TRIM_NUM | strong_recall_1pct | 1 | [1,1] | 9 |
| WS|NEAR | STITCHED_PRESERVE_DET_TRIM_NUM | vus_pr | 0.611581 | [0.527459,0.701756] | 9 |
| WS|NEAR | STITCHED_PRESERVE_DET_TRIM_NUM | weak_coverage_1pct | 0.247396 | [0.0798611,0.450521] | 9 |
| WS|NEAR | STITCHED_PRESERVE_DET_TRIM_NUM | weak_local_ap | 0.490692 | [0.366279,0.61171] | 9 |
| WS|NEAR | STITCHED_PRESERVE_DET_TRIM_NUM | weak_local_contrast_iqr | 6.24596 | [3.45739,9.57703] | 9 |
| WS|NEAR | STITCHED_PRESERVE_DET_TRIM_NUM | weak_recall_1pct | 0.444444 | [0.194444,0.722222] | 9 |
| WS|NEAR | ZFUSE_NUM | event_outside_far_1pct | 0.0123456 | [0.00751037,0.0172773] | 9 |
| WS|NEAR | ZFUSE_NUM | event_outside_far_1pct:FAR_121_239 | 0.00467471 | [0,0.00966234] | 9 |
| WS|NEAR | ZFUSE_NUM | event_outside_far_1pct:FAR_17_32 | 0.0972222 | [0.0338542,0.165799] | 9 |
| WS|NEAR | ZFUSE_NUM | event_outside_far_1pct:FAR_240_1440 | 0.0037616 | [0.00159399,0.00602177] | 9 |
| WS|NEAR | ZFUSE_NUM | event_outside_far_1pct:FAR_33_60 | 0.0223214 | [0.00496032,0.0431548] | 9 |
| WS|NEAR | ZFUSE_NUM | event_outside_far_1pct:FAR_61_120 | 0.00949074 | [0,0.0233796] | 9 |
| WS|NEAR | ZFUSE_NUM | event_outside_far_1pct:FAR_9_16 | 0.435764 | [0.288194,0.569444] | 9 |
| WS|NEAR | ZFUSE_NUM | fa_ep_per_1k_1pct | 0.752315 | [0.327932,1.19599] | 9 |
| WS|NEAR | ZFUSE_NUM | far_point_1pct | 0.0123456 | [0.00751037,0.0172773] | 9 |
| WS|NEAR | ZFUSE_NUM | far_point_halo_1pct | 0.00458515 | [0.001945,0.00736483] | 9 |
| WS|NEAR | ZFUSE_NUM | joint_recall_1pct | 0.444444 | [0.194444,0.722222] | 9 |
| WS|NEAR | ZFUSE_NUM | shift128_inner64_coverage_1pct | 0.267361 | [0.0850694,0.481771] | 9 |
| WS|NEAR | ZFUSE_NUM | strong_coverage_1pct | 0.703993 | [0.617188,0.801226] | 9 |
| WS|NEAR | ZFUSE_NUM | strong_local_ap | 0.944811 | [0.903973,0.980746] | 9 |
| WS|NEAR | ZFUSE_NUM | strong_recall_1pct | 1 | [1,1] | 9 |
| WS|NEAR | ZFUSE_NUM | vus_pr | 0.608181 | [0.527251,0.693816] | 9 |
| WS|NEAR | ZFUSE_NUM | weak_coverage_1pct | 0.247396 | [0.0798611,0.450521] | 9 |
| WS|NEAR | ZFUSE_NUM | weak_local_ap | 0.490692 | [0.366279,0.61171] | 9 |
| WS|NEAR | ZFUSE_NUM | weak_local_contrast_iqr | 6.24596 | [3.45739,9.57703] | 9 |
| WS|NEAR | ZFUSE_NUM | weak_recall_1pct | 0.444444 | [0.194444,0.722222] | 9 |
| WS|SAME | BASE_LMP | event_outside_far_1pct | 0.0370437 | [0.0306493,0.0435328] | 9 |
| WS|SAME | BASE_LMP | event_outside_far_1pct:FAR_121_239 | 0 | [0,0] | 9 |
| WS|SAME | BASE_LMP | event_outside_far_1pct:FAR_17_32 | 0.771701 | [0.661458,0.871528] | 9 |
| WS|SAME | BASE_LMP | event_outside_far_1pct:FAR_240_1440 | 0.00173271 | [0,0.00519814] | 9 |
| WS|SAME | BASE_LMP | event_outside_far_1pct:FAR_33_60 | 0.123016 | [0.0340608,0.224537] | 9 |
| WS|SAME | BASE_LMP | event_outside_far_1pct:FAR_61_120 | 0.0176949 | [0.000487329,0.0419737] | 9 |
| WS|SAME | BASE_LMP | event_outside_far_1pct:FAR_9_16 | 1 | [1,1] | 9 |
| WS|SAME | BASE_LMP | fa_ep_per_1k_1pct | 0.0964506 | [0,0.250772] | 9 |
| WS|SAME | BASE_LMP | far_point_1pct | 0.0370437 | [0.0306493,0.0435328] | 9 |
| WS|SAME | BASE_LMP | far_point_halo_1pct | 0.00187618 | [0,0.00562853] | 9 |
| WS|SAME | BASE_LMP | joint_recall_1pct | 0.611111 | [0.416667,0.805556] | 9 |
| WS|SAME | BASE_LMP | shift128_inner64_coverage_1pct | 0.956597 | [0.869792,1] | 9 |
| WS|SAME | BASE_LMP | strong_coverage_1pct | 0.989149 | [0.967448,1] | 9 |
| WS|SAME | BASE_LMP | strong_local_ap | 0.983452 | [0.96925,0.994784] | 9 |
| WS|SAME | BASE_LMP | strong_recall_1pct | 1 | [1,1] | 9 |
| WS|SAME | BASE_LMP | vus_pr | 0.592441 | [0.561605,0.623864] | 9 |
| WS|SAME | BASE_LMP | weak_coverage_1pct | 0.490451 | [0.289062,0.697917] | 9 |
| WS|SAME | BASE_LMP | weak_local_ap | 0.301643 | [0.247131,0.387007] | 9 |
| WS|SAME | BASE_LMP | weak_local_contrast_iqr | 0.00717869 | [0.00411054,0.010293] | 9 |
| WS|SAME | BASE_LMP | weak_recall_1pct | 0.611111 | [0.416667,0.805556] | 9 |
| WS|SAME | BASE_P | event_outside_far_1pct | 0.0176515 | [0.0142025,0.0215345] | 9 |
| WS|SAME | BASE_P | event_outside_far_1pct:FAR_121_239 | 0 | [0,0] | 9 |
| WS|SAME | BASE_P | event_outside_far_1pct:FAR_17_32 | 0.179688 | [0.0954861,0.28125] | 9 |
| WS|SAME | BASE_P | event_outside_far_1pct:FAR_240_1440 | 0.0018197 | [0,0.0054591] | 9 |
| WS|SAME | BASE_P | event_outside_far_1pct:FAR_33_60 | 0.00925926 | [0,0.0251323] | 9 |
| WS|SAME | BASE_P | event_outside_far_1pct:FAR_61_120 | 0.00236355 | [0,0.00570175] | 9 |
| WS|SAME | BASE_P | event_outside_far_1pct:FAR_9_16 | 0.951389 | [0.916667,0.982639] | 9 |
| WS|SAME | BASE_P | fa_ep_per_1k_1pct | 0.0771605 | [0,0.231481] | 9 |
| WS|SAME | BASE_P | far_point_1pct | 0.0176515 | [0.0142025,0.0215345] | 9 |
| WS|SAME | BASE_P | far_point_halo_1pct | 0.00196947 | [0,0.0059084] | 9 |
| WS|SAME | BASE_P | joint_recall_1pct | 0.305556 | [0.138889,0.472222] | 9 |
| WS|SAME | BASE_P | shift128_inner64_coverage_1pct | 0.644097 | [0.411458,0.861979] | 9 |
| WS|SAME | BASE_P | strong_coverage_1pct | 0.892144 | [0.816835,0.95791] | 9 |
| WS|SAME | BASE_P | strong_local_ap | 0.980816 | [0.966348,0.993088] | 9 |
| WS|SAME | BASE_P | strong_recall_1pct | 1 | [1,1] | 9 |
| WS|SAME | BASE_P | vus_pr | 0.598382 | [0.564087,0.632966] | 9 |
| WS|SAME | BASE_P | weak_coverage_1pct | 0.213542 | [0.0972222,0.336806] | 9 |
| WS|SAME | BASE_P | weak_local_ap | 0.418464 | [0.318882,0.540714] | 9 |
| WS|SAME | BASE_P | weak_local_contrast_iqr | 0.0156685 | [0.0103528,0.0215146] | 9 |
| WS|SAME | BASE_P | weak_recall_1pct | 0.305556 | [0.138889,0.472222] | 9 |
| WS|SAME | NUM_knn1_m4 | event_outside_far_1pct | 0.00757221 | [0.0020407,0.0140114] | 9 |
| WS|SAME | NUM_knn1_m4 | event_outside_far_1pct:FAR_121_239 | 0.00420168 | [0,0.0102708] | 9 |
| WS|SAME | NUM_knn1_m4 | event_outside_far_1pct:FAR_17_32 | 0 | [0,0] | 9 |
| WS|SAME | NUM_knn1_m4 | event_outside_far_1pct:FAR_240_1440 | 0.00985781 | [0.00288704,0.0178956] | 9 |
| WS|SAME | NUM_knn1_m4 | event_outside_far_1pct:FAR_33_60 | 0.00396825 | [0,0.0119048] | 9 |
| WS|SAME | NUM_knn1_m4 | event_outside_far_1pct:FAR_61_120 | 0 | [0,0] | 9 |
| WS|SAME | NUM_knn1_m4 | event_outside_far_1pct:FAR_9_16 | 0 | [0,0] | 9 |
| WS|SAME | NUM_knn1_m4 | fa_ep_per_1k_1pct | 1.21528 | [0.308642,2.3341] | 9 |
| WS|SAME | NUM_knn1_m4 | far_point_1pct | 0.00757221 | [0.0020407,0.0140114] | 9 |
| WS|SAME | NUM_knn1_m4 | far_point_halo_1pct | 0.0103488 | [0.0029246,0.0190389] | 9 |
| WS|SAME | NUM_knn1_m4 | joint_recall_1pct | 0.138889 | [0,0.277778] | 9 |
| WS|SAME | NUM_knn1_m4 | shift128_inner64_coverage_1pct | 0.0138889 | [0,0.0416667] | 9 |
| WS|SAME | NUM_knn1_m4 | strong_coverage_1pct | 0.544054 | [0.535807,0.557943] | 9 |
| WS|SAME | NUM_knn1_m4 | strong_local_ap | 0.837781 | [0.768351,0.908643] | 9 |
| WS|SAME | NUM_knn1_m4 | strong_recall_1pct | 1 | [1,1] | 9 |
| WS|SAME | NUM_knn1_m4 | vus_pr | 0.487297 | [0.378141,0.604889] | 9 |
| WS|SAME | NUM_knn1_m4 | weak_coverage_1pct | 0.03125 | [0,0.0659722] | 9 |
| WS|SAME | NUM_knn1_m4 | weak_local_ap | 0.534851 | [0.407228,0.654513] | 9 |
| WS|SAME | NUM_knn1_m4 | weak_local_contrast_iqr | 0.465512 | [0.372256,0.580917] | 9 |
| WS|SAME | NUM_knn1_m4 | weak_recall_1pct | 0.138889 | [0,0.277778] | 9 |
| WS|SAME | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct | 0.00686688 | [0.00363576,0.0105352] | 9 |
| WS|SAME | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_121_239 | 0.000466853 | [0,0.00140056] | 9 |
| WS|SAME | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_17_32 | 0.0486111 | [0.0104167,0.09375] | 9 |
| WS|SAME | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_240_1440 | 0.00628273 | [0.00309119,0.00957991] | 9 |
| WS|SAME | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_33_60 | 0.014881 | [0.00198413,0.0324074] | 9 |
| WS|SAME | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_61_120 | 0.00671053 | [0.0014961,0.0134211] | 9 |
| WS|SAME | PRESERVE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_9_16 | 0.0364583 | [0,0.0885417] | 9 |
| WS|SAME | PRESERVE_VIEWEX_DET_TRIM_NUM | fa_ep_per_1k_1pct | 0.964506 | [0.617284,1.35031] | 9 |
| WS|SAME | PRESERVE_VIEWEX_DET_TRIM_NUM | far_point_1pct | 0.00686688 | [0.00363576,0.0105352] | 9 |
| WS|SAME | PRESERVE_VIEWEX_DET_TRIM_NUM | far_point_halo_1pct | 0.00634019 | [0.0028829,0.00994551] | 9 |
| WS|SAME | PRESERVE_VIEWEX_DET_TRIM_NUM | joint_recall_1pct | 0.527778 | [0.305556,0.777778] | 9 |
| WS|SAME | PRESERVE_VIEWEX_DET_TRIM_NUM | shift128_inner64_coverage_1pct | 0.333333 | [0.09375,0.614583] | 9 |
| WS|SAME | PRESERVE_VIEWEX_DET_TRIM_NUM | strong_coverage_1pct | 0.691406 | [0.582899,0.81684] | 9 |
| WS|SAME | PRESERVE_VIEWEX_DET_TRIM_NUM | strong_local_ap | 0.884452 | [0.822847,0.948742] | 9 |
| WS|SAME | PRESERVE_VIEWEX_DET_TRIM_NUM | strong_recall_1pct | 1 | [1,1] | 9 |
| WS|SAME | PRESERVE_VIEWEX_DET_TRIM_NUM | vus_pr | 0.592133 | [0.464809,0.718098] | 9 |
| WS|SAME | PRESERVE_VIEWEX_DET_TRIM_NUM | weak_coverage_1pct | 0.294271 | [0.112847,0.488715] | 9 |
| WS|SAME | PRESERVE_VIEWEX_DET_TRIM_NUM | weak_local_ap | 0.585673 | [0.458964,0.711177] | 9 |
| WS|SAME | PRESERVE_VIEWEX_DET_TRIM_NUM | weak_local_contrast_iqr | 10.7679 | [4.13118,19.2283] | 9 |
| WS|SAME | PRESERVE_VIEWEX_DET_TRIM_NUM | weak_recall_1pct | 0.527778 | [0.305556,0.777778] | 9 |
| WS|SAME | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct | 0.0219597 | [0.00794151,0.0371101] | 9 |
| WS|SAME | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_121_239 | 0 | [0,0] | 9 |
| WS|SAME | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_17_32 | 0.382812 | [0.182292,0.585069] | 9 |
| WS|SAME | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_240_1440 | 0.00111282 | [0,0.00299051] | 9 |
| WS|SAME | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_33_60 | 0.216931 | [0.0132192,0.428571] | 9 |
| WS|SAME | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_61_120 | 0.0233967 | [0,0.0467934] | 9 |
| WS|SAME | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | event_outside_far_1pct:FAR_9_16 | 0.369792 | [0.138889,0.605903] | 9 |
| WS|SAME | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | fa_ep_per_1k_1pct | 0.482253 | [0.289352,0.655864] | 9 |
| WS|SAME | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | far_point_1pct | 0.0219597 | [0.00794151,0.0371101] | 9 |
| WS|SAME | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | far_point_halo_1pct | 0.00120453 | [0,0.00323653] | 9 |
| WS|SAME | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | joint_recall_1pct | 0.555556 | [0.333333,0.777778] | 9 |
| WS|SAME | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | shift128_inner64_coverage_1pct | 0.622396 | [0.403646,0.824653] | 9 |
| WS|SAME | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | strong_coverage_1pct | 0.850694 | [0.768446,0.930339] | 9 |
| WS|SAME | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | strong_local_ap | 0.954567 | [0.929172,0.979856] | 9 |
| WS|SAME | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | strong_recall_1pct | 1 | [1,1] | 9 |
| WS|SAME | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | vus_pr | 0.656969 | [0.561291,0.756033] | 9 |
| WS|SAME | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | weak_coverage_1pct | 0.225694 | [0.0694444,0.431424] | 9 |
| WS|SAME | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | weak_local_ap | 0.436461 | [0.23595,0.646241] | 9 |
| WS|SAME | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | weak_local_contrast_iqr | 32.7457 | [14.299,53.8409] | 9 |
| WS|SAME | SCALE_SAFE_VIEWEX_DET_TRIM_NUM | weak_recall_1pct | 0.555556 | [0.333333,0.777778] | 9 |
| WS|SAME | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct | 0.0154342 | [0.010669,0.0210704] | 9 |
| WS|SAME | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_121_239 | 0 | [0,0] | 9 |
| WS|SAME | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_17_32 | 0.165799 | [0.0807292,0.265625] | 9 |
| WS|SAME | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_240_1440 | 0.00491208 | [0.00257984,0.00731405] | 9 |
| WS|SAME | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_33_60 | 0.0138889 | [0.0026455,0.0277778] | 9 |
| WS|SAME | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_61_120 | 0.014771 | [0.0047271,0.0254101] | 9 |
| WS|SAME | STITCHED_PRESERVE_DET_TRIM_NUM | event_outside_far_1pct:FAR_9_16 | 0.559028 | [0.402778,0.725694] | 9 |
| WS|SAME | STITCHED_PRESERVE_DET_TRIM_NUM | fa_ep_per_1k_1pct | 0.733025 | [0.482253,1.00309] | 9 |
| WS|SAME | STITCHED_PRESERVE_DET_TRIM_NUM | far_point_1pct | 0.0154342 | [0.010669,0.0210704] | 9 |
| WS|SAME | STITCHED_PRESERVE_DET_TRIM_NUM | far_point_halo_1pct | 0.00505889 | [0.00237248,0.00783702] | 9 |
| WS|SAME | STITCHED_PRESERVE_DET_TRIM_NUM | joint_recall_1pct | 0.583333 | [0.361111,0.805556] | 9 |
| WS|SAME | STITCHED_PRESERVE_DET_TRIM_NUM | shift128_inner64_coverage_1pct | 0.392361 | [0.138889,0.697917] | 9 |
| WS|SAME | STITCHED_PRESERVE_DET_TRIM_NUM | strong_coverage_1pct | 0.761936 | [0.649951,0.881727] | 9 |
| WS|SAME | STITCHED_PRESERVE_DET_TRIM_NUM | strong_local_ap | 0.970901 | [0.952903,0.98829] | 9 |
| WS|SAME | STITCHED_PRESERVE_DET_TRIM_NUM | strong_recall_1pct | 1 | [1,1] | 9 |
| WS|SAME | STITCHED_PRESERVE_DET_TRIM_NUM | vus_pr | 0.654808 | [0.578407,0.740958] | 9 |
| WS|SAME | STITCHED_PRESERVE_DET_TRIM_NUM | weak_coverage_1pct | 0.344618 | [0.168403,0.526042] | 9 |
| WS|SAME | STITCHED_PRESERVE_DET_TRIM_NUM | weak_local_ap | 0.52193 | [0.395079,0.656748] | 9 |
| WS|SAME | STITCHED_PRESERVE_DET_TRIM_NUM | weak_local_contrast_iqr | 5.41211 | [2.69764,8.72962] | 9 |
| WS|SAME | STITCHED_PRESERVE_DET_TRIM_NUM | weak_recall_1pct | 0.583333 | [0.361111,0.805556] | 9 |
| WS|SAME | ZFUSE_NUM | event_outside_far_1pct | 0.0154342 | [0.010669,0.0210704] | 9 |
| WS|SAME | ZFUSE_NUM | event_outside_far_1pct:FAR_121_239 | 0 | [0,0] | 9 |
| WS|SAME | ZFUSE_NUM | event_outside_far_1pct:FAR_17_32 | 0.165799 | [0.0807292,0.265625] | 9 |
| WS|SAME | ZFUSE_NUM | event_outside_far_1pct:FAR_240_1440 | 0.00491208 | [0.00257984,0.00731405] | 9 |
| WS|SAME | ZFUSE_NUM | event_outside_far_1pct:FAR_33_60 | 0.0138889 | [0.0026455,0.0277778] | 9 |
| WS|SAME | ZFUSE_NUM | event_outside_far_1pct:FAR_61_120 | 0.014771 | [0.0047271,0.0254101] | 9 |
| WS|SAME | ZFUSE_NUM | event_outside_far_1pct:FAR_9_16 | 0.559028 | [0.402778,0.725694] | 9 |
| WS|SAME | ZFUSE_NUM | fa_ep_per_1k_1pct | 0.733025 | [0.482253,1.00309] | 9 |
| WS|SAME | ZFUSE_NUM | far_point_1pct | 0.0154342 | [0.010669,0.0210704] | 9 |
| WS|SAME | ZFUSE_NUM | far_point_halo_1pct | 0.00505889 | [0.00237248,0.00783702] | 9 |
| WS|SAME | ZFUSE_NUM | joint_recall_1pct | 0.583333 | [0.361111,0.805556] | 9 |
| WS|SAME | ZFUSE_NUM | shift128_inner64_coverage_1pct | 0.392361 | [0.138889,0.697917] | 9 |
| WS|SAME | ZFUSE_NUM | strong_coverage_1pct | 0.761936 | [0.649951,0.881727] | 9 |
| WS|SAME | ZFUSE_NUM | strong_local_ap | 0.970901 | [0.952903,0.98829] | 9 |
| WS|SAME | ZFUSE_NUM | strong_recall_1pct | 1 | [1,1] | 9 |
| WS|SAME | ZFUSE_NUM | vus_pr | 0.653204 | [0.577938,0.737748] | 9 |
| WS|SAME | ZFUSE_NUM | weak_coverage_1pct | 0.344618 | [0.168403,0.526042] | 9 |
| WS|SAME | ZFUSE_NUM | weak_local_ap | 0.52193 | [0.395079,0.656748] | 9 |
| WS|SAME | ZFUSE_NUM | weak_local_contrast_iqr | 5.41211 | [2.69764,8.72962] | 9 |
| WS|SAME | ZFUSE_NUM | weak_recall_1pct | 0.583333 | [0.361111,0.805556] | 9 |

## 完整機器可讀附錄
- `absolute_metric_summary.csv`：全部要求分層 × 方法 × 指標的平均及 base bootstrap CI。
- `per_base_absolute_metrics.csv`：每個 base × 分層 × 方法 × 指標值。
- `per_base_scope_metrics.csv`：每個 base × scope × 方法 × 指標值。
- `paired_deltas.csv`：所有候選對照 paired delta、95% CI 與正／負 base 數。
- `thresholds_outer_lobo.csv`：每個 held base、方法的 outer-LOBO 門檻與 gate。
- `h1_22_criteria.csv`、`secondary_candidate_criteria.csv`、`h2_h3_criteria.csv`、`scope_metric_summary.csv`、`scope_checks.csv`。
- `CONFIRM_RESULTS.json`：完整遠端衍生結果與 render hashes；本機副本不含 token tensor。

## 事實與推論界線
- 【事實】表格數值是按 frozen prereg、固定方法與 outer-LOBO 執行所得的資料摘要。
- 【推論】H1/H2/H3 措辭僅按 §3 預定規則；H2/H3 為次要，多重比較限制仍適用。
- Scope 僅描述；不得用於救回或推翻 H1。負結果照預先登記規則列報。
